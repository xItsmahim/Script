import gc
import json
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import ultralytics
from ultralytics import YOLO
import yaml

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
LEAKFREE_DIR = SCRIPT_DIR / "revision_week1_audit_benchmark" / "leakfree_dataset_70_15_15"
DATA_YAML = LEAKFREE_DIR / "leakfree_data.yaml"
OUT_ROOT = SCRIPT_DIR / "revision_week2_leakfree_3seed"
RUNS_DIR = OUT_ROOT / "train_runs"
EVAL_DIR = OUT_ROOT / "test_evals"

MODELS = {
    "YOLOv5nu": "yolov5nu.pt",
    "YOLOv8n": "yolov8n.pt",
    "YOLOv9s": "yolov9s.pt",
}
SEEDS = [0, 42, 123]

# Exact training protocol matching manuscript Section 2.3 (Windows-safe workers=2)
TRAIN_EPOCHS = 50
IMGSZ = 640
BATCH_SIZE = 16
WORKERS = 2

# Latency profiler iterations (run once per architecture on seed 42)
BENCH_WARMUP = 30
BENCH_ITERS = 200
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ==============================================================================
# 2. BUILD STRATIFIED LEAK-FREE TEST YAMLS (NO DUPLICATE IMAGE COPYING)
# ==============================================================================
def build_stratified_test_yamls() -> dict[str, tuple[Path, int]]:
    """Splits test/images into Full, Synthetic Underwater, and Terrestrial subsets via .txt lists."""
    test_img_dir = LEAKFREE_DIR / "test" / "images"
    test_lbl_dir = LEAKFREE_DIR / "test" / "labels"
    if not test_img_dir.is_dir():
        raise FileNotFoundError(f"Leak-free test folder not found: {test_img_dir}")

    all_imgs = sorted([p for p in test_img_dir.iterdir() if p.suffix.lower() in VALID_EXTS])
    syn_imgs = []
    terr_imgs = []
    bg_only_imgs = []

    for p in all_imgs:
        lbl = test_lbl_dir / f"{p.stem}.txt"
        has_box = lbl.is_file() and lbl.stat().st_size > 0
        if not has_box:
            bg_only_imgs.append(p)
        if "synthetic_hilsa" in p.name.lower():
            syn_imgs.append(p)
        elif has_box:
            terr_imgs.append(p)

    subset_dir = OUT_ROOT / "stratified_test_yamls"
    subset_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic Underwater test includes synthetic_hilsa + background-only river negatives
    syn_with_neg = sorted(set(syn_imgs).union(set(bg_only_imgs)))

    subsets = {
        "Test_Full": all_imgs,
        "Test_Synthetic_Underwater": syn_with_neg,
        "Test_Terrestrial_Only": terr_imgs,
    }

    yaml_registry: dict[str, tuple[Path, int]] = {}
    print("\n=== STRATIFIED LEAK-FREE TEST SUBSETS ===")
    for name, img_list in subsets.items():
        if not img_list:
            continue
        txt_path = subset_dir / f"{name}.txt"
        txt_path.write_text("\n".join(str(p.resolve()) for p in img_list), encoding="utf-8")

        yml_path = subset_dir / f"{name}.yaml"
        cfg = {
            "path": str(LEAKFREE_DIR.resolve()),
            "train": "train/images",
            "val": "val/images",
            "test": str(txt_path.resolve()),
            "names": {0: "Hilsa"},
        }
        with open(yml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        yaml_registry[name] = (yml_path, len(img_list))
        print(f"  {name:26s}: {len(img_list):4d} images -> {yml_path.name}")

    return yaml_registry


# ==============================================================================
# 3. RESUMABLE 3-SEED TRAINING LOOP (LOGS TRAIN TIME & PEAK TRAIN VRAM)
# ==============================================================================
def is_run_complete(run_dir: Path, expected_epochs: int) -> bool:
    best_pt = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"
    if not (best_pt.is_file() and results_csv.is_file()):
        return False
    try:
        df = pd.read_csv(results_csv)
        return len(df) >= expected_epochs
    except Exception:
        return False


def train_all_seeds() -> dict[tuple[str, int], dict]:
    """Trains YOLOv5nu, YOLOv8n, YOLOv9s across 3 seeds, skipping finished runs and resuming partial ones."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    meta_map: dict[tuple[str, int], dict] = {}
    total_jobs = len(MODELS) * len(SEEDS)
    job_idx = 0

    print(f"\n=== STAGE 1/3: 3-SEED LEAK-FREE TRAINING ({total_jobs} RUNS) ===")
    print(f"Hardware: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} "
          f"| PyTorch: {torch.__version__} | Ultralytics: {ultralytics.__version__}")

    def read_total_train_min(results_csv: Path, fallback_min: float) -> float:
        try:
            res_df = pd.read_csv(results_csv)
            res_df.columns = [c.strip() for c in res_df.columns]
            if "time" in res_df.columns and len(res_df) > 0:
                return round(float(res_df["time"].iloc[-1]) / 60.0, 2)
        except Exception:
            pass
        return round(fallback_min, 2)

    for model_name, ckpt in MODELS.items():
        for seed in SEEDS:
            job_idx += 1
            run_name = f"{model_name}_seed{seed}"
            run_dir = RUNS_DIR / run_name
            meta_json = run_dir / "run_meta.json"
            last_pt = run_dir / "weights" / "last.pt"
            results_csv = run_dir / "results.csv"

            if is_run_complete(run_dir, TRAIN_EPOCHS):
                print(f"[{job_idx}/{total_jobs}] [SKIP - ALREADY COMPLETE] {run_name}")
                if meta_json.is_file():
                    meta = json.loads(meta_json.read_text(encoding="utf-8"))
                else:
                    meta = {
                        "train_time_min": read_total_train_min(results_csv, np.nan),
                        "peak_train_vram_mb": np.nan,
                    }
                meta["weights"] = str(run_dir / "weights" / "best.pt")
                meta_map[(model_name, seed)] = meta
                continue

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()

            # Resume in-place if a partial checkpoint exists (e.g., YOLOv5nu_seed123 at epoch 38)
            if last_pt.is_file():
                print(f"\n[{job_idx}/{total_jobs}] Resuming {run_name} from {last_pt}...")
                model = YOLO(str(last_pt))
                model.train(resume=True)
            else:
                batch_try = BATCH_SIZE
                while True:
                    try:
                        print(
                            f"\n[{job_idx}/{total_jobs}] Training {run_name} "
                            f"(seed={seed}, epochs={TRAIN_EPOCHS}, batch={batch_try})..."
                        )
                        model = YOLO(ckpt)
                        model.train(
                            data=str(DATA_YAML),
                            epochs=TRAIN_EPOCHS,
                            imgsz=IMGSZ,
                            batch=batch_try,
                            optimizer="AdamW",
                            lr0=0.001,
                            momentum=0.9,
                            weight_decay=0.0005,
                            cos_lr=True,
                            seed=seed,
                            deterministic=True,
                            workers=WORKERS,
                            cache=False,
                            project=str(RUNS_DIR),
                            name=run_name,
                            exist_ok=True,
                            plots=True,
                            verbose=True,
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        if batch_try <= 8:
                            raise
                        print(f"[WARN] CUDA OOM on {run_name} with batch={batch_try}. Retrying with batch=8...")
                        batch_try = 8
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()

            elapsed_min = (time.perf_counter() - t0) / 60.0
            train_min = read_total_train_min(results_csv, elapsed_min)
            peak_train_vram = (
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                if torch.cuda.is_available()
                else np.nan
            )

            meta = {
                "model": model_name,
                "seed": seed,
                "pretrained_ckpt": ckpt,
                "train_time_min": train_min,
                "peak_train_vram_mb": peak_train_vram,
                "weights": str(run_dir / "weights" / "best.pt"),
            }
            meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            meta_map[(model_name, seed)] = meta
            print(f"[DONE] {run_name} | Train Time: {train_min:.2f} min | Peak Train VRAM: {peak_train_vram} MB")

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return meta_map

# ==============================================================================
# 4. COMPLEXITY, LATENCY & STRATIFIED TEST EVALUATION
# ==============================================================================
def profile_architecture(weights_path: Path, sample_frame: np.ndarray) -> dict:
    """Profiles Size, Params, GFLOPs, Peak Inference VRAM, Stage Latencies, and FPS."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    mdl = YOLO(str(weights_path))
    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2)
    params_m = round(sum(p.numel() for p in mdl.model.parameters()) / 1e6, 3)

    gflops = np.nan
    try:
        info = mdl.info(verbose=False)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            gflops = round(float(info[3]), 2)
    except Exception:
        pass

    for _ in range(BENCH_WARMUP):
        mdl.predict(sample_frame, imgsz=IMGSZ, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    pre_ms, inf_ms, nms_ms, wall_ms = [], [], [], []
    for _ in range(BENCH_ITERS):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = mdl.predict(sample_frame, imgsz=IMGSZ, verbose=False)[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        pre_ms.append(res.speed["preprocess"])
        inf_ms.append(res.speed["inference"])
        nms_ms.append(res.speed["postprocess"])

    peak_inf_vram = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else np.nan
    )
    total_ms = float(np.mean(pre_ms) + np.mean(inf_ms) + np.mean(nms_ms))
    fps = round(1000.0 / max(total_ms, 1e-6), 1)

    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "Size_MB": size_mb,
        "Params_M": params_m,
        "GFLOPs": gflops,
        "Peak_Inf_VRAM_MB": peak_inf_vram,
        "Total_Latency_ms": round(total_ms, 3),
        "Wall_ms_Mean": round(float(np.mean(wall_ms)), 3),
        "Wall_ms_Std": round(float(np.std(wall_ms)), 3),
        "FPS": fps,
    }


def extract_cm_counts(metrics) -> tuple[int, int, int]:
    """Extracts (TP, FP, FN) from Ultralytics confusion matrix (requires plots=True)."""
    try:
        cm = metrics.confusion_matrix.matrix
        tp = int(round(cm[0, 0]))
        fp = int(round(cm[0, 1]))
        fn = int(round(cm[1, 0]))
        return tp, fp, fn
    except Exception:
        return -1, -1, -1


def evaluate_all_runs(meta_map: dict, test_yamls: dict[str, tuple[Path, int]]) -> None:
    """Evaluates all 9 trained models across all stratified test subsets and writes mean +/- SD."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    test_img_dir = LEAKFREE_DIR / "test" / "images"
    sample_img_path = next((p for p in sorted(test_img_dir.iterdir()) if p.suffix.lower() in VALID_EXTS), None)
    sample_frame = cv2.imread(str(sample_img_path))

    print("\n=== STAGE 2/3: PROFILING ARCHITECTURE COMPLEXITY & LATENCY ===")
    arch_profiles = {}
    for model_name in MODELS:
        w_ref = Path(meta_map[(model_name, SEEDS[1])]["weights"])  # Seed 42 reference checkpoint
        arch_profiles[model_name] = profile_architecture(w_ref, sample_frame)
        print(f"  {model_name}: {arch_profiles[model_name]}")

    print("\n=== STAGE 3/3: EVALUATING ALL 9 CHECKPOINTS ACROSS STRATIFIED TEST SETS ===")
    raw_rows = []
    for model_name in MODELS:
        for seed in SEEDS:
            meta = meta_map[(model_name, seed)]
            w_path = Path(meta["weights"])
            mdl = YOLO(str(w_path))

            for subset_name, (yml_path, n_imgs) in test_yamls.items():
                eval_tag = f"{model_name}_seed{seed}_{subset_name}"
                # plots=True guarantees confusion_matrix is populated (fixes TP/FP/FN = 0)
                metrics = mdl.val(
                    data=str(yml_path),
                    split="test",
                    imgsz=IMGSZ,
                    conf=0.25,
                    iou=0.50,
                    workers=WORKERS,
                    plots=True,
                    project=str(EVAL_DIR),
                    name=eval_tag,
                    exist_ok=True,
                    verbose=False,
                )
                p_val = float(metrics.box.mp)
                r_val = float(metrics.box.mr)
                f1_val = (2.0 * p_val * r_val) / max(p_val + r_val, 1e-8)
                tp, fp, fn = extract_cm_counts(metrics)

                row = {
                    "Model": model_name,
                    "Seed": seed,
                    "Subset": subset_name,
                    "Test_Images": n_imgs,
                    "Train_Time_min": meta["train_time_min"],
                    "Peak_Train_VRAM_MB": meta["peak_train_vram_mb"],
                    **arch_profiles[model_name],
                    "Precision": round(p_val, 4),
                    "Recall": round(r_val, 4),
                    "F1_Score": round(f1_val, 4),
                    "mAP50": round(float(metrics.box.map50), 4),
                    "mAP50_95": round(float(metrics.box.map), 4),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                }
                raw_rows.append(row)
                print(
                    f"  {eval_tag:42s} -> P={row['Precision']:.4f} R={row['Recall']:.4f} "
                    f"mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50_95']:.4f} (TP={tp}, FP={fp}, FN={fn})"
                )

            del mdl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_df = pd.DataFrame(raw_rows)
    raw_csv = OUT_ROOT / "leakfree_3seed_raw_runs.csv"
    raw_df.to_csv(raw_csv, index=False)

    # Aggregate Mean +/- SD across the 3 random seeds
    metric_cols = ["Precision", "Recall", "F1_Score", "mAP50", "mAP50_95", "Train_Time_min", "TP", "FP", "FN"]
    summary_rows = []
    for (subset_name, model_name), grp in raw_df.groupby(["Subset", "Model"], sort=False):
        rec = {
            "Subset": subset_name,
            "Model": model_name,
            "Test_Images": int(grp["Test_Images"].iloc[0]),
            "Size_MB": grp["Size_MB"].iloc[0],
            "Params_M": grp["Params_M"].iloc[0],
            "GFLOPs": grp["GFLOPs"].iloc[0],
            "Peak_Inf_VRAM_MB": grp["Peak_Inf_VRAM_MB"].iloc[0],
            "Total_Latency_ms": grp["Total_Latency_ms"].iloc[0],
            "FPS": grp["FPS"].iloc[0],
        }
        for col in metric_cols:
            rec[f"{col}_Mean"] = round(float(grp[col].mean()), 4)
            rec[f"{col}_SD"] = round(float(grp[col].std(ddof=1)), 4)
        summary_rows.append(rec)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = OUT_ROOT / "leakfree_3seed_summary_mean_std.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n=== LEAK-FREE 3-SEED SUMMARY (MEAN +/- SD) ===")
    for subset_name in summary_df["Subset"].unique():
        sub = summary_df[summary_df["Subset"] == subset_name]
        print(f"\n--- {subset_name} (n={sub['Test_Images'].iloc[0]} images) ---")
        for _, r in sub.iterrows():
            print(
                f"  {r['Model']:8s} | P={r['Precision_Mean']:.4f}±{r['Precision_SD']:.4f} | "
                f"R={r['Recall_Mean']:.4f}±{r['Recall_SD']:.4f} | "
                f"F1={r['F1_Score_Mean']:.4f}±{r['F1_Score_SD']:.4f} | "
                f"mAP50={r['mAP50_Mean']:.4f}±{r['mAP50_SD']:.4f} | "
                f"mAP50-95={r['mAP50_95_Mean']:.4f}±{r['mAP50_95_SD']:.4f} | "
                f"TP={r['TP_Mean']:.1f} FP={r['FP_Mean']:.1f} FN={r['FN_Mean']:.1f}"
            )

    # Export publication-ready LaTeX table for Test_Full + Test_Synthetic_Underwater
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Leak-Free 3-Seed Performance (Mean $\pm$ SD, Seeds 0/42/123) and Computational Efficiency on RTX 4060 Ti (640$\times$640).}",
        r"\label{tab:leakfree_3seed}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Test Subset & Model & Params (M) & GFLOPs & FPS & Train Time (min) & Precision & Recall & mAP@0.5 & mAP@0.5:0.95 \\",
        r"\midrule",
    ]
    for _, r in summary_df.iterrows():
        sub_lbl = r["Subset"].replace("_", " ")
        tex_lines.append(
            f"{sub_lbl} & {r['Model']} & {r['Params_M']:.3f} & {r['GFLOPs']:.2f} & {r['FPS']:.1f} & "
            f"{r['Train_Time_min_Mean']:.1f}$\\pm${r['Train_Time_min_SD']:.1f} & "
            f"{r['Precision_Mean']:.4f}$\\pm${r['Precision_SD']:.4f} & "
            f"{r['Recall_Mean']:.4f}$\\pm${r['Recall_SD']:.4f} & "
            f"{r['mAP50_Mean']:.4f}$\\pm${r['mAP50_SD']:.4f} & "
            f"{r['mAP50_95_Mean']:.4f}$\\pm${r['mAP50_95_SD']:.4f} \\\\"
        )
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    tex_path = OUT_ROOT / "table_leakfree_3seed_results.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"\n[OK] Saved raw 9-run CSV     : {raw_csv}")
    print(f"[OK] Saved Mean +/- SD CSV   : {summary_csv}")
    print(f"[OK] Saved LaTeX table       : {tex_path}")


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Leak-free YAML not found: {DATA_YAML}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    test_yamls = build_stratified_test_yamls()
    meta_map = train_all_seeds()
    evaluate_all_runs(meta_map, test_yamls)


if __name__ == "__main__":
    main()