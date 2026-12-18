import gc
import shutil
import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO
import yaml

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
LEAKFREE_TEST_DIR = SCRIPT_DIR / "revision_week1_audit_benchmark" / "leakfree_dataset_70_15_15" / "test"
WEEK2_DIR = SCRIPT_DIR / "revision_week2_leakfree_3seed"
RUNS_DIR = WEEK2_DIR / "train_runs"
SYN_LIST_TXT = WEEK2_DIR / "stratified_test_yamls" / "Test_Synthetic_Underwater.txt"

OUTPUT_ROOT = SCRIPT_DIR / "revision_module1_leakfree_ablation"
MODELS = ["YOLOv5nu", "YOLOv8n", "YOLOv9s"]
SEEDS = [42]  # Change to [0, 42, 123] for 3-seed turbidity Mean +/- SD

CLASS_NAMES = {0: "Hilsa"}
IMGSZ = 640
WORKERS = 2
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FORCE_REGENERATE_TIERS = False  # Set True to overwrite previously generated degraded images

# Estuarine turbidity tiers: scalar attenuation coefficient beta_0 (m^-1)
TIERS = {
    "Tier0_Clear": 0.0,
    "Tier1_LightSilt": 0.4,
    "Tier2_Moderate": 0.8,
    "Tier3_HeavyBackscatter": 1.2,
}
PREPROC_MODES = ["Raw", "LAB_CLAHE", "Canny_Overlay"]

# Exact estuarine optical constants (BGR order) from initial Module 1
CHANNEL_MULTIPLIERS = np.array([0.85, 1.00, 1.45], dtype=np.float32)  # B, G, R
VEILING_LIGHT_BGR = np.array([0.28, 0.42, 0.36], dtype=np.float32)    # Estuarine silt tint
CANNY_ALPHA = 0.20  # Blending weight for Canny morphological edge overlay


# ==============================================================================
# 2. OPTICAL DEGRADATION & PREPROCESSING FUNCTIONS
# ==============================================================================
def build_depth_map(height: int, width: int) -> np.ndarray:
    """Deterministic 1.0 m (bottom) to 3.0 m (top) estuarine camera range map."""
    y_grad = np.linspace(3.0, 1.0, height, dtype=np.float32)[:, None]
    x_center = np.abs(np.linspace(-1.0, 1.0, width, dtype=np.float32))[None, :]
    depth = y_grad + 0.25 * (x_center ** 2)
    return depth[:, :, None]


def apply_beer_lambert(img_bgr: np.ndarray, beta_0: float, depth_map: np.ndarray) -> np.ndarray:
    """Jaffe-McGlamery / Beer-Lambert underwater attenuation and veiling backscatter."""
    if beta_0 == 0.0:
        return img_bgr.copy()
    img_norm = img_bgr.astype(np.float32) / 255.0
    beta_c = beta_0 * CHANNEL_MULTIPLIERS[None, None, :]
    transmission = np.exp(-beta_c * depth_map)
    degraded = img_norm * transmission + VEILING_LIGHT_BGR[None, None, :] * (1.0 - transmission)
    return np.clip(degraded * 255.0, 0, 255).astype(np.uint8)


def apply_lab_clahe(img_bgr: np.ndarray, clahe: cv2.CLAHE) -> tuple[np.ndarray, float]:
    """Luminance-only CLAHE in CIE L*a*b* space (preserves chromatic channels)."""
    t0 = time.perf_counter()
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enh = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return enhanced_bgr, (time.perf_counter() - t0) * 1000.0


def apply_canny_overlay(img_bgr: np.ndarray, alpha: float = CANNY_ALPHA) -> tuple[np.ndarray, float]:
    """Blends Gaussian-smoothed Canny contours onto the RGB frame to test edge-assisted detection."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    fused = cv2.addWeighted(img_bgr, 1.0 - alpha, edges_bgr, alpha, 0.0)
    return fused, (time.perf_counter() - t0) * 1000.0


def resolve_leakfree_underwater_images() -> tuple[list[Path], Path]:
    """Loads the 496-image leak-free Test_Synthetic_Underwater list and label directory."""
    lbl_dir = LEAKFREE_TEST_DIR / "labels"
    img_dir = LEAKFREE_TEST_DIR / "images"
    if not (img_dir.is_dir() and lbl_dir.is_dir()):
        raise FileNotFoundError(f"Leak-free test split not found at {LEAKFREE_TEST_DIR}")

    if SYN_LIST_TXT.is_file():
        img_paths = [
            Path(line.strip())
            for line in SYN_LIST_TXT.read_text(encoding="utf-8").splitlines()
            if line.strip() and Path(line.strip()).is_file()
        ]
        if img_paths:
            print(f"[OK] Loaded {len(img_paths)} leak-free underwater test images from {SYN_LIST_TXT.name}")
            return sorted(img_paths), lbl_dir

    # Fallback: select synthetic_hilsa images + empty background negatives from leakfree test/
    img_paths = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in VALID_EXTS:
            continue
        lbl = lbl_dir / f"{p.stem}.txt"
        is_empty = (not lbl.is_file()) or (lbl.stat().st_size == 0)
        if "synthetic_hilsa" in p.name.lower() or is_empty:
            img_paths.append(p)
    if not img_paths:
        raise FileNotFoundError(f"No underwater test images resolved inside {img_dir}")
    print(f"[OK] Resolved {len(img_paths)} leak-free underwater test images from {img_dir}")
    return img_paths, lbl_dir


# ==============================================================================
# 3. STAGE 1: GENERATE DEGRADED & PREPROCESSED DATASETS + VISUAL TIER GRID
# ==============================================================================
def prepare_datasets(image_paths: list[Path], lbl_dir: Path) -> dict[str, dict]:
    """Creates Raw, LAB_CLAHE, and Canny_Overlay datasets for all 4 turbidity tiers."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    depth_cache: dict[tuple[int, int], np.ndarray] = {}
    registry: dict[str, dict] = {}

    # Warm up OpenCV pipelines so initial JIT/thread-pool overhead does not skew latency
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    for _ in range(5):
        apply_lab_clahe(dummy, clahe)
        apply_canny_overlay(dummy)

    # Pick a representative positive Hilsa image for the 3x4 qualitative paper figure
    sample_vis_path = next(
        (
            p for p in image_paths
            if "synthetic_hilsa" in p.name.lower()
            and (lbl_dir / f"{p.stem}.txt").is_file()
            and (lbl_dir / f"{p.stem}.txt").stat().st_size > 0
        ),
        image_paths[0],
    )
    sample_grid_imgs: dict[tuple[str, float], np.ndarray] = {}

    print("\n=== STAGE 1/3: GENERATING LEAK-FREE TURBIDITY & PREPROCESSING DATASETS ===")
    for tier_idx, (tier_name, beta_0) in enumerate(TIERS.items(), start=1):
        mode_dirs = {m: OUTPUT_ROOT / "datasets" / f"{tier_name}_{m}" for m in PREPROC_MODES}
        already_ready = (not FORCE_REGENERATE_TIERS) and all(
            (d / "images").is_dir() and len(list((d / "images").iterdir())) >= len(image_paths)
            for d in mode_dirs.values()
        )

        latencies = {"Raw": [0.0], "LAB_CLAHE": [], "Canny_Overlay": []}

        if already_ready:
            print(f"[SKIP - CACHED] Tier {tier_idx}/{len(TIERS)}: {tier_name} (beta={beta_0})")
            # Still compute representative latency and visual sample on the chosen frame
            sample_bgr = cv2.imread(str(sample_vis_path))
            h, w = sample_bgr.shape[:2]
            deg_s = apply_beer_lambert(sample_bgr, beta_0, build_depth_map(h, w))
            clahe_s, _ = apply_lab_clahe(deg_s, clahe)
            canny_s, _ = apply_canny_overlay(deg_s)
            sample_grid_imgs[("Raw", beta_0)] = deg_s
            sample_grid_imgs[("LAB_CLAHE", beta_0)] = clahe_s
            sample_grid_imgs[("Canny_Overlay", beta_0)] = canny_s

            # Measure preprocessing latency over 100 sample frames
            for p in image_paths[:100]:
                im = cv2.imread(str(mode_dirs["Raw"] / "images" / p.name))
                if im is not None:
                    _, dt_c = apply_lab_clahe(im, clahe)
                    _, dt_e = apply_canny_overlay(im)
                    latencies["LAB_CLAHE"].append(dt_c)
                    latencies["Canny_Overlay"].append(dt_e)
        else:
            for d in mode_dirs.values():
                (d / "images").mkdir(parents=True, exist_ok=True)
                (d / "labels").mkdir(parents=True, exist_ok=True)

            pbar = tqdm(
                image_paths,
                desc=f"[Tier {tier_idx}/{len(TIERS)}] {tier_name} (beta={beta_0})",
                unit="img",
                ncols=95,
            )
            for img_path in pbar:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                if (h, w) not in depth_cache:
                    depth_cache[(h, w)] = build_depth_map(h, w)

                deg_img = apply_beer_lambert(img, beta_0, depth_cache[(h, w)])
                clahe_img, dt_clahe = apply_lab_clahe(deg_img, clahe)
                canny_img, dt_canny = apply_canny_overlay(deg_img)

                latencies["LAB_CLAHE"].append(dt_clahe)
                latencies["Canny_Overlay"].append(dt_canny)

                cv2.imwrite(str(mode_dirs["Raw"] / "images" / img_path.name), deg_img)
                cv2.imwrite(str(mode_dirs["LAB_CLAHE"] / "images" / img_path.name), clahe_img)
                cv2.imwrite(str(mode_dirs["Canny_Overlay"] / "images" / img_path.name), canny_img)

                if img_path == sample_vis_path:
                    sample_grid_imgs[("Raw", beta_0)] = deg_img
                    sample_grid_imgs[("LAB_CLAHE", beta_0)] = clahe_img
                    sample_grid_imgs[("Canny_Overlay", beta_0)] = canny_img

                src_lbl = lbl_dir / f"{img_path.stem}.txt"
                for d in mode_dirs.values():
                    dst_lbl = d / "labels" / f"{img_path.stem}.txt"
                    if src_lbl.is_file():
                        shutil.copy2(src_lbl, dst_lbl)
                    else:
                        dst_lbl.write_text("", encoding="utf-8")

        yaml_dir = OUTPUT_ROOT / "yamls"
        yaml_dir.mkdir(parents=True, exist_ok=True)
        for mode in PREPROC_MODES:
            yml_path = yaml_dir / f"{tier_name}_{mode}.yaml"
            cfg = {
                "path": str(mode_dirs[mode].resolve()),
                "train": "images",
                "val": "images",
                "names": CLASS_NAMES,
            }
            with open(yml_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            registry[f"{tier_name}_{mode}"] = {
                "tier": tier_name,
                "beta_0": beta_0,
                "mode": mode,
                "yaml": yml_path,
                "preproc_ms": float(np.mean(latencies[mode])) if latencies[mode] else 0.0,
            }

    # Save 3x4 Qualitative Turbidity & Preprocessing Visual Strip (300 DPI)
    fig, axes = plt.subplots(len(PREPROC_MODES), len(TIERS), figsize=(13.0, 7.2), dpi=300)
    beta_list = list(TIERS.values())
    tier_labels = [
        r"Tier 0 ($\beta_0=0.0\,\mathrm{m}^{-1}$)",
        r"Tier 1 ($\beta_0=0.4\,\mathrm{m}^{-1}$)",
        r"Tier 2 ($\beta_0=0.8\,\mathrm{m}^{-1}$)",
        r"Tier 3 ($\beta_0=1.2\,\mathrm{m}^{-1}$)",
    ]
    mode_titles = {"Raw": "Raw Degraded", "LAB_CLAHE": "LAB-CLAHE", "Canny_Overlay": "Canny Overlay"}

    for r_idx, mode in enumerate(PREPROC_MODES):
        for c_idx, beta_0 in enumerate(beta_list):
            rgb = cv2.cvtColor(sample_grid_imgs[(mode, beta_0)], cv2.COLOR_BGR2RGB)
            axes[r_idx, c_idx].imshow(rgb)
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(tier_labels[c_idx], fontsize=10, fontweight="bold")
            if c_idx == 0:
                axes[r_idx, c_idx].set_ylabel(mode_titles[mode], fontsize=10, fontweight="bold")

    plt.suptitle(
        f"Leak-Free Test Sample ({sample_vis_path.name}) Across Jaffe–McGlamery Turbidity Tiers & Preprocessing Modes",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    grid_fig = OUTPUT_ROOT / "fig_module1_visual_tiers_grid.png"
    plt.savefig(grid_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved 3x4 turbidity visual grid: {grid_fig}")

    return registry


# ==============================================================================
# 4. STAGE 2: EVALUATE ALL 3 LEAK-FREE ARCHITECTURES
# ==============================================================================
def evaluate_models(registry: dict[str, dict]) -> pd.DataFrame:
    """Evaluates YOLOv5nu, YOLOv8n, YOLOv9s across all 12 (Tier x Preprocessing) conditions."""
    raw_csv = OUTPUT_ROOT / "module1_leakfree_results.csv"
    rows = []
    total_evals = len(MODELS) * len(SEEDS) * len(registry)
    done_idx = 0
    t_all = time.perf_counter()

    print(f"\n=== STAGE 2/3: EVALUATING {len(MODELS)} LEAK-FREE MODELS x {len(SEEDS)} SEED(S) x {len(registry)} CONDITIONS ===")
    for model_name in MODELS:
        for seed in SEEDS:
            w_path = RUNS_DIR / f"{model_name}_seed{seed}" / "weights" / "best.pt"
            if not w_path.is_file():
                raise FileNotFoundError(f"Leak-free checkpoint missing: {w_path}")

            mdl = YOLO(str(w_path))
            for exp_name, info in registry.items():
                done_idx += 1
                metrics = mdl.val(
                    data=str(info["yaml"]),
                    split="val",
                    imgsz=IMGSZ,
                    workers=WORKERS,
                    plots=False,
                    verbose=False,
                )
                p_val = float(metrics.box.mp)
                r_val = float(metrics.box.mr)
                f1_val = (2.0 * p_val * r_val) / max(p_val + r_val, 1e-8)

                rec = {
                    "Model": model_name,
                    "Seed": seed,
                    "Tier": info["tier"],
                    "Beta_0": info["beta_0"],
                    "Preprocessing": info["mode"],
                    "Preproc_ms": round(info["preproc_ms"], 3),
                    "Precision": round(p_val, 4),
                    "Recall": round(r_val, 4),
                    "F1_Score": round(f1_val, 4),
                    "mAP50": round(float(metrics.box.map50), 4),
                    "mAP50_95": round(float(metrics.box.map), 4),
                }
                rows.append(rec)
                pd.DataFrame(rows).to_csv(raw_csv, index=False)

                elapsed_min = (time.perf_counter() - t_all) / 60.0
                print(
                    f"[{done_idx:2d}/{total_evals}] {model_name}_s{seed} | beta={info['beta_0']:.1f} | "
                    f"{info['mode']:13s} -> mAP50={rec['mAP50']:.4f} mAP50-95={rec['mAP50_95']:.4f} "
                    f"R={rec['Recall']:.4f} ({elapsed_min:.1f} min)"
                )

            del mdl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    return df


# ==============================================================================
# 5. STAGE 3: SUMMARY TABLE, LATEX EXPORT & 300 DPI PUBLICATION FIGURES
# ==============================================================================
def export_summaries_and_figures(df: pd.DataFrame) -> None:
    print("\n=== STAGE 3/3: GENERATING SUMMARY CSV, LATEX TABLE & 300 DPI FIGURES ===")

    # Aggregate across seeds (handles both single-seed and 3-seed runs cleanly)
    agg = df.groupby(["Model", "Beta_0", "Preprocessing"], as_index=False).agg(
        Preproc_ms=("Preproc_ms", "mean"),
        Precision_Mean=("Precision", "mean"),
        Precision_SD=("Precision", "std"),
        Recall_Mean=("Recall", "mean"),
        Recall_SD=("Recall", "std"),
        F1_Mean=("F1_Score", "mean"),
        F1_SD=("F1_Score", "std"),
        mAP50_Mean=("mAP50", "mean"),
        mAP50_SD=("mAP50", "std"),
        mAP50_95_Mean=("mAP50_95", "mean"),
        mAP50_95_SD=("mAP50_95", "std"),
    )
    summary_csv = OUTPUT_ROOT / "module1_leakfree_summary.csv"
    agg.to_csv(summary_csv, index=False)
    print("\n=== MODULE 1 LEAK-FREE TURBIDITY & PREPROCESSING SUMMARY ===")
    print(agg[["Model", "Beta_0", "Preprocessing", "Preproc_ms", "Recall_Mean", "mAP50_Mean", "mAP50_95_Mean"]].to_string(index=False))

    # --- Figure 1: 3-Architecture Turbidity Degradation & Preprocessing Ablation (300 DPI) ---
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), dpi=300, sharex=True)
    mode_styles = {
        "Raw": ("o-", "#1f77b4", "Raw Degraded"),
        "LAB_CLAHE": ("s--", "#2ca02c", "LAB-CLAHE"),
        "Canny_Overlay": ("^:", "#d62728", "Canny Overlay (20%)"),
    }

    for col_idx, model_name in enumerate(MODELS):
        sub_m = agg[agg["Model"] == model_name]
        for mode, (fmt, col, lbl) in mode_styles.items():
            sub_p = sub_m[sub_m["Preprocessing"] == mode].sort_values("Beta_0")
            axes[0, col_idx].plot(sub_p["Beta_0"], sub_p["mAP50_Mean"], fmt, color=col, linewidth=2.0, markersize=6, label=lbl)
            axes[1, col_idx].plot(sub_p["Beta_0"], sub_p["mAP50_95_Mean"], fmt, color=col, linewidth=2.0, markersize=6, label=lbl)

        axes[0, col_idx].set_title(f"{model_name}", fontsize=11, fontweight="bold")
        axes[0, col_idx].set_ylim(0.0, 1.05)
        axes[1, col_idx].set_ylim(0.0, 1.00)
        axes[0, col_idx].grid(True, linestyle=":", alpha=0.7)
        axes[1, col_idx].grid(True, linestyle=":", alpha=0.7)
        axes[1, col_idx].set_xlabel(r"Attenuation Coefficient $\beta_0$ ($\mathrm{m}^{-1}$)", fontsize=10)
        if col_idx == 0:
            axes[0, col_idx].set_ylabel("mAP@0.5", fontsize=10, fontweight="bold")
            axes[1, col_idx].set_ylabel("mAP@0.5:0.95", fontsize=10, fontweight="bold")
        if col_idx == 2:
            axes[0, col_idx].legend(loc="lower left", fontsize=8.5)

    plt.suptitle(
        "Leak-Free Optical Turbidity Degradation & Preprocessing Ablation (Test Synthetic Underwater, n=496)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig1_path = OUTPUT_ROOT / "fig_module1_turbidity_curves.png"
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved turbidity ablation figure : {fig1_path}")

    # --- Export Ready-to-Paste LaTeX Table for Module 1 ---
    multi_seed = len(SEEDS) > 1
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Leak-Free Optical Turbidity Ablation ($\beta_0 \in \{0.0, 0.4, 0.8, 1.2\}\,\mathrm{m}^{-1}$) and Preprocessing Comparison (Raw vs.\ LAB-CLAHE vs.\ Canny Overlay) on \textit{Test Synthetic Underwater} ($n=496$).}",
        r"\label{tab:module1_leakfree}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & $\beta_0$ ($\mathrm{m}^{-1}$) & Preprocessing & Preproc. (ms) & Precision & Recall & mAP@0.5 & mAP@0.5:0.95 \\",
        r"\midrule",
    ]
    for _, r in agg.iterrows():
        mode_lbl = r["Preprocessing"].replace("_", "-")
        if multi_seed:
            p_s = f"{r['Precision_Mean']:.4f}$\\pm${r['Precision_SD']:.4f}"
            r_s = f"{r['Recall_Mean']:.4f}$\\pm${r['Recall_SD']:.4f}"
            m50_s = f"{r['mAP50_Mean']:.4f}$\\pm${r['mAP50_SD']:.4f}"
            m95_s = f"{r['mAP50_95_Mean']:.4f}$\\pm${r['mAP50_95_SD']:.4f}"
        else:
            p_s = f"{r['Precision_Mean']:.4f}"
            r_s = f"{r['Recall_Mean']:.4f}"
            m50_s = f"{r['mAP50_Mean']:.4f}"
            m95_s = f"{r['mAP50_95_Mean']:.4f}"
        tex.append(
            f"{r['Model']} & {r['Beta_0']:.1f} & {mode_lbl} & {r['Preproc_ms']:.2f} & {p_s} & {r_s} & {m50_s} & {m95_s} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    tex_path = OUTPUT_ROOT / "table_module1_leakfree_ablation.tex"
    tex_path.write_text("\n".join(tex), encoding="utf-8")
    print(f"[OK] Saved Module 1 LaTeX table      : {tex_path}")

    # --- Bonus 300 DPI Figures from Week 2 CSVs (DeepFish FPPI + Pareto Trade-off) ---
    fppi_csv = WEEK2_DIR / "external_real_underwater_fppi_summary.csv"
    week2_csv = WEEK2_DIR / "leakfree_3seed_summary_mean_std.csv"

    if fppi_csv.is_file():
        fppi_df = pd.read_csv(fppi_csv)
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
        colors = {"YOLOv5nu": "#1f77b4", "YOLOv8n": "#ff7f0e", "YOLOv9s": "#2ca02c"}
        markers = {"YOLOv5nu": "o-", "YOLOv8n": "s--", "YOLOv9s": "^-."}

        for ax, ds_key, title in [
            (axes[0], "Real_Underwater_Empty_Murky", "DeepFish Empty Murky Habitats (n=200)"),
            (axes[1], "Real_Underwater_NonHilsa_Fish", "DeepFish Non-Hilsa Underwater Fish (n=200)"),
        ]:
            sub_ds = fppi_df[fppi_df["Negative_Dataset"] == ds_key]
            for m in MODELS:
                sub_m = sub_ds[sub_ds["Model"] == m].sort_values("Conf_Threshold")
                ax.errorbar(
                    sub_m["Conf_Threshold"],
                    sub_m["FPPI_Mean"],
                    yerr=sub_m["FPPI_SD"],
                    fmt=markers[m],
                    color=colors[m],
                    linewidth=2.0,
                    capsize=4,
                    label=m,
                )
            ax.axvline(0.70, color="#555555", linestyle=":", linewidth=1.4, label=r"Recommended $\tau=0.70$")
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel(r"Confidence Threshold ($\tau$)", fontsize=10)
            ax.set_ylabel("False Positives Per Image (FPPI)", fontsize=10)
            ax.set_xticks([0.10, 0.25, 0.50, 0.70])
            ax.set_ylim(bottom=-0.02)
            ax.grid(True, linestyle=":", alpha=0.7)
            ax.legend(fontsize=8.5)

        plt.suptitle("Out-of-Distribution Real Underwater Specificity Across Confidence Thresholds (3-Seed Mean ± SD)", fontsize=11, fontweight="bold")
        plt.tight_layout()
        fppi_fig = OUTPUT_ROOT / "fig_deepfish_ood_fppi.png"
        plt.savefig(fppi_fig, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved DeepFish OOD FPPI figure  : {fppi_fig}")

    if fppi_csv.is_file() and week2_csv.is_file():
        fppi_df = pd.read_csv(fppi_csv)
        w2_df = pd.read_csv(week2_csv)
        w2_full = w2_df[w2_df["Subset"] == "Test_Full"].set_index("Model")
        fppi_70 = fppi_df[
            (fppi_df["Negative_Dataset"] == "Real_Underwater_NonHilsa_Fish")
            & (fppi_df["Conf_Threshold"] == 0.70)
        ].set_index("Model")

        fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
        fused_gflops = {"YOLOv5nu": 7.62, "YOLOv8n": 8.64, "YOLOv9s": 26.73}
        colors = {"YOLOv5nu": "#1f77b4", "YOLOv8n": "#ff7f0e", "YOLOv9s": "#2ca02c"}

        for m in MODELS:
            fps = float(w2_full.loc[m, "FPS"])
            map95 = float(w2_full.loc[m, "mAP50_95_Mean"])
            clean_pct = float(fppi_70.loc[m, "Clean_Rate_Mean"])
            ax.scatter(
                fps,
                clean_pct,
                s=fused_gflops[m] * 28,
                color=colors[m],
                alpha=0.85,
                edgecolors="black",
                linewidth=1.2,
                label=f"{m} ({fused_gflops[m]:.2f} GFLOPs)",
            )
            ax.annotate(
                f"{m}\nmAP50-95={map95:.4f}\nClean={clean_pct:.2f}% | {fps:.1f} FPS",
                (fps, clean_pct),
                textcoords="offset points",
                xytext=(-10, -34) if m == "YOLOv8n" else (10, -14),
                fontsize=8.5,
                fontweight="bold",
            )

        ax.axvline(30.0, color="#d62728", linestyle="--", linewidth=1.4, label="30 FPS Real-Time Floor")
        ax.set_xlabel("Throughput on RTX 4060 Ti (FPS)", fontsize=10)
        ax.set_ylabel(r"DeepFish Non-Hilsa Clean Rejection Rate at $\tau=0.70$ (%)", fontsize=10)
        ax.set_title("Multi-Objective Trade-Off: Speed vs. OOD Specificity (Bubble Size ∝ GFLOPs)", fontsize=10.5, fontweight="bold")
        ax.set_xlim(20, 130)
        ax.set_ylim(87, 100.5)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="lower left", fontsize=8.5)
        plt.tight_layout()
        pareto_fig = OUTPUT_ROOT / "fig_pareto_tradeoff.png"
        plt.savefig(pareto_fig, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved Pareto trade-off figure   : {pareto_fig}")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    image_paths, lbl_dir = resolve_leakfree_underwater_images()
    registry = prepare_datasets(image_paths, lbl_dir)
    df = evaluate_models(registry)
    export_summaries_and_figures(df)


if __name__ == "__main__":
    main()