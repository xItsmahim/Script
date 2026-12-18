import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import ultralytics
from ultralytics import YOLO
import yaml

# ==============================================================================
# 1. CONFIGURATION (Verify dataset root & model weight paths before running)
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR  # Folder containing your 3,949-image train/val split
OUTPUT_ROOT = SCRIPT_DIR / "revision_week1_audit_benchmark"
LEAKFREE_DIR = OUTPUT_ROOT / "leakfree_dataset_70_15_15"

# Exact weights OR parent folders to auto-search for each architecture's best.pt
MODEL_TARGETS = {
    "YOLOv5nu": SCRIPT_DIR / "runs_yolo5",
    "YOLOv8n": SCRIPT_DIR / "runs_yolo8" / "detect" / "hilsa_tracker_v3" / "weights" / "best.pt",
    "YOLOv9s": SCRIPT_DIR / "runs_yolo9",
}
# Leakage audit & split hyperparameters
VISUAL_SIM_THRESHOLD = 0.86  # Cosine similarity cutoff for same source-fish crop
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # Train / Val / Independent Test
RANDOM_SEED = 42
REBUILD_LEAKFREE_SPLIT = True  # Set False after first run to skip re-copying files

# Latency profiler parameters
BENCH_WARMUP = 30
BENCH_ITERS = 200
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ==============================================================================
# 2. DATASET DISCOVERY & DUAL-METHOD LEAKAGE AUDIT
# ==============================================================================
class UnionFind:
    """Disjoint-set structure for clustering synthetic images sharing a source photo."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def discover_existing_splits(root: Path) -> list[dict]:
    """Finds all existing train/val/test image+label pairs under DATASET_ROOT."""
    split_candidates = [
        ("train", root / "images" / "train", root / "labels" / "train"),
        ("val", root / "images" / "val", root / "labels" / "val"),
        ("val", root / "images" / "valid", root / "labels" / "valid"),
        ("test", root / "images" / "test", root / "labels" / "test"),
        ("train", root / "train" / "images", root / "train" / "labels"),
        ("val", root / "val" / "images", root / "val" / "labels"),
        ("val", root / "valid" / "images", root / "valid" / "labels"),
        ("test", root / "test" / "images", root / "test" / "labels"),
    ]

    records = []
    seen_img_paths = set()

    for split_name, img_dir, lbl_dir in split_candidates:
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in VALID_EXTS:
                continue
            resolved = img_path.resolve()
            if resolved in seen_img_paths:
                continue
            seen_img_paths.add(resolved)

            lbl_path = lbl_dir / f"{img_path.stem}.txt" if lbl_dir.is_dir() else None
            if lbl_path is not None and not lbl_path.is_file():
                lbl_path = None

            boxes = []
            if lbl_path is not None and lbl_path.stat().st_size > 0:
                for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(float(parts[0]))
                        xc, yc, bw, bh = map(float, parts[1:5])
                        boxes.append((cls_id, xc, yc, bw, bh))

            records.append({
                "orig_split": split_name,
                "img_path": img_path,
                "lbl_path": lbl_path,
                "filename": img_path.name,
                "num_instances": len(boxes),
                "boxes": boxes,
            })

    if not records:
        raise FileNotFoundError(
            f"No YOLO image folders found under {root}. "
            "Expected images/train + images/val OR train/images + val/images."
        )
    return records


def extract_source_stem(filename: str) -> str:
    """Strips Roboflow hashes and common synthetic/augmentation suffixes from filenames."""
    stem = re.sub(r"\.rf\.[a-fA-F0-9]+.*$", "", filename)
    stem = re.sub(r"\.(jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\.(jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.IGNORECASE)

    suffix_patterns = [
        r"[_-](aug|syn|copy|var|ver|crop|rot|flip|blur|bright|dark|turbid|clahe|clean|bg)\w*$",
        r"[_-]v\d+$",
    ]
    prev = None
    while prev != stem:
        prev = stem
        for pat in suffix_patterns:
            stem = re.sub(pat, "", stem, flags=re.IGNORECASE)
    return stem


def extract_fg_descriptor(img_bgr: np.ndarray, boxes: list[tuple], clahe: cv2.CLAHE) -> tuple[np.ndarray, np.ndarray]:
    """Extracts lighting- & turbidity-robust descriptors from the primary fish crop (orig + hflip)."""
    h, w = img_bgr.shape[:2]

    if boxes:
        # Select largest ground-truth fish bounding box as the foreground anchor
        _, xc, yc, bw, bh = max(boxes, key=lambda b: b[3] * b[4])
        x1 = max(0, int((xc - bw / 2.0) * w))
        y1 = max(0, int((yc - bh / 2.0) * h))
        x2 = min(w, int((xc + bw / 2.0) * w))
        y2 = min(h, int((yc + bh / 2.0) * h))
        crop = img_bgr[y1:y2, x1:x2] if (x2 - x1 >= 8 and y2 - y1 >= 8) else img_bgr
    else:
        crop = img_bgr

    # Trim 8% perimeter to reduce synthetic river background bleed around the fish contour
    ch, cw = crop.shape[:2]
    my, mx = int(ch * 0.08), int(cw * 0.08)
    inner = crop[my : max(my + 4, ch - my), mx : max(mx + 4, cw - mx)]
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    eq = clahe.apply(gray)

    def _vec(img_g: np.ndarray) -> np.ndarray:
        small = cv2.resize(img_g, (40, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        blur = cv2.GaussianBlur(small, (3, 3), 0)

        inten = blur.flatten()
        inten = (inten - inten.mean()) / (np.linalg.norm(inten - inten.mean()) + 1e-8)

        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy).flatten()
        mag = (mag - mag.mean()) / (np.linalg.norm(mag - mag.mean()) + 1e-8)

        combined = np.concatenate([0.5 * inten, 0.5 * mag])
        return combined / (np.linalg.norm(combined) + 1e-8)

    return _vec(eq), _vec(cv2.flip(eq, 1))


def audit_source_leakage(records: list[dict]) -> tuple[dict[int, list[int]], pd.DataFrame]:
    """Runs filename + visual crop leakage audit and returns Union-Find source clusters."""
    n = len(records)
    uf = UnionFind(n)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n=== STEP 1/3: AUDITING {n} IMAGES FOR SOURCE-PHOTO LEAKAGE (Device: {device}) ===")

    # --- Audit A: Filename base-stem matching ---
    stem_groups: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        stem = extract_source_stem(rec["filename"])
        rec["source_stem"] = stem
        stem_groups[stem].append(idx)

    stem_leaked_groups = 0
    stem_leaked_imgs = 0
    # Only merge filename stems if stems actually cluster images (prevents merging identical generic names)
    valid_stem_merges = 0
    for stem, idxs in stem_groups.items():
        if 2 <= len(idxs) <= 30:
            splits = {records[i]["orig_split"] for i in idxs}
            if len(splits) > 1:
                stem_leaked_groups += 1
                stem_leaked_imgs += len(idxs)
            for j in idxs[1:]:
                uf.union(idxs[0], j)
                valid_stem_merges += 1

    # --- Audit B: Foreground Bounding-Box Visual Similarity (catches renamed composites) ---
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    feats_orig = np.zeros((n, 1920), dtype=np.float32)
    feats_flip = np.zeros((n, 1920), dtype=np.float32)

    for idx, rec in enumerate(tqdm(records, desc="Extracting FG Descriptors", ncols=95)):
        img = cv2.imread(str(rec["img_path"]))
        if img is None:
            continue
        f_o, f_f = extract_fg_descriptor(img, rec["boxes"], clahe)
        feats_orig[idx] = f_o
        feats_flip[idx] = f_f

    t_orig = torch.from_numpy(feats_orig).to(device)
    t_flip = torch.from_numpy(feats_flip).to(device)

    # Pairwise max cosine similarity across original and horizontally flipped orientations
    sim_mat = torch.maximum(t_orig @ t_orig.T, t_orig @ t_flip.T)
    triu_mask = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
    hit_i, hit_j = torch.where(triu_mask & (sim_mat >= VISUAL_SIM_THRESHOLD))
    hit_scores = sim_mat[hit_i, hit_j].cpu().numpy()
    hit_i_np = hit_i.cpu().numpy()
    hit_j_np = hit_j.cpu().numpy()

    # Free GPU memory before YOLO benchmarking
    del t_orig, t_flip, sim_mat, triu_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pair_rows = []
    visual_cross_split_pairs = 0
    for i, j, score in zip(hit_i_np, hit_j_np, hit_scores):
        uf.union(int(i), int(j))
        cross_split = records[i]["orig_split"] != records[j]["orig_split"]
        if cross_split:
            visual_cross_split_pairs += 1
        pair_rows.append({
            "img_a": records[i]["filename"],
            "split_a": records[i]["orig_split"],
            "img_b": records[j]["filename"],
            "split_b": records[j]["orig_split"],
            "cosine_sim": round(float(score), 4),
            "cross_split_leak": cross_split,
        })

    pairs_df = pd.DataFrame(pair_rows).sort_values("cosine_sim", ascending=False) if pair_rows else pd.DataFrame()
    pairs_csv = OUTPUT_ROOT / "leakage_audit_pairs.csv"
    pairs_df.to_csv(pairs_csv, index=False)

    # Assemble final connected source-photo clusters
    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[uf.find(idx)].append(idx)

    total_leaked_clusters = 0
    total_leaked_images = 0
    cluster_sizes = [len(v) for v in clusters.values()]
    for idxs in clusters.values():
        splits = {records[i]["orig_split"] for i in idxs}
        if len(splits) > 1:
            total_leaked_clusters += 1
            total_leaked_images += len(idxs)

    print("\n--- LEAKAGE AUDIT SUMMARY ---")
    print(f"Total Images Audited                : {n}")
    print(f"Total Ground-Truth Fish Instances   : {sum(r['num_instances'] for r in records)}")
    print(f"Unique Source-Photo Clusters Found  : {len(clusters)} (Max cluster size: {max(cluster_sizes)})")
    print(f"Filename-Stem Cross-Split Clusters  : {stem_leaked_groups} ({stem_leaked_imgs} images)")
    print(f"Visual-Crop Cross-Split Pairs       : {visual_cross_split_pairs} (sim >= {VISUAL_SIM_THRESHOLD})")
    print(f"Combined Cross-Split Leaked Clusters: {total_leaked_clusters} ({total_leaked_images} images, {100.0 * total_leaked_images / n:.2f}%)")
    if max(cluster_sizes) > 30:
        print(
            f"[WARN] Largest cluster has {max(cluster_sizes)} images. Inspect leakage_visual_audit_montage.png; "
            "if unrelated fish were chained together, raise VISUAL_SIM_THRESHOLD (e.g., to 0.90)."
        )

    # Export a visual montage of up to 8 cross-split / borderline matched pairs for manual inspection
    if not pairs_df.empty:
        sample_df = pairs_df[pairs_df["cross_split_leak"]].head(8)
        if sample_df.empty:
            sample_df = pairs_df.head(8)
        name_to_path = {r["filename"]: r["img_path"] for r in records}
        k_rows = len(sample_df)
        fig, axes = plt.subplots(k_rows, 2, figsize=(7.5, 2.2 * k_rows), dpi=200)
        if k_rows == 1:
            axes = np.array([axes])
        for row_idx, (_, pr) in enumerate(sample_df.iterrows()):
            img_a = cv2.cvtColor(cv2.imread(str(name_to_path[pr["img_a"]])), cv2.COLOR_BGR2RGB)
            img_b = cv2.cvtColor(cv2.imread(str(name_to_path[pr["img_b"]])), cv2.COLOR_BGR2RGB)
            axes[row_idx, 0].imshow(img_a)
            axes[row_idx, 0].set_title(f"{pr['split_a']}: {pr['img_a'][:28]}", fontsize=8)
            axes[row_idx, 0].axis("off")
            axes[row_idx, 1].imshow(img_b)
            axes[row_idx, 1].set_title(f"{pr['split_b']}: {pr['img_b'][:24]} (sim={pr['cosine_sim']:.3f})", fontsize=8)
            axes[row_idx, 1].axis("off")
        plt.tight_layout()
        montage_path = OUTPUT_ROOT / "leakage_visual_audit_montage.png"
        plt.savefig(montage_path)
        plt.close(fig)
        print(f"[OK] Saved visual leakage verification montage: {montage_path}")

    return clusters, pairs_df


# ==============================================================================
# 3. STRICT LEAK-FREE 70 / 15 / 15 GROUP SPLIT BUILDER
# ==============================================================================
def build_leakfree_split(records: list[dict], clusters: dict[int, list[int]]) -> Path:
    """Splits dataset strictly by source-photo cluster into 70% Train / 15% Val / 15% Test."""
    print("\n=== STEP 2/3: BUILDING STRICT LEAK-FREE 70/15/15 TRAIN/VAL/TEST SPLIT ===")
    rng = np.random.default_rng(RANDOM_SEED)
    cluster_ids = list(clusters.keys())
    rng.shuffle(cluster_ids)

    n_total = len(records)
    targets = {
        "train": SPLIT_RATIOS[0] * n_total,
        "val": SPLIT_RATIOS[1] * n_total,
        "test": SPLIT_RATIOS[2] * n_total,
    }
    split_clusters: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}

    for cid in cluster_ids:
        deficits = {
            s: (targets[s] - len(split_indices[s])) / max(targets[s], 1.0)
            for s in ("train", "val", "test")
        }
        chosen = max(deficits, key=deficits.get)
        split_clusters[chosen].add(cid)
        split_indices[chosen].extend(clusters[cid])

    # Mathematical zero-leakage assertion across all three subsets
    assert len(split_clusters["train"] & split_clusters["val"]) == 0, "Leakage detected: Train & Val overlap!"
    assert len(split_clusters["train"] & split_clusters["test"]) == 0, "Leakage detected: Train & Test overlap!"
    assert len(split_clusters["val"] & split_clusters["test"]) == 0, "Leakage detected: Val & Test overlap!"
    print("[VERIFIED] Zero source-photo cluster overlap across Train, Val, and Independent Test splits.")

    # Copy images & labels into clean YOLO directory layout
    if REBUILD_LEAKFREE_SPLIT:
        if LEAKFREE_DIR.exists():
            shutil.rmtree(LEAKFREE_DIR)
        for split_name in ("train", "val", "test"):
            img_out = LEAKFREE_DIR / split_name / "images"
            lbl_out = LEAKFREE_DIR / split_name / "labels"
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            for idx in tqdm(split_indices[split_name], desc=f"Writing {split_name:5s}", ncols=90):
                rec = records[idx]
                # Prefix original split if duplicate filenames ever existed across old folders
                dst_img = img_out / rec["filename"]
                if dst_img.exists():
                    dst_img = img_out / f"{rec['orig_split']}_{idx}_{rec['filename']}"
                shutil.copy2(rec["img_path"], dst_img)

                dst_lbl = lbl_out / f"{dst_img.stem}.txt"
                if rec["lbl_path"] is not None:
                    shutil.copy2(rec["lbl_path"], dst_lbl)
                else:
                    dst_lbl.write_text("", encoding="utf-8")

    # Write Ultralytics YAML for leak-free training & independent testing
    yaml_path = LEAKFREE_DIR / "leakfree_data.yaml"
    yaml_cfg = {
        "path": str(LEAKFREE_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {0: "Hilsa"},
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False)

    # Save reconciled Dataset Breakdown table (directly answers Reviewer 2 Points #2, #3, #4)
    summary_rows = []
    for split_name in ("train", "val", "test"):
        idxs = split_indices[split_name]
        n_imgs = len(idxs)
        n_inst = sum(records[i]["num_instances"] for i in idxs)
        n_empty = sum(1 for i in idxs if records[i]["num_instances"] == 0)
        summary_rows.append({
            "Split": split_name.capitalize(),
            "Source_Clusters": len(split_clusters[split_name]),
            "Images": n_imgs,
            "Image_Share_Pct": round(100.0 * n_imgs / n_total, 2),
            "Annotated_Instances": n_inst,
            "Avg_Instances_Per_Img": round(n_inst / max(n_imgs, 1), 3),
            "Background_Only_Imgs": n_empty,
        })

    tot_inst = sum(r["Annotated_Instances"] for r in summary_rows)
    summary_rows.append({
        "Split": "Total",
        "Source_Clusters": len(clusters),
        "Images": n_total,
        "Image_Share_Pct": 100.00,
        "Annotated_Instances": tot_inst,
        "Avg_Instances_Per_Img": round(tot_inst / max(n_total, 1), 3),
        "Background_Only_Imgs": sum(r["Background_Only_Imgs"] for r in summary_rows),
    })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = OUTPUT_ROOT / "dataset_split_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n=== LEAK-FREE DATASET BREAKDOWN (FOR PAPER TABLE) ===")
    print(summary_df.to_string(index=False))
    print(f"[OK] Saved YAML          : {yaml_path}")
    print(f"[OK] Saved split summary : {summary_csv}")
    return yaml_path


# ==============================================================================
# 4. FAIR MODEL PROFILER (PARAMS, GFLOPS, VRAM, FPS & METRICS ACROSS v5/v8/v9)
# ==============================================================================
def resolve_weight_path(target: Path) -> Path | None:
    if target.is_file():
        return target
    if target.is_dir():
        found = list(target.rglob("best.pt"))
        if found:
            found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return found[0]
    return None


def extract_model_complexity(mdl: YOLO) -> tuple[float, float]:
    """Returns (Parameters in Millions, GFLOPs at 640x640)."""
    params_m = sum(p.numel() for p in mdl.model.parameters()) / 1e6
    gflops = np.nan
    try:
        info = mdl.info(verbose=False)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            gflops = float(info[3])
    except Exception:
        pass
    if np.isnan(gflops):
        try:
            from ultralytics.utils.torch_utils import get_flops
            gflops = float(get_flops(mdl.model, imgsz=640))
        except Exception:
            pass
    return round(params_m, 3), (round(gflops, 2) if not np.isnan(gflops) else np.nan)


def extract_binary_cm_counts(metrics) -> tuple[int, int, int]:
    """Extracts (TP, FP, FN) from Ultralytics single-class confusion matrix."""
    try:
        cm = metrics.confusion_matrix.matrix
        tp = int(round(cm[0, 0]))
        fp = int(round(cm[0, 1]))
        fn = int(round(cm[1, 0]))
        return tp, fp, fn
    except Exception:
        return -1, -1, -1


def benchmark_all_models(leakfree_yaml: Path) -> pd.DataFrame:
    """Profiles Parameters, GFLOPs, Size, Peak VRAM, Latency, FPS, and Val/Test accuracy."""
    print("\n=== STEP 3/3: PROFILING YOLOv5nu, YOLOv8n & YOLOv9s ===")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Hardware: {gpu_name} | PyTorch: {torch.__version__} | Ultralytics: {ultralytics.__version__}")

    test_img_dir = LEAKFREE_DIR / "test" / "images"
    sample_img_path = next((p for p in sorted(test_img_dir.iterdir()) if p.suffix.lower() in VALID_EXTS), None)
    sample_frame = (
        cv2.imread(str(sample_img_path))
        if sample_img_path is not None
        else np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    )

    rows = []
    for model_name, target_path in MODEL_TARGETS.items():
        w_path = resolve_weight_path(target_path)
        if w_path is None:
            print(f"[SKIP] {model_name}: No best.pt found in {target_path}. Update MODEL_TARGETS to include it.")
            continue

        print(f"\n--- Profiling {model_name} ({w_path}) ---")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        mdl = YOLO(str(w_path))
        size_mb = round(w_path.stat().st_size / (1024 * 1024), 2)
        params_m, gflops = extract_model_complexity(mdl)

        # Warm-up passes
        for _ in range(BENCH_WARMUP):
            mdl.predict(sample_frame, imgsz=640, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # Timed inference latency sweep (200 frames)
        pre_ms, inf_ms, nms_ms, wall_ms = [], [], [], []
        for _ in tqdm(range(BENCH_ITERS), desc=f"{model_name} Latency", ncols=90):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = mdl.predict(sample_frame, imgsz=640, verbose=False)[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0

            pre_ms.append(res.speed["preprocess"])
            inf_ms.append(res.speed["inference"])
            nms_ms.append(res.speed["postprocess"])
            wall_ms.append(dt)

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else np.nan
        )

        # Evaluate on Independent Test Split (note: retrain on leakfree_data.yaml for strictly unseen scores)
        test_metrics = mdl.val(
            data=str(leakfree_yaml),
            split="test",
            imgsz=640,
            workers=2,
            plots=False,
            verbose=False,
        )
        p_val = float(test_metrics.box.mp)
        r_val = float(test_metrics.box.mr)
        f1_val = (2.0 * p_val * r_val) / max(p_val + r_val, 1e-8)
        tp, fp, fn = extract_binary_cm_counts(test_metrics)

        mean_pre = float(np.mean(pre_ms))
        mean_inf = float(np.mean(inf_ms))
        mean_nms = float(np.mean(nms_ms))
        stage_sum = mean_pre + mean_inf + mean_nms
        fps = 1000.0 / max(stage_sum, 1e-6)

        rows.append({
            "Model": model_name,
            "Weights_Path": str(w_path),
            "Size_MB": size_mb,
            "Params_M": params_m,
            "GFLOPs": gflops,
            "Peak_VRAM_MB": peak_vram_mb,
            "Pre_ms": round(mean_pre, 3),
            "Infer_ms": round(mean_inf, 3),
            "NMS_ms": round(mean_nms, 3),
            "Total_ms": round(stage_sum, 3),
            "Wall_ms_Mean": round(float(np.mean(wall_ms)), 3),
            "Wall_ms_Std": round(float(np.std(wall_ms)), 3),
            "FPS": round(fps, 1),
            "Precision": round(p_val, 4),
            "Recall": round(r_val, 4),
            "F1_Score": round(f1_val, 4),
            "mAP50": round(float(test_metrics.box.map50), 4),
            "mAP50_95": round(float(test_metrics.box.map), 4),
            "TP": tp,
            "FP": fp,
            "FN": fn,
        })

    bench_df = pd.DataFrame(rows)
    bench_csv = OUTPUT_ROOT / "model_comparison_benchmark.csv"
    bench_df.to_csv(bench_csv, index=False)

    print("\n=== FAIR MODEL COMPARISON BENCHMARK (FOR REVIEWER 2 POINTS #5, #6, #13) ===")
    if not bench_df.empty:
        display_cols = [
            "Model", "Size_MB", "Params_M", "GFLOPs", "Peak_VRAM_MB",
            "Total_ms", "FPS", "Precision", "Recall", "mAP50", "mAP50_95", "TP", "FP", "FN"
        ]
        print(bench_df[display_cols].to_string(index=False))

        # Write ready-to-paste LaTeX table
        tex_lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Comprehensive Performance and Computational Efficiency Comparison of YOLOv5nu, YOLOv8n, and YOLOv9s on RTX 4060 Ti (640$\times$640 Input).}",
            r"\label{tab:model_comparison}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lcccccccccc}",
            r"\toprule",
            r"Model & Size (MB) & Params (M) & GFLOPs & Peak VRAM (MB) & Latency (ms) & FPS & Precision & Recall & mAP@0.5 & mAP@0.5:0.95 \\",
            r"\midrule",
        ]
        for _, r in bench_df.iterrows():
            tex_lines.append(
                f"{r['Model']} & {r['Size_MB']:.2f} & {r['Params_M']:.3f} & {r['GFLOPs']:.2f} & "
                f"{r['Peak_VRAM_MB']:.1f} & {r['Total_ms']:.2f} & {r['FPS']:.1f} & "
                f"{r['Precision']:.4f} & {r['Recall']:.4f} & {r['mAP50']:.4f} & {r['mAP50_95']:.4f} \\\\"
            )
        tex_lines += [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
        tex_path = OUTPUT_ROOT / "model_comparison_table.tex"
        tex_path.write_text("\n".join(tex_lines), encoding="utf-8")
        print(f"\n[OK] Saved benchmark CSV   : {bench_csv}")
        print(f"[OK] Saved LaTeX table     : {tex_path}")
    return bench_df


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = discover_existing_splits(DATASET_ROOT)
    clusters, _ = audit_source_leakage(records)
    leakfree_yaml = build_leakfree_split(records, clusters)
    benchmark_all_models(leakfree_yaml)


if __name__ == "__main__":
    main()