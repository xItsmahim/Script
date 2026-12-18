import shutil
import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml
from ultralytics import YOLO

# ==============================================================================
# 1. CONFIGURATION (Anchored to F:\Thesis NAOE 4000\Added_Dataset)
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR / "module1_turbidity_ablation"
WEIGHTS_SEARCH_ROOT = SCRIPT_DIR / "runs_yolo9"
MODEL_TAG = "yolov9"

TIERS = {
    "Tier0_Clear": 0.0,
    "Tier1_LightSilt": 0.4,
    "Tier2_Moderate": 0.8,
    "Tier3_HeavyBackscatter": 1.2,
}

# Estuarine optical constants (BGR order)
CHANNEL_MULTIPLIERS = np.array([0.85, 1.00, 1.45], dtype=np.float32)  # B, G, R
VEILING_LIGHT_BGR = np.array([0.28, 0.42, 0.36], dtype=np.float32)    # Estuarine silt tint
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_best_weights(search_root: Path) -> Path:
    candidates = list(search_root.rglob("best.pt"))
    if not candidates:
        raise FileNotFoundError(f"No best.pt found anywhere inside {search_root}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def resolve_input_dataset(base_dir: Path) -> tuple[Path, Path]:
    """Locates the images and labels folders inside Added_Dataset."""
    candidates = [
        (base_dir / "images" / "train", base_dir / "labels" / "train"),
        (base_dir / "images" / "val", base_dir / "labels" / "val"),
        (base_dir / "val" / "images", base_dir / "val" / "labels"),
        (base_dir / "valid" / "images", base_dir / "valid" / "labels"),
        (base_dir / "train" / "images", base_dir / "train" / "labels"),
    ]
    for img_dir, lbl_dir in candidates:
        if img_dir.is_dir() and lbl_dir.is_dir():
            if any(p.suffix.lower() in VALID_EXTS for p in img_dir.iterdir()):
                return img_dir, lbl_dir
    raise FileNotFoundError(
        f"Could not find images/labels folders inside {base_dir}. "
        f"Checked: {[str(c[0]) for c in candidates]}"
    )


# ==============================================================================
# 2. OPTICAL DEGRADATION & LAB-CLAHE FUNCTIONS
# ==============================================================================
def build_depth_map(height: int, width: int) -> np.ndarray:
    """Generates a deterministic 1.0m (bottom) to 3.0m (top) range map."""
    y_grad = np.linspace(3.0, 1.0, height, dtype=np.float32)[:, None]
    x_center = np.abs(np.linspace(-1.0, 1.0, width, dtype=np.float32))[None, :]
    depth = y_grad + 0.25 * (x_center ** 2)
    return depth[:, :, None]


def apply_beer_lambert(img_bgr: np.ndarray, beta_0: float, depth_map: np.ndarray) -> np.ndarray:
    """Applies Jaffe-McGlamery / Beer-Lambert underwater attenuation and backscatter."""
    if beta_0 == 0.0:
        return img_bgr.copy()

    img_norm = img_bgr.astype(np.float32) / 255.0
    beta_c = beta_0 * CHANNEL_MULTIPLIERS[None, None, :]
    transmission = np.exp(-beta_c * depth_map)

    degraded = img_norm * transmission + VEILING_LIGHT_BGR[None, None, :] * (1.0 - transmission)
    return np.clip(degraded * 255.0, 0, 255).astype(np.uint8)


def apply_lab_clahe(img_bgr: np.ndarray, clahe: cv2.CLAHE) -> tuple[np.ndarray, float]:
    """Applies CLAHE strictly on the L* luminance channel and returns latency in ms."""
    t0 = time.perf_counter()
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enh = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return enhanced_bgr, elapsed_ms


# ==============================================================================
# 3. DATASET PREPARATION (REUSES EXISTING TIERS IF ALREADY PRESENT)
# ==============================================================================
def prepare_or_reuse_datasets(model_names: dict) -> dict[str, dict]:
    """Reuses existing degraded Tier folders if available; otherwise generates them."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    dataset_registry = {}

    # Preserve previously measured CLAHE latency if an existing CSV is present
    preproc_lookup = {}
    existing_csv = OUTPUT_ROOT / "module1_results.csv"
    if existing_csv.is_file():
        old_df = pd.read_csv(existing_csv)
        preproc_lookup = dict(zip(old_df["Experiment"], old_df["Preproc_ms"]))

    # Check whether all 8 degraded folders already exist with images
    all_tiers_exist = all(
        (OUTPUT_ROOT / f"{t}_{m}" / "images").is_dir()
        and any(p.suffix.lower() in VALID_EXTS for p in (OUTPUT_ROOT / f"{t}_{m}" / "images").iterdir())
        for t in TIERS
        for m in ("Raw", "CLAHE")
    )

    if all_tiers_exist:
        print("\n=== STAGE 1/2: REUSING EXISTING TURBIDITY & CLAHE DATASETS (SKIPPING REGENERATION) ===")
        for tier_name, beta_0 in TIERS.items():
            for mode in ("Raw", "CLAHE"):
                exp_name = f"{tier_name}_{mode}"
                folder = OUTPUT_ROOT / exp_name
                yaml_path = OUTPUT_ROOT / f"{exp_name}_{MODEL_TAG}.yaml"
                yaml_cfg = {
                    "path": str(folder.resolve()),
                    "train": "images",
                    "val": "images",
                    "names": model_names,
                }
                with open(yaml_path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(yaml_cfg, f)

                dataset_registry[exp_name] = {
                    "tier": tier_name,
                    "beta_0": beta_0,
                    "mode": mode,
                    "yaml": yaml_path,
                    "preproc_ms": float(preproc_lookup.get(exp_name, 0.0)),
                }
        return dataset_registry

    # Otherwise generate all 8 folders from Added_Dataset
    val_images_dir, val_labels_dir = resolve_input_dataset(SCRIPT_DIR)
    image_paths = sorted([p for p in val_images_dir.iterdir() if p.suffix.lower() in VALID_EXTS])
    print(f"[OK] Input Images  : {val_images_dir} ({len(image_paths)} images)")
    print(f"[OK] Input Labels  : {val_labels_dir}")

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    depth_cache: dict[tuple[int, int], np.ndarray] = {}
    total_tiers = len(TIERS)

    print("\n=== STAGE 1/2: GENERATING SYNTHETIC TURBIDITY & CLAHE DATASETS ===")
    for tier_idx, (tier_name, beta_0) in enumerate(TIERS.items(), start=1):
        raw_dir = OUTPUT_ROOT / f"{tier_name}_Raw"
        enh_dir = OUTPUT_ROOT / f"{tier_name}_CLAHE"

        for d in (raw_dir / "images", raw_dir / "labels", enh_dir / "images", enh_dir / "labels"):
            d.mkdir(parents=True, exist_ok=True)

        clahe_latencies = []
        progress_bar = tqdm(
            image_paths,
            desc=f"[Tier {tier_idx}/{total_tiers}] {tier_name} (beta={beta_0})",
            unit="img",
            ncols=95,
        )

        for img_path in progress_bar:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            if (h, w) not in depth_cache:
                depth_cache[(h, w)] = build_depth_map(h, w)

            degraded_img = apply_beer_lambert(img, beta_0, depth_cache[(h, w)])
            cv2.imwrite(str(raw_dir / "images" / img_path.name), degraded_img)

            enhanced_img, dt_ms = apply_lab_clahe(degraded_img, clahe)
            clahe_latencies.append(dt_ms)
            cv2.imwrite(str(enh_dir / "images" / img_path.name), enhanced_img)

            src_label = val_labels_dir / f"{img_path.stem}.txt"
            if src_label.exists():
                shutil.copy2(src_label, raw_dir / "labels" / src_label.name)
                shutil.copy2(src_label, enh_dir / "labels" / src_label.name)

        for mode, folder, preproc_ms in [
            ("Raw", raw_dir, 0.0),
            ("CLAHE", enh_dir, float(np.mean(clahe_latencies))),
        ]:
            exp_name = f"{tier_name}_{mode}"
            yaml_path = OUTPUT_ROOT / f"{exp_name}_{MODEL_TAG}.yaml"
            yaml_cfg = {
                "path": str(folder.resolve()),
                "train": "images",
                "val": "images",
                "names": model_names,
            }
            with open(yaml_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_cfg, f)

            dataset_registry[exp_name] = {
                "tier": tier_name,
                "beta_0": beta_0,
                "mode": mode,
                "yaml": yaml_path,
                "preproc_ms": preproc_ms,
            }

    return dataset_registry


# ==============================================================================
# 4. EVALUATION & CLEAN DYNAMIC PLOTTING
# ==============================================================================
def evaluate_and_plot(model: YOLO, registry: dict[str, dict]) -> None:
    """Runs model.val() across all 8 conditions and saves model-tagged CSV + figure."""
    records = []
    total_exps = len(registry)
    csv_path = OUTPUT_ROOT / f"module1_results_{MODEL_TAG}.csv"
    t_start_all = time.perf_counter()

    print(f"\n=== STAGE 2/2: EVALUATING {MODEL_TAG.upper()} ACROSS ALL 8 CONDITIONS ===")
    for exp_idx, (exp_name, info) in enumerate(registry.items(), start=1):
        print(f"\n[{exp_idx}/{total_exps}] Evaluating {exp_name} (beta_0={info['beta_0']})...")
        t_exp = time.perf_counter()

        metrics = model.val(
            data=str(info["yaml"]),
            split="val",
            workers=2,
            plots=False,
            verbose=True,
        )

        exp_sec = time.perf_counter() - t_exp
        total_min = (time.perf_counter() - t_start_all) / 60.0

        records.append({
            "Experiment": exp_name,
            "Tier": info["tier"],
            "Beta_0": info["beta_0"],
            "Preprocessing": info["mode"],
            "Preproc_ms": round(info["preproc_ms"], 3),
            "Precision": round(float(metrics.box.mp), 4),
            "Recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
        })

        df = pd.DataFrame(records)
        df.to_csv(csv_path, index=False)
        print(
            f"[DONE {exp_idx}/{total_exps}] {exp_name} -> "
            f"mAP50={records[-1]['mAP50']:.4f}, Recall={records[-1]['Recall']:.4f} "
            f"({exp_sec:.1f}s | Total elapsed: {total_min:.1f} min)"
        )

    print(f"\n=== FINAL {MODEL_TAG.upper()} SUMMARY TABLE ===")
    print(df.to_string(index=False))

    # Plot with dynamic y-axis scaling and non-colliding annotations
    raw_df = df[df["Preprocessing"] == "Raw"].sort_values("Beta_0").reset_index(drop=True)
    clahe_df = df[df["Preprocessing"] == "CLAHE"].sort_values("Beta_0").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    panels = [
        ("mAP50", f"{MODEL_TAG.upper()} Detection Accuracy (mAP@50) vs. Turbidity", "mAP@50"),
        ("Recall", f"{MODEL_TAG.upper()} Detection Recall vs. Turbidity", "Recall"),
    ]

    for ax, (col, title, ylabel) in zip(axes, panels):
        ax.plot(raw_df["Beta_0"], raw_df[col], "o-", linewidth=2, markersize=6, label="Raw Degraded")
        ax.plot(clahe_df["Beta_0"], clahe_df[col], "s--", linewidth=2, markersize=6, label="LAB-CLAHE Enhanced")

        for i in range(len(raw_df)):
            x = raw_df.loc[i, "Beta_0"]
            y_raw = raw_df.loc[i, col]
            y_clahe = clahe_df.loc[i, col]
            raw_off = 8 if y_raw >= y_clahe else -14
            clahe_off = 8 if y_clahe > y_raw else -14
            ax.annotate(f"{y_raw:.3f}", (x, y_raw), textcoords="offset points", xytext=(0, raw_off), ha="center", fontsize=8)
            ax.annotate(f"{y_clahe:.3f}", (x, y_clahe), textcoords="offset points", xytext=(0, clahe_off), ha="center", fontsize=8)

        ymin, ymax = df[col].min(), df[col].max()
        margin = max((ymax - ymin) * 0.25, 0.02)
        ax.set_ylim(max(0.0, ymin - margin), min(1.04, ymax + margin))
        ax.set_xticks(raw_df["Beta_0"])
        ax.set_title(title)
        ax.set_xlabel(r"Attenuation Coefficient $\beta_0$ ($\mathrm{m}^{-1}$)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="lower left")

    plt.tight_layout()
    fig_path = OUTPUT_ROOT / f"module1_turbidity_curve_{MODEL_TAG}.png"
    plt.savefig(fig_path)
    plt.close(fig)
    print(f"\nSaved results table to: {csv_path}")
    print(f"Saved thesis figure to: {fig_path}")


if __name__ == "__main__":
    weights_path = find_best_weights(WEIGHTS_SEARCH_ROOT)
    model = YOLO(str(weights_path))
    print(f"[OK] Using Weights : {weights_path}")
    print(f"[OK] Model Classes : {model.names}")

    reg = prepare_or_reuse_datasets(model.names)
    evaluate_and_plot(model, reg)