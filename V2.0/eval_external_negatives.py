from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
RUNS_DIR = SCRIPT_DIR / "revision_week2_leakfree_3seed" / "train_runs"
NEG_ROOT = SCRIPT_DIR / "external_real_underwater_negatives"
OUT_CSV = SCRIPT_DIR / "revision_week2_leakfree_3seed" / "external_real_underwater_fppi.csv"

MODELS = ["YOLOv5nu", "YOLOv8n", "YOLOv9s"]
SEEDS = [0, 42, 123]
CONF_THRESHOLDS = [0.10, 0.25, 0.50, 0.70]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in VALID_EXTS])


def main() -> None:
    sub_folders = {
        "Real_Underwater_NonHilsa_Fish": NEG_ROOT / "non_hilsa_fish",
        "Real_Underwater_Empty_Murky": NEG_ROOT / "empty_murky_habitats",
    }

    datasets = {name: collect_images(path) for name, path in sub_folders.items()}
    datasets = {k: v for k, v in datasets.items() if v}
    if not datasets:
        raise FileNotFoundError(
            f"No images found inside {NEG_ROOT}. "
            "Add DeepFish/OzFish images to non_hilsa_fish/ and/or empty_murky_habitats/."
        )

    rows = []
    for model_name in MODELS:
        for seed in SEEDS:
            w_path = RUNS_DIR / f"{model_name}_seed{seed}" / "weights" / "best.pt"
            if not w_path.is_file():
                print(f"[SKIP] Missing checkpoint: {w_path}")
                continue
            mdl = YOLO(str(w_path))

            for ds_name, img_paths in datasets.items():
                # Single inference pass at lowest threshold, then filter for all thresholds
                per_img_confs = []
                for p in tqdm(img_paths, desc=f"{model_name}_s{seed} | {ds_name}", ncols=95):
                    res = mdl.predict(str(p), imgsz=640, conf=min(CONF_THRESHOLDS), verbose=False)[0]
                    confs = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) else []
                    per_img_confs.append(confs)

                n_frames = len(img_paths)
                for tau in CONF_THRESHOLDS:
                    fps_per_img = [sum(1 for c in cs if c >= tau) for cs in per_img_confs]
                    total_fp = sum(fps_per_img)
                    frames_with_fp = sum(1 for k in fps_per_img if k > 0)
                    clean_rate = 100.0 * (n_frames - frames_with_fp) / n_frames
                    fppi = total_fp / n_frames

                    rows.append({
                        "Model": model_name,
                        "Seed": seed,
                        "Negative_Dataset": ds_name,
                        "Total_Frames": n_frames,
                        "Conf_Threshold": tau,
                        "Total_FP": total_fp,
                        "Frames_With_FP": frames_with_fp,
                        "Clean_Frame_Rate_Pct": round(clean_rate, 2),
                        "FPPI": round(fppi, 5),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    # Aggregate Mean +/- SD across 3 seeds
    agg = df.groupby(["Negative_Dataset", "Model", "Conf_Threshold"], as_index=False).agg(
        Total_Frames=("Total_Frames", "first"),
        Clean_Rate_Mean=("Clean_Frame_Rate_Pct", "mean"),
        Clean_Rate_SD=("Clean_Frame_Rate_Pct", "std"),
        FPPI_Mean=("FPPI", "mean"),
        FPPI_SD=("FPPI", "std"),
    )
    agg_csv = OUT_CSV.with_name("external_real_underwater_fppi_summary.csv")
    agg.to_csv(agg_csv, index=False)

    print("\n=== REAL UNDERWATER NEGATIVE-CONTROL SUMMARY (MEAN +/- SD) ===")
    print(agg.to_string(index=False))
    print(f"\n[OK] Saved raw FPPI CSV     : {OUT_CSV}")
    print(f"[OK] Saved summary FPPI CSV : {agg_csv}")


if __name__ == "__main__":
    main()