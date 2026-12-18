from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
WEIGHTS_PATH = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\runs\detect\train\weights\best.pt")
VAL_IMAGES_DIR = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\images\train")
VAL_LABELS_DIR = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\labels\train")
TURBID_IMAGES_DIR = Path(
    r"F:\Thesis NAOE 4000\Ablation_Dataset\module1_turbidity_ablation\Tier2_Moderate_Raw\images"
)

# Optional: Point to a folder of real fish-free images OR an empty-water video
EMPTY_FRAMES_DIR = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\empty_water_frames")
EMPTY_VIDEO_PATH = Path(r"")  # e.g., Path(r"F:\Thesis NAOE 4000\empty_water.mp4")

OUTPUT_ROOT = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\module2_explainability")
NUM_SALIENCY_SAMPLES = 6
FPPI_THRESHOLDS = [0.10, 0.25, 0.50, 0.70]
SYNTHETIC_EMPTY_COUNT = 500


# ==============================================================================
# 2. MULTI-SCALE LETTERBOX-ALIGNED EIGEN-CAM EXTRACTOR
# ==============================================================================
class YOLOv8EigenCAM:
    """Computes letterbox-aligned multi-scale Eigen-CAM heatmaps from YOLOv8's Detect head."""

    def __init__(self, yolo_model: YOLO):
        self.yolo = yolo_model
        self.feat_maps: list[torch.Tensor] | None = None
        self.input_hw: tuple[int, int] | None = None

        # Warm up predictor once so AutoBackend fuses Conv+BN layers before hooking
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        self.yolo.predict(dummy, verbose=False)

        backend = self.yolo.predictor.model
        det_model = backend.model if hasattr(backend, "model") else self.yolo.model

        # Hook stem input (for letterbox dimensions) and Detect head input ([P3, P4, P5])
        self.h_in = det_model.model[0].register_forward_pre_hook(self._capture_input_shape)
        self.h_feat = det_model.model[-1].register_forward_pre_hook(self._capture_detect_inputs)

    def _capture_input_shape(self, module, inputs):
        if inputs and isinstance(inputs[0], torch.Tensor):
            _, _, h, w = inputs[0].shape
            self.input_hw = (h, w)

    def _capture_detect_inputs(self, module, inputs):
        if not inputs:
            return
        raw = inputs[0]
        if isinstance(raw, (list, tuple)):
            self.feat_maps = [t.detach() for t in raw if isinstance(t, torch.Tensor)]
        elif isinstance(raw, torch.Tensor):
            self.feat_maps = [raw.detach()]

    def remove_hooks(self):
        self.h_in.remove()
        self.h_feat.remove()

    @staticmethod
    def _single_scale_svd_cam(act: torch.Tensor, target_hw: tuple[int, int]) -> np.ndarray:
        """Computes normalized first-principal-component saliency for one feature scale."""
        c, hf, wf = act.shape
        mat = act.reshape(c, hf * wf).float()
        mat_centered = mat - mat.mean(dim=1, keepdim=True)

        u, _, _ = torch.linalg.svd(mat_centered, full_matrices=False)
        cam_flat = torch.matmul(u[:, 0], mat_centered)

        # Align eigenvector sign with positive channel activation energy
        if torch.dot(cam_flat, mat.mean(dim=0)) < 0:
            cam_flat = -cam_flat

        cam = np.maximum(cam_flat.reshape(hf, wf).cpu().numpy(), 0.0)
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        in_h, in_w = target_hw
        return cv2.resize(cam, (in_w, in_h), interpolation=cv2.INTER_CUBIC)

    def generate(self, img_bgr: np.ndarray, conf: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        """Returns (annotated_bgr, eigencam_overlay_bgr) aligned to original image size."""
        orig_h, orig_w = img_bgr.shape[:2]
        self.feat_maps = None
        results = self.yolo.predict(img_bgr, conf=conf, verbose=False)
        annotated = results[0].plot(line_width=2, font_size=0.55)

        if not self.feat_maps or self.input_hw is None:
            raise RuntimeError("Forward hooks failed to capture YOLOv8 Detect head features.")

        # Fuse Eigen-CAM across P3, P4, and P5 feature pyramid scales
        scale_cams = [self._single_scale_svd_cam(f[0], self.input_hw) for f in self.feat_maps]
        weights = [0.2, 0.4, 0.4] if len(scale_cams) == 3 else [1.0 / len(scale_cams)] * len(scale_cams)
        cam_input = sum(w * c for w, c in zip(weights, scale_cams))

        if cam_input.max() > 1e-8:
            cam_input = (cam_input - cam_input.min()) / (cam_input.max() - cam_input.min())

        # Remove letterbox padding to align pixel-for-pixel with original image
        in_h, in_w = self.input_hw
        scale = min(in_h / orig_h, in_w / orig_w)
        new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        dw, dh = (in_w - new_w) / 2.0, (in_h - new_h) / 2.0

        top = max(0, int(round(dh - 0.1)))
        bottom = min(in_h, int(round(in_h - dh + 0.1)))
        left = max(0, int(round(dw - 0.1)))
        right = min(in_w, int(round(in_w - dw + 0.1)))

        cam_unpadded = cam_input[top:bottom, left:right]
        cam_orig = cv2.resize(cam_unpadded, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        cam_uint8 = np.clip(cam_orig * 255.0, 0, 255).astype(np.uint8)

        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_bgr, 0.55, heatmap_bgr, 0.45, 0)

        for box in results[0].boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)

        return annotated, overlay


# ==============================================================================
# 3. NEGATIVE-CONTROL FRAME LOADER / GENERATOR FOR FPPI
# ==============================================================================
def collect_negative_frames() -> tuple[list[np.ndarray], list[str], str]:
    """Loads real empty-water frames/video, or generates synthetic silt/bubble controls."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    frames, names = [], []

    if EMPTY_FRAMES_DIR.is_dir():
        paths = sorted([p for p in EMPTY_FRAMES_DIR.iterdir() if p.suffix.lower() in valid_exts])
        for p in paths:
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(img)
                names.append(p.name)
        if frames:
            return frames, names, f"Real Empty-Water Image Folder ({len(frames)} frames)"

    if str(EMPTY_VIDEO_PATH) and EMPTY_VIDEO_PATH.is_file():
        cap = cv2.VideoCapture(str(EMPTY_VIDEO_PATH))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % 3 == 0:
                frames.append(frame)
                names.append(f"{EMPTY_VIDEO_PATH.stem}_f{idx:05d}.jpg")
            idx += 1
        cap.release()
        if frames:
            return frames, names, f"Real Empty-Water Video ({len(frames)} sampled frames)"

    if VAL_LABELS_DIR.is_dir() and VAL_IMAGES_DIR.is_dir():
        for lbl_path in sorted(VAL_LABELS_DIR.glob("*.txt")):
            if lbl_path.stat().st_size == 0:
                for ext in valid_exts:
                    img_path = VAL_IMAGES_DIR / f"{lbl_path.stem}{ext}"
                    if img_path.exists():
                        img = cv2.imread(str(img_path))
                        if img is not None:
                            frames.append(img)
                            names.append(img_path.name)
                        break
        if len(frames) >= 50:
            return frames, names, f"Dataset Background Frames ({len(frames)} empty-label images)"

    rng = np.random.default_rng(42)
    h, w = 640, 640
    for i in range(SYNTHETIC_EMPTY_COUNT):
        base_bgr = rng.uniform([45, 75, 55], [95, 135, 110]).astype(np.float32)
        bg = np.tile(base_bgr, (h, w, 1))

        noise_low = rng.normal(0, 18, (16, 16, 3)).astype(np.float32)
        silt_cloud = cv2.GaussianBlur(cv2.resize(noise_low, (w, h)), (0, 0), sigmaX=25)
        frame = np.clip(bg + silt_cloud, 0, 255).astype(np.uint8)

        for _ in range(int(rng.integers(5, 35))):
            cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
            rad = int(rng.integers(1, 6))
            brightness = int(rng.integers(150, 235))
            cv2.circle(frame, (cx, cy), rad, (brightness, brightness + 10, brightness), -1)

        frames.append(frame)
        names.append(f"synthetic_silt_empty_{i:04d}.jpg")

    return frames, names, f"Synthetic Estuarine Silt & Bubble Controls ({len(frames)} frames)"


# ==============================================================================
# 4. MAIN WORKFLOW
# ==============================================================================
def main() -> None:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Weights not found: {WEIGHTS_PATH}")

    saliency_dir = OUTPUT_ROOT / "eigencam_samples"
    fp_audit_dir = OUTPUT_ROOT / "false_positive_audit"
    saliency_dir.mkdir(parents=True, exist_ok=True)
    fp_audit_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS_PATH))
    print(f"[OK] Loaded Weights : {WEIGHTS_PATH}")
    print(f"[OK] Model Classes  : {model.names}")

    # --------------------------------------------------------------------------
    # PART A: EIGEN-CAM ANATOMICAL SALIENCY (CLEAR VS. TURBID)
    # --------------------------------------------------------------------------
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs = sorted([p for p in VAL_IMAGES_DIR.iterdir() if p.suffix.lower() in valid_exts])
    if not all_imgs:
        raise FileNotFoundError(f"No images found in {VAL_IMAGES_DIR}")

    step = max(1, len(all_imgs) // NUM_SALIENCY_SAMPLES)
    sample_paths = all_imgs[::step][:NUM_SALIENCY_SAMPLES]
    has_turbid = TURBID_IMAGES_DIR.is_dir()

    cam_extractor = YOLOv8EigenCAM(model)
    rows = 3 if has_turbid else 2
    fig, axes = plt.subplots(rows, len(sample_paths), figsize=(3.2 * len(sample_paths), 2.8 * rows), dpi=300)

    print(f"\n=== PART A: GENERATING EIGEN-CAM HEATMAPS ({len(sample_paths)} samples) ===")
    for col_idx, img_path in enumerate(tqdm(sample_paths, desc="Eigen-CAM", ncols=90)):
        img_clear = cv2.imread(str(img_path))
        det_clear, cam_clear = cam_extractor.generate(img_clear, conf=0.25)

        cv2.imwrite(str(saliency_dir / f"{img_path.stem}_clear_eigencam.jpg"), cam_clear)

        axes[0, col_idx].imshow(cv2.cvtColor(det_clear, cv2.COLOR_BGR2RGB))
        axes[0, col_idx].set_title(img_path.stem[:14], fontsize=8)
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(cv2.cvtColor(cam_clear, cv2.COLOR_BGR2RGB))
        axes[1, col_idx].axis("off")

        if has_turbid:
            turbid_path = TURBID_IMAGES_DIR / img_path.name
            if turbid_path.exists():
                img_turbid = cv2.imread(str(turbid_path))
                _, cam_turbid = cam_extractor.generate(img_turbid, conf=0.25)
                cv2.imwrite(str(saliency_dir / f"{img_path.stem}_turbid_eigencam.jpg"), cam_turbid)
                axes[2, col_idx].imshow(cv2.cvtColor(cam_turbid, cv2.COLOR_BGR2RGB))
            axes[2, col_idx].axis("off")

    cam_extractor.remove_hooks()

    row_labels = ["Clear Detections", "Clear Eigen-CAM"] + (["Turbid Eigen-CAM"] if has_turbid else [])
    for r_idx, label in enumerate(row_labels):
        axes[r_idx, 0].set_ylabel(label, fontsize=9, fontweight="bold")
        axes[r_idx, 0].yaxis.set_visible(True)
        axes[r_idx, 0].set_yticks([])

    plt.tight_layout()
    grid_path = OUTPUT_ROOT / "module2_eigencam_grid.png"
    plt.savefig(grid_path)
    plt.close(fig)
    print(f"[OK] Saved Eigen-CAM comparison grid: {grid_path}")

    # --------------------------------------------------------------------------
    # PART B: EMPTY-FRAME NEGATIVE CONTROL & FPPI BENCHMARK
    # --------------------------------------------------------------------------
    print("\n=== PART B: COMPUTING FALSE POSITIVES PER IMAGE (FPPI) ===")
    neg_frames, neg_names, source_desc = collect_negative_frames()
    print(f"Negative Control Source: {source_desc}")

    min_conf = min(FPPI_THRESHOLDS)
    raw_confs_per_frame: list[np.ndarray] = []
    saved_fp_count = 0

    for frame, fname in tqdm(zip(neg_frames, neg_names), total=len(neg_frames), desc="FPPI Sweep", ncols=90):
        res = model.predict(frame, conf=min_conf, verbose=False)[0]
        confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.array([], dtype=np.float32)
        raw_confs_per_frame.append(confs)

        if np.any(confs >= 0.25) and saved_fp_count < 30:
            fp_vis = model.predict(frame, conf=0.25, verbose=False)[0].plot(line_width=2)
            cv2.imwrite(str(fp_audit_dir / f"FP_{fname}"), fp_vis)
            saved_fp_count += 1

    n_total = len(neg_frames)
    fppi_rows = []
    for tau in FPPI_THRESHOLDS:
        total_fps = int(sum(np.sum(c >= tau) for c in raw_confs_per_frame))
        frames_with_fp = int(sum(np.any(c >= tau) for c in raw_confs_per_frame))
        fppi = total_fps / n_total
        fppi_rows.append({
            "Control_Source": source_desc,
            "Total_Empty_Frames": n_total,
            "Conf_Threshold": tau,
            "Total_False_Positives": total_fps,
            "Frames_With_FP": frames_with_fp,
            "Clean_Frame_Rate_Pct": round(100.0 * (1.0 - frames_with_fp / n_total), 2),
            "FPPI": round(fppi, 5),
        })

    fppi_df = pd.DataFrame(fppi_rows)
    fppi_csv = OUTPUT_ROOT / "module2_fppi_results.csv"
    fppi_df.to_csv(fppi_csv, index=False)

    print("\n=== MODULE 2 FPPI SUMMARY TABLE ===")
    print(fppi_df.to_string(index=False))
    print(f"\nSaved FPPI CSV          : {fppi_csv}")
    print(f"Saved FP audit images   : {fp_audit_dir} ({saved_fp_count} images)")


if __name__ == "__main__":
    main()