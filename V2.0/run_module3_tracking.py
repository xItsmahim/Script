from collections import defaultdict
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
WEIGHTS_PATH = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\runs\detect\train\weights\best.pt")
VAL_IMAGES_DIR = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\images\train")
VAL_LABELS_DIR = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\labels\train")

# Optional: Set path to a real underwater test video (.mp4 / .avi).
# Leave empty Path(r"") to auto-generate a calibrated 30 FPS migration test clip.
VIDEO_PATH = Path(r"")

OUTPUT_ROOT = Path(r"F:\Thesis NAOE 4000\Ablation_Dataset\module3_tracking_kinematics")

# Virtual tripwire normalized coordinates (vertical line at x = 0.50 * width)
LINE_START_NORM = (0.50, 0.05)
LINE_END_NORM = (0.50, 0.95)

# Tracking & Spectral Hyperparameters
CONF_THRESHOLD = 0.25
MIN_TRACK_HITS = 3          # Debounce threshold (eliminates transient FPs from Module 2)
CROSSING_COOLDOWN = 15      # Frames before the same ID can trigger another crossing
MIN_FFT_FRAMES = 45         # Minimum uninterrupted track length (1.5 s at 30 FPS)
BIO_FREQ_BAND = (1.0, 10.0) # Valid biological Hilsa tail-beat frequency band (Hz)


# ==============================================================================
# 2. CALIBRATED UNDERWATER SWIMMING VIDEO BUILDER (FALLBACK IF NO VIDEO GIVEN)
# ==============================================================================
def build_calibrated_test_video(out_video_path: Path, fps: float = 30.0, duration_s: float = 10.0) -> Path:
    """Synthesizes a 30 FPS underwater migration video with known counts and tail-beat Hz."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    crops = []

    for img_path in sorted(VAL_IMAGES_DIR.iterdir()):
        if img_path.suffix.lower() not in valid_exts:
            continue
        lbl_path = VAL_LABELS_DIR / f"{img_path.stem}.txt"
        if not lbl_path.exists() or lbl_path.stat().st_size == 0:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, xc, yc, bw, bh = map(float, parts[:5])
            if 0.12 <= bw <= 0.45 and 0.06 <= bh <= 0.30:
                x1 = max(0, int((xc - bw / 2) * w))
                y1 = max(0, int((yc - bh / 2) * h))
                x2 = min(w, int((xc + bw / 2) * w))
                y2 = min(h, int((yc + bh / 2) * h))
                crop = img[y1:y2, x1:x2]
                if crop.shape[0] > 20 and crop.shape[1] > 40:
                    crops.append(crop)
                    break
        if len(crops) >= 3:
            break

    if not crops:
        raise RuntimeError("Could not extract sample Hilsa crops to build synthetic test video.")

    frame_w, frame_h = 960, 540
    total_frames = int(fps * duration_s)
    writer = cv2.VideoWriter(
        str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_w, frame_h)
    )

    # Create smooth estuarine river background
    rng = np.random.default_rng(7)
    base = np.tile(np.array([62, 102, 82], dtype=np.float32), (frame_h, frame_w, 1))
    silt = cv2.GaussianBlur(
        cv2.resize(rng.normal(0, 14, (18, 32, 3)).astype(np.float32), (frame_w, frame_h)),
        (0, 0),
        sigmaX=28,
    )
    bg_template = np.clip(base + silt, 0, 255).astype(np.uint8)

    # Define 3 virtual swimming Hilsa crossing the center line (2 Left->Right, 1 Right->Left)
    swimmers = [
        {"crop": crops[0], "y0": 150, "x_start": 60, "vx": 84.0, "freq_hz": 3.5, "dir": 1},
        {"crop": crops[min(1, len(crops) - 1)], "y0": 380, "x_start": 880, "vx": -82.0, "freq_hz": 4.8, "dir": -1},
        {"crop": crops[min(2, len(crops) - 1)], "y0": 265, "x_start": 40, "vx": 88.0, "freq_hz": 4.0, "dir": 1},
    ]

    for f_idx in tqdm(range(total_frames), desc="Building Calibration Clip", ncols=90):
        t = f_idx / fps
        frame = bg_template.copy()

        for sw in swimmers:
            cx = int(sw["x_start"] + sw["vx"] * t)
            cy = int(sw["y0"] + 12.0 * np.sin(2 * np.pi * 0.4 * t))

            fish = sw["crop"]
            if sw["dir"] < 0:
                fish = cv2.flip(fish, 1)

            # Simulate carangiform aspect-ratio oscillation at exact freq_hz
            osc = 1.0 + 0.14 * np.sin(2 * np.pi * sw["freq_hz"] * t)
            target_w = 185
            target_h = max(24, int(72 * osc))
            fish_resized = cv2.resize(fish, (target_w, target_h))

            # Soft elliptical alpha mask so fish blends naturally into water
            yy, xx = np.ogrid[:target_h, :target_w]
            ellip = ((xx - target_w / 2) / (target_w / 2)) ** 2 + ((yy - target_h / 2) / (target_h / 2)) ** 2
            alpha = np.clip(1.35 - ellip, 0.0, 1.0)[:, :, None]

            # Boundary-safe ROI clipping so edge entry/exit never mismatches array shapes
            x1_raw = cx - target_w // 2
            y1_raw = cy - target_h // 2
            x2_raw = x1_raw + target_w
            y2_raw = y1_raw + target_h

            x1 = max(0, x1_raw)
            y1 = max(0, y1_raw)
            x2 = min(frame_w, x2_raw)
            y2 = min(frame_h, y2_raw)
            if x2 <= x1 or y2 <= y1:
                continue

            fx1, fy1 = x1 - x1_raw, y1 - y1_raw
            fx2, fy2 = fx1 + (x2 - x1), fy1 + (y2 - y1)

            roi = frame[y1:y2, x1:x2].astype(np.float32)
            fish_crop = fish_resized[fy1:fy2, fx1:fx2].astype(np.float32)
            alpha_crop = alpha[fy1:fy2, fx1:fx2]

            blended = fish_crop * alpha_crop + roi * (1.0 - alpha_crop)
            frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        writer.write(frame)

    writer.release()
    return out_video_path


# ==============================================================================
# 3. VIRTUAL LINE CROSSING & SPECTRAL KINEMATICS HELPERS (PURE NUMPY FFT)
# ==============================================================================
def signed_side(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """2D cross product determining which side of line AB point P lies on."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def linear_detrend(signal: np.ndarray) -> np.ndarray:
    """Removes linear perspective/distance trend using least-squares fit."""
    idx = np.arange(len(signal), dtype=np.float64)
    coeffs = np.polyfit(idx, signal, 1)
    return signal - np.polyval(coeffs, idx)


def compute_tailbeat_spectrum(
    frame_indices: np.ndarray, aspect_ratios: np.ndarray, fps: float
) -> dict | None:
    """Computes detrended Hann-windowed NumPy RFFT PSD to extract tail-beat frequency."""
    if len(frame_indices) < MIN_FFT_FRAMES:
        return None

    uniform_frames = np.arange(frame_indices[0], frame_indices[-1] + 1)
    if len(uniform_frames) < MIN_FFT_FRAMES:
        return None

    r_interp = np.interp(uniform_frames, frame_indices, aspect_ratios)
    t_sec = (uniform_frames - uniform_frames[0]) / fps

    r_detrended = linear_detrend(r_interp)
    window = np.hanning(len(r_detrended))
    r_win = r_detrended * window

    n_fft = max(1024, 1 << int(np.ceil(np.log2(len(r_win) * 4))))
    spectrum = np.abs(np.fft.rfft(r_win, n=n_fft)) ** 2
    psd = (2.0 / (fps * np.sum(window ** 2))) * spectrum
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fps)

    band_mask = (freqs >= BIO_FREQ_BAND[0]) & (freqs <= BIO_FREQ_BAND[1])
    if not np.any(band_mask):
        return None

    band_freqs = freqs[band_mask]
    band_psd = psd[band_mask]
    peak_idx = int(np.argmax(band_psd))
    f_tail = float(band_freqs[peak_idx])
    peak_power = float(band_psd[peak_idx])
    median_noise = float(np.median(band_psd)) + 1e-12
    snr_db = 10.0 * np.log10(peak_power / median_noise)

    # Strouhal swimming speed scaling (St = 0.30, A/L = 0.20 -> U/L = 0.667 * f_tail)
    est_speed_bl = (0.20 / 0.30) * f_tail

    return {
        "t_sec": t_sec,
        "r_detrended": r_detrended,
        "freqs": freqs,
        "psd": psd,
        "f_tail_hz": round(f_tail, 3),
        "snr_db": round(snr_db, 2),
        "est_speed_bl_s": round(est_speed_bl, 3),
        "duration_s": round(len(uniform_frames) / fps, 2),
    }


# ==============================================================================
# 4. MAIN BYTETRACK & KINEMATICS PIPELINE
# ==============================================================================
def main() -> None:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Weights not found: {WEIGHTS_PATH}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if str(VIDEO_PATH) and VIDEO_PATH.is_file():
        active_video = VIDEO_PATH
        print(f"[OK] Using User Video     : {active_video}")
    else:
        active_video = build_calibrated_test_video(OUTPUT_ROOT / "synthetic_hilsa_migration.mp4")
        print(f"[OK] Generated Test Video : {active_video}")

    cap = cv2.VideoCapture(str(active_video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ax_px, ay_px = LINE_START_NORM[0] * width, LINE_START_NORM[1] * height
    bx_px, by_px = LINE_END_NORM[0] * width, LINE_END_NORM[1] * height

    out_vid_path = OUTPUT_ROOT / "module3_tracked_output.mp4"
    writer = cv2.VideoWriter(
        str(out_vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    model = YOLO(str(WEIGHTS_PATH))
    print(f"[OK] Loaded Weights       : {WEIGHTS_PATH} ({width}x{height} @ {fps:.1f} FPS)")

    track_history: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    last_crossing_frame: dict[int, int] = {}
    crossing_direction: dict[int, str] = {}
    upstream_count = 0
    downstream_count = 0
    telemetry_rows = []

    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="ByteTrack + Counting", ncols=95)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            tracker="bytetrack.yaml",
            persist=True,
            conf=CONF_THRESHOLD,
            iou=0.5,
            verbose=False,
        )[0]

        vis = frame.copy()
        cv2.line(vis, (int(ax_px), int(ay_px)), (int(bx_px), int(by_px)), (0, 255, 255), 2)

        if results.boxes is not None and results.boxes.id is not None:
            boxes_xyxy = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.int().cpu().tolist()
            confs = results.boxes.conf.cpu().numpy()

            for box, tid, conf in zip(boxes_xyxy, track_ids, confs):
                x1, y1, x2, y2 = box
                w_box = float(x2 - x1)
                h_box = float(y2 - y1)
                cx = float((x1 + x2) / 2.0)
                cy = float((y1 + y2) / 2.0)
                aspect = w_box / max(h_box, 1e-6)

                telemetry_rows.append({
                    "frame_idx": frame_idx,
                    "time_s": round(frame_idx / fps, 4),
                    "track_id": tid,
                    "cx": round(cx, 2),
                    "cy": round(cy, 2),
                    "w_px": round(w_box, 2),
                    "h_px": round(h_box, 2),
                    "aspect_ratio": round(aspect, 4),
                    "conf": round(float(conf), 4),
                })

                hist = track_history[tid]
                hist.append((frame_idx, cx, cy))

                if len(hist) >= MIN_TRACK_HITS:
                    _, prev_cx, prev_cy = hist[-2]
                    s_prev = signed_side(prev_cx, prev_cy, ax_px, ay_px, bx_px, by_px)
                    s_curr = signed_side(cx, cy, ax_px, ay_px, bx_px, by_px)
                    cooldown_ok = (frame_idx - last_crossing_frame.get(tid, -999)) > CROSSING_COOLDOWN

                    if cooldown_ok and (s_prev < 0 <= s_curr):
                        upstream_count += 1
                        last_crossing_frame[tid] = frame_idx
                        crossing_direction[tid] = "Upstream (L->R)"
                    elif cooldown_ok and (s_prev >= 0 > s_curr):
                        downstream_count += 1
                        last_crossing_frame[tid] = frame_idx
                        crossing_direction[tid] = "Downstream (R->L)"

                color = (0, 220, 0) if tid in crossing_direction else (255, 170, 0)
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    vis,
                    f"ID:{tid} ({conf:.2f})",
                    (int(x1), max(18, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                pts = np.array([(int(px), int(py)) for _, px, py in hist[-25:]], dtype=np.int32)
                if len(pts) > 1:
                    cv2.polylines(vis, [pts], isClosed=False, color=color, thickness=2)

        net_flux = upstream_count - downstream_count
        hud_lines = [
            f"Upstream (L->R)  : {upstream_count}",
            f"Downstream (R->L): {downstream_count}",
            f"Net Migration    : {net_flux:+d}",
        ]
        for idx_line, text in enumerate(hud_lines):
            y_pos = 28 + idx_line * 26
            cv2.putText(vis, text, (16, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, text, (16, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        writer.write(vis)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()

    telem_df = pd.DataFrame(telemetry_rows)
    telem_csv = OUTPUT_ROOT / "module3_track_telemetry.csv"
    telem_df.to_csv(telem_csv, index=False)

    print("\n=== COMPUTING SPECTRAL TAIL-BEAT KINEMATICS (NUMPY RFFT) ===")
    kinematics_rows = []
    best_spectrum = None
    best_tid = None
    best_len = 0

    if not telem_df.empty:
        for tid, grp in telem_df.groupby("track_id"):
            grp = grp.sort_values("frame_idx")
            f_arr = grp["frame_idx"].to_numpy()
            r_arr = grp["aspect_ratio"].to_numpy()
            spec = compute_tailbeat_spectrum(f_arr, r_arr, fps)

            kinematics_rows.append({
                "Track_ID": int(tid),
                "Frames_Tracked": int(len(grp)),
                "Duration_s": round(len(grp) / fps, 2),
                "Crossing_Event": crossing_direction.get(int(tid), "None"),
                "TailBeat_Freq_Hz": spec["f_tail_hz"] if spec else np.nan,
                "Spectral_SNR_dB": spec["snr_db"] if spec else np.nan,
                "Est_Speed_BL_per_s": spec["est_speed_bl_s"] if spec else np.nan,
            })

            if spec and len(grp) > best_len:
                best_len = len(grp)
                best_spectrum = spec
                best_tid = int(tid)

    kin_df = pd.DataFrame(kinematics_rows)
    kin_csv = OUTPUT_ROOT / "module3_kinematics_summary.csv"
    kin_df.to_csv(kin_csv, index=False)

    print("\n=== MODULE 3 DIRECTIONAL COUNT & KINEMATICS SUMMARY ===")
    print(f"Upstream Count (L->R)   : {upstream_count}")
    print(f"Downstream Count (R->L) : {downstream_count}")
    print(f"Net Migration Flux      : {upstream_count - downstream_count:+d}\n")
    print(kin_df.to_string(index=False))

    if best_spectrum is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

        axes[0].plot(best_spectrum["t_sec"], best_spectrum["r_detrended"], color="#1f77b4", linewidth=1.6)
        axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=1)
        axes[0].set_title(f"Detrended Aspect-Ratio Modulation (Track ID {best_tid})")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel(r"Detrended Aspect Ratio $\tilde{r}(t) = w(t)/h(t) - \bar{r}$")
        axes[0].grid(True, linestyle=":", alpha=0.7)

        freqs = best_spectrum["freqs"]
        psd = best_spectrum["psd"]
        mask_plot = freqs <= 12.0
        f_peak = best_spectrum["f_tail_hz"]
        snr_peak = best_spectrum["snr_db"]

        axes[1].plot(freqs[mask_plot], psd[mask_plot], color="#d95f02", linewidth=2)
        axes[1].axvspan(BIO_FREQ_BAND[0], BIO_FREQ_BAND[1], color="#1b9e77", alpha=0.08, label="Biological Band (1–10 Hz)")
        axes[1].axvline(f_peak, color="#e7298a", linestyle="--", linewidth=1.5, label=f"Peak $f_{{tail}}$ = {f_peak:.2f} Hz (SNR: {snr_peak:.1f} dB)")
        axes[1].set_title(f"Tail-Beat Power Spectral Density (Est. Speed: {best_spectrum['est_speed_bl_s']:.2f} BL/s)")
        axes[1].set_xlabel("Frequency (Hz)")
        axes[1].set_ylabel(r"Power Spectral Density ($\mathrm{Hz}^{-1}$)")
        axes[1].grid(True, linestyle=":", alpha=0.7)
        axes[1].legend(loc="upper right", fontsize=8.5)

        plt.tight_layout()
        psd_fig_path = OUTPUT_ROOT / "module3_tailbeat_psd.png"
        plt.savefig(psd_fig_path)
        plt.close(fig)
        print(f"\nSaved tracked video     : {out_vid_path}")
        print(f"Saved kinematics CSV    : {kin_csv}")
        print(f"Saved PSD thesis figure : {psd_fig_path}")


if __name__ == "__main__":
    main()