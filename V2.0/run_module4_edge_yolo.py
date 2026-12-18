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
# 1. CONFIGURATION (Change ONLY MODEL_TAG & WEIGHTS_SEARCH_ROOT for v5 vs. v9)
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MODEL_TAG = "yolov9"                             # Change to "yolov9" for YOLOv9s
WEIGHTS_SEARCH_ROOT = SCRIPT_DIR / "runs_yolo9"  # Change to e.g. SCRIPT_DIR / "runs_yolo9"
RUN_AUV_SIL = True                               # Set False to run Part A latency/mAP benchmark only

OUTPUT_ROOT = SCRIPT_DIR / f"module4_edge_auv_sil_{MODEL_TAG}"

# Latency benchmark parameters
BENCH_WARMUP = 30
BENCH_ITERS = 200
REALTIME_BUDGET_MS = 33.33  # 30 FPS real-time ceiling

# 4-DOF AUV Visual-Servoing SIL parameters (20 Hz control loop over 20 seconds)
SIM_DT = 0.05
SIM_STEPS = 400
FRAME_W, FRAME_H = 960, 540
FX, FY = 685.0, 685.0
CX0, CY0 = FRAME_W / 2.0, FRAME_H / 2.0
HILSA_LENGTH_M = 0.42
TARGET_STANDOFF_M = 2.00


def resolve_assets() -> tuple[Path, Path, Path]:
    """Finds best.pt inside WEIGHTS_SEARCH_ROOT, plus image and label folders."""
    if not WEIGHTS_SEARCH_ROOT.is_dir():
        raise FileNotFoundError(f"Weights folder not found: {WEIGHTS_SEARCH_ROOT}")

    local_weights = list(WEIGHTS_SEARCH_ROOT.rglob("best.pt"))
    if not local_weights:
        raise FileNotFoundError(f"No best.pt found anywhere inside {WEIGHTS_SEARCH_ROOT}")
    local_weights.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    weights_path = local_weights[0]

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    rel_candidates = [
        (r"images\train", r"labels\train"),
        (r"val\images", r"val\labels"),
        (r"valid\images", r"valid\labels"),
        (r"images\val", r"labels\val"),
    ]
    for base in (SCRIPT_DIR, PROJECT_ROOT / "Added_Dataset"):
        if not base.is_dir():
            continue
        for img_rel, lbl_rel in rel_candidates:
            img_dir = base / img_rel
            lbl_dir = base / lbl_rel
            if img_dir.is_dir() and lbl_dir.is_dir():
                if any(f.suffix.lower() in valid_exts for f in img_dir.iterdir()):
                    return weights_path, img_dir, lbl_dir

    raise FileNotFoundError(f"Could not find images/labels folders inside {SCRIPT_DIR}")


# ==============================================================================
# 2. PART A: DEPLOYMENT FORMAT EXPORT & STAGE-LATENCY PROFILER
# ==============================================================================
def build_fresh_parity_yaml(val_images_dir: Path, model_names: dict) -> Path:
    """Writes a fresh YAML pointing directly to the resolved Added_Dataset images."""
    yaml_path = OUTPUT_ROOT / "parity_eval.yaml"
    cfg = {
        "path": str(val_images_dir.parent.resolve()),
        "train": val_images_dir.name,
        "val": val_images_dir.name,
        "names": model_names,
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return yaml_path


def get_model_complexity(pt_model: YOLO) -> tuple[float, float]:
    """Safely extracts parameter count (Millions) and GFLOPs from a PyTorch YOLO model."""
    params_m = sum(p.numel() for p in pt_model.model.parameters()) / 1e6
    gflops = np.nan
    try:
        info = pt_model.info(verbose=False)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            gflops = float(info[3])
    except Exception:
        pass
    return round(params_m, 3), (round(gflops, 2) if not np.isnan(gflops) else np.nan)


def run_deployment_benchmark(base_pt_path: Path, val_images_dir: Path) -> pd.DataFrame:
    """Benchmarks PyTorch FP32/FP16, ONNX, and TensorRT FP16 latencies, VRAM & mAP."""
    pt_model = YOLO(str(base_pt_path))
    params_m, gflops = get_model_complexity(pt_model)
    parity_yaml = build_fresh_parity_yaml(val_images_dir, pt_model.names)

    candidates: list[tuple[str, YOLO, bool, Path]] = [
        ("PyTorch FP32 (.pt)", pt_model, False, base_pt_path)
    ]
    if torch.cuda.is_available():
        candidates.append(("PyTorch FP16 (.pt)", YOLO(str(base_pt_path)), True, base_pt_path))

    try:
        onnx_exported = Path(pt_model.export(format="onnx", imgsz=640, simplify=True, verbose=False))
        candidates.append(("ONNX Runtime (.onnx)", YOLO(str(onnx_exported), task="detect"), False, onnx_exported))
    except Exception as exc:
        print(f"[INFO] Skipping ONNX export ({type(exc).__name__}: {exc})")

    if torch.cuda.is_available():
        try:
            trt_exported = Path(pt_model.export(format="engine", imgsz=640, half=True, verbose=False))
            candidates.append(("TensorRT FP16 (.engine)", YOLO(str(trt_exported), task="detect"), True, trt_exported))
        except Exception as exc:
            print(f"[INFO] Skipping TensorRT export ({type(exc).__name__}: {exc})")

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    sample_img_path = next(
        (p for p in sorted(val_images_dir.iterdir()) if p.suffix.lower() in valid_exts), None
    )
    sample_frame = (
        cv2.imread(str(sample_img_path))
        if sample_img_path is not None
        else np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    )

    rows = []
    print(f"\n=== PART A ({MODEL_TAG.upper()}): PROFILING LATENCIES, VRAM & QUANTIZATION PARITY ===")
    for label, mdl, use_half, artifact_path in candidates:
        print(f"\nBenchmarking {label} ({BENCH_ITERS} frames)...")
        size_mb = artifact_path.stat().st_size / (1024 * 1024) if artifact_path.is_file() else np.nan

        for _ in range(BENCH_WARMUP):
            mdl.predict(sample_frame, imgsz=640, half=use_half, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        pre_ms, inf_ms, nms_ms, wall_ms = [], [], [], []
        for _ in tqdm(range(BENCH_ITERS), desc=label, ncols=90):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = mdl.predict(sample_frame, imgsz=640, half=use_half, verbose=False)[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0

            spd = res.speed
            pre_ms.append(spd["preprocess"])
            inf_ms.append(spd["inference"])
            nms_ms.append(spd["postprocess"])
            wall_ms.append(dt)

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else np.nan
        )

        try:
            val_res = mdl.val(
                data=str(parity_yaml), split="val", workers=2, half=use_half, plots=False, verbose=False
            )
            map50_val = round(float(val_res.box.map50), 4)
            map50_95_val = round(float(val_res.box.map), 4)
        except Exception as exc:
            print(f"[WARN] Parity validation skipped for {label}: {exc}")
            map50_val = np.nan
            map50_95_val = np.nan

        mean_pre = float(np.mean(pre_ms))
        mean_inf = float(np.mean(inf_ms))
        mean_nms = float(np.mean(nms_ms))
        mean_stage_sum = mean_pre + mean_inf + mean_nms
        mean_wall = float(np.mean(wall_ms))
        std_wall = float(np.std(wall_ms))
        fps_est = 1000.0 / max(mean_stage_sum, 1e-6)

        rows.append({
            "Model": MODEL_TAG,
            "Runtime_Format": label,
            "Params_M": params_m,
            "GFLOPs": gflops,
            "Model_Size_MB": round(size_mb, 2) if not np.isnan(size_mb) else np.nan,
            "Peak_VRAM_MB": peak_vram_mb,
            "Preprocess_ms": round(mean_pre, 3),
            "Inference_ms": round(mean_inf, 3),
            "NMS_Postprocess_ms": round(mean_nms, 3),
            "Stage_Sum_ms": round(mean_stage_sum, 3),
            "Wall_Clock_ms": round(mean_wall, 3),
            "Wall_Std_ms": round(std_wall, 3),
            "Throughput_FPS": round(fps_est, 1),
            "Realtime_30FPS_OK": bool(mean_stage_sum <= REALTIME_BUDGET_MS),
            "mAP50_Parity": map50_val,
            "mAP50_95_Parity": map50_95_val,
        })

    bench_df = pd.DataFrame(rows)
    bench_csv = OUTPUT_ROOT / f"module4_latency_benchmark_{MODEL_TAG}.csv"
    bench_df.to_csv(bench_csv, index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)
    x = np.arange(len(bench_df))
    bar_w = 0.48

    ax.bar(x, bench_df["Preprocess_ms"], bar_w, label="Pre-process (Resize/Norm)", color="#4e79a7")
    ax.bar(
        x,
        bench_df["Inference_ms"],
        bar_w,
        bottom=bench_df["Preprocess_ms"],
        label="Forward Inference",
        color="#f28e2b",
    )
    bottom_nms = bench_df["Preprocess_ms"] + bench_df["Inference_ms"]
    ax.bar(x, bench_df["NMS_Postprocess_ms"], bar_w, bottom=bottom_nms, label="Post-process (NMS)", color="#59a14f")

    ax.axhline(
        REALTIME_BUDGET_MS,
        color="#e15759",
        linestyle="--",
        linewidth=1.8,
        label=f"30 FPS Real-Time Budget ({REALTIME_BUDGET_MS:.1f} ms)",
    )

    for idx_b, row in bench_df.iterrows():
        tot = row["Stage_Sum_ms"]
        ax.text(
            idx_b,
            tot + 0.8,
            f"{tot:.2f} ms\n({row['Throughput_FPS']:.0f} FPS)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(bench_df["Runtime_Format"], fontsize=9.5)
    ax.set_ylabel("Per-Frame Latency (ms)")
    ax.set_title(f"{MODEL_TAG.upper()} Edge Inference Latency Breakdown vs. 30 FPS Constraint")
    ax.set_ylim(0, max(REALTIME_BUDGET_MS * 1.22, bench_df["Stage_Sum_ms"].max() * 1.25))
    ax.grid(True, axis="y", linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    chart_path = OUTPUT_ROOT / f"module4_latency_chart_{MODEL_TAG}.png"
    plt.savefig(chart_path)
    plt.close(fig)

    print(f"\n=== MODULE 4 ({MODEL_TAG.upper()}) LATENCY & QUANTIZATION PARITY TABLE ===")
    print(bench_df.to_string(index=False))
    print(f"\nSaved benchmark CSV   : {bench_csv}")
    print(f"Saved latency chart   : {chart_path}")
    return bench_df


# ==============================================================================
# 3. PART B: 4-DOF AUV VISION-IN-THE-LOOP (IBVS) SIMULATION
# ==============================================================================
def extract_hilsa_template(val_images_dir: Path, val_labels_dir: Path) -> np.ndarray:
    """Extracts a clean Hilsa crop from the dataset for 3D camera projection."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for img_path in sorted(val_images_dir.iterdir()):
        if img_path.suffix.lower() not in valid_exts:
            continue
        lbl_path = val_labels_dir / f"{img_path.stem}.txt"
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
            if 0.15 <= bw <= 0.50 and 0.06 <= bh <= 0.30:
                x1 = max(0, int((xc - bw / 2) * w))
                y1 = max(0, int((yc - bh / 2) * h))
                x2 = min(w, int((xc + bw / 2) * w))
                y2 = min(h, int((yc + bh / 2) * h))
                crop = img[y1:y2, x1:x2]
                if crop.shape[0] > 20 and crop.shape[1] > 40:
                    return crop
    raise RuntimeError("No valid Hilsa crop found in dataset for SIL rendering.")


def render_auv_camera_frame(
    bg_template: np.ndarray, fish_crop: np.ndarray, u_px: float, v_px: float, w_px: float, h_px: float, t_sec: float
) -> np.ndarray:
    """Renders projected Hilsa target onto estuarine river background with swimming motion."""
    frame = bg_template.copy()
    tw = max(24, int(round(w_px)))
    th = max(12, int(round(h_px * (1.0 + 0.08 * np.sin(2 * np.pi * 3.8 * t_sec)))))
    fish_scaled = cv2.resize(fish_crop, (tw, th))

    yy, xx = np.ogrid[:th, :tw]
    ellip = ((xx - tw / 2) / (tw / 2)) ** 2 + ((yy - th / 2) / (th / 2)) ** 2
    alpha = np.clip(1.35 - ellip, 0.0, 1.0)[:, :, None]

    x1_raw = int(round(u_px - tw / 2))
    y1_raw = int(round(v_px - th / 2))
    x2_raw = x1_raw + tw
    y2_raw = y1_raw + th

    x1, y1 = max(0, x1_raw), max(0, y1_raw)
    x2, y2 = min(FRAME_W, x2_raw), min(FRAME_H, y2_raw)
    if x2 > x1 and y2 > y1:
        fx1, fy1 = x1 - x1_raw, y1 - y1_raw
        fx2, fy2 = fx1 + (x2 - x1), fy1 + (y2 - y1)
        roi = frame[y1:y2, x1:x2].astype(np.float32)
        blended = fish_scaled[fy1:fy2, fx1:fx2].astype(np.float32) * alpha[fy1:fy2, fx1:fx2] + roi * (
            1.0 - alpha[fy1:fy2, fx1:fx2]
        )
        frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    return frame


def run_auv_visual_servoing_sil(base_pt_path: Path, val_images_dir: Path, val_labels_dir: Path) -> pd.DataFrame:
    """Runs closed-loop 4-DOF AUV IBVS pursuit driven by live YOLO detections."""
    print(f"\n=== PART B ({MODEL_TAG.upper()}): RUNNING 4-DOF AUV VISION-IN-THE-LOOP (IBVS) SIMULATION ===")
    model = YOLO(str(base_pt_path))
    fish_crop = extract_hilsa_template(val_images_dir, val_labels_dir)

    rng = np.random.default_rng(19)
    base = np.tile(np.array([58, 98, 78], dtype=np.float32), (FRAME_H, FRAME_W, 1))
    silt = cv2.GaussianBlur(
        cv2.resize(rng.normal(0, 14, (18, 32, 3)).astype(np.float32), (FRAME_W, FRAME_H)), (0, 0), sigmaX=28
    )
    bg_template = np.clip(base + silt, 0, 255).astype(np.uint8)

    M = np.array([42.0, 55.0, 58.0, 4.5])
    D_lin = np.array([18.0, 32.0, 35.0, 3.2])
    D_quad = np.array([12.0, 24.0, 26.0, 1.8])

    eta = np.array([0.0, 0.0, 2.0, 0.0], dtype=np.float64)
    nu = np.array([0.35, 0.0, 0.0, 0.0], dtype=np.float64)
    v_curr_earth = np.array([0.15, 0.25, 0.0], dtype=np.float64)

    Kp = np.array([95.0, 55.0, 14.0])
    Ki = np.array([12.0, 8.0, 2.0])
    Kd = np.array([35.0, 22.0, 6.5])

    err_int = np.zeros(3, dtype=np.float64)
    err_prev = np.zeros(3, dtype=np.float64)
    last_valid_err = np.zeros(3, dtype=np.float64)
    calibrated_target_area: float | None = None

    fpv_video_path = OUTPUT_ROOT / f"module4_auv_fpv_pursuit_{MODEL_TAG}.mp4"
    writer = cv2.VideoWriter(
        str(fpv_video_path), cv2.VideoWriter_fourcc(*"mp4v"), int(round(1.0 / SIM_DT)), (FRAME_W, FRAME_H)
    )

    sil_rows = []
    for k in tqdm(range(SIM_STEPS), desc=f"AUV SIL ({MODEL_TAG})", ncols=90):
        t = k * SIM_DT

        fish_pos = np.array([
            TARGET_STANDOFF_M + 0.55 * t,
            0.65 * np.sin(0.45 * t),
            2.00 + 0.35 * np.cos(0.35 * t),
        ])

        dx, dy, dz = fish_pos - eta[:3]
        psi = eta[3]
        c_p, s_p = np.cos(psi), np.sin(psi)
        x_b = c_p * dx + s_p * dy
        y_b = -s_p * dx + c_p * dy
        z_b = dz
        true_dist = float(np.linalg.norm(fish_pos - eta[:3]))

        depth_safe = max(x_b, 0.25)
        u_true = FX * (y_b / depth_safe) + CX0
        v_true = FY * (z_b / depth_safe) + CY0
        w_true = FX * (HILSA_LENGTH_M / depth_safe)
        h_true = w_true * 0.39

        cam_frame = render_auv_camera_frame(bg_template, fish_crop, u_true, v_true, w_true, h_true, t)
        det = model.predict(cam_frame, conf=0.25, verbose=False)[0]

        detected = len(det.boxes) > 0
        if detected:
            best_i = int(torch.argmax(det.boxes.conf).item())
            bx1, by1, bx2, by2 = det.boxes.xyxy[best_i].cpu().numpy()
            det_conf = float(det.boxes.conf[best_i].item())
            det_xc = 0.5 * (bx1 + bx2)
            det_yc = 0.5 * (by1 + by2)
            det_area_norm = float(((bx2 - bx1) * (by2 - by1)) / (FRAME_W * FRAME_H))

            if calibrated_target_area is None:
                calibrated_target_area = det_area_norm

            e_surge = float(np.clip((calibrated_target_area - det_area_norm) / calibrated_target_area, -1.5, 1.5))
            e_heave = float(np.clip((det_yc - CY0) / (FRAME_H / 2.0), -1.0, 1.0))
            e_yaw = float(np.clip((det_xc - CX0) / (FRAME_W / 2.0), -1.0, 1.0))
            err = np.array([e_surge, e_heave, e_yaw])
            last_valid_err = err.copy()
        else:
            det_conf = 0.0
            bx1 = by1 = bx2 = by2 = np.nan
            err = last_valid_err * 0.90

        err_int = np.clip(err_int + err * SIM_DT, -1.0, 1.0)
        err_der = (err - err_prev) / SIM_DT
        err_prev = err.copy()

        ctrl = Kp * err + Ki * err_int + Kd * err_der
        tau_u = float(np.clip(ctrl[0], -20.0, 120.0))
        tau_w = float(np.clip(ctrl[1], -60.0, 60.0))
        tau_r = float(np.clip(ctrl[2], -25.0, 25.0))
        tau_vec = np.array([tau_u, 0.0, tau_w, tau_r])

        def f_dyn(state_eta: np.ndarray, state_nu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            cp, sp = np.cos(state_eta[3]), np.sin(state_eta[3])
            u_cb = cp * v_curr_earth[0] + sp * v_curr_earth[1]
            v_cb = -sp * v_curr_earth[0] + cp * v_curr_earth[1]
            nu_rel = np.array([state_nu[0] - u_cb, state_nu[1] - v_cb, state_nu[2], state_nu[3]])
            d_nu = (tau_vec - D_lin * nu_rel - D_quad * np.abs(nu_rel) * nu_rel) / M
            d_eta = np.array([
                state_nu[0] * cp - state_nu[1] * sp,
                state_nu[0] * sp + state_nu[1] * cp,
                state_nu[2],
                state_nu[3],
            ])
            return d_eta, d_nu

        k1_eta, k1_nu = f_dyn(eta, nu)
        k2_eta, k2_nu = f_dyn(eta + 0.5 * SIM_DT * k1_eta, nu + 0.5 * SIM_DT * k1_nu)
        eta = eta + SIM_DT * k2_eta
        nu = nu + SIM_DT * k2_nu

        # Render clean single-pass HUD overlay
        vis = cam_frame.copy()
        cx_i, cy_i = int(CX0), int(CY0)
        cv2.line(vis, (cx_i - 22, cy_i), (cx_i + 22, cy_i), (255, 255, 255), 1)
        cv2.line(vis, (cx_i, cy_i - 22), (cx_i, cy_i + 22), (255, 255, 255), 1)

        if detected:
            cv2.rectangle(vis, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 235, 0), 2)
            cv2.line(vis, (cx_i, cy_i), (int(det_xc), int(det_yc)), (0, 255, 255), 2)
            label_y = int(by2) + 20 if by1 < 110 else int(by1) - 8
            cv2.putText(
                vis,
                f"HILSA LOCK ({det_conf:.2f}) | Range: {true_dist:.2f}m",
                (int(bx1), min(FRAME_H - 10, label_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 235, 0),
                2,
                cv2.LINE_AA,
            )

        overlay = vis.copy()
        cv2.rectangle(overlay, (8, 8), (535, 94), (15, 20, 25), -1)
        vis = cv2.addWeighted(overlay, 0.65, vis, 0.35, 0)

        hud = [
            f"{MODEL_TAG.upper()} | t = {t:5.2f}s | Cross-Current: 0.25 m/s",
            f"IBVS Err [Yaw, Heave, Surge]: [{err[2]:+.2f}, {err[1]:+.2f}, {err[0]:+.2f}]",
            f"Thrusters [Tau_u, Tau_w, Tau_r]: [{tau_u:+5.1f}N, {tau_w:+5.1f}N, {tau_r:+4.1f}Nm]",
        ]
        for idx_h, txt in enumerate(hud):
            yp = 30 + idx_h * 24
            cv2.putText(vis, txt, (16, yp), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(vis)

        sil_rows.append({
            "time_s": round(t, 3),
            "auv_x": round(float(eta[0]), 4),
            "auv_y": round(float(eta[1]), 4),
            "auv_z": round(float(eta[2]), 4),
            "auv_yaw_deg": round(float(np.degrees(eta[3])), 2),
            "fish_x": round(float(fish_pos[0]), 4),
            "fish_y": round(float(fish_pos[1]), 4),
            "fish_z": round(float(fish_pos[2]), 4),
            "standoff_dist_m": round(true_dist, 4),
            "detected": detected,
            "e_surge": round(err[0], 4),
            "e_heave": round(err[1], 4),
            "e_yaw": round(err[2], 4),
            "tau_surge_N": round(tau_u, 2),
            "tau_heave_N": round(tau_w, 2),
            "tau_yaw_Nm": round(tau_r, 2),
        })

    writer.release()
    sil_df = pd.DataFrame(sil_rows)
    sil_csv = OUTPUT_ROOT / f"module4_sil_telemetry_{MODEL_TAG}.csv"
    sil_df.to_csv(sil_csv, index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=300)

    axes[0].plot(sil_df["fish_x"], sil_df["fish_y"], "--", color="#d95f02", linewidth=2, label="Hilsa Trajectory")
    axes[0].plot(sil_df["auv_x"], sil_df["auv_y"], "-", color="#1f77b4", linewidth=2, label="AUV Pursuit Path")
    axes[0].scatter(sil_df["auv_x"].iloc[0], sil_df["auv_y"].iloc[0], color="#1f77b4", s=45, zorder=5, label="AUV Start")
    axes[0].set_title(f"{MODEL_TAG.upper()}: Horizontal Pursuit (0.25 m/s Cross-Current)")
    axes[0].set_xlabel("Surge Position X (m)")
    axes[0].set_ylabel("Sway Position Y (m)")
    axes[0].grid(True, linestyle=":", alpha=0.7)
    axes[0].legend(loc="upper left", fontsize=8)

    axes[1].plot(sil_df["time_s"], sil_df["e_yaw"], label=r"Yaw Error $e_{\mathrm{yaw}}$", linewidth=1.7)
    axes[1].plot(sil_df["time_s"], sil_df["e_heave"], label=r"Heave Error $e_{\mathrm{heave}}$", linewidth=1.7)
    axes[1].plot(sil_df["time_s"], sil_df["e_surge"], label=r"Surge Scale Error $e_{\mathrm{surge}}$", linewidth=1.7)
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title(f"{MODEL_TAG.upper()}: IBVS Visual Error Convergence")
    axes[1].set_xlabel("Simulation Time (s)")
    axes[1].set_ylabel("Normalized Image Error")
    axes[1].grid(True, linestyle=":", alpha=0.7)
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(sil_df["time_s"], sil_df["tau_surge_N"], label=r"Surge Thrust $\tau_u$ (N)", linewidth=1.6)
    axes[2].plot(sil_df["time_s"], sil_df["tau_heave_N"], label=r"Heave Force $\tau_w$ (N)", linewidth=1.6)
    axes[2].plot(sil_df["time_s"], sil_df["tau_yaw_Nm"], label=r"Yaw Moment $\tau_r$ (N$\cdot$m)", linewidth=1.6)
    axes[2].set_title(f"{MODEL_TAG.upper()}: Closed-Loop PID Thruster Commands")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].set_ylabel("Actuator Command")
    axes[2].grid(True, linestyle=":", alpha=0.7)
    axes[2].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    sil_fig_path = OUTPUT_ROOT / f"module4_auv_ibvs_convergence_{MODEL_TAG}.png"
    plt.savefig(sil_fig_path)
    plt.close(fig)

    steady_err = sil_df.iloc[-100:][["e_yaw", "e_heave", "e_surge"]].abs().mean()
    det_rate = 100.0 * sil_df["detected"].mean()
    print(f"\n=== MODULE 4 ({MODEL_TAG.upper()}) CLOSED-LOOP AUV SIL SUMMARY ===")
    print(f"Closed-Loop Detection Lock Rate : {det_rate:.2f}% ({sil_df['detected'].sum()}/{len(sil_df)} frames)")
    print(f"Final Standoff Distance         : {sil_df['standoff_dist_m'].iloc[-1]:.3f} m (Target: {TARGET_STANDOFF_M:.2f} m)")
    print(
        f"Steady-State Mean |Error| (last 5s) -> "
        f"Yaw: {steady_err['e_yaw']:.4f}, Heave: {steady_err['e_heave']:.4f}, Surge: {steady_err['e_surge']:.4f}"
    )
    print(f"\nSaved SIL telemetry CSV : {sil_csv}")
    print(f"Saved AUV IBVS figure   : {sil_fig_path}")
    print(f"Saved FPV pursuit video : {fpv_video_path}")
    return sil_df


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    weights_path, val_images_dir, val_labels_dir = resolve_assets()

    print(f"[OK] Model Tag        : {MODEL_TAG}")
    print(f"[OK] Resolved Weights : {weights_path}")
    print(f"[OK] Resolved Images  : {val_images_dir}")
    print(f"[OK] Resolved Labels  : {val_labels_dir}")
    print(f"[OK] Output Folder    : {OUTPUT_ROOT}")

    run_deployment_benchmark(weights_path, val_images_dir)
    if RUN_AUV_SIL:
        run_auv_visual_servoing_sil(weights_path, val_images_dir, val_labels_dir)


if __name__ == "__main__":
    main()