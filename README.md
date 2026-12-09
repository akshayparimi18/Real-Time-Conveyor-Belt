# Real-Time Conveyor Belt Counter & Speed Monitor (Guardex AI – Task 1)

A lightweight, CPU-first real-time computer vision system that monitors an off-angle factory CCTV camera feed and outputs **three live metrics**:
1. **Total Object Count** (with anti-double-count hysteresis gate)
2. **Per-Object Speed (`cm/s`)** (ground-contact projected OLS velocity with zero-snap)
3. **Independent Belt Surface Speed (`cm/s`)** (texture-gated multi-lane 1D gradient NCC on rectified bird's-eye mat strips)

---

## Architecture Highlights

- **Strict Edge Runtime Separation:** Inference (`run.py`, `calibrate.py`, and `src/*`) relies exclusively on `onnxruntime`, `opencv-python`, `numpy`, `scipy`, and `pyyaml` — **zero `torch` or `ultralytics` imports at runtime**. Model export is isolated to `export_model.py`.
- **Axis-Aligned 4-Point Metric Homography:** Clicking 4 floor-tile corners (`P0 → P1` along belt travel) maps image pixels directly into belt-aligned centimeters (`+X_cm` travel, `+Y_cm` cross-belt). Object ground-contact uses bottom-center projection to eliminate tall-object parallax distortion.
- **Open-Class ONNX Detection + Contour Fallback:** Runs native NMS-free `YOLO26n` ONNX `(1, 300, 6)` (with automatic raw-head fallback for `YOLO11n`/`YOLOv8n`), accepts any valid-sized object inside the Belt ROI (excluding `person`), and includes a CIE `Lab` foreground-contour fallback for non-COCO hardware parts.
- **Texture-Gated Multi-Lane 1D Gradient NCC (Belt Speed):** Rectifies the Belt ROI, applies Retinex illumination normalization, computes horizontal Sobel gradients *before* applying dilated `object + person` masks (eliminating mask-edge spikes and hand-held jam corruption), and aggregates only lanes passing both gradient-energy and NCC peak-confidence gates. Sparse Lucas-Kanade (`--backend sparse_lk`) is included as a configurable fallback.
- **Belt-Aware Kalman Tracking & Stop Retention:** When `belt_speed` snaps to `0.0 cm/s`, Kalman coasting freezes and track retention expands (`max_age_stopped: 90`), preserving upstream-confirmed `track_id`s across extended stops and room-light toggles.
- **Accurate `dt` Handling:** Recorded video files use fixed `1.0 / video_fps` for exact real-world `cm/s` regardless of CPU render rate; live streams use `time.perf_counter()` deltas.

---

## Repository Layout

```text
Real-Time-Conveyor-Belt/
├── config.yaml              # Pipeline settings, filtering, tracker, gate & belt-speed tuning
├── requirements-edge.txt    # Minimal CPU edge-runtime dependencies (no torch/ultralytics)
├── requirements.txt         # Full environment including ultralytics for export_model.py
├── export_model.py          # Exports YOLO26n (nms=False -> (1, 300, 6)) to ONNX & benchmarks CPU latency
├── calibrate.py             # Interactive 4-point tile + Belt ROI + gate setup -> calibration.json + preview PNG
├── run.py                   # Real-time CLI monitor (webcam/RTSP/video -> HUD, CSV logs, annotated MP4)
└── src/
    ├── config.py            # Typed dataclass config & calibration loader
    ├── geometry.py          # Homography solver, bottom-center projection, warped Belt ROI & occlusion masking
    ├── detector.py          # CPU ONNX detector + open-class ROI filter + Lab contour fallback
    ├── tracker.py           # Belt-aware Kalman + Hungarian matcher with class-label voting
    ├── counter.py           # Upstream-confirmed hysteresis virtual line counter
    ├── speed.py             # Rolling OLS object velocity + Schmitt-trigger zero-velocity snap
    ├── belt_speed.py        # Texture-gated multi-lane 1D Gradient NCC + Sparse LK fallback
    ├── telemetry.py         # Per-frame & crossing-event CSV logger
    └── visualizer.py        # CCTV HUD overlay
```

---

## Quick Start (Windows / CPU)

### 1. Create Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(For pure edge deployment where `models/yolo26n.onnx` is already exported, `pip install -r requirements-edge.txt` is sufficient.)*

### 2. Export `YOLO26n` to NMS-Free ONNX (`imgsz=416`)
```powershell
python export_model.py --model yolo26n.pt --imgsz 416 --output models/yolo26n.onnx --threads 4
```
Fallback example (`YOLO11n` or `YOLOv8n`):
```powershell
python export_model.py --model yolov8n.pt --imgsz 416 --output models/yolov8n.onnx --threads 4
```

### 3. Calibrate Perspective & Counting Gate
Click 4 floor-tile corners clockwise (`P0 -> P1` aligned with belt travel `+X`), outline the Belt ROI polygon, and click to confirm the counting line:
```powershell
python calibrate.py --source path/to/conveyor_video.mp4 --frame 0 --tile-width-cm 30.0 --tile-height-cm 30.0
```
Or calibrate directly from a live webcam (`--source 0`):
```powershell
python calibrate.py --source 0 --tile-width-cm 30.0 --tile-height-cm 30.0
```
Outputs `calibration.json` and `calibration_preview.png` for visual verification.

### 4. Run Real-Time Monitoring
Run on a recorded video and save annotated demo + CSV logs:
```powershell
python run.py --source path/to/conveyor_video.mp4 --save-video outputs/demo_annotated.mp4 --save-csv outputs/telemetry.csv --save-events-csv outputs/events.csv
```
Run on a live webcam feed:
```powershell
python run.py --source 0
```
Switch belt-speed backend to Sparse Lucas-Kanade:
```powershell
python run.py --source path/to/conveyor_video.mp4 --backend sparse_lk
```

---

## Configuration Tips (`config.yaml`)

- **Tape vs. Hardware Parts (`contour_fallback`):** `min_width_cm` (`2.2`) and `max_aspect_ratio` (`2.8`) reject thin masking tape strips while detecting non-COCO hardware parts (nuts, blocks, small boxes). Set `contour_fallback.enabled: false` if your belt contains wide square tape patches.
- **CPU Threading (`intra_op_num_threads: 4`):** Tuned to avoid SMT oversubscription on 8–16 logical-core CPUs.
- **Light Flips & Stops:** `belt_speed.min_ncc_confidence` rejects transient exposure-flash frames without dropping speed to garbage values, while `tracker.max_age_stopped: 90` preserves `track_id`s across 3-second belt halts.
