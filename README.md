# Real-Time Conveyor Belt Counter & Speed Monitor

**Created by Akshay** ([@akshayparimi18](https://github.com/akshayparimi18))

> **CPU-first factory conveyor monitoring system** built with `ONNX Runtime`, `OpenCV`, and metric floor-tile homography. Processes off-angle `30 FPS` CCTV feeds in real time to output **total object count**, **per-object speed (`cm/s`)**, and **independent belt surface speed (`cm/s`)** — with **zero `torch` or `ultralytics` dependencies at runtime**.

---

## Live Demo Showcase (9s Clip)

![9-Second Conveyor Belt Monitoring Showcase](assets/demo_showcase.gif)

> **9-second showcase (`28.0s–37.0s` from real test run):** Starts cleanly settled at **`0.0 cm/s (STOPPED)`** with zero drift, accelerates smoothly into **`RUNNING`**, separates and counts **two touching steel tumblers** sequentially (`COUNT: 2 → 3 → 4`), and tracks per-object and independent belt speeds live on CPU (`~15 ms` ONNX inference).
>
> **HD Video Clip (9.0s, 720p H.264):** [`assets/demo_showcase.mp4`](assets/demo_showcase.mp4)

---

## Key Capabilities & Engineering Highlights

| Metric / Edge Case | How It Is Handled | Verified Result |
|---|---|---|
| **1. Total Object Count** | Upstream-confirmed virtual line with `±2.0 cm` hysteresis band & `track_id` lock | `6/6` crossing items counted cleanly (`#7` held upstream without false count) |
| **2. Per-Object Speed (`cm/s`)** | Bottom-center ground-contact projection + rolling 8-frame OLS slope + Schmitt zero-snap | `1.2–5.0 cm/s` matched against calibrated motion |
| **3. Belt Surface Speed (`cm/s`)** | Texture-gated multi-lane 1D Sobel Gradient NCC on bird's-eye rectified ROI (`Sparse LK` fallback) | `0.00 cm/s` during halts; `15.00 cm/s` vs `15.00 cm/s` GT in self-test |
| **Touching Objects** | End-to-end NMS-free `YOLO26n` ONNX + class-agnostic IoU dedup + Hungarian matching | Side-by-side steel tumblers split cleanly into separate tracked IDs (`#3` & `#4`) |
| **Belt Stops & Resumes** | Belt-aware Kalman velocity damping + `max_age_stopped: 90` prevents ID loss during halts | Clean `0.0 cm/s` lock across `5–7s` pauses with zero double-counts |
| **Object Jam / Slip & Light Flips** | Dilated `object + person` occlusion masks + Retinex illumination normalization + NCC gate | Jammed part reads `0.00 cm/s` while belt reads `15.00 cm/s` (`tests/verify_pipeline.py`) |
| **CPU Edge Budget** | Strict edge runtime (`onnxruntime` + `opencv` + `numpy` + `scipy`), `imgsz=416`, 4 threads | **`15.44 ms`** mean ONNX latency (`44.2 FPS` headless; `20.5 FPS` with 1080p encode) |

---

## Visual Overview

| Metric Homography & Gate Calibration | Live Touching-Object Separation (`t = 35.43s`) |
|---|---|
| ![Metric Tile Calibration Preview](assets/calibration_preview.png) | ![Touching Cups Separated and Counted](assets/sample_touching_count.jpg) |
| *`60 × 60 cm` floor-tile 4-point perspective transform, `+X` axis, Belt ROI, and `72.4 ± 2.0 cm` counting gate.* | *Touching tumblers `#3` and `#4` tracked independently (`3.8 cm/s` & `3.6 cm/s`) alongside live belt NCC.* |

---

## System Architecture

```mermaid
flowchart LR
    A["CCTV Video / Camera (30 FPS)"] --> B["YOLO26n ONNX (imgsz=416, CPU)"]
    A --> C["4-Point Homography (H_px_to_cm)"]
    B -->|"Boxes + Excluded Person Masks"| D["Belt-Aware Kalman + Hungarian Tracker"]
    C -->|"Bottom-Center (cm)"| D
    D -->|"track_id + history"| E["Rolling OLS Speed + Schmitt Zero-Snap"]
    D -->|"Upstream-Confirmed Hysteresis Gate"| F["Total Count & Event Logger"]
    A --> G["Bird's-Eye Belt ROI Warp"]
    C --> G
    B -->|"Dilated Occlusion Mask"| H["Retinex + 1D Sobel NCC (or Sparse LK)"]
    G --> H
    H -->|"Belt Speed + Stopped Flag"| D
    E & F & H --> I["HUD Overlay, MP4 Video & CSV Telemetry"]
```

### Design Choices
- **Ground-Contact Homography vs. Centroid:** Tall cups/bottles lean outward from the optical center under a `35–45°` CCTV tilt. Projecting the **bottom-center (`(x1+x2)/2, y2`)** puts every object onto the floor plane (`z = 0`), preserving accurate `cm/s` regardless of object height.
- **Texture-Gated Multi-Lane 1D Gradient NCC vs. Naive Optical Flow:** On belts with tape markers down the center and low-texture outer strips, taking a blind median fails on untextured regions or lighting steps. Our estimator warps the Belt ROI, applies Retinex illumination normalization (`blur_ksize: 51`), computes horizontal Sobel gradients *before* applying dilated `object + person` masks, correlates over the valid-pixel intersection (`valid_prev & valid_curr_shifted`), and retains only lanes passing both `min_grad_energy` (`14.0`) and `min_ncc_confidence` (`0.42`).
- **Strict Edge Runtime Separation:** [`run.py`](run.py), [`calibrate.py`](calibrate.py), and [`src/`](src) import only lightweight runtime packages (`requirements-edge.txt`) — **`torch` and `ultralytics` are isolated strictly inside [`export_model.py`](export_model.py)**.

---

## Verified Benchmark Results (`Final video2.MOV`)

Calibrated on a real `60 × 60 cm` floor tile setup (`1920×1080 @ 30.00 FPS`, `1,825` frames / `60.84s`, running `models/yolo26n.onnx` on CPU):

```text
[Summary] Frames=1825 | Total Count=6 | Mean Belt Speed=1.76 cm/s | Mean ONNX Latency=15.44 ms | Loop FPS=20.5
```

| Event # | Track ID | Class | Timestamp (`s`) | Object Speed (`cm/s`) | Belt Speed (`cm/s`) | Notes |
|---:|---:|---|---:|---:|---:|---|
| `1` | `1` | `cup` | `10.43` | `1.69` | `0.00` | Initial pull acceleration crossing `72.4 cm` gate |
| `2` | `2` | `bowl` | `21.07` | `1.17` | `0.00` | Crossed cleanly, then parked downstream through `7s` halt |
| `3` | `3` | `cup` | `32.93` | `5.02` | `5.80` | Lead tumbler of touching pair |
| `4` | `4` | `cup` | `35.43` | `3.05` | `2.07` | Trailing tumbler of touching pair (zero merge) |
| `5` | `5` | `cup` | `48.43` | `4.64` | `4.79` | Mid-belt tumbler after second `5s` halt |
| `6` | `6` | `cup` | `58.80` | `3.49` | `3.46` | Final crossing tumbler (`#7` held cleanly upstream) |

---

## Repository Structure

```text
Real-Time-Conveyor-Belt/
├── assets/                     # README showcase media (demo_showcase.gif/.mp4, calibration preview)
├── config.yaml                 # Detector, filtering, tracker, gate, and belt-speed settings
├── requirements-edge.txt       # Minimal CPU inference dependencies (no torch/ultralytics)
├── requirements.txt            # Full setup including ultralytics for model export
├── export_model.py             # Exports YOLO26n (nms=False -> (1, 1000, 6)) & benchmarks CPU
├── calibrate.py                # 4-point tile homography, Belt ROI, and counting gate tool
├── run.py                      # Real-time CLI monitor (file/camera -> HUD, MP4, CSV logs)
├── src/
│   ├── belt_speed.py           # Texture-gated multi-lane 1D Sobel NCC & Sparse LK fallback
│   ├── config.py               # Typed configuration and calibration loader
│   ├── counter.py              # Upstream-confirmed hysteresis gate counter
│   ├── detector.py             # CPU ONNX detector, dedup, ROI filter, optional contour fallback
│   ├── geometry.py             # Homography, ground-contact projection, bird's-eye warp & masks
│   ├── speed.py                # Rolling OLS velocity with Schmitt-trigger zero-velocity snap
│   ├── telemetry.py            # Per-frame and crossing-event CSV writers
│   ├── tracker.py              # Belt-aware Kalman + Hungarian matcher with vote smoothing
│   └── visualizer.py           # Live HUD, ROI/gate overlay, and tracking trails
└── tests/
    └── verify_pipeline.py      # Edge import audit + off-angle synthetic factory stress suite
```

---

## Quick Start (Windows / CPU)

### 1. Set Up Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(For edge deployment with a pre-exported ONNX model, `pip install -r requirements-edge.txt` installs only lightweight CPU packages.)*

### 2. Export `YOLO26n` to NMS-Free ONNX (`imgsz=416`)
```powershell
python export_model.py --model yolo26n.pt --imgsz 416 --output models/yolo26n.onnx --threads 4
```
*(Supports automatic schema fallback for raw `(1, 4+C, N)` models such as `yolo11n.pt` or `yolov8n.pt`.)*

### 3. Calibrate Floor-Tile Homography & Counting Gate
Click 4 floor-tile corners clockwise (`P0 → P1` aligned along `+X` belt travel), click the Belt ROI polygon, and set the virtual gate:
```powershell
python calibrate.py --source "Final video2.MOV" --frame 0 --tile-width-cm 60 --tile-height-cm 60
```
Outputs `calibration.json` and `calibration_preview.png`.

### 4. Run Real-Time Monitoring
Run on recorded video with annotated H.264 output and CSV logs:
```powershell
python run.py --source "Final video2.MOV" --calib calibration.json --save-video outputs/demo.mp4 --save-csv outputs/telemetry.csv --save-events-csv outputs/events.csv
```
Run live on a webcam (`--source 0`) or switch to Sparse Lucas-Kanade optical flow (`--backend sparse_lk`):
```powershell
python run.py --source 0
python run.py --source "Final video2.MOV" --backend sparse_lk
```

---

## Automated Verification Suite

Verify strict edge imports, calibration, lighting flips, stop-resume hysteresis, jammed-object independence, and both belt-speed backends:
```powershell
python tests/verify_pipeline.py
```
Latest verified self-test run:
- **Test 1/4:** Strict edge import check passed (`0` `torch` or `ultralytics` imports)
- **Test 2/4:** `calibrate.py` JSON + preview verification passed
- **Test 3/4:** `NCC` belt speed `15.00 cm/s` early, `0.00 cm/s` during stop + `+38%` lighting flip, `15.00 cm/s` late, `final_count = 2` (`GT = 2`)
- **Test 4/4:** `Sparse LK` fallback `14.98 / 0.00 cm/s`; stationary jammed object reads `0.00 cm/s` while belt reads `15.00 cm/s`; headless pipeline speed **`22.64 ms` (`44.2 FPS`)**

---

*Created by Akshay*
