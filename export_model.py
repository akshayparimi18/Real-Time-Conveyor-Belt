"""Export YOLO26n (or YOLO11n/YOLOv8n fallback) to CPU-optimized ONNX and benchmark latency.

Note: `ultralytics` (and transitively `torch`) is isolated strictly to this script.
Inference (`run.py`, `calibrate.py`, and `src/*`) requires ONLY `onnxruntime`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLO model to ONNX for CPU edge inference."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="Model weights name or path (e.g., yolo26n.pt, yolo11n.pt, yolov8n.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Square inference resolution (default: 416).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/yolo26n.onnx",
        help="Destination path for exported ONNX model.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="ONNX Runtime intra_op_num_threads for verification benchmark.",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=30,
        help="Number of dummy CPU forward passes to time after export.",
    )
    return parser.parse_args()


def verify_onnx_cpu(onnx_path: Path, imgsz: int, threads: int, runs: int) -> None:
    """Verify exported ONNX schema and measure CPU inference latency."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    print(f"[Verify] ONNX path:    {onnx_path}")
    print(f"[Verify] Input:        name={inp.name}, shape={inp.shape}, type={inp.type}")
    print(f"[Verify] Output:       name={out.name}, shape={out.shape}, type={out.type}")

    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(5):
        sess.run(None, {inp.name: dummy})

    latencies_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        result = sess.run(None, {inp.name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    out_arr = result[0]
    avg_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.median(latencies_ms))
    print(f"[Verify] Output tensor runtime shape: {out_arr.shape}")
    if out_arr.ndim == 3 and out_arr.shape[-1] == 6:
        print("[Verify] Detected native NMS-free end-to-end output head (1, N, 6).")
    else:
        print("[Verify] Detected raw multi-class output head (will use cv2.dnn.NMSBoxes fallback).")
    print(
        f"[Verify] CPU latency ({threads} threads, imgsz={imgsz}): "
        f"mean={avg_ms:.2f} ms, median={p50_ms:.2f} ms ({1000.0 / avg_ms:.1f} FPS max throughput)"
    )


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Export] Loading {args.model}...")
    model = YOLO(args.model)

    # Explicitly pass nms=False so YOLO26n exports its native (1, 300, 6) NMS-free graph
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        nms=False,
        simplify=True,
    )
    exported_path = Path(str(exported))
    if not exported_path.exists():
        raise FileNotFoundError(f"Expected exported ONNX at {exported_path}")

    if exported_path.resolve() != out_path.resolve():
        shutil.move(str(exported_path), str(out_path))
        print(f"[Export] Saved ONNX model to {out_path}")

    # Clean up downloaded .pt weight in workspace root if user exported into models/
    local_pt = Path(args.model)
    if local_pt.exists() and local_pt.parent == Path(".") and out_path.parent != Path("."):
        models_pt = out_path.parent / local_pt.name
        if not models_pt.exists():
            shutil.move(str(local_pt), str(models_pt))

    verify_onnx_cpu(out_path, args.imgsz, args.threads, args.benchmark_runs)


if __name__ == "__main__":
    main()
