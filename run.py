"""Real-time conveyor belt monitoring CLI runner (lightweight CPU edge runtime)."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

from src.belt_speed import BeltSpeedEstimator
from src.config import load_calibration, load_config
from src.counter import LineCounter
from src.detector import EdgeDetector
from src.geometry import CalibrationGeometry
from src.speed import ObjectSpeedEstimator
from src.telemetry import TelemetryLogger
from src.tracker import BeltTracker
from src.visualizer import ConveyorVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time factory conveyor belt object counter & speed monitor."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Config YAML path.")
    parser.add_argument("--source", type=str, default=None, help="Camera index or video path.")
    parser.add_argument("--calib", type=str, default=None, help="Calibration JSON path.")
    parser.add_argument("--model", type=str, default=None, help="ONNX model path.")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["ncc", "sparse_lk"],
        default=None,
        help="Belt speed estimation backend.",
    )
    parser.add_argument("--save-video", type=str, default=None, help="Output annotated MP4 path.")
    parser.add_argument("--save-csv", type=str, default=None, help="Per-frame telemetry CSV path.")
    parser.add_argument("--save-events-csv", type=str, default=None, help="Crossing events CSV path.")
    parser.add_argument("--no-display", action="store_true", help="Disable GUI preview window.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit (0=all).")
    return parser.parse_args()


def _resolve_source_and_mode(
    raw_source: str, is_live_cfg: str | bool
) -> tuple[int | str, bool]:
    is_cam_idx = raw_source.isdigit()
    is_stream = raw_source.lower().startswith(("rtsp://", "http://", "https://"))
    source: int | str = int(raw_source) if is_cam_idx else raw_source

    if isinstance(is_live_cfg, bool):
        return source, is_live_cfg
    if str(is_live_cfg).lower().strip() == "auto":
        return source, (is_cam_idx or is_stream)
    return source, str(is_live_cfg).lower().strip() == "true"


def _create_video_writer(out_path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Create a browser/IDE-compatible H.264 MP4 writer with mp4v fallback."""
    candidates = [
        (cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1")),
        (cv2.CAP_ANY, cv2.VideoWriter_fourcc(*"avc1")),
        (cv2.CAP_ANY, cv2.VideoWriter_fourcc(*"mp4v")),
    ]
    for api_pref, fourcc in candidates:
        writer = cv2.VideoWriter(str(out_path), api_pref, fourcc, fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Failed to initialize VideoWriter for {out_path}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.source is not None:
        cfg.runtime.source = args.source
    if args.calib is not None:
        cfg.calibration.path = args.calib
    if args.model is not None:
        cfg.model.onnx_path = args.model
    if args.backend is not None:
        cfg.belt_speed.backend = args.backend
    if args.save_video is not None:
        cfg.runtime.save_video = args.save_video
    if args.save_csv is not None:
        cfg.runtime.save_csv = args.save_csv
    if args.save_events_csv is not None:
        cfg.runtime.save_events_csv = args.save_events_csv
    if args.no_display:
        cfg.runtime.display = False

    calib = load_calibration(cfg.calibration.path)
    geometry = CalibrationGeometry(calib, warp_px_per_cm=cfg.calibration.warp_px_per_cm)
    detector = EdgeDetector(cfg.model, cfg.filtering, cfg.contour_fallback, geometry)
    belt_estimator = BeltSpeedEstimator(cfg.belt_speed, geometry)
    tracker = BeltTracker(
        cfg.tracker,
        geometry,
        speed_window=cfg.object_speed.window_frames,
        trail_length=cfg.runtime.trail_length,
    )
    speed_estimator = ObjectSpeedEstimator(cfg.object_speed)
    counter = LineCounter(
        cfg.counter,
        line_x_cm=calib.counting_line_cm,
        hysteresis_cm=calib.hysteresis_cm,
        min_hits=cfg.tracker.min_hits,
    )
    visualizer = ConveyorVisualizer(geometry, min_hits_to_draw=max(1, cfg.tracker.min_hits - 1))
    logger = TelemetryLogger(cfg.runtime.save_csv, cfg.runtime.save_events_csv)

    source, is_live = _resolve_source_and_mode(cfg.runtime.source, cfg.runtime.is_live)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {cfg.runtime.source}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
    video_fps = raw_fps if (raw_fps > 1.0 and raw_fps < 240.0) else cfg.runtime.fallback_fps
    fixed_dt = 1.0 / video_fps

    writer: cv2.VideoWriter | None = None
    if cfg.runtime.save_video:
        out_p = Path(cfg.runtime.save_video)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or calib.image_width
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or calib.image_height
        writer = _create_video_writer(out_p, video_fps, (w, h))

    print(
        f"[Run] Source={cfg.runtime.source} | Mode={'LIVE' if is_live else f'FILE ({video_fps:.2f} FPS)'} | "
        f"Model={cfg.model.onnx_path} | BeltBackend={cfg.belt_speed.backend}"
    )

    frame_idx = 0
    timestamp_s = 0.0
    prev_wall = time.perf_counter()
    fps_ema = 0.0
    last_occluders: list[tuple[float, float, float, float]] = []
    last_inf_ms = 0.0
    count_flash = 0
    inf_times: list[float] = []
    belt_speeds: list[float] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            now_wall = time.perf_counter()
            wall_dt = max(1e-5, now_wall - prev_wall)
            prev_wall = now_wall
            inst_fps = 1.0 / wall_dt
            fps_ema = inst_fps if frame_idx == 0 else (0.15 * inst_fps + 0.85 * fps_ema)

            if is_live:
                dt = float(min(max(wall_dt, 1e-4), 0.5))
                timestamp_s += dt
            else:
                dt = fixed_dt
                timestamp_s = frame_idx * fixed_dt

            warped_bgr = geometry.warp_belt(frame)

            run_det = (frame_idx % max(1, cfg.model.detect_every_n)) == 0
            if run_det:
                det_res = detector.detect(frame, warped_bgr=warped_bgr)
                last_occluders = det_res.occluder_boxes
                last_inf_ms = det_res.inference_ms
                inf_times.append(last_inf_ms)
            else:
                det_res = None

            # 1) Measure belt speed BEFORE updating tracker so stop state governs track retention
            belt_res = belt_estimator.update(warped_bgr, last_occluders, dt)
            belt_speeds.append(belt_res.speed_cms)

            # 2) Update tracks & compute per-object speed
            if det_res is not None:
                tracks = tracker.update(
                    det_res.detections,
                    dt=dt,
                    timestamp_s=timestamp_s,
                    is_belt_stopped=belt_res.is_stopped,
                )
            else:
                tracks = tracker.predict_only(dt=dt, is_belt_stopped=belt_res.is_stopped)

            speed_estimator.update(tracks, is_belt_stopped=belt_res.is_stopped)

            # 3) Update virtual hysteresis line counter
            count_res = counter.update(tracks, timestamp_s=timestamp_s)
            if count_res.new_events:
                count_flash = 8
                for ev in count_res.new_events:
                    print(
                        f"[COUNT #{ev.total_count}] t={ev.timestamp_s:.2f}s | "
                        f"track={ev.track_id} ({ev.class_name}) | speed={ev.speed_cms:.1f} cm/s"
                    )
            else:
                count_flash = max(0, count_flash - 1)

            logger.log_frame(
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                total_count=count_res.total_count,
                belt_res=belt_res,
                tracks=tracks,
                inference_ms=last_inf_ms,
                fps=fps_ema,
            )
            logger.log_events(count_res.new_events, belt_res.speed_cms)

            if cfg.runtime.display or writer is not None:
                hud = visualizer.render(
                    frame,
                    tracks=tracks,
                    total_count=count_res.total_count,
                    belt_res=belt_res,
                    fps=fps_ema,
                    inference_ms=last_inf_ms,
                    occluder_boxes=last_occluders,
                    count_flash_frames=count_flash,
                )
                if writer is not None:
                    writer.write(hud)
                if cfg.runtime.display:
                    cv2.imshow(cfg.runtime.window_name, hud)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        logger.close()
        if cfg.runtime.display:
            cv2.destroyAllWindows()

    avg_inf = sum(inf_times) / len(inf_times) if inf_times else 0.0
    avg_belt = sum(belt_speeds) / len(belt_speeds) if belt_speeds else 0.0
    print(
        f"\n[Summary] Frames={frame_idx} | Total Count={counter.total_count} | "
        f"Mean Belt Speed={avg_belt:.2f} cm/s | Mean ONNX Latency={avg_inf:.2f} ms | "
        f"Loop FPS={fps_ema:.1f}"
    )


if __name__ == "__main__":
    main()
