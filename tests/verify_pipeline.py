"""Automated verification suite: edge import check, synthetic off-angle factory video, and unit checks."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def verify_strict_edge_imports() -> None:
    """Assert zero torch or ultralytics imports when loading edge runtime modules."""
    before = set(sys.modules.keys())
    import calibrate  # noqa: F401
    import run  # noqa: F401
    from src import belt_speed, config, counter, detector, geometry, speed, telemetry, tracker, visualizer  # noqa: F401

    loaded = set(sys.modules.keys()) - before
    forbidden = [m for m in loaded if m == "torch" or m.startswith("torch.") or m == "ultralytics" or m.startswith("ultralytics.")]
    assert not forbidden, f"Forbidden heavy imports found in edge runtime: {forbidden}"
    print("[Test 1/4] Strict edge import separation PASSED (zero torch/ultralytics loaded).")


def _build_synthetic_conveyor_video(out_video: Path) -> tuple[Path, dict]:
    """Generate a 720p @ 30 FPS off-angle conveyor belt video testing all factory edge cases.

    Timeline (300 frames = 10.0s @ 30 FPS, true moving belt speed = 15.0 cm/s):
      - 0.0s..3.5s (frames 0..104): Belt moves at 15.0 cm/s; Object A (block) enters & crosses line;
        Object B enters and reaches counting line at t=3.5s.
      - 3.5s..6.5s (frames 105..194): FULL STOP (0.0 cm/s) for 3.0s with Object B parked ON the counting line
        and a sudden lighting flip (+35% brightness step) at frame 140..150!
      - 6.5s..10.0s (frames 195..299): Belt resumes 15.0 cm/s; Object B finishes crossing (must count ONCE total=2!);
        Object C is held stationary (JAMMED at 0.0 cm/s) while belt moves underneath at 15.0 cm/s!
    """
    w_img, h_img = 1280, 720
    fps = 30.0
    total_frames = 300

    # Define a realistic 38-deg perspective homography from world floor cm -> image px
    # World frame covers roughly X in [-10, 70] cm, Y in [-5, 35] cm
    world_tile = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]], dtype=np.float32)
    img_tile = np.array(
        [[300.0, 220.0], [820.0, 220.0], [920.0, 560.0], [200.0, 560.0]],
        dtype=np.float32,
    )
    h_cm_to_px = cv2.getPerspectiveTransform(world_tile, img_tile).astype(np.float64)

    def proj(pts_cm: np.ndarray) -> np.ndarray:
        ones = np.ones((len(pts_cm), 1), dtype=np.float64)
        hom = np.hstack([pts_cm, ones]) @ h_cm_to_px.T
        return hom[:, :2] / hom[:, 2:3]

    # Pre-render static beige tiled floor in world top-down canvas (700x400 px -> 0.1 cm/px)
    # World X: [-15, 65] cm (80 cm -> 800 px), World Y: [-5, 35] cm (40 cm -> 400 px)
    scale = 10.0  # px per cm in world generator
    wx0, wy0 = -15.0, -5.0
    w_canv, h_canv = 800, 400
    h_world_to_cm = np.array(
        [[1.0 / scale, 0.0, wx0], [0.0, 1.0 / scale, wy0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    h_world_to_img = h_cm_to_px @ h_world_to_cm

    floor_world = np.full((h_canv, w_canv, 3), (185, 205, 220), dtype=np.uint8)
    for gx in range(0, w_canv, int(30 * scale)):
        cv2.line(floor_world, (gx, 0), (gx, h_canv), (130, 145, 160), 3)
    for gy in range(0, h_canv, int(30 * scale)):
        cv2.line(floor_world, (0, gy), (w_canv, gy), (130, 145, 160), 3)

    # Belt ROI occupies world X in [-10, 55] cm, Y in [3, 27] cm (width=65cm, height=24cm)
    mat_y1_w = int((3.0 - wy0) * scale)
    mat_y2_w = int((27.0 - wy0) * scale)
    mat_x1_w = int((-10.0 - wx0) * scale)
    mat_x2_w = int((55.0 - wx0) * scale)
    mat_mid_y_w = int((15.0 - wy0) * scale)

    belt_roi_cm = np.array([[-10.0, 3.0], [55.0, 3.0], [55.0, 27.0], [-10.0, 27.0]], dtype=np.float64)
    belt_roi_px = proj(belt_roi_cm).tolist()

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_img, h_img))

    # Belt motion integration (cm)
    belt_offset_cm = 0.0
    # Object A: starts X=-4 cm, moves with belt across line at X=22.5 cm -> counted!
    # Object B: starts X=-29 cm, reaches X=22.5 cm (ON the line!) right at frame 105 when belt stops!
    #   Wait: 105 frames * 1/30 * 15 cm/s = 52.5 cm travel! So -30 + 52.5 = 22.5 cm!
    # Object C (jammed): starts at X=5 cm when belt resumes or stays fixed at X=8.0 cm throughout!
    obj_a_x = -4.0
    obj_b_x = -30.0
    obj_c_x = 6.0

    belt_speeds_gt = []
    for fi in range(total_frames):
        if 105 <= fi < 195:
            v_belt = 0.0
        else:
            v_belt = 15.0
        belt_speeds_gt.append(v_belt)

        dx_cm = v_belt / fps
        belt_offset_cm += dx_cm
        obj_a_x += dx_cm
        obj_b_x += dx_cm
        # obj_c_x remains JAMMED at 6.0 cm!

        world_img = floor_world.copy()
        # Draw dark maroon yoga mat (outer lanes stay solid maroon!)
        cv2.rectangle(world_img, (mat_x1_w, mat_y1_w), (mat_x2_w, mat_y2_w), (42, 30, 88), -1)

        # Draw masking tape strips ONLY along center band (Y +/- 3.0 cm around midline)
        # Spacing = 10 cm, strip width = 1.5 cm -> rejected by contour_fallback min_width_cm=2.2
        tape_period_cm = 10.0
        tape_half_h = int(3.0 * scale)
        tape_w_px = int(1.5 * scale)
        phase_cm = belt_offset_cm % tape_period_cm
        x_cursor_cm = -10.0 + phase_cm - tape_period_cm
        while x_cursor_cm < 55.0:
            tx1 = int((x_cursor_cm - wx0) * scale)
            tx2 = tx1 + tape_w_px
            if tx2 > mat_x1_w and tx1 < mat_x2_w:
                cv2.rectangle(
                    world_img,
                    (max(mat_x1_w, tx1), mat_mid_y_w - tape_half_h),
                    (min(mat_x2_w, tx2), mat_mid_y_w + tape_half_h),
                    (205, 225, 232),
                    -1,
                )
            x_cursor_cm += tape_period_cm

        # Draw Object A, Object B, and Object C (4.5cm x 4.5cm high-contrast colored factory blocks)
        for ox_cm, oy_cm, color in [
            (obj_a_x, 9.0, (220, 140, 30)),
            (obj_b_x, 15.0, (40, 210, 230)),
            (obj_c_x, 21.5, (60, 200, 80)),
        ]:
            if -8.0 <= ox_cm <= 53.0:
                cx_w = int((ox_cm - wx0) * scale)
                cy_w = int((oy_cm - wy0) * scale)
                half = int(2.25 * scale)
                cv2.rectangle(
                    world_img,
                    (cx_w - half, cy_w - half),
                    (cx_w + half, cy_w + half),
                    color,
                    -1,
                )
                cv2.rectangle(
                    world_img,
                    (cx_w - half, cy_w - half),
                    (cx_w + half, cy_w + half),
                    (20, 20, 20),
                    2,
                )

        # Warp world plane to off-angle camera frame
        frame = cv2.warpPerspective(world_img, h_world_to_img, (w_img, h_img))

        # Simulate lighting flip during stop (frames 140..155)
        if 140 <= fi <= 155:
            frame = np.clip(frame.astype(np.float32) * 1.38 + 20.0, 0, 255).astype(np.uint8)

        writer.write(frame)

    writer.release()

    preset = {
        "tile_points_px": img_tile.tolist(),
        "belt_roi_px": belt_roi_px,
        "counting_line_cm": 22.5,
    }
    return out_video, preset


def test_belt_backends_and_pipeline() -> None:
    from src.belt_speed import BeltSpeedEstimator
    from src.config import load_calibration, load_config
    from src.geometry import CalibrationGeometry

    scratch_dir = PROJECT_ROOT / "outputs" / "self_test"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    video_path = scratch_dir / "synthetic_belt.mp4"
    preset_path = scratch_dir / "preset.json"
    calib_path = scratch_dir / "calib_test.json"
    preview_path = scratch_dir / "calib_preview_test.png"

    _, preset = _build_synthetic_conveyor_video(video_path)
    preset_path.write_text(json.dumps(preset, indent=2), encoding="utf-8")

    # Test 2: Run calibrate.py non-interactively with preset JSON
    cmd_cal = [
        sys.executable,
        str(PROJECT_ROOT / "calibrate.py"),
        "--source",
        str(video_path),
        "--frame",
        "0",
        "--tile-width-cm",
        "30.0",
        "--tile-height-cm",
        "30.0",
        "--output",
        str(calib_path),
        "--preview",
        str(preview_path),
        "--preset-json",
        str(preset_path),
    ]
    subprocess.run(cmd_cal, check=True, cwd=str(PROJECT_ROOT))
    assert calib_path.exists(), "calibration.json was not created"
    assert preview_path.exists(), "calibration_preview.png was not created"
    print("[Test 2/4] calibrate.py generated calibration JSON + preview PNG PASSED.")

    # Test 3: Run full run.py pipeline with NCC backend (enabling contour_fallback in a test config for synthetic blocks)
    import yaml
    test_cfg = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert test_cfg["contour_fallback"]["enabled"] is False, "Default config.yaml should have contour_fallback disabled"
    assert test_cfg["model"]["imgsz"] == 416, "Default config.yaml should keep imgsz=416 (<35ms CPU budget)"
    test_cfg["contour_fallback"]["enabled"] = True
    test_cfg_path = scratch_dir / "config_test.yaml"
    test_cfg_path.write_text(yaml.safe_dump(test_cfg, sort_keys=False), encoding="utf-8")

    csv_ncc = scratch_dir / "telemetry_ncc.csv"
    ev_ncc = scratch_dir / "events_ncc.csv"
    out_mp4 = scratch_dir / "annotated_ncc.mp4"
    cmd_run = [
        sys.executable,
        str(PROJECT_ROOT / "run.py"),
        "--config",
        str(test_cfg_path),
        "--source",
        str(video_path),
        "--calib",
        str(calib_path),
        "--backend",
        "ncc",
        "--save-video",
        str(out_mp4),
        "--save-csv",
        str(csv_ncc),
        "--save-events-csv",
        str(ev_ncc),
        "--no-display",
    ]
    subprocess.run(cmd_run, check=True, cwd=str(PROJECT_ROOT))

    # Inspect telemetry CSV to verify stop behavior, belt speed accuracy, and exact count
    lines = csv_ncc.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 301, f"Expected 300 frame rows + header, got {len(lines)}"
    rows = [line.split(",") for line in lines[1:]]

    moving_early = [float(r[3]) for r in rows[20:95]]
    stopped_mid = [float(r[3]) for r in rows[120:190]]
    moving_late = [float(r[3]) for r in rows[215:290]]
    final_count = int(rows[-1][2])

    mean_early = float(np.mean(moving_early))
    max_stopped = float(np.max(stopped_mid))
    mean_late = float(np.mean(moving_late))

    print(
        f"    NCC Belt Speeds -> early={mean_early:.2f} cm/s (GT=15.0), "
        f"stopped_max={max_stopped:.2f} cm/s (GT=0.0), late={mean_late:.2f} cm/s (GT=15.0), "
        f"final_count={final_count} (GT=2)"
    )

    assert 12.0 <= mean_early <= 18.0, f"Early belt speed out of bounds: {mean_early}"
    assert max_stopped <= 0.1, f"Belt failed to snap to 0.0 during stop: {max_stopped}"
    assert 12.0 <= mean_late <= 18.0, f"Late belt speed out of bounds: {mean_late}"
    assert final_count == 2, f"Expected exactly 2 counted objects (no stop double-count!), got {final_count}"
    print("[Test 3/4] Full ONNX + Contour + Tracker + NCC Pipeline PASSED.")

    # Test 4: Verify Sparse LK fallback backend directly on synthetic frames
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    cfg.belt_speed.backend = "sparse_lk"
    calib = load_calibration(calib_path)
    geom = CalibrationGeometry(calib, warp_px_per_cm=cfg.calibration.warp_px_per_cm)
    lk_est = BeltSpeedEstimator(cfg.belt_speed, geom)

    cap = cv2.VideoCapture(str(video_path))
    lk_early = []
    lk_stopped = []
    try:
        idx = 0
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            warped = geom.warp_belt(frm)
            res = lk_est.update(warped, [], 1.0 / 30.0)
            if 20 <= idx <= 95:
                lk_early.append(res.speed_cms)
            elif 125 <= idx <= 185:
                lk_stopped.append(res.speed_cms)
            idx += 1
    finally:
        cap.release()

    lk_mean = float(np.mean(lk_early))
    lk_stop_max = float(np.max(lk_stopped))
    print(f"    Sparse LK fallback -> early={lk_mean:.2f} cm/s (GT=15.0), stopped_max={lk_stop_max:.2f} cm/s")
    assert 11.0 <= lk_mean <= 19.0, f"Sparse LK speed out of bounds: {lk_mean}"
    assert lk_stop_max <= 0.1, f"Sparse LK failed to snap to 0.0 during stop: {lk_stop_max}"
    print("[Test 4/4] Sparse LK fallback backend PASSED.")

    # Verify jammed object speed stays 0.0 cm/s while belt moves (after Object B exits ROI around frame 260)
    mean_obj_late = [float(r[8]) for r in rows[270:295]]
    print(f"    Jammed Object C check -> mean object speed (frames 270..295)={np.mean(mean_obj_late):.2f} cm/s (belt={mean_late:.2f} cm/s)")
    assert float(np.mean(mean_obj_late)) <= 0.1, f"Jammed stationary object should read 0.0 cm/s, got {np.mean(mean_obj_late)}"

    # Benchmark per-frame runtime without MP4 VideoWriter overhead
    import time
    from src.detector import EdgeDetector
    det = EdgeDetector(cfg.model, cfg.filtering, cfg.contour_fallback, geom)
    cfg_ncc = load_config(PROJECT_ROOT / "config.yaml")
    ncc_est = BeltSpeedEstimator(cfg_ncc.belt_speed, geom)
    cap = cv2.VideoCapture(str(video_path))
    lat_ms = []
    try:
        for i in range(60):
            ok, frm = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            warped = geom.warp_belt(frm)
            dr = det.detect(frm, warped_bgr=warped)
            ncc_est.update(warped, dr.occluder_boxes, 1.0 / 30.0)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if i >= 5:
                lat_ms.append(dt_ms)
    finally:
        cap.release()
    mean_pipe_ms = float(np.mean(lat_ms))
    print(f"    Headless pipeline latency (warp + ONNX + contour + NCC): {mean_pipe_ms:.2f} ms ({1000.0 / mean_pipe_ms:.1f} FPS)")


if __name__ == "__main__":
    verify_strict_edge_imports()
    test_belt_backends_and_pipeline()
    print("\nALL SELF-TESTS PASSED SUCCESSFULLY.")
