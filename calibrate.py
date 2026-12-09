"""Interactive 4-point tile homography, Belt ROI, and virtual gate calibration tool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.config import CalibrationData, load_config, save_calibration
from src.geometry import CalibrationGeometry, compute_tile_homography


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate floor-tile homography, Belt ROI polygon, and counting gate."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Config YAML path.")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video file path, image path, or camera index (e.g., 0).",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Frame index to grab from video file for calibration (default: 0).",
    )
    parser.add_argument(
        "--tile-width-cm",
        type=float,
        default=None,
        help="Real-world width of the tile rectangle along +X belt travel axis (cm).",
    )
    parser.add_argument(
        "--tile-height-cm",
        type=float,
        default=None,
        help="Real-world height of the tile rectangle along +Y cross-belt axis (cm).",
    )
    parser.add_argument(
        "--hysteresis-cm",
        type=float,
        default=None,
        help="Half-width of virtual counting hysteresis band (cm).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output calibration JSON path (defaults to config calibration.path).",
    )
    parser.add_argument(
        "--preview",
        type=str,
        default=None,
        help="Output visual verification PNG path (defaults to config calibration.preview_path).",
    )
    parser.add_argument(
        "--preset-json",
        type=str,
        default="",
        help="Optional non-interactive JSON file/string with tile_points_px and belt_roi_px.",
    )
    return parser.parse_args()


def load_reference_frame(source: str, frame_idx: int) -> np.ndarray:
    """Grab frame N from a video file, image file, or live camera."""
    p = Path(source)
    if p.exists() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read calibration image: {source}")
        return img

    cap_src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open source for calibration: {source}")

    try:
        if not isinstance(cap_src, int) and frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} from source: {source}")
        return frame
    finally:
        cap.release()


def render_verification_preview(
    frame_bgr: np.ndarray, calib: CalibrationData
) -> np.ndarray:
    """Render annotated calibration_preview.png with tile grid, +X arrow, Belt ROI, and gate."""
    geom = CalibrationGeometry(calib)
    vis = frame_bgr.copy()

    # Belt ROI shaded polygon
    roi_poly = np.round(geom.belt_roi_px).astype(np.int32).reshape(-1, 1, 2)
    overlay = vis.copy()
    cv2.fillPoly(overlay, [roi_poly], (255, 180, 60))
    cv2.addWeighted(overlay, 0.18, vis, 0.82, 0, vis)
    cv2.polylines(vis, [roi_poly], True, (255, 200, 60), 2, lineType=cv2.LINE_AA)

    # Tile rectangle wireframe & numbered corners
    tile_pts = np.asarray(calib.tile_points_px, dtype=np.int32)
    cv2.polylines(vis, [tile_pts.reshape(-1, 1, 2)], True, (0, 255, 255), 2, lineType=cv2.LINE_AA)
    for idx, (px, py) in enumerate(calib.tile_points_px):
        c = (int(round(px)), int(round(py)))
        cv2.circle(vis, c, 6, (0, 255, 255), -1)
        cv2.putText(
            vis,
            f"P{idx}",
            (c[0] + 8, c[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # +X belt travel arrow (P0 -> P1 direction, drawn across top edge)
    p0 = (int(round(calib.tile_points_px[0][0])), int(round(calib.tile_points_px[0][1])))
    p1 = (int(round(calib.tile_points_px[1][0])), int(round(calib.tile_points_px[1][1])))
    cv2.arrowedLine(vis, p0, p1, (0, 255, 100), 3, tipLength=0.12)
    mid_x = int(0.5 * (p0[0] + p1[0]))
    mid_y = int(0.5 * (p0[1] + p1[1])) - 10
    cv2.putText(
        vis,
        f"+X TRAVEL ({calib.tile_width_cm:.1f} cm)",
        (max(10, mid_x - 80), max(24, mid_y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 100),
        2,
        cv2.LINE_AA,
    )

    # Counting line & hysteresis band
    entry, center, exit_ = geom.get_counting_band_px()
    band_poly = np.array([entry[0], exit_[0], exit_[1], entry[1]], dtype=np.int32)
    band_overlay = vis.copy()
    cv2.fillPoly(band_overlay, [band_poly], (0, 140, 255))
    cv2.addWeighted(band_overlay, 0.25, vis, 0.75, 0, vis)

    for line_pts, col, thick in [
        (entry, (255, 200, 80), 1),
        (center, (0, 120, 255), 3),
        (exit_, (255, 200, 80), 1),
    ]:
        a = (int(round(line_pts[0][0])), int(round(line_pts[0][1])))
        b = (int(round(line_pts[1][0])), int(round(line_pts[1][1])))
        cv2.line(vis, a, b, col, thick, lineType=cv2.LINE_AA)

    info = (
        f"Tile: {calib.tile_width_cm:.1f}x{calib.tile_height_cm:.1f} cm | "
        f"ROI X:[{geom.x_min_cm:.1f}, {geom.x_max_cm:.1f}] cm | "
        f"Gate: {calib.counting_line_cm:.1f} +/- {calib.hysteresis_cm:.1f} cm | "
        f"Warp: {geom.warp_w}x{geom.warp_h} px"
    )
    cv2.rectangle(vis, (10, 10), (min(vis.shape[1] - 10, 880), 44), (20, 22, 28), -1)
    cv2.putText(
        vis,
        info,
        (18, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    return vis


def interactive_calibrate(
    frame_bgr: np.ndarray,
    tile_w_cm: float,
    tile_h_cm: float,
    hysteresis_cm: float,
    warp_px_per_cm: float,
) -> CalibrationData:
    """Three-stage OpenCV GUI calibration: Tile Corners -> Belt ROI -> Counting Gate."""
    state: dict = {
        "stage": 1,  # 1=tile corners, 2=belt ROI, 3=counting line
        "tile_pts": [],
        "roi_pts": [],
        "line_x_cm": None,
        "hover": (0, 0),
    }

    win = "Guardex AI - Calibration (u=undo, r=reset, Enter=next, q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        state["hover"] = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if state["stage"] == 1 and len(state["tile_pts"]) < 4:
            state["tile_pts"].append([float(x), float(y)])
            if len(state["tile_pts"]) == 4:
                state["stage"] = 2
        elif state["stage"] == 2:
            state["roi_pts"].append([float(x), float(y)])
        elif state["stage"] == 3:
            h_mat = compute_tile_homography(state["tile_pts"], tile_w_cm, tile_h_cm)
            pt_cm = CalibrationGeometry._project(np.array([[x, y]]), h_mat)[0]
            state["line_x_cm"] = float(pt_cm[0])

    cv2.setMouseCallback(win, on_mouse)

    try:
        while True:
            vis = frame_bgr.copy()
            # Draw current tile points
            for idx, (px, py) in enumerate(state["tile_pts"]):
                c = (int(px), int(py))
                cv2.circle(vis, c, 6, (0, 255, 255), -1)
                cv2.putText(
                    vis,
                    f"P{idx}",
                    (c[0] + 6, c[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
            if len(state["tile_pts"]) >= 2:
                pts_t = np.array(state["tile_pts"], dtype=np.int32)
                closed = len(state["tile_pts"]) == 4
                cv2.polylines(vis, [pts_t.reshape(-1, 1, 2)], closed, (0, 255, 255), 2)

            # Draw ROI points
            for px, py in state["roi_pts"]:
                cv2.circle(vis, (int(px), int(py)), 5, (255, 180, 60), -1)
            if len(state["roi_pts"]) >= 2:
                pts_r = np.array(state["roi_pts"], dtype=np.int32)
                cv2.polylines(
                    vis,
                    [pts_r.reshape(-1, 1, 2)],
                    state["stage"] == 3,
                    (255, 180, 60),
                    2,
                )

            if state["stage"] == 1:
                prompt = (
                    f"STEP 1/3: Click 4 floor-tile corners clockwise (P0->P1 = +X belt dir). "
                    f"[{len(state['tile_pts'])}/4]"
                )
            elif state["stage"] == 2:
                prompt = (
                    f"STEP 2/3: Click Belt ROI polygon ({len(state['roi_pts'])} pts). "
                    "Press ENTER/SPACE to finish, or 's' to reuse tile box."
                )
            else:
                h_mat = compute_tile_homography(state["tile_pts"], tile_w_cm, tile_h_cm)
                roi_cm = CalibrationGeometry._project(np.array(state["roi_pts"]), h_mat)
                if state["line_x_cm"] is None:
                    state["line_x_cm"] = float(0.5 * (np.min(roi_cm[:, 0]) + np.max(roi_cm[:, 0])))
                # Preview counting line
                y0, y1 = float(np.min(roi_cm[:, 1])), float(np.max(roi_cm[:, 1]))
                h_inv = np.linalg.inv(h_mat)
                line_px = CalibrationGeometry._project(
                    np.array([[state["line_x_cm"], y0], [state["line_x_cm"], y1]]), h_inv
                )
                cv2.line(
                    vis,
                    (int(line_px[0][0]), int(line_px[0][1])),
                    (int(line_px[1][0]), int(line_px[1][1])),
                    (0, 120, 255),
                    3,
                )
                prompt = (
                    f"STEP 3/3: Click to move counting gate (X={state['line_x_cm']:.1f} cm). "
                    "Press ENTER/SPACE to save."
                )

            cv2.rectangle(vis, (10, 10), (vis.shape[1] - 10, 44), (20, 22, 28), -1)
            cv2.putText(
                vis,
                prompt,
                (18, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                raise SystemExit("Calibration aborted by user.")
            elif key == ord("r"):
                state["stage"] = 1
                state["tile_pts"].clear()
                state["roi_pts"].clear()
                state["line_x_cm"] = None
            elif key == ord("u"):
                if state["stage"] == 1 and state["tile_pts"]:
                    state["tile_pts"].pop()
                elif state["stage"] == 2:
                    if state["roi_pts"]:
                        state["roi_pts"].pop()
                    else:
                        state["stage"] = 1
                        state["tile_pts"].pop()
                elif state["stage"] == 3:
                    state["stage"] = 2
                    state["line_x_cm"] = None
            elif state["stage"] == 2 and key == ord("s"):
                state["roi_pts"] = [pt[:] for pt in state["tile_pts"]]
                state["stage"] = 3
            elif key in (13, 32):  # Enter or Space
                if state["stage"] == 2 and len(state["roi_pts"]) >= 4:
                    state["stage"] = 3
                elif state["stage"] == 3:
                    break
    finally:
        cv2.destroyWindow(win)

    h_mat = compute_tile_homography(state["tile_pts"], tile_w_cm, tile_h_cm)
    return CalibrationData(
        image_width=int(frame_bgr.shape[1]),
        image_height=int(frame_bgr.shape[0]),
        tile_points_px=state["tile_pts"],
        tile_width_cm=tile_w_cm,
        tile_height_cm=tile_h_cm,
        belt_roi_px=state["roi_pts"],
        counting_line_cm=float(state["line_x_cm"]),
        hysteresis_cm=hysteresis_cm,
        homography_px_to_cm=h_mat.tolist(),
        warp_px_per_cm=warp_px_per_cm,
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    tile_w = (
        args.tile_width_cm
        if args.tile_width_cm is not None
        else cfg.calibration.default_tile_width_cm
    )
    tile_h = (
        args.tile_height_cm
        if args.tile_height_cm is not None
        else cfg.calibration.default_tile_height_cm
    )
    hyst = (
        args.hysteresis_cm
        if args.hysteresis_cm is not None
        else cfg.calibration.default_hysteresis_cm
    )
    calib_out = args.output if args.output is not None else cfg.calibration.path
    preview_out = args.preview if args.preview is not None else cfg.calibration.preview_path

    frame = load_reference_frame(args.source, args.frame)

    if args.preset_json:
        preset_path = Path(args.preset_json)
        raw = (
            json.loads(preset_path.read_text(encoding="utf-8"))
            if preset_path.exists()
            else json.loads(args.preset_json)
        )
        tile_pts = [[float(x), float(y)] for x, y in raw["tile_points_px"]]
        roi_pts = [[float(x), float(y)] for x, y in raw.get("belt_roi_px", tile_pts)]
        h_mat = compute_tile_homography(tile_pts, tile_w, tile_h)
        roi_cm = CalibrationGeometry._project(np.array(roi_pts), h_mat)
        line_x_cm = float(
            raw.get("counting_line_cm", 0.5 * (np.min(roi_cm[:, 0]) + np.max(roi_cm[:, 0])))
        )
        calib = CalibrationData(
            image_width=int(frame.shape[1]),
            image_height=int(frame.shape[0]),
            tile_points_px=tile_pts,
            tile_width_cm=tile_w,
            tile_height_cm=tile_h,
            belt_roi_px=roi_pts,
            counting_line_cm=line_x_cm,
            hysteresis_cm=hyst,
            homography_px_to_cm=h_mat.tolist(),
            warp_px_per_cm=cfg.calibration.warp_px_per_cm,
        )
    else:
        calib = interactive_calibrate(
            frame,
            tile_w,
            tile_h,
            hyst,
            cfg.calibration.warp_px_per_cm,
        )

    save_calibration(calib, calib_out)
    preview_img = render_verification_preview(frame, calib)
    Path(preview_out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(preview_out, preview_img)
    print(f"[Calibrate] Saved calibration -> {calib_out}")
    print(f"[Calibrate] Saved preview     -> {preview_out}")


if __name__ == "__main__":
    main()
