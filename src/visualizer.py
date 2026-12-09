"""Clean CCTV-style live HUD rendering for count, object speeds, belt speed, and diagnostics."""

from __future__ import annotations

import cv2
import numpy as np

from src.belt_speed import BeltSpeedResult
from src.geometry import CalibrationGeometry
from src.tracker import Track


class ConveyorVisualizer:
    """Renders calibrated ROI, virtual hysteresis gate, tracked objects, and live telemetry HUD."""

    def __init__(self, geometry: CalibrationGeometry, min_hits_to_draw: int = 2) -> None:
        self.geometry = geometry
        self.min_hits_to_draw = min_hits_to_draw
        self.roi_poly = np.round(geometry.belt_roi_px).astype(np.int32).reshape(-1, 1, 2)
        self.entry_line, self.center_line, self.exit_line = geometry.get_counting_band_px()

    @staticmethod
    def _draw_line(img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
        p0 = (int(round(pts[0][0])), int(round(pts[0][1])))
        p1 = (int(round(pts[1][0])), int(round(pts[1][1])))
        cv2.line(img, p0, p1, color, thickness, lineType=cv2.LINE_AA)

    def render(
        self,
        frame_bgr: np.ndarray,
        tracks: list[Track],
        total_count: int,
        belt_res: BeltSpeedResult,
        fps: float,
        inference_ms: float,
        occluder_boxes: list[tuple[float, float, float, float]] | None = None,
        count_flash_frames: int = 0,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()

        # Draw Belt ROI boundary
        cv2.polylines(canvas, [self.roi_poly], isClosed=True, color=(80, 190, 255), thickness=2)

        # Draw hysteresis counting band
        band_poly = np.array(
            [
                self.entry_line[0],
                self.exit_line[0],
                self.exit_line[1],
                self.entry_line[1],
            ],
            dtype=np.int32,
        )
        overlay = canvas.copy()
        band_color = (0, 255, 140) if count_flash_frames > 0 else (0, 180, 255)
        cv2.fillPoly(overlay, [band_poly], band_color)
        cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

        self._draw_line(canvas, self.entry_line, (255, 200, 70), 1)
        self._draw_line(canvas, self.center_line, (0, 255, 140) if count_flash_frames > 0 else (0, 220, 255), 2)
        self._draw_line(canvas, self.exit_line, (255, 200, 70), 1)

        # Draw Tracks & Per-Object Speeds
        for trk in tracks:
            if trk.hits < self.min_hits_to_draw and not trk.counted:
                continue

            x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
            if trk.counted:
                box_color = (60, 230, 110)
            elif trk.is_stopped:
                box_color = (40, 165, 255)
            else:
                box_color = (255, 210, 50)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

            # Ground-contact marker & trail
            cx_px, cy_px = int(round(trk.contact_px[0])), int(round(trk.contact_px[1]))
            cv2.circle(canvas, (cx_px, cy_px), 4, (0, 0, 255), -1)
            if len(trk.trail_px) >= 2:
                pts_trail = np.array(list(trk.trail_px), dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts_trail], False, box_color, 2, lineType=cv2.LINE_AA)

            # Label tag: ID + Class + Speed
            jam_tag = " [JAM]" if (trk.is_stopped and not belt_res.is_stopped and trk.hits >= 5) else ""
            label = f"#{trk.track_id} {trk.display_class} | {trk.speed_cms:.1f} cm/s{jam_tag}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            ty = max(th + 8, y1 - 4)
            cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), box_color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ty - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

        # Top-left HUD Panel
        hud_w, hud_h = 370, 146
        hud_overlay = canvas.copy()
        cv2.rectangle(hud_overlay, (12, 12), (12 + hud_w, 12 + hud_h), (20, 22, 28), -1)
        cv2.addWeighted(hud_overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (12, 12), (12 + hud_w, 12 + hud_h), (90, 110, 140), 1)

        belt_state = "STOPPED" if belt_res.is_stopped else "RUNNING"
        belt_col = (70, 150, 255) if belt_res.is_stopped else (80, 240, 130)

        cv2.putText(
            canvas,
            f"OBJECT COUNT: {total_count}",
            (26, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"BELT SPEED:   {belt_res.speed_cms:5.1f} cm/s ({belt_state})",
            (26, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            belt_col,
            2,
            cv2.LINE_AA,
        )
        active_objs = sum(1 for t in tracks if t.hits >= self.min_hits_to_draw)
        cv2.putText(
            canvas,
            f"ACTIVE ITEMS: {active_objs}  |  LANES: {belt_res.active_lanes}/{belt_res.total_lanes} ({belt_res.backend.upper()})",
            (26, 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (210, 220, 230),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"FPS: {fps:5.1f}  |  ONNX: {inference_ms:4.1f} ms  |  CONF: {belt_res.confidence:.2f}",
            (26, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 200, 220),
            1,
            cv2.LINE_AA,
        )
        return canvas
