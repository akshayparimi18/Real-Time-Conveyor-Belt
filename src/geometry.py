"""Perspective homography, metric ground-contact projection, and warped Belt ROI geometry."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import CalibrationData


def compute_tile_homography(
    tile_points_px: list[list[float]] | np.ndarray,
    tile_width_cm: float,
    tile_height_cm: float,
) -> np.ndarray:
    """Solve 4-point homography mapping image pixels to belt-aligned cm coordinates.

    Point ordering convention:
      P0: upstream-top    -> (0, 0)
      P1: downstream-top  -> (tile_width_cm, 0)         [defines +X belt axis]
      P2: downstream-bot  -> (tile_width_cm, tile_height_cm)
      P3: upstream-bot    -> (0, tile_height_cm)        [defines +Y cross-belt axis]
    """
    src = np.asarray(tile_points_px, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [
            [0.0, 0.0],
            [tile_width_cm, 0.0],
            [tile_width_cm, tile_height_cm],
            [0.0, tile_height_cm],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


class CalibrationGeometry:
    """Handles metric coordinate projections and rectified bird's-eye Belt ROI warping."""

    def __init__(self, calib: CalibrationData, warp_px_per_cm: float | None = None) -> None:
        self.calib = calib
        self.H_px_to_cm = np.asarray(calib.homography_px_to_cm, dtype=np.float64)
        self.H_cm_to_px = np.linalg.inv(self.H_px_to_cm)

        self.belt_roi_px = np.asarray(calib.belt_roi_px, dtype=np.float32).reshape(-1, 2)
        self.belt_roi_cm = self.px_to_cm(self.belt_roi_px)

        self.x_min_cm = float(np.min(self.belt_roi_cm[:, 0]))
        self.x_max_cm = float(np.max(self.belt_roi_cm[:, 0]))
        self.y_min_cm = float(np.min(self.belt_roi_cm[:, 1]))
        self.y_max_cm = float(np.max(self.belt_roi_cm[:, 1]))

        span_x = max(1e-3, self.x_max_cm - self.x_min_cm)
        span_y = max(1e-3, self.y_max_cm - self.y_min_cm)
        # Cap warped strip size so long/steep ROIs never stall CPU NCC or contour fallback
        req_px_per_cm = float(
            warp_px_per_cm if warp_px_per_cm is not None else calib.warp_px_per_cm
        )
        self.warp_px_per_cm = min(req_px_per_cm, 480.0 / span_x, 220.0 / span_y)

        self.warp_w = max(64, int(round(span_x * self.warp_px_per_cm)))
        self.warp_h = max(32, int(round(span_y * self.warp_px_per_cm)))

        # Affine map from real-world cm to rectified bird's-eye strip pixels
        t_cm_to_warp = np.array(
            [
                [self.warp_px_per_cm, 0.0, -self.x_min_cm * self.warp_px_per_cm],
                [0.0, self.warp_px_per_cm, -self.y_min_cm * self.warp_px_per_cm],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.M_px_to_warp = t_cm_to_warp @ self.H_px_to_cm
        self.M_warp_to_px = np.linalg.inv(self.M_px_to_warp)

        self.belt_roi_warp = self._project(self.belt_roi_px, self.M_px_to_warp).astype(
            np.float32
        )
        # Ensure M_warp_to_px has positive homogeneous w at the Belt ROI center (inv may flip overall sign)
        roi_center_w = np.array(
            [float(np.mean(self.belt_roi_warp[:, 0])), float(np.mean(self.belt_roi_warp[:, 1])), 1.0],
            dtype=np.float64,
        )
        if float((roi_center_w @ self.M_warp_to_px.T)[2]) < 0.0:
            self.M_warp_to_px = -self.M_warp_to_px
        self.static_belt_mask = np.zeros((self.warp_h, self.warp_w), dtype=np.uint8)
        cv2.fillPoly(
            self.static_belt_mask,
            [np.round(self.belt_roi_warp).astype(np.int32)],
            255,
        )
        # Clip static mask via exact warp->image check (avoids horizon wrap-around when image top is above floor horizon)
        gx, gy = np.meshgrid(
            np.arange(self.warp_w, dtype=np.float64),
            np.arange(self.warp_h, dtype=np.float64),
        )
        pts_w = np.column_stack(
            [gx.ravel(), gy.ravel(), np.ones(self.warp_w * self.warp_h, dtype=np.float64)]
        )
        hom = pts_w @ self.M_warp_to_px.T
        w_ok = hom[:, 2] > 1e-3
        w_safe = np.where(w_ok, hom[:, 2], 1.0)
        px_x = hom[:, 0] / w_safe
        px_y = hom[:, 1] / w_safe
        in_cam = (
            w_ok
            & (px_x >= 1.0)
            & (px_x <= calib.image_width - 2.0)
            & (px_y >= 1.0)
            & (px_y <= calib.image_height - 2.0)
        )
        cam_mask = in_cam.reshape(self.warp_h, self.warp_w).astype(np.uint8) * 255
        self.static_belt_mask = cv2.bitwise_and(self.static_belt_mask, cam_mask)

        # Clamped bounding box of Belt ROI in image coordinates (for safe occlusion masking)
        self.roi_img_x1 = max(0.0, float(np.min(self.belt_roi_px[:, 0])) - 4.0)
        self.roi_img_y1 = max(0.0, float(np.min(self.belt_roi_px[:, 1])) - 4.0)
        self.roi_img_x2 = min(
            float(calib.image_width - 1), float(np.max(self.belt_roi_px[:, 0])) + 4.0
        )
        self.roi_img_y2 = min(
            float(calib.image_height - 1), float(np.max(self.belt_roi_px[:, 1])) + 4.0
        )

    @staticmethod
    def _project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        ones = np.ones((len(pts), 1), dtype=np.float64)
        homog = np.hstack([pts, ones]) @ matrix.T
        w = np.where(np.abs(homog[:, 2:3]) < 1e-9, 1e-9, homog[:, 2:3])
        return homog[:, :2] / w

    def px_to_cm(self, points_px: np.ndarray | list[list[float]]) -> np.ndarray:
        return self._project(np.asarray(points_px, dtype=np.float64), self.H_px_to_cm)

    def cm_to_px(self, points_cm: np.ndarray | list[list[float]]) -> np.ndarray:
        return self._project(np.asarray(points_cm, dtype=np.float64), self.H_cm_to_px)

    def warp_to_px(self, points_warp: np.ndarray | list[list[float]]) -> np.ndarray:
        return self._project(np.asarray(points_warp, dtype=np.float64), self.M_warp_to_px)

    @staticmethod
    def bbox_contact_px(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        """Return bottom-center ground-contact pixel coordinate of an axis-aligned bbox."""
        x1, _, x2, y2 = bbox
        return (0.5 * (x1 + x2), float(y2))

    def bbox_contact_cm(self, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        cx_px, cy_px = self.bbox_contact_px(bbox)
        pt_cm = self.px_to_cm([[cx_px, cy_px]])[0]
        return (float(pt_cm[0]), float(pt_cm[1]))

    def bbox_metric_footprint(
        self, bbox: tuple[float, float, float, float]
    ) -> tuple[float, float, float]:
        """Estimate (width_cm, height_cm, area_cm2) robustly without top-edge horizon blowup."""
        x1, y1, x2, y2 = bbox
        base_pts_cm = self.px_to_cm([[x1, y2], [x2, y2]])
        w_cm = float(np.linalg.norm(base_pts_cm[1] - base_pts_cm[0]))

        # Use local horizontal pixel-to-cm scale at bottom-center to estimate vertical span safely
        cx = 0.5 * (x1 + x2)
        probe_px = max(4.0, 0.5 * (x2 - x1))
        probe_cm = self.px_to_cm([[cx - probe_px, y2], [cx + probe_px, y2]])
        cm_per_px = float(np.linalg.norm(probe_cm[1] - probe_cm[0])) / (2.0 * probe_px)
        h_cm = max(0.0, float(y2 - y1) * cm_per_px)
        return (w_cm, h_cm, w_cm * h_cm)

    def is_point_in_belt_roi_px(self, pt_px: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self.belt_roi_px, pt_px, False) >= 0

    def warp_belt(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Warp the camera frame directly into the rectified bird's-eye Belt ROI strip."""
        return cv2.warpPerspective(
            frame_bgr,
            self.M_px_to_warp,
            (self.warp_w, self.warp_h),
            flags=cv2.INTER_LINEAR,
        )

    def build_warped_exclusion_and_valid_masks(
        self,
        occluder_boxes_px: list[tuple[float, float, float, float]],
        pad_px: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build (valid_belt_mask, dilated_object_mask) in warped coordinates.

        - dilated_object_mask: uint8 (255 where objects/persons + safety padding sit)
        - valid_belt_mask: bool (True on unoccluded Belt ROI pixels)
        """
        obj_mask = np.zeros((self.warp_h, self.warp_w), dtype=np.uint8)
        for x1, y1, x2, y2 in occluder_boxes_px:
            cx1 = max(self.roi_img_x1, float(x1))
            cy1 = max(self.roi_img_y1, float(y1))
            cx2 = min(self.roi_img_x2, float(x2))
            cy2 = min(self.roi_img_y2, float(y2))
            if cx2 <= cx1 or cy2 <= cy1:
                continue

            corners = np.array(
                [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]], dtype=np.float64
            )
            ones = np.ones((4, 1), dtype=np.float64)
            homog = np.hstack([corners, ones]) @ self.M_px_to_warp.T
            if np.any(homog[:, 2] <= 1e-3):
                continue
            pts_warp = np.round(homog[:, :2] / homog[:, 2:3]).astype(np.int32)
            cv2.fillConvexPoly(obj_mask, pts_warp, 255)

        if pad_px > 0 and np.any(obj_mask):
            k = 2 * int(pad_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            obj_mask = cv2.dilate(obj_mask, kernel)

        valid_mask = (self.static_belt_mask > 0) & (obj_mask == 0)
        return valid_mask, obj_mask

    def warp_rect_to_image_bbox(
        self, x_w: float, y_w: float, w_w: float, h_w: float
    ) -> tuple[float, float, float, float]:
        """Project a warped bird's-eye rectangle back to an image-space bounding box."""
        corners_w = np.array(
            [
                [x_w, y_w],
                [x_w + w_w, y_w],
                [x_w + w_w, y_w + h_w],
                [x_w, y_w + h_w],
            ],
            dtype=np.float64,
        )
        pts_px = self.warp_to_px(corners_w)
        x1 = float(np.clip(np.min(pts_px[:, 0]), 0.0, self.calib.image_width - 1.0))
        y1 = float(np.clip(np.min(pts_px[:, 1]), 0.0, self.calib.image_height - 1.0))
        x2 = float(np.clip(np.max(pts_px[:, 0]), 0.0, self.calib.image_width - 1.0))
        y2 = float(np.clip(np.max(pts_px[:, 1]), 0.0, self.calib.image_height - 1.0))
        return (x1, y1, x2, y2)

    def get_counting_band_px(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return image pixel endpoints for (entry_line, center_line, exit_line)."""
        x_c = self.calib.counting_line_cm
        h = self.calib.hysteresis_cm
        y0, y1 = self.y_min_cm, self.y_max_cm

        entry = self.cm_to_px([[x_c - h, y0], [x_c - h, y1]])
        center = self.cm_to_px([[x_c, y0], [x_c, y1]])
        exit_ = self.cm_to_px([[x_c + h, y0], [x_c + h, y1]])
        return entry, center, exit_
