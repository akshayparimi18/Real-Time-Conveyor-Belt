"""Independent belt surface velocity estimation (Texture-Gated Multi-Lane 1D Gradient NCC + Sparse LK fallback)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from src.config import BeltSpeedConfig
from src.geometry import CalibrationGeometry


@dataclass
class BeltSpeedResult:
    speed_cms: float
    velocity_cms: float
    is_stopped: bool
    confidence: float
    active_lanes: int
    total_lanes: int
    backend: str
    low_conf_skipped: bool = False


class BeltSpeedEstimator:
    """Measures belt surface velocity strictly from unmasked mat/tape regions."""

    def __init__(self, cfg: BeltSpeedConfig, geometry: CalibrationGeometry) -> None:
        self.cfg = cfg
        self.geometry = geometry

        self._prev_grad_x: np.ndarray | None = None
        self._prev_norm_u8: np.ndarray | None = None
        self._prev_valid: np.ndarray | None = None

        self._recent_vel: deque[float] = deque(maxlen=max(1, int(cfg.window_frames)))
        self._ema_vel: float = 0.0
        self._is_stopped: bool = True
        self._low_conf_streak: int = 0

    def _illumination_normalize(
        self, warped_bgr: np.ndarray, valid_mask: np.ndarray
    ) -> np.ndarray:
        """Retinex-style local normalization using valid mat median fill inside masked zones."""
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if np.any(valid_mask):
            valid_vals = gray[valid_mask]
            mat_median = float(np.median(valid_vals[::8] if len(valid_vals) > 64 else valid_vals))
        else:
            mat_median = float(np.median(gray[::4, ::4]))

        # Fill object/person masks with mat median before blurring so object brightness never bleeds into mat
        gray_filled = np.where(valid_mask, gray, mat_median)
        h, w = gray_filled.shape
        # Compute smooth illumination field at half-resolution for ~4x faster Retinex normalization
        half_w, half_h = max(8, w // 2), max(8, h // 2)
        k_half = max(3, (int(self.cfg.illumination_blur_ksize) // 2) | 1)
        illum_half = cv2.GaussianBlur(
            cv2.resize(gray_filled, (half_w, half_h), interpolation=cv2.INTER_AREA),
            (k_half, k_half),
            0,
        )
        illum = cv2.resize(illum_half, (w, h), interpolation=cv2.INTER_LINEAR)
        norm = np.clip((gray / (illum + 1e-3)) * 128.0, 0.0, 255.0).astype(np.float32)
        return norm

    @staticmethod
    def _parabolic_refine(vals: np.ndarray, idx: int) -> float:
        if idx <= 0 or idx >= len(vals) - 1:
            return 0.0
        y0, y1, y2 = float(vals[idx - 1]), float(vals[idx]), float(vals[idx + 1])
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) < 1e-9:
            return 0.0
        offset = (y0 - y2) / denom
        return float(np.clip(offset, -0.5, 0.5))

    def _estimate_ncc(
        self,
        prev_grad: np.ndarray,
        prev_valid: np.ndarray,
        curr_grad: np.ndarray,
        curr_valid: np.ndarray,
        dt: float,
    ) -> tuple[float | None, float, int]:
        """Texture-Gated Multi-Lane 1D Gradient NCC strictly over valid_prev & valid_curr_shifted."""
        h, w = curr_grad.shape
        num_lanes = max(1, int(self.cfg.num_lanes))
        lane_h = h // num_lanes
        if lane_h < 4 or w < 32:
            return None, 0.0, 0

        h_eff = lane_h * num_lanes
        p_lanes = prev_grad[:h_eff].reshape(num_lanes, lane_h, w)
        c_lanes = curr_grad[:h_eff].reshape(num_lanes, lane_h, w)
        pv_lanes = prev_valid[:h_eff].reshape(num_lanes, lane_h, w)
        cv_lanes = curr_valid[:h_eff].reshape(num_lanes, lane_h, w)

        max_lag = int(
            round(self.cfg.max_displacement_cms * self.geometry.warp_px_per_cm * max(dt, 1e-3))
        )
        max_lag = int(np.clip(max_lag, 2, max(2, w // 3)))
        lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
        num_lags = len(lags)

        ncc_scores = np.full((num_lanes, num_lags), -1.0, dtype=np.float32)
        rms_energies = np.zeros((num_lanes, num_lags), dtype=np.float32)
        valid_counts = np.zeros((num_lanes, num_lags), dtype=np.int32)

        min_valid_px = max(64, int(0.20 * lane_h * w))

        for li, d in enumerate(lags):
            d_int = int(d)
            if d_int >= 0:
                ov_w = w - d_int
                if ov_w < 16:
                    continue
                pg = p_lanes[:, :, :ov_w]
                cg = c_lanes[:, :, d_int:]
                inter = pv_lanes[:, :, :ov_w] & cv_lanes[:, :, d_int:]
            else:
                ad = -d_int
                ov_w = w - ad
                if ov_w < 16:
                    continue
                pg = p_lanes[:, :, ad:]
                cg = c_lanes[:, :, :ov_w]
                inter = pv_lanes[:, :, ad:] & cv_lanes[:, :, :ov_w]

            counts = inter.sum(axis=(1, 2), dtype=np.int32)
            valid_counts[:, li] = counts
            n_safe = np.maximum(counts, 1).astype(np.float32)

            pm = pg * inter
            cm = cg * inter

            sum_p = pm.sum(axis=(1, 2), dtype=np.float32)
            sum_c = cm.sum(axis=(1, 2), dtype=np.float32)
            sum_p2 = np.square(pm).sum(axis=(1, 2), dtype=np.float32)
            sum_c2 = np.square(cm).sum(axis=(1, 2), dtype=np.float32)
            sum_pc = (pm * cm).sum(axis=(1, 2), dtype=np.float32)

            var_p = np.maximum(np.float32(0.0), sum_p2 - (sum_p * sum_p) / n_safe)
            var_c = np.maximum(np.float32(0.0), sum_c2 - (sum_c * sum_c) / n_safe)
            cov = sum_pc - (sum_p * sum_c) / n_safe
            denom = np.sqrt(var_p * var_c)

            ok = (counts >= min_valid_px) & (denom > 1e-5)
            ncc_scores[ok, li] = cov[ok] / denom[ok]
            rms_energies[ok, li] = np.sqrt((sum_p2[ok] + sum_c2[ok]) / (2.0 * n_safe[ok]))

        lane_displacements: list[float] = []
        lane_confs: list[float] = []

        for lane_idx in range(num_lanes):
            row_ncc = ncc_scores[lane_idx]
            best_li = int(np.argmax(row_ncc))
            best_conf = float(row_ncc[best_li])
            best_energy = float(rms_energies[lane_idx, best_li])

            # Texture gate + Peak confidence gate (drops solid maroon lanes & light flickers)
            if best_energy < self.cfg.min_grad_energy:
                continue
            if best_conf < self.cfg.min_ncc_confidence:
                continue

            sub_offset = 0.0
            if (
                0 < best_li < num_lags - 1
                and valid_counts[lane_idx, best_li - 1] >= min_valid_px
                and valid_counts[lane_idx, best_li + 1] >= min_valid_px
                and row_ncc[best_li - 1] > -0.9
                and row_ncc[best_li + 1] > -0.9
            ):
                sub_offset = self._parabolic_refine(row_ncc, best_li)

            dx_px = float(lags[best_li]) + sub_offset
            lane_displacements.append(dx_px)
            lane_confs.append(best_conf)

        if not lane_displacements:
            return None, 0.0, 0

        dx_med = float(np.median(lane_displacements))
        conf_med = float(np.median(lane_confs))
        return dx_med, conf_med, len(lane_displacements)

    def _estimate_sparse_lk(
        self,
        prev_u8: np.ndarray,
        prev_valid: np.ndarray,
        curr_u8: np.ndarray,
        curr_valid: np.ndarray,
    ) -> tuple[float | None, float, int]:
        """Masked Sparse Lucas-Kanade fallback backend on warped bird's-eye ROI."""
        mask_u8 = (prev_valid.astype(np.uint8)) * 255
        pts_prev = cv2.goodFeaturesToTrack(
            prev_u8,
            maxCorners=self.cfg.lk_max_corners,
            qualityLevel=self.cfg.lk_quality_level,
            minDistance=self.cfg.lk_min_distance,
            mask=mask_u8,
        )
        if pts_prev is None or len(pts_prev) < self.cfg.lk_min_inliers:
            return None, 0.0, 0

        k = max(5, int(self.cfg.lk_win_size) | 1)
        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_u8,
            curr_u8,
            pts_prev,
            None,
            winSize=(k, k),
            maxLevel=3,
        )
        if pts_curr is None or status is None:
            return None, 0.0, 0

        h, w = curr_valid.shape
        dx_inliers: list[float] = []
        for p0, p1, st in zip(pts_prev.reshape(-1, 2), pts_curr.reshape(-1, 2), status.flatten()):
            if st != 1:
                continue
            x1, y1 = int(round(p1[0])), int(round(p1[1]))
            if not (0 <= x1 < w and 0 <= y1 < h) or not curr_valid[y1, x1]:
                continue
            dx = float(p1[0] - p0[0])
            dy = float(p1[1] - p0[1])
            if abs(dy) > self.cfg.lk_max_dy_px:
                continue
            dx_inliers.append(dx)

        if len(dx_inliers) < self.cfg.lk_min_inliers:
            return None, 0.0, len(dx_inliers)

        med_dx = float(np.median(dx_inliers))
        inlier_ratio = min(1.0, len(dx_inliers) / max(1.0, float(len(pts_prev))))
        return med_dx, inlier_ratio, len(dx_inliers)

    def _apply_temporal_filter(self, raw_vel_cms: float | None) -> tuple[float, bool]:
        if raw_vel_cms is None:
            self._low_conf_streak += 1
            if self._low_conf_streak <= self.cfg.hold_on_low_conf_frames:
                speed = 0.0 if self._is_stopped else abs(self._ema_vel)
                vel = 0.0 if self._is_stopped else self._ema_vel
                return vel, self._is_stopped
            # Prolonged occlusion / failure decays gracefully toward stop
            self._ema_vel *= 0.5
            if abs(self._ema_vel) < self.cfg.stop_threshold_cms:
                self._ema_vel = 0.0
                self._is_stopped = True
            return self._ema_vel, self._is_stopped

        self._low_conf_streak = 0
        self._recent_vel.append(raw_vel_cms)
        med_vel = float(np.median(self._recent_vel))
        self._ema_vel = (
            self.cfg.ema_alpha * med_vel + (1.0 - self.cfg.ema_alpha) * self._ema_vel
        )

        mag = abs(self._ema_vel)
        if self._is_stopped:
            if mag >= self.cfg.wake_threshold_cms:
                self._is_stopped = False
            else:
                self._ema_vel = 0.0
        else:
            if mag < self.cfg.stop_threshold_cms:
                self._is_stopped = True
                self._ema_vel = 0.0
                self._recent_vel.clear()

        return self._ema_vel, self._is_stopped

    def update(
        self,
        warped_bgr: np.ndarray,
        occluder_boxes_px: list[tuple[float, float, float, float]],
        dt: float,
    ) -> BeltSpeedResult:
        """Estimate independent belt speed from unmasked warped mat texture."""
        valid_mask, _ = self.geometry.build_warped_exclusion_and_valid_masks(
            occluder_boxes_px, pad_px=self.cfg.mask_padding_px
        )
        # Trim 2 px from outer ROI border so Sobel_x doesn't catch polygon boundary steps
        valid_inner = cv2.erode(
            valid_mask.astype(np.uint8) * 255,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
        ) > 0

        norm_f32 = self._illumination_normalize(warped_bgr, valid_inner)
        # Compute horizontal gradients BEFORE applying mask to avoid artificial mask-edge spikes
        grad_x = cv2.Sobel(norm_f32, cv2.CV_32F, 1, 0, ksize=3)
        norm_u8 = np.clip(norm_f32, 0.0, 255.0).astype(np.uint8)

        if self._prev_grad_x is None or self._prev_valid is None or self._prev_norm_u8 is None:
            self._prev_grad_x = grad_x
            self._prev_norm_u8 = norm_u8
            self._prev_valid = valid_inner
            return BeltSpeedResult(
                speed_cms=0.0,
                velocity_cms=0.0,
                is_stopped=True,
                confidence=0.0,
                active_lanes=0,
                total_lanes=self.cfg.num_lanes,
                backend=self.cfg.backend,
            )

        backend = self.cfg.backend.lower().strip()
        if backend == "sparse_lk":
            dx_px, conf, active_count = self._estimate_sparse_lk(
                self._prev_norm_u8, self._prev_valid, norm_u8, valid_inner
            )
        else:
            dx_px, conf, active_count = self._estimate_ncc(
                self._prev_grad_x, self._prev_valid, grad_x, valid_inner, dt
            )

        self._prev_grad_x = grad_x
        self._prev_norm_u8 = norm_u8
        self._prev_valid = valid_inner

        raw_vel_cms = (
            dx_px / (self.geometry.warp_px_per_cm * max(dt, 1e-4))
            if dx_px is not None
            else None
        )
        vel_cms, is_stopped = self._apply_temporal_filter(raw_vel_cms)
        return BeltSpeedResult(
            speed_cms=0.0 if is_stopped else abs(vel_cms),
            velocity_cms=vel_cms,
            is_stopped=is_stopped,
            confidence=conf,
            active_lanes=active_count,
            total_lanes=self.cfg.num_lanes if backend != "sparse_lk" else self.cfg.lk_max_corners,
            backend=backend,
            low_conf_skipped=(dx_px is None),
        )
