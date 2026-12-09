"""Per-object speed estimation using rolling OLS slope + Schmitt-trigger zero snap."""

from __future__ import annotations

import numpy as np

from src.config import ObjectSpeedConfig
from src.tracker import Track


class ObjectSpeedEstimator:
    """Computes real-world per-object speed (cm/s) along the calibrated belt axis."""

    def __init__(self, cfg: ObjectSpeedConfig) -> None:
        self.cfg = cfg

    def update(self, tracks: list[Track], is_belt_stopped: bool) -> None:
        for trk in tracks:
            # If track wasn't observed this frame and belt is stopped, snap immediately to 0.0
            if not trk.matched_this_frame and is_belt_stopped:
                trk.velocity_cms = 0.0
                trk.speed_cms = 0.0
                trk.is_stopped = True
                continue

            if len(trk.history_cm) < 3:
                trk.velocity_cms = 0.0
                trk.speed_cms = 0.0
                trk.is_stopped = True
                continue

            pts = np.asarray(trk.history_cm, dtype=np.float64)
            t = pts[:, 0]
            x = pts[:, 1]
            t_span = float(t[-1] - t[0])
            if t_span < 0.04:
                continue

            tc = t - t.mean()
            xc = x - x.mean()
            denom = float(np.dot(tc, tc))
            if denom < 1e-9:
                continue

            slope = float(np.dot(tc, xc) / denom)
            slope = float(np.clip(slope, -self.cfg.max_plausible_cms, self.cfg.max_plausible_cms))

            if trk.is_stopped:
                if abs(slope) >= self.cfg.wake_threshold_cms:
                    trk.is_stopped = False
                    trk.velocity_cms = slope
                else:
                    trk.velocity_cms = 0.0
            else:
                smoothed = (
                    self.cfg.ema_alpha * slope
                    + (1.0 - self.cfg.ema_alpha) * trk.velocity_cms
                )
                if abs(smoothed) < self.cfg.stop_threshold_cms:
                    trk.is_stopped = True
                    trk.velocity_cms = 0.0
                else:
                    trk.velocity_cms = smoothed

            trk.speed_cms = 0.0 if trk.is_stopped else abs(trk.velocity_cms)
