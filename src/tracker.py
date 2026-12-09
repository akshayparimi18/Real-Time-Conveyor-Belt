"""Belt-aware class-agnostic Kalman + Hungarian tracker with extended stop retention."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.config import TrackerConfig
from src.detector import Detection, compute_iou
from src.geometry import CalibrationGeometry


class _BoxKalmanFilter:
    """6-state Kalman filter [cx_bottom, cy_bottom, w, h, vx, vy] in pixel space."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        x1, y1, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)
        cy = float(y2)
        w = max(2.0, x2 - x1)
        h = max(2.0, y2 - y1)

        self.x = np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 50.0, 50.0, 400.0, 400.0])
        self.H = np.eye(4, 6, dtype=np.float64)
        self.R = np.diag([9.0, 9.0, 16.0, 16.0])

    def predict(self, dt: float, is_belt_stopped: bool, vel_damping_stopped: float) -> None:
        if is_belt_stopped:
            self.x[4] *= vel_damping_stopped
            self.x[5] *= vel_damping_stopped

        step = 0.0 if (is_belt_stopped and vel_damping_stopped == 0.0) else min(max(dt, 1e-3), 0.25)
        F = np.eye(6, dtype=np.float64)
        F[0, 4] = step
        F[1, 5] = step

        q_pos = 1.0 if is_belt_stopped else 4.0
        q_vel = 2.0 if is_belt_stopped else 40.0
        Q = np.diag([q_pos, q_pos, 2.0, 2.0, q_vel, q_vel])

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])

    def update(self, bbox: tuple[float, float, float, float]) -> None:
        x1, y1, x2, y2 = bbox
        z = np.array([0.5 * (x1 + x2), float(y2), max(2.0, x2 - x1), max(2.0, y2 - y1)])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ self.H
        self.P = I_KH @ self.P
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.x[0], self.x[1], self.x[2], self.x[3]
        return (float(cx - 0.5 * w), float(cy - h), float(cx + 0.5 * w), float(cy))


@dataclass
class Track:
    track_id: int
    kf: _BoxKalmanFilter
    bbox: tuple[float, float, float, float]
    contact_px: tuple[float, float]
    contact_cm: tuple[float, float]
    confidence: float
    source: str
    class_votes: Counter = field(default_factory=Counter)
    display_class: str = "object"
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    effective_missed: float = 0.0
    history_cm: deque = field(default_factory=lambda: deque(maxlen=16))
    trail_px: deque = field(default_factory=lambda: deque(maxlen=25))
    min_x_cm: float = 0.0
    max_x_cm: float = 0.0
    entered_upstream: bool = False
    entry_side: int = 0
    counted: bool = False
    speed_cms: float = 0.0
    velocity_cms: float = 0.0
    is_stopped: bool = True
    matched_this_frame: bool = True

    @property
    def total_travel_cm(self) -> float:
        return max(0.0, self.max_x_cm - self.min_x_cm)


class BeltTracker:
    """Class-agnostic tracker with Kalman stop-freeze and extended stop retention."""

    def __init__(
        self,
        cfg: TrackerConfig,
        geometry: CalibrationGeometry,
        speed_window: int = 8,
        trail_length: int = 20,
    ) -> None:
        self.cfg = cfg
        self.geometry = geometry
        self.speed_window = max(3, int(speed_window))
        self.trail_length = max(2, int(trail_length))
        self._next_id = 1
        self.tracks: list[Track] = []

    def _create_track(self, det: Detection, timestamp_s: float) -> Track:
        tid = self._next_id
        self._next_id += 1
        kf = _BoxKalmanFilter(det.bbox)
        hist: deque = deque(maxlen=self.speed_window)
        hist.append((timestamp_s, det.contact_cm[0], det.contact_cm[1]))

        trail: deque = deque(maxlen=self.trail_length)
        trail.append((int(round(det.contact_px[0])), int(round(det.contact_px[1]))))

        votes: Counter = Counter()
        votes[det.class_name] += 1

        return Track(
            track_id=tid,
            kf=kf,
            bbox=det.bbox,
            contact_px=det.contact_px,
            contact_cm=det.contact_cm,
            confidence=det.confidence,
            source=det.source,
            class_votes=votes,
            display_class=det.class_name,
            min_x_cm=det.contact_cm[0],
            max_x_cm=det.contact_cm[0],
            history_cm=hist,
            trail_px=trail,
        )

    def predict_only(self, dt: float, is_belt_stopped: bool) -> list[Track]:
        """Advance tracks during skipped detection frames (when detect_every_n > 1)."""
        for trk in self.tracks:
            trk.kf.predict(dt, is_belt_stopped, self.cfg.vel_damping_stopped)
            trk.bbox = trk.kf.bbox
            trk.contact_px = self.geometry.bbox_contact_px(trk.bbox)
            trk.contact_cm = self.geometry.bbox_contact_cm(trk.bbox)
            trk.age += 1
            trk.matched_this_frame = False
        return self.tracks

    def update(
        self,
        detections: list[Detection],
        dt: float,
        timestamp_s: float,
        is_belt_stopped: bool = False,
    ) -> list[Track]:
        """Associate detections class-agnostically and manage belt-aware retention."""
        for trk in self.tracks:
            trk.kf.predict(dt, is_belt_stopped, self.cfg.vel_damping_stopped)
            trk.bbox = trk.kf.bbox
            trk.contact_px = self.geometry.bbox_contact_px(trk.bbox)
            trk.contact_cm = self.geometry.bbox_contact_cm(trk.bbox)
            trk.age += 1
            trk.matched_this_frame = False

        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_dets = list(range(len(detections)))
        matches: list[tuple[int, int]] = []

        if self.tracks and detections:
            n_t = len(self.tracks)
            n_d = len(detections)
            cost_matrix = np.full((n_t, n_d), 1e6, dtype=np.float64)

            for ti, trk in enumerate(self.tracks):
                tx_cm, ty_cm = trk.contact_cm
                for di, det in enumerate(detections):
                    dx_cm, dy_cm = det.contact_cm
                    dist_cm = math.hypot(dx_cm - tx_cm, dy_cm - ty_cm)
                    if dist_cm > self.cfg.max_match_dist_cm:
                        continue
                    iou = compute_iou(trk.bbox, det.bbox)
                    if iou < self.cfg.min_iou_for_match and dist_cm > 0.5 * self.cfg.max_match_dist_cm:
                        continue
                    norm_dist = min(1.0, dist_cm / max(self.cfg.max_match_dist_cm, 1e-3))
                    cost_matrix[ti, di] = (
                        self.cfg.iou_weight * (1.0 - iou) + self.cfg.dist_weight * norm_dist
                    )

            row_idx, col_idx = linear_sum_assignment(cost_matrix)
            matched_t = set()
            matched_d = set()
            for r, c in zip(row_idx, col_idx):
                if cost_matrix[r, c] < 1e5:
                    matches.append((int(r), int(c)))
                    matched_t.add(int(r))
                    matched_d.add(int(c))

            unmatched_tracks = [i for i in range(n_t) if i not in matched_t]
            unmatched_dets = [j for j in range(n_d) if j not in matched_d]

        # Update matched tracks
        for ti, di in matches:
            trk = self.tracks[ti]
            det = detections[di]
            trk.kf.update(det.bbox)
            trk.bbox = trk.kf.bbox
            trk.contact_px = det.contact_px
            trk.contact_cm = det.contact_cm
            trk.confidence = det.confidence
            trk.source = det.source
            trk.hits += 1
            trk.time_since_update = 0
            trk.effective_missed = 0.0
            trk.matched_this_frame = True

            # Majority vote class label (immune to single-frame flicker)
            if det.class_name != "part" or not trk.class_votes:
                trk.class_votes[det.class_name] += 1
            trk.display_class = trk.class_votes.most_common(1)[0][0]

            trk.min_x_cm = min(trk.min_x_cm, det.contact_cm[0])
            trk.max_x_cm = max(trk.max_x_cm, det.contact_cm[0])
            trk.history_cm.append((timestamp_s, det.contact_cm[0], det.contact_cm[1]))
            trk.trail_px.append(
                (int(round(det.contact_px[0])), int(round(det.contact_px[1])))
            )

        # Fractional miss penalty when stopped avoids sudden purge when belt resumes
        miss_increment = (
            float(self.cfg.max_age_moving) / max(1.0, float(self.cfg.max_age_stopped))
            if is_belt_stopped
            else 1.0
        )
        for ti in unmatched_tracks:
            trk = self.tracks[ti]
            trk.time_since_update += 1
            trk.effective_missed += miss_increment

        # Spawn tracks for unmatched detections
        for di in unmatched_dets:
            self.tracks.append(self._create_track(detections[di], timestamp_s))

        # Prune expired tracks
        self.tracks = [
            trk
            for trk in self.tracks
            if trk.effective_missed <= float(self.cfg.max_age_moving)
        ]
        return self.tracks
