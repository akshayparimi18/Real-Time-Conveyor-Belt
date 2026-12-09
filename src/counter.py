"""Upstream-confirmed hysteresis virtual line counter (prevents stop/jitter double-counting)."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import CounterConfig
from src.tracker import Track


@dataclass
class CrossingEvent:
    track_id: int
    class_name: str
    timestamp_s: float
    speed_cms: float
    total_count: int


@dataclass
class CountingResult:
    total_count: int
    new_events: list[CrossingEvent]


class LineCounter:
    """Directional virtual counting gate in calibrated metric coordinates (cm)."""

    def __init__(
        self,
        cfg: CounterConfig,
        line_x_cm: float,
        hysteresis_cm: float,
        min_hits: int = 3,
    ) -> None:
        self.cfg = cfg
        self.line_x_cm = float(line_x_cm)
        self.hysteresis_cm = max(0.2, float(hysteresis_cm))
        self.min_hits = int(min_hits)

        self.total_count: int = 0
        self.counted_ids: set[int] = set()

    def update(self, tracks: list[Track], timestamp_s: float) -> CountingResult:
        new_events: list[CrossingEvent] = []
        entry_x = self.line_x_cm - self.hysteresis_cm
        exit_x = self.line_x_cm + self.hysteresis_cm
        direction = self.cfg.direction

        for trk in tracks:
            x_cm = trk.contact_cm[0]

            if direction == "positive_x":
                if x_cm <= entry_x:
                    trk.entered_upstream = True
                can_count = (
                    trk.track_id not in self.counted_ids
                    and trk.hits >= self.min_hits
                    and trk.total_travel_cm >= self.cfg.min_travel_cm
                    and (not self.cfg.require_upstream_visit or trk.entered_upstream)
                    and x_cm >= exit_x
                )
            elif direction == "negative_x":
                if x_cm >= exit_x:
                    trk.entered_upstream = True
                can_count = (
                    trk.track_id not in self.counted_ids
                    and trk.hits >= self.min_hits
                    and trk.total_travel_cm >= self.cfg.min_travel_cm
                    and (not self.cfg.require_upstream_visit or trk.entered_upstream)
                    and x_cm <= entry_x
                )
            else:  # "both"
                if trk.entry_side == 0:
                    if x_cm <= entry_x:
                        trk.entry_side = -1
                    elif x_cm >= exit_x:
                        trk.entry_side = 1
                crossed_pos = trk.entry_side == -1 and x_cm >= exit_x
                crossed_neg = trk.entry_side == 1 and x_cm <= entry_x
                can_count = (
                    trk.track_id not in self.counted_ids
                    and trk.hits >= self.min_hits
                    and trk.total_travel_cm >= self.cfg.min_travel_cm
                    and (crossed_pos or crossed_neg)
                )

            if can_count:
                self.counted_ids.add(trk.track_id)
                trk.counted = True
                self.total_count += 1
                new_events.append(
                    CrossingEvent(
                        track_id=trk.track_id,
                        class_name=trk.display_class,
                        timestamp_s=timestamp_s,
                        speed_cms=trk.speed_cms,
                        total_count=self.total_count,
                    )
                )

        return CountingResult(total_count=self.total_count, new_events=new_events)
