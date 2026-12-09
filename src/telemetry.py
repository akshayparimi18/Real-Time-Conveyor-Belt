"""Optional CSV logging for per-frame telemetry and object crossing events."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TextIO

from src.belt_speed import BeltSpeedResult
from src.counter import CrossingEvent
from src.tracker import Track


class TelemetryLogger:
    """Writes optional per-frame metrics and crossing-event records to CSV."""

    def __init__(
        self, frame_csv_path: str = "", events_csv_path: str = ""
    ) -> None:
        self._frame_fh: TextIO | None = None
        self._frame_writer: csv.writer | None = None
        self._event_fh: TextIO | None = None
        self._event_writer: csv.writer | None = None

        if frame_csv_path:
            p = Path(frame_csv_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._frame_fh = p.open("w", newline="", encoding="utf-8")
            self._frame_writer = csv.writer(self._frame_fh)
            self._frame_writer.writerow(
                [
                    "frame_idx",
                    "timestamp_s",
                    "total_count",
                    "belt_speed_cms",
                    "belt_stopped",
                    "belt_conf",
                    "active_lanes",
                    "active_tracks",
                    "mean_object_speed_cms",
                    "inference_ms",
                    "fps",
                ]
            )

        if events_csv_path:
            p = Path(events_csv_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._event_fh = p.open("w", newline="", encoding="utf-8")
            self._event_writer = csv.writer(self._event_fh)
            self._event_writer.writerow(
                [
                    "total_count",
                    "track_id",
                    "class_name",
                    "timestamp_s",
                    "object_speed_cms",
                    "belt_speed_cms",
                ]
            )

    def log_frame(
        self,
        frame_idx: int,
        timestamp_s: float,
        total_count: int,
        belt_res: BeltSpeedResult,
        tracks: list[Track],
        inference_ms: float,
        fps: float,
    ) -> None:
        if self._frame_writer is None:
            return
        confirmed = [t for t in tracks if t.hits >= 2]
        mean_obj_speed = (
            sum(t.speed_cms for t in confirmed) / len(confirmed) if confirmed else 0.0
        )
        self._frame_writer.writerow(
            [
                frame_idx,
                f"{timestamp_s:.4f}",
                total_count,
                f"{belt_res.speed_cms:.2f}",
                int(belt_res.is_stopped),
                f"{belt_res.confidence:.3f}",
                belt_res.active_lanes,
                len(confirmed),
                f"{mean_obj_speed:.2f}",
                f"{inference_ms:.2f}",
                f"{fps:.1f}",
            ]
        )

    def log_events(
        self, events: list[CrossingEvent], belt_speed_cms: float
    ) -> None:
        if self._event_writer is None or not events:
            return
        for ev in events:
            self._event_writer.writerow(
                [
                    ev.total_count,
                    ev.track_id,
                    ev.class_name,
                    f"{ev.timestamp_s:.4f}",
                    f"{ev.speed_cms:.2f}",
                    f"{belt_speed_cms:.2f}",
                ]
            )

    def close(self) -> None:
        if self._frame_fh is not None:
            self._frame_fh.close()
            self._frame_fh = None
        if self._event_fh is not None:
            self._event_fh.close()
            self._event_fh = None
