"""Typed configuration and calibration loader for the conveyor belt monitor."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    onnx_path: str = "models/yolo26n.onnx"
    imgsz: int = 416
    conf_threshold: float = 0.22
    iou_threshold: float = 0.45
    intra_op_num_threads: int = 4
    inter_op_num_threads: int = 1
    detect_every_n: int = 1


@dataclass
class FilteringConfig:
    occluder_classes: list[int] = field(default_factory=lambda: [0])
    excluded_classes: list[int] = field(default_factory=lambda: [57, 59, 60, 72])
    allowed_classes: list[int] = field(default_factory=list)
    min_area_cm2: float = 6.0
    max_area_cm2: float = 900.0
    min_dim_cm: float = 1.8
    max_dim_cm: float = 45.0
    require_contact_in_roi: bool = True


@dataclass
class ContourFallbackConfig:
    enabled: bool = True
    min_confidence: float = 0.55
    delta_e_threshold: float = 18.0
    min_area_cm2: float = 7.0
    max_area_cm2: float = 450.0
    min_width_cm: float = 2.2
    min_height_cm: float = 2.2
    max_aspect_ratio: float = 2.8
    min_solidity: float = 0.48
    yolo_overlap_iou: float = 0.15


@dataclass
class CalibrationConfig:
    path: str = "calibration.json"
    preview_path: str = "calibration_preview.png"
    warp_px_per_cm: float = 6.0
    default_tile_width_cm: float = 30.0
    default_tile_height_cm: float = 30.0
    default_hysteresis_cm: float = 2.0


@dataclass
class TrackerConfig:
    iou_weight: float = 0.55
    dist_weight: float = 0.45
    max_match_dist_cm: float = 10.0
    min_iou_for_match: float = 0.05
    min_hits: int = 3
    max_age_moving: int = 15
    max_age_stopped: int = 90
    vel_damping_stopped: float = 0.0


@dataclass
class CounterConfig:
    direction: str = "positive_x"
    min_travel_cm: float = 3.0
    require_upstream_visit: bool = True


@dataclass
class ObjectSpeedConfig:
    window_frames: int = 8
    stop_threshold_cms: float = 0.8
    wake_threshold_cms: float = 1.2
    ema_alpha: float = 0.45
    max_plausible_cms: float = 120.0


@dataclass
class BeltSpeedConfig:
    backend: str = "ncc"
    mask_padding_px: int = 14
    num_lanes: int = 5
    max_displacement_cms: float = 60.0
    min_grad_energy: float = 25.0
    min_ncc_confidence: float = 0.42
    illumination_blur_ksize: int = 51
    lk_max_corners: int = 120
    lk_quality_level: float = 0.015
    lk_min_distance: int = 10
    lk_win_size: int = 21
    lk_max_dy_px: float = 2.5
    lk_min_inliers: int = 6
    window_frames: int = 5
    ema_alpha: float = 0.35
    stop_threshold_cms: float = 0.8
    wake_threshold_cms: float = 1.2
    hold_on_low_conf_frames: int = 4


@dataclass
class RuntimeConfig:
    source: str = "0"
    is_live: str | bool = "auto"
    fallback_fps: float = 30.0
    display: bool = True
    window_name: str = "Guardex AI - Conveyor Belt Monitor"
    save_video: str = ""
    save_csv: str = ""
    save_events_csv: str = ""
    trail_length: int = 20


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    filtering: FilteringConfig = field(default_factory=FilteringConfig)
    contour_fallback: ContourFallbackConfig = field(default_factory=ContourFallbackConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    counter: CounterConfig = field(default_factory=CounterConfig)
    object_speed: ObjectSpeedConfig = field(default_factory=ObjectSpeedConfig)
    belt_speed: BeltSpeedConfig = field(default_factory=BeltSpeedConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


@dataclass
class CalibrationData:
    image_width: int
    image_height: int
    tile_points_px: list[list[float]]
    tile_width_cm: float
    tile_height_cm: float
    belt_roi_px: list[list[float]]
    counting_line_cm: float
    hysteresis_cm: float
    homography_px_to_cm: list[list[float]]
    warp_px_per_cm: float = 6.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "tile_points_px": self.tile_points_px,
            "tile_width_cm": self.tile_width_cm,
            "tile_height_cm": self.tile_height_cm,
            "belt_roi_px": self.belt_roi_px,
            "counting_line_cm": self.counting_line_cm,
            "hysteresis_cm": self.hysteresis_cm,
            "homography_px_to_cm": self.homography_px_to_cm,
            "warp_px_per_cm": self.warp_px_per_cm,
        }


def _populate_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = {f_name for f_name in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """Load application configuration from YAML with dataclass defaults."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(
        model=_populate_dataclass(ModelConfig, raw.get("model")),
        filtering=_populate_dataclass(FilteringConfig, raw.get("filtering")),
        contour_fallback=_populate_dataclass(
            ContourFallbackConfig, raw.get("contour_fallback")
        ),
        calibration=_populate_dataclass(CalibrationConfig, raw.get("calibration")),
        tracker=_populate_dataclass(TrackerConfig, raw.get("tracker")),
        counter=_populate_dataclass(CounterConfig, raw.get("counter")),
        object_speed=_populate_dataclass(ObjectSpeedConfig, raw.get("object_speed")),
        belt_speed=_populate_dataclass(BeltSpeedConfig, raw.get("belt_speed")),
        runtime=_populate_dataclass(RuntimeConfig, raw.get("runtime")),
    )


def load_calibration(calib_path: str | Path) -> CalibrationData:
    """Load calibration metadata from calibration.json."""
    path = Path(calib_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {path}. Run calibrate.py first."
        )
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    return CalibrationData(
        image_width=int(raw["image_width"]),
        image_height=int(raw["image_height"]),
        tile_points_px=[[float(x), float(y)] for x, y in raw["tile_points_px"]],
        tile_width_cm=float(raw["tile_width_cm"]),
        tile_height_cm=float(raw["tile_height_cm"]),
        belt_roi_px=[[float(x), float(y)] for x, y in raw["belt_roi_px"]],
        counting_line_cm=float(raw["counting_line_cm"]),
        hysteresis_cm=float(raw["hysteresis_cm"]),
        homography_px_to_cm=[
            [float(v) for v in row] for row in raw["homography_px_to_cm"]
        ],
        warp_px_per_cm=float(raw.get("warp_px_per_cm", 6.0)),
    )


def save_calibration(calib: CalibrationData, calib_path: str | Path) -> None:
    """Persist calibration metadata cleanly as JSON."""
    path = Path(calib_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(calib.to_dict(), f, indent=2)
