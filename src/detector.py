"""ONNX Runtime CPU detector (YOLO26n NMS-free + YOLOv8/11 raw-head fallback + ROI contour fallback)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import time

import cv2
import numpy as np
import onnxruntime as ort

from src.config import ContourFallbackConfig, FilteringConfig, ModelConfig
from src.geometry import CalibrationGeometry

# Standard 80-class COCO label table used when ONNX model metadata omits names.
COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    contact_px: tuple[float, float]
    contact_cm: tuple[float, float]
    source: str = "yolo"


@dataclass
class DetectorResult:
    detections: list[Detection]
    occluder_boxes: list[tuple[float, float, float, float]]
    inference_ms: float


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _letterbox(
    img: np.ndarray, new_shape: int, color: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while keeping aspect ratio (Ultralytics-compatible)."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_unpad_w = int(round(w * scale))
    new_unpad_h = int(round(h * scale))
    dw = (new_shape - new_unpad_w) / 2.0
    dh = (new_shape - new_unpad_h) / 2.0

    if (w, h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(img, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (dw, dh)


class EdgeDetector:
    """Lightweight CPU-only ONNX detector with optional warped-ROI contour fallback."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        filter_cfg: FilteringConfig,
        contour_cfg: ContourFallbackConfig,
        geometry: CalibrationGeometry,
    ) -> None:
        self.model_cfg = model_cfg
        self.filter_cfg = filter_cfg
        self.contour_cfg = contour_cfg
        self.geometry = geometry

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(model_cfg.intra_op_num_threads))
        sess_opts.inter_op_num_threads = max(1, int(model_cfg.inter_op_num_threads))
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_cfg.onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.imgsz = self._resolve_imgsz(model_cfg.imgsz)
        self.class_names = self._load_class_names()

        self._occluder_ids = set(filter_cfg.occluder_classes)
        self._excluded_ids = set(filter_cfg.excluded_classes)
        self._allowed_ids = set(filter_cfg.allowed_classes)

        # Pre-allocate reusable NCHW buffer
        self._blob_buf = np.empty((1, 3, self.imgsz, self.imgsz), dtype=np.float32)

    def _resolve_imgsz(self, fallback_imgsz: int) -> int:
        shape = self.input_meta.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            return int(shape[2])
        return int(fallback_imgsz)

    def _load_class_names(self) -> dict[int, str]:
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw_names = meta.get("names")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
                if isinstance(parsed, (list, tuple)):
                    return {idx: str(name) for idx, name in enumerate(parsed)}
            except (ValueError, SyntaxError):
                pass
        return {idx: name for idx, name in enumerate(COCO_CLASSES)}

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        padded, scale, (dw, dh) = _letterbox(frame_bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
        self._blob_buf[0] = chw
        return self._blob_buf, scale, (dw, dh)

    def _decode_outputs(
        self,
        raw_output: np.ndarray,
        scale: float,
        pad: tuple[float, float],
        orig_w: int,
        orig_h: int,
    ) -> list[tuple[tuple[float, float, float, float], float, int]]:
        """Decode either end-to-end (1, N, 6) or raw multi-class (1, 4+C, N) tensors."""
        dw, dh = pad
        out = np.squeeze(raw_output, axis=0) if raw_output.ndim == 3 else raw_output
        if out.ndim != 2:
            return []

        results: list[tuple[tuple[float, float, float, float], float, int]] = []
        conf_th = self.model_cfg.conf_threshold

        # Schema A: YOLO26n native NMS-free end-to-end head -> (N, 6): [x1, y1, x2, y2, conf, cls]
        if out.shape[1] == 6:
            valid = out[out[:, 4] >= conf_th]
            if len(valid) == 0:
                return results
            # Sort by confidence desc and suppress rare near-identical duplicate anchor boxes (IoU > 0.65)
            # without touching adjacent/touching objects (typically IoU <= 0.25).
            order = np.argsort(-valid[:, 4])
            kept: list[tuple[tuple[float, float, float, float], float, int]] = []
            for row in valid[order]:
                x1, y1, x2, y2, score, cls_f = row
                bx1 = float(np.clip((x1 - dw) / scale, 0.0, orig_w - 1.0))
                by1 = float(np.clip((y1 - dh) / scale, 0.0, orig_h - 1.0))
                bx2 = float(np.clip((x2 - dw) / scale, 0.0, orig_w - 1.0))
                by2 = float(np.clip((y2 - dh) / scale, 0.0, orig_h - 1.0))
                if bx2 <= bx1 + 1.0 or by2 <= by1 + 1.0:
                    continue
                cand = (bx1, by1, bx2, by2)
                if any(compute_iou(cand, prev_box) > 0.65 for prev_box, _, _ in kept):
                    continue
                kept.append((cand, float(score), int(round(cls_f))))
            return kept

        # Schema B: Raw YOLO11n / YOLOv8n head -> (4+C, N) or (N, 4+C)
        preds = out.T if out.shape[0] < out.shape[1] else out
        if preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(preds)), cls_ids]
        mask = scores >= conf_th
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        cls_ids = cls_ids[mask]

        cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - 0.5 * w - dw) / scale
        y1 = (cy - 0.5 * h - dh) / scale
        bw = w / scale
        bh = h / scale

        nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            scores.tolist(),
            conf_th,
            self.model_cfg.iou_threshold,
        )
        if len(indices) == 0:
            return []

        for idx in np.asarray(indices).flatten():
            bx1 = float(np.clip(x1[idx], 0.0, orig_w - 1.0))
            by1 = float(np.clip(y1[idx], 0.0, orig_h - 1.0))
            bx2 = float(np.clip(x1[idx] + bw[idx], 0.0, orig_w - 1.0))
            by2 = float(np.clip(y1[idx] + bh[idx], 0.0, orig_h - 1.0))
            if bx2 > bx1 + 1.0 and by2 > by1 + 1.0:
                results.append(((bx1, by1, bx2, by2), float(scores[idx]), int(cls_ids[idx])))
        return results

    def _detect_contour_fallback(
        self,
        warped_bgr: np.ndarray,
        occupied_boxes_px: list[tuple[float, float, float, float]],
    ) -> list[Detection]:
        """Detect non-COCO compact foreground parts inside the warped Belt ROI."""
        cfg = self.contour_cfg
        if not cfg.enabled:
            return []

        _, obj_mask_warp = self.geometry.build_warped_exclusion_and_valid_masks(
            occupied_boxes_px, pad_px=4
        )
        # Erode outer ROI border by 2 px so bilinear floor-tile edge blending never creates false contours
        static_mask = (
            cv2.erode(
                self.geometry.static_belt_mask,
                np.ones((5, 5), dtype=np.uint8),
                iterations=1,
            )
            > 0
        )
        bg_sample_mask = static_mask & (obj_mask_warp == 0)
        if int(np.count_nonzero(bg_sample_mask)) < 200:
            return []

        lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        bg_pixels = lab[bg_sample_mask]
        sample_bg = bg_pixels[::8] if len(bg_pixels) > 64 else bg_pixels
        med_lab = np.median(sample_bg, axis=0)
        delta_e = np.linalg.norm(lab - med_lab.reshape(1, 1, 3), axis=2)

        fg_mask = (
            (delta_e >= cfg.delta_e_threshold)
            & static_mask
            & (obj_mask_warp == 0)
        ).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        px_per_cm = self.geometry.warp_px_per_cm
        fallback_dets: list[Detection] = []

        for cnt in contours:
            area_px = cv2.contourArea(cnt)
            area_cm2 = area_px / (px_per_cm * px_per_cm)
            if area_cm2 < cfg.min_area_cm2 or area_cm2 > cfg.max_area_cm2:
                continue

            x_w, y_w, w_w, h_w = cv2.boundingRect(cnt)
            w_cm = w_w / px_per_cm
            h_cm = h_w / px_per_cm
            if w_cm < cfg.min_width_cm or h_cm < cfg.min_height_cm:
                continue

            aspect = max(w_cm / max(h_cm, 1e-4), h_cm / max(w_cm, 1e-4))
            if aspect > cfg.max_aspect_ratio:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area_px / hull_area if hull_area > 1e-4 else 0.0
            if solidity < cfg.min_solidity:
                continue

            bbox_px = self.geometry.warp_rect_to_image_bbox(x_w, y_w, w_w, h_w)
            if any(
                compute_iou(bbox_px, occ) > cfg.yolo_overlap_iou
                for occ in occupied_boxes_px
            ):
                continue

            contact_px = self.geometry.bbox_contact_px(bbox_px)
            if self.filter_cfg.require_contact_in_roi and not self.geometry.is_point_in_belt_roi_px(
                contact_px
            ):
                continue

            contact_cm = self.geometry.bbox_contact_cm(bbox_px)
            fallback_dets.append(
                Detection(
                    bbox=bbox_px,
                    confidence=cfg.min_confidence,
                    class_id=-1,
                    class_name="part",
                    contact_px=contact_px,
                    contact_cm=contact_cm,
                    source="contour",
                )
            )
        return fallback_dets

    def detect(
        self, frame_bgr: np.ndarray, warped_bgr: np.ndarray | None = None
    ) -> DetectorResult:
        """Run ONNX inference, apply open-class + ROI filtering, and run contour fallback."""
        orig_h, orig_w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        blob, scale, pad = self._preprocess(frame_bgr)
        outputs = self.session.run(None, {self.input_name: blob})
        raw_preds = self._decode_outputs(outputs[0], scale, pad, orig_w, orig_h)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[Detection] = []
        occluder_boxes: list[tuple[float, float, float, float]] = []

        for bbox, conf, cls_id in raw_preds:
            if cls_id in self._occluder_ids:
                occluder_boxes.append(bbox)
                continue
            if cls_id in self._excluded_ids:
                continue
            if self._allowed_ids and cls_id not in self._allowed_ids:
                continue

            contact_px = self.geometry.bbox_contact_px(bbox)
            if self.filter_cfg.require_contact_in_roi and not self.geometry.is_point_in_belt_roi_px(
                contact_px
            ):
                continue

            w_cm, h_cm, area_cm2 = self.geometry.bbox_metric_footprint(bbox)
            if area_cm2 < self.filter_cfg.min_area_cm2 or area_cm2 > self.filter_cfg.max_area_cm2:
                continue
            if min(w_cm, h_cm) < self.filter_cfg.min_dim_cm or max(w_cm, h_cm) > self.filter_cfg.max_dim_cm:
                continue

            contact_cm = self.geometry.bbox_contact_cm(bbox)
            cls_name = self.class_names.get(cls_id, f"cls_{cls_id}")
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                    contact_px=contact_px,
                    contact_cm=contact_cm,
                    source="yolo",
                )
            )
            occluder_boxes.append(bbox)

        if warped_bgr is not None and self.contour_cfg.enabled:
            contour_dets = self._detect_contour_fallback(warped_bgr, occluder_boxes)
            for det in contour_dets:
                detections.append(det)
                occluder_boxes.append(det.bbox)

        return DetectorResult(
            detections=detections,
            occluder_boxes=occluder_boxes,
            inference_ms=inference_ms,
        )
