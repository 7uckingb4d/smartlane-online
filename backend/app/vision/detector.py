from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Any, TypedDict

import numpy as np
from loguru import logger
import torch
import torch.nn.functional as torch_functional
from ultralytics import YOLO


class DetectorConfig(TypedDict):
    model_path: str
    reid_model_path: str
    confidence: float
    iou: float
    image_size: int
    device: str
    classes: list[int] | None
    inference_fps: float


def _positive_float(name: str, default: float, maximum: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a number.") from error
    if not 0 < parsed <= maximum:
        raise RuntimeError(f"{name} must be greater than 0 and at most {maximum}.")
    return parsed


def _positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a whole number.") from error
    if parsed <= 0:
        raise RuntimeError(f"{name} must be greater than 0.")
    return parsed


def _unit_interval_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a number.") from error
    if not 0 <= parsed <= 1:
        raise RuntimeError(f"{name} must be between 0 and 1.")
    return parsed


def get_detector_config() -> DetectorConfig:
    model_path_value = os.getenv("VISION_MODEL_PATH")
    if not model_path_value or not model_path_value.strip():
        raise RuntimeError(
            "VISION_MODEL_PATH is required and must point to a model file."
        )
    model_path = model_path_value.strip()
    reid_model_path_value = os.getenv("VISION_REID_MODEL_PATH")
    reid_model_path = (
        reid_model_path_value.strip()
        if reid_model_path_value is not None
        else str(
            Path(__file__).resolve().parents[2]
            / "models_weights"
            / "yolo26n.pt"
        )
    )
    if not reid_model_path:
        raise RuntimeError(
            "VISION_REID_MODEL_PATH cannot be blank when it is configured."
        )
    device_value = os.getenv("VISION_MODEL_DEVICE")
    device = device_value.strip() if device_value and device_value.strip() else "cpu"
    classes_value = os.getenv("VISION_MODEL_CLASSES")
    classes: list[int] | None = None
    if classes_value and classes_value.strip():
        class_values = [value.strip() for value in classes_value.split(",")]
        if any(not value for value in class_values):
            raise RuntimeError(
                "VISION_MODEL_CLASSES must be comma-separated class IDs."
            )
        try:
            classes = [int(value) for value in class_values]
        except ValueError as error:
            raise RuntimeError(
                "VISION_MODEL_CLASSES must be comma-separated class IDs."
            ) from error
        if any(class_id < 0 for class_id in classes):
            raise RuntimeError("VISION_MODEL_CLASSES cannot contain negative IDs.")
        if len(set(classes)) != len(classes):
            raise RuntimeError("VISION_MODEL_CLASSES cannot contain duplicate IDs.")

    return {
        "model_path": model_path,
        "reid_model_path": reid_model_path,
        "confidence": _unit_interval_float("VISION_CONFIDENCE_THRESHOLD", 0.1),
        "iou": _unit_interval_float("VISION_IOU_THRESHOLD", 0.5),
        "image_size": _positive_int("VISION_MODEL_IMAGE_SIZE", 640),
        "device": device,
        "classes": classes,
        "inference_fps": _positive_float("VISION_INFERENCE_FPS", 10.0, 120.0),
    }


class _PretrainedCropEncoder:
    def __init__(
        self,
        model_path: Path,
        device: str,
        *,
        image_size: int = 224,
    ) -> None:
        self.image_size = image_size
        self.device = device
        self.model: YOLO | None = None
        self.encoder: Any | None = None
        if model_path.suffix.casefold() == ".pt":
            model = YOLO(str(model_path))
            model.embed(
                torch.zeros((1, 3, image_size, image_size)),
                imgsz=image_size,
                device=device,
                verbose=False,
                save=False,
            )
            self.model = model
        else:
            from ultralytics.trackers.utils.reid import ReID

            self.encoder = ReID(
                str(model_path),
                imgsz=image_size,
                device=device,
            )

    def encode(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> list[np.ndarray | None]:
        if self.encoder is not None:
            boxes_xywh = np.asarray(
                [
                    [
                        (detection["bbox"]["x1"] + detection["bbox"]["x2"]) / 2,
                        (detection["bbox"]["y1"] + detection["bbox"]["y2"]) / 2,
                        detection["bbox"]["x2"] - detection["bbox"]["x1"],
                        detection["bbox"]["y2"] - detection["bbox"]["y1"],
                    ]
                    for detection in detections
                ],
                dtype=np.float32,
            )
            encoded = self.encoder(frame, boxes_xywh)
            if len(encoded) != len(detections):
                raise RuntimeError(
                    "The Re-ID encoder returned an unexpected embedding count."
                )
            return [
                (
                    np.asarray(embedding, dtype=np.float32).reshape(-1)
                    if embedding is not None
                    else None
                )
                for embedding in encoded
            ]

        from ultralytics.utils.plotting import save_one_box

        crops: list[np.ndarray] = []
        valid_positions: list[int] = []
        for index, detection in enumerate(detections):
            bbox = detection["bbox"]
            crop = save_one_box(
                (
                    bbox["x1"],
                    bbox["y1"],
                    bbox["x2"],
                    bbox["y2"],
                ),
                frame,
                save=False,
                BGR=True,
            )
            if crop.size:
                crops.append(crop)
                valid_positions.append(index)

        embeddings: list[np.ndarray | None] = [None] * len(detections)
        if not crops:
            return embeddings

        if self.model is not None:
            batch = torch.stack(
                [
                    torch_functional.interpolate(
                        torch.from_numpy(
                            np.ascontiguousarray(crop[..., ::-1])
                        )
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .float()
                        .div_(255.0),
                        size=(self.image_size, self.image_size),
                        mode="bilinear",
                        align_corners=False,
                    )[0]
                    for crop in crops
                ]
            )
            features = self.model.embed(
                batch,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
                save=False,
            )
            if len(features) != len(valid_positions):
                raise RuntimeError(
                    "The Re-ID encoder returned an unexpected embedding count."
                )
            for position, feature in zip(valid_positions, features):
                embeddings[position] = feature.detach().cpu().numpy().reshape(-1)
            return embeddings

        raise RuntimeError("The configured Re-ID encoder is not loaded.")


class YOLODetector:
    def __init__(
        self,
        model_path: str | Path,
        *,
        confidence: float = 0.1,
        iou: float = 0.5,
        image_size: int = 640,
        device: str = "cpu",
        classes: list[int] | None = None,
        reid_model_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = device
        self.classes = classes
        self.reid_model_path = (
            Path(reid_model_path).resolve()
            if reid_model_path is not None
            else None
        )
        self.model: YOLO | None = None  # initialized in warmup()
        self.reid_encoder: _PretrainedCropEncoder | None = None
        self._lock = Lock()

    def warmup(self) -> None:
        if self.model is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YOLO weights were not found: {self.model_path}"
            )

        model = YOLO(str(self.model_path))
        frame = np.zeros(
            (self.image_size, self.image_size, 3),
            dtype=np.uint8,
        )
        model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            dnn=False,
            classes=self.classes,
            verbose=False,
        )
        reid_encoder = None
        if self.reid_model_path is not None:
            if not self.reid_model_path.is_file():
                raise FileNotFoundError(
                    "Re-ID weights were not found: "
                    f"{self.reid_model_path}"
                )
            reid_encoder = _PretrainedCropEncoder(
                self.reid_model_path,
                self.device,
            )
        self.model = model
        self.reid_encoder = reid_encoder
        logger.info(
            "Loaded YOLO model {} on {}",
            self.model_path,
            self.device,
        )
        logger.info(f"Model configuration set: confidence = {self.confidence}")
        logger.info(f"Model configuration set: iou = {self.iou}")
        logger.info(f"Model configuration set: image_size = {self.image_size}")
        logger.info(f"Model configuration set: device = {self.device}")
        logger.info(f"Model configuration set: classes = {self.classes}")

    def predict(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array.")
        if frame.ndim != 3 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise ValueError("Frame must have non-empty height and width.")

        with self._lock:
            if self.model is None:
                raise RuntimeError("Detector is not loaded. Call warmup() first.")
            results = self.model.predict(
                source=frame,
                conf=self.confidence,
                iou=self.iou,
                imgsz=self.image_size,
                device=self.device,
                dnn=False,
                classes=self.classes,
                verbose=False,
            )

            if not results:
                return []

            detections: list[dict[str, Any]] = []
            result = results[0]

            if result.boxes is None:
                return detections

            boxes = result.boxes.xyxy.cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            class_ids = result.boxes.cls.cpu().tolist()

            for box, confidence, class_id in zip(
                boxes,
                confidences,
                class_ids,
            ):
                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_name": result.names[int(class_id)],
                        "confidence": float(confidence),
                        "bbox": {
                            "x1": float(box[0]),
                            "y1": float(box[1]),
                            "x2": float(box[2]),
                            "y2": float(box[3]),
                        },
                    }
                )

            return detections

    def embed_detections(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> list[np.ndarray | None]:
        with self._lock:
            if self.model is None:
                raise RuntimeError("Detector is not loaded. Call warmup() first.")
            if self.reid_encoder is None:
                return [None] * len(detections)
            return self.reid_encoder.encode(frame, detections)

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.model is not None,
            "model_path": str(self.model_path),
            "device": self.device,
            "confidence": self.confidence,
            "iou": self.iou,
            "image_size": self.image_size,
            "classes": self.classes,
            "reid_model_path": (
                str(self.reid_model_path)
                if self.reid_model_path is not None
                else None
            ),
            "reid_loaded": self.reid_encoder is not None,
        }

    def unload(self) -> None:
        with self._lock:
            self.model = None
            self.reid_encoder = None
        logger.info("YOLO detector unloaded")