"""
Tác dụng của file: Pipeline xử lý thị giác máy tính thời gian thực bằng OpenCV + YOLOv8 (Ultralytics).
- Đọc luồng khung hình từ Webcam thật / file video, hoặc tự động chuyển sang luồng mô phỏng khi không có camera.
- Chạy nhận diện đối tượng bằng YOLOv8n (nhẹ, tối ưu cho thiết bị biên AIoT).
- Vẽ khung bounding box, vùng giám sát ROI, thông số FPS/Latency và mã hóa JPEG để stream MJPEG.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from app.analytics import DetectionRecord, check_boxes_in_roi
from app.config import VisionConfig

try:
    import cv2  # type: ignore[import-not-found]

    CV2_AVAILABLE = True
except ModuleNotFoundError:
    cv2 = None  # type: ignore[assignment]
    CV2_AVAILABLE = False

try:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    YOLO_AVAILABLE = True
except ModuleNotFoundError:
    YOLO = None  # type: ignore[assignment]
    YOLO_AVAILABLE = False


class EdgeVisionEngine:
    """Bộ xử lý nhận diện đối tượng & vẽ trực quan trên từng khung hình camera."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        self._cap: Any = None
        self._model: Any = None
        self._using_demo_feed = False
        self._frame_id = 0
        self._init_source()
        self._init_model()

    @property
    def mode_label(self) -> str:
        cam_mode = "Synthetic Demo Feed" if self._using_demo_feed else f"Camera ({self.config.video_source})"
        ai_mode = f"YOLOv8 ({self.config.model_name})" if self._model is not None else "Simulated Detector"
        return f"{cam_mode} · {ai_mode}"

    def _init_source(self) -> None:
        if not CV2_AVAILABLE or self.config.video_source.lower() == "demo":
            self._using_demo_feed = True
            return
        src: int | str = int(self.config.video_source) if self.config.video_source.isdigit() else self.config.video_source
        cap = cv2.VideoCapture(src)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
            self._cap = cap
            self._using_demo_feed = False
        else:
            self._using_demo_feed = True

    def _init_model(self) -> None:
        if YOLO_AVAILABLE and not self._using_demo_feed:
            try:
                self._model = YOLO(self.config.model_name)
            except Exception:
                self._model = None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # Sinh khung hình mô phỏng + đối tượng di chuyển khi chạy demo không cắm webcam
    def _generate_demo_frame(self) -> tuple[np.ndarray, list[tuple[str, float, tuple[int, int, int, int]]]]:
        w, h = self.config.frame_width, self.config.frame_height
        frame = np.full((h, w, 3), (22, 18, 15), dtype=np.uint8)
        t = self._frame_id * 0.08

        # Tạo 2 đối tượng di chuyển qua lại vào/ra vùng ROI để kiểm chứng cảnh báo trực quan
        cx1 = int(w * (0.5 + 0.34 * math.sin(t)))
        cy1 = int(h * 0.52)
        cx2 = int(w * (0.5 + 0.25 * math.cos(t * 0.7)))
        cy2 = int(h * 0.42)

        raw_dets = [
            ("person", 0.89, (cx1 - 45, cy1 - 85, cx1 + 45, cy1 + 85)),
            ("laptop", 0.78, (cx2 - 55, cy2 - 35, cx2 + 55, cy2 + 35)),
        ]

        if CV2_AVAILABLE:
            # Vẽ lưới nền kiểu camera giám sát công nghiệp
            for gx in range(0, w, 64):
                cv2.line(frame, (gx, 0), (gx, h), (35, 30, 26), 1)
            for gy in range(0, h, 64):
                cv2.line(frame, (0, gy), (w, gy), (35, 30, 26), 1)
            for label, _, (x1, y1, x2, y2) in raw_dets:
                fill = (55, 80, 120) if label == "person" else (90, 75, 45)
                cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
        return frame, raw_dets

    def _detect_with_yolo(self, frame: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        results = self._model.predict(
            source=frame,
            conf=self.config.confidence_threshold,
            verbose=False,
        )
        parsed: list[tuple[str, float, tuple[int, int, int, int]]] = []
        allowed = set(self.config.target_classes)
        for res in results:
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls[0])
                label = str(names.get(cls_id, cls_id))
                if allowed and label not in allowed:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                parsed.append((label, conf, (x1, y1, x2, y2)))
        return parsed

    # Chạy trọn vẹn 1 chu kỳ: đọc frame -> phát hiện đối tượng -> tính ROI bằng NumPy -> vẽ khung chú thích
    def process_next_frame(self) -> tuple[int, bytes, list[DetectionRecord], float]:
        self._frame_id += 1
        t0 = time.perf_counter()

        if not self._using_demo_feed and self._cap is not None and CV2_AVAILABLE:
            ok, frame = self._cap.read()
            if not ok:
                self._using_demo_feed = True
                frame, raw_dets = self._generate_demo_frame()
            else:
                frame = cv2.resize(frame, (self.config.frame_width, self.config.frame_height))
                raw_dets = self._detect_with_yolo(frame) if self._model is not None else []
        else:
            frame, raw_dets = self._generate_demo_frame()
            raw_dets = [d for d in raw_dets if d[1] >= self.config.confidence_threshold]

        h, w = frame.shape[:2]
        boxes_arr = np.asarray([d[2] for d in raw_dets], dtype=np.float64) if raw_dets else np.empty((0, 4))
        in_roi_flags = check_boxes_in_roi(boxes_arr, w, h, self.config.roi_box)

        detections = [
            DetectionRecord(label=label, confidence=conf, bbox=bbox, in_roi=bool(in_roi))
            for (label, conf, bbox), in_roi in zip(raw_dets, in_roi_flags)
        ]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        jpeg_bytes = self._annotate_and_encode(frame, detections, latency_ms)
        return self._frame_id, jpeg_bytes, detections, latency_ms

    def _annotate_and_encode(
        self,
        frame: np.ndarray,
        detections: list[DetectionRecord],
        latency_ms: float,
    ) -> bytes:
        if not CV2_AVAILABLE:
            return b""

        h, w = frame.shape[:2]
        rx1 = int(self.config.roi_box[0] * w)
        ry1 = int(self.config.roi_box[1] * h)
        rx2 = int(self.config.roi_box[2] * w)
        ry2 = int(self.config.roi_box[3] * h)

        has_intrusion = any(d.in_roi for d in detections)
        roi_color = (68, 68, 239) if has_intrusion else (11, 158, 245)  # BGR: đỏ khi xâm nhập, amber khi an toàn
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), roi_color, 2)
        cv2.putText(
            frame,
            "ROI ALERT" if has_intrusion else "MONITORED ROI",
            (rx1 + 8, max(ry1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            roi_color,
            2,
        )

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = (68, 68, 239) if det.in_roi else (153, 211, 52)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            tag = f"{det.label} {det.confidence:.2f}"
            cv2.putText(
                frame,
                tag,
                (x1, max(y1 - 6, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        cv2.putText(
            frame,
            f"Frame #{self._frame_id} | {latency_ms:.1f} ms | {self.mode_label}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (235, 240, 245),
            1,
        )
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return bytes(buf) if ok else b""
