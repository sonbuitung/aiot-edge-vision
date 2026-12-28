"""
Tác dụng của file: Pipeline xử lý thị giác máy tính thời gian thực bằng OpenCV + YOLOv8 + YuNet.
- Đọc luồng khung hình từ Webcam thật / file video, hoặc tự động chuyển sang luồng mô phỏng khi không có camera.
- Chạy nhận diện người & đối tượng bằng YOLOv8n (tự động tận dụng GPU CUDA nếu có).
- Chạy phát hiện khuôn mặt + 5 điểm mốc bằng OpenCV YuNet (`FaceDetectorYN`) để kiểm tra người phía sau
  có thực sự đang nhìn vào màn hình (chống báo nhầm người đi lướt qua).
- Vẽ khung chủ máy (OWNER), người nhìn lén (PEEKER!), hướng mặt, vùng ROI và mã hóa JPEG stream MJPEG.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from app.analytics import (
    DetectionRecord,
    FaceRecord,
    analyze_peeking_scene,
    check_boxes_in_roi,
    evaluate_face_orientation,
)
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
    """Bộ xử lý nhận diện đối tượng, phát hiện người nhìn lén & vẽ trực quan trên từng khung hình camera."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        self._cap: Any = None
        self._model: Any = None
        self._face_detector: Any = None
        self._using_demo_feed = False
        self._frame_id = 0
        self.last_faces: list[FaceRecord] = []
        self.last_peeking_analysis: dict[str, Any] = {
            "peekingDetected": False,
            "peekerCount": 0,
            "personCount": 0,
            "faceCount": 0,
            "facingFaceCount": 0,
        }
        self._init_source()
        self._init_model()
        self._init_face_detector()

    @property
    def face_detector_ready(self) -> bool:
        return self._face_detector is not None or self._using_demo_feed

    @property
    def mode_label(self) -> str:
        cam_mode = "Synthetic Demo Feed" if self._using_demo_feed else f"Camera ({self.config.video_source})"
        ai_mode = f"YOLOv8 ({self.config.model_name})" if self._model is not None else "Simulated Detector"
        face_mode = " + YuNet Face" if self._face_detector is not None else (" + Sim Face" if self._using_demo_feed else "")
        return f"{cam_mode} · {ai_mode}{face_mode}"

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

    def _init_face_detector(self) -> None:
        if self._using_demo_feed or not CV2_AVAILABLE or not hasattr(cv2, "FaceDetectorYN"):
            return
        model_path = Path(self.config.face_model_path)
        if not model_path.exists():
            return
        try:
            self._face_detector = cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                (self.config.frame_width, self.config.frame_height),
                self.config.face_score_threshold,
                0.3,
                5000,
            )
        except Exception:
            self._face_detector = None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # Sinh khung hình mô phỏng chủ máy + người phía sau ngó vào nhìn lén theo chu kỳ
    def _generate_demo_frame(
        self,
    ) -> tuple[np.ndarray, list[tuple[str, float, tuple[int, int, int, int]]], list[FaceRecord]]:
        w, h = self.config.frame_width, self.config.frame_height
        frame = np.full((h, w, 3), (22, 18, 15), dtype=np.uint8)
        t = self._frame_id * 0.06
        phase = self._frame_id % 160

        # Chủ máy ngồi gần trung tâm (bounding box lớn nhất)
        owner_cx, owner_cy = int(w * 0.42), int(h * 0.56)
        owner_box = (owner_cx - 75, owner_cy - 125, owner_cx + 75, owner_cy + 145)
        owner_face_box = (owner_cx - 38, owner_cy - 108, owner_cx + 38, owner_cy - 22)
        owner_lm = np.array(
            [
                [owner_cx - 15, owner_cy - 76],
                [owner_cx + 15, owner_cy - 76],
                [owner_cx + 2, owner_cy - 58],
                [owner_cx - 12, owner_cy - 40],
                [owner_cx + 12, owner_cy - 40],
            ],
            dtype=np.float64,
        )
        owner_facing, owner_yaw = evaluate_face_orientation(owner_lm, self.config.max_face_yaw_ratio)
        faces: list[FaceRecord] = [
            FaceRecord(
                bbox=owner_face_box,
                confidence=0.95,
                landmarks=tuple((float(p[0]), float(p[1])) for p in owner_lm),
                yaw_ratio=owner_yaw,
                facing_screen=owner_facing,
            )
        ]

        raw_dets: list[tuple[str, float, tuple[int, int, int, int]]] = [
            ("person", 0.92, owner_box),
        ]

        # Chu kỳ mô phỏng:
        # - Frame 0..55: Người thứ 2 ghé vai nhìn thẳng vào màn hình -> PEEKER! (kích hoạt tối dần)
        # - Frame 56..105: Người thứ 2 quay mặt đi chỗ khác (passerby) -> không nhìn lén (hồi sáng dần)
        # - Frame 106..159: Không có người thứ 2 (chỉ có laptop bên cạnh) -> an toàn
        if phase < 105:
            peek_cx = int(w * (0.68 + 0.05 * math.sin(t)))
            peek_cy = int(h * 0.44)
            peek_box = (peek_cx - 50, peek_cy - 85, peek_cx + 50, peek_cy + 95)
            raw_dets.append(("person", 0.86, peek_box))

            looking_at_screen = phase < 56
            nose_shift = 2.0 if looking_at_screen else 22.0
            peek_face_box = (peek_cx - 28, peek_cy - 72, peek_cx + 28, peek_cy - 8)
            peek_lm = np.array(
                [
                    [peek_cx - 11, peek_cy - 48],
                    [peek_cx + 11, peek_cy - 48],
                    [peek_cx + nose_shift, peek_cy - 34],
                    [peek_cx - 9, peek_cy - 20],
                    [peek_cx + 9, peek_cy - 20],
                ],
                dtype=np.float64,
            )
            p_facing, p_yaw = evaluate_face_orientation(peek_lm, self.config.max_face_yaw_ratio)
            faces.append(
                FaceRecord(
                    bbox=peek_face_box,
                    confidence=0.88,
                    landmarks=tuple((float(p[0]), float(p[1])) for p in peek_lm),
                    yaw_ratio=p_yaw,
                    facing_screen=p_facing,
                )
            )
        else:
            cx2 = int(w * (0.72 + 0.06 * math.cos(t)))
            cy2 = int(h * 0.62)
            raw_dets.append(("laptop", 0.81, (cx2 - 52, cy2 - 34, cx2 + 52, cy2 + 34)))

        if CV2_AVAILABLE:
            for gx in range(0, w, 64):
                cv2.line(frame, (gx, 0), (gx, h), (35, 30, 26), 1)
            for gy in range(0, h, 64):
                cv2.line(frame, (0, gy), (w, gy), (35, 30, 26), 1)
            for idx, (label, _, (x1, y1, x2, y2)) in enumerate(raw_dets):
                if label == "person":
                    fill = (48, 86, 72) if idx == 0 else (58, 56, 118)
                else:
                    fill = (90, 75, 45)
                cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
            for face in faces:
                fx1, fy1, fx2, fy2 = face.bbox
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (85, 98, 122), -1)

        return frame, raw_dets, faces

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

    def _detect_faces_with_yunet(self, frame: np.ndarray) -> list[FaceRecord]:
        if self._face_detector is None or not CV2_AVAILABLE:
            return []
        h, w = frame.shape[:2]
        self._face_detector.setInputSize((w, h))
        _, raw_faces = self._face_detector.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        parsed: list[FaceRecord] = []
        for row in raw_faces:
            fx, fy, fw, fh = [int(v) for v in row[0:4]]
            score = float(row[14])
            if score < self.config.face_score_threshold or fw < 16 or fh < 16:
                continue
            lm = np.array(
                [
                    [row[4], row[5]],    # mắt phải
                    [row[6], row[7]],    # mắt trái
                    [row[8], row[9]],    # đầu mũi
                    [row[10], row[11]],  # khóe miệng phải
                    [row[12], row[13]],  # khóe miệng trái
                ],
                dtype=np.float64,
            )
            facing, yaw_ratio = evaluate_face_orientation(lm, self.config.max_face_yaw_ratio)
            x1 = max(0, fx)
            y1 = max(0, fy)
            x2 = min(w - 1, fx + fw)
            y2 = min(h - 1, fy + fh)
            parsed.append(
                FaceRecord(
                    bbox=(x1, y1, x2, y2),
                    confidence=round(score, 3),
                    landmarks=tuple((float(p[0]), float(p[1])) for p in lm),
                    yaw_ratio=yaw_ratio,
                    facing_screen=facing,
                )
            )
        return parsed

    # Chạy trọn vẹn 1 chu kỳ: đọc frame -> YOLOv8 -> YuNet khuôn mặt -> phân tích nhìn lén & ROI -> vẽ khung
    def process_next_frame(self, dim_level: float = 0.0) -> tuple[int, bytes, list[DetectionRecord], float]:
        self._frame_id += 1
        t0 = time.perf_counter()

        if not self._using_demo_feed and self._cap is not None and CV2_AVAILABLE:
            ok, frame = self._cap.read()
            if not ok:
                self._using_demo_feed = True
                frame, raw_dets, faces = self._generate_demo_frame()
            else:
                frame = cv2.resize(frame, (self.config.frame_width, self.config.frame_height))
                raw_dets = self._detect_with_yolo(frame) if self._model is not None else []
                faces = self._detect_faces_with_yunet(frame)
        else:
            frame, raw_dets, faces = self._generate_demo_frame()
            raw_dets = [d for d in raw_dets if d[1] >= self.config.confidence_threshold]

        h, w = frame.shape[:2]
        boxes_arr = np.asarray([d[2] for d in raw_dets], dtype=np.float64) if raw_dets else np.empty((0, 4))
        in_roi_flags = check_boxes_in_roi(boxes_arr, w, h, self.config.roi_box)

        detections = [
            DetectionRecord(label=label, confidence=conf, bbox=bbox, in_roi=bool(in_roi))
            for (label, conf, bbox), in_roi in zip(raw_dets, in_roi_flags)
        ]

        effective_require_face = self.config.require_face_facing and self.face_detector_ready
        peeking_info = analyze_peeking_scene(
            detections=detections,
            faces=faces,
            require_face_facing=effective_require_face,
            away_mode=self.config.away_mode,
        )
        # Loại trừ chủ máy (OWNER) khỏi cảnh báo xâm nhập ROI khi ở chế độ bình thường
        for det in detections:
            if det.role == "owner":
                det.in_roi = False

        self.last_faces = faces
        self.last_peeking_analysis = peeking_info

        latency_ms = (time.perf_counter() - t0) * 1000.0
        jpeg_bytes = self._annotate_and_encode(frame, detections, faces, peeking_info, dim_level, latency_ms)
        return self._frame_id, jpeg_bytes, detections, latency_ms

    def _annotate_and_encode(
        self,
        frame: np.ndarray,
        detections: list[DetectionRecord],
        faces: list[FaceRecord],
        peeking_info: dict[str, Any],
        dim_level: float,
        latency_ms: float,
    ) -> bytes:
        if not CV2_AVAILABLE:
            return b""

        h, w = frame.shape[:2]
        rx1 = int(self.config.roi_box[0] * w)
        ry1 = int(self.config.roi_box[1] * h)
        rx2 = int(self.config.roi_box[2] * w)
        ry2 = int(self.config.roi_box[3] * h)

        peeking_active = bool(peeking_info.get("peekingDetected")) and self.config.privacy_enabled
        has_intrusion = any(d.in_roi for d in detections)
        roi_color = (68, 68, 239) if (peeking_active or has_intrusion) else (11, 158, 245)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), roi_color, 2)
        roi_title = "PEEKING ZONE ALERT" if peeking_active else ("ROI ALERT" if has_intrusion else "MONITORED ROI")
        cv2.putText(
            frame,
            roi_title,
            (rx1 + 8, max(ry1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            roi_color,
            2,
        )

        # Vẽ khung đối tượng YOLOv8 (tô nổi bật chủ máy vs người nhìn lén)
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            if det.role == "peeker":
                color = (68, 68, 239)
                thickness = 3
                tag = f"PEEKER! {det.confidence:.2f}"
            elif det.role == "owner":
                color = (153, 211, 52)
                thickness = 2
                tag = f"OWNER {det.confidence:.2f}"
            else:
                color = (68, 68, 239) if det.in_roi else (200, 180, 90)
                thickness = 2
                tag = f"{det.label} {det.confidence:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                frame,
                tag,
                (max(x1, 8), max(y1 - 6, 52)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
            )

        # Vẽ khung khuôn mặt YuNet + 5 điểm mốc (mắt, mũi, miệng) + trạng thái hướng nhìn
        for face in faces:
            fx1, fy1, fx2, fy2 = face.bbox
            if face.role == "peeker":
                f_color = (60, 60, 255)
                f_label = f"PEEKING FACE (yaw {face.yaw_ratio:.2f})"
                thick = 2
            elif face.role == "owner":
                f_color = (235, 210, 60)
                f_label = f"OWNER FACE (yaw {face.yaw_ratio:.2f})"
                thick = 1
            else:
                f_color = (130, 145, 165)
                f_label = f"PASSERBY (yaw {face.yaw_ratio:.2f})"
                thick = 1
            cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), f_color, thick)
            cv2.putText(
                frame,
                f_label,
                (fx1, min(fy2 + 16, h - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                f_color,
                1,
            )
            for lx, ly in face.landmarks:
                cv2.circle(frame, (int(lx), int(ly)), 2, f_color, -1)

        # Dải cảnh báo nổi phía trên khung hình khi đang phát hiện nhìn lén / tối dần
        if peeking_active or dim_level > 0.05:
            banner_color = (45, 45, 220) if peeking_active else (20, 130, 210)
            cv2.rectangle(frame, (0, 0), (w, 34), banner_color, -1)
            msg = (
                f"PEEKING ALERT! ({peeking_info.get('peekerCount', 0)} peeker) | DIM {int(round(dim_level * 100))}%"
                if peeking_active
                else f"RECOVERING BRIGHTNESS | DIM {int(round(dim_level * 100))}%"
            )
            cv2.putText(
                frame,
                msg,
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
            )
        else:
            cv2.rectangle(frame, (0, 0), (w, 32), (18, 22, 30), -1)
            cv2.putText(
                frame,
                f"Frame #{self._frame_id} | {latency_ms:.1f} ms | {self.mode_label}",
                (12, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 240, 245),
                1,
            )

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return bytes(buf) if ok else b""
