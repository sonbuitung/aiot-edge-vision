"""
Tác dụng của file: Xử lý toán học, phân tích dữ liệu telemetry, phát hiện người nhìn lén và phát hiện bất thường.
- NumPy: Tính tâm bounding box, kiểm tra xâm nhập vùng ROI, ước lượng góc quay mặt (head yaw) từ 5 điểm mốc YuNet,
  phân loại chủ máy (owner) vs người nhìn lén (peeker) vs người đi ngang qua (passerby), thống kê FPS & độ trễ p95.
- Pandas: Ghi nhật ký sự kiện ra file CSV, đọc và tổng hợp thống kê theo nhãn đối tượng.
- Scikit-learn: Dùng Pipeline(StandardScaler + OneClassSVM) phát hiện bất thường về mật độ đối tượng/độ trễ.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


@dataclass
class DetectionRecord:
    """Một đối tượng được phát hiện trong khung hình hiện tại."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) theo pixel
    in_roi: bool
    role: str = ""  # "owner" | "peeker" | "" (áp dụng cho nhãn person)


@dataclass
class FaceRecord:
    """Một khuôn mặt được phát hiện bởi OpenCV YuNet kèm 5 điểm mốc & hướng nhìn."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    landmarks: tuple[tuple[float, float], ...]  # (mắt phải, mắt trái, mũi, khóe miệng phải, khóe miệng trái)
    yaw_ratio: float
    facing_screen: bool
    role: str = "passerby"  # "owner" | "peeker" | "passerby"


# Dùng NumPy kiểm tra hàng loạt tọa độ tâm bounding box có nằm trong vùng cấm ROI hay không
def check_boxes_in_roi(
    boxes_xyxy: np.ndarray,
    frame_width: int,
    frame_height: int,
    roi_norm: tuple[float, float, float, float],
) -> np.ndarray:
    if boxes_xyxy.size == 0:
        return np.zeros((0,), dtype=bool)
    rx1 = roi_norm[0] * frame_width
    ry1 = roi_norm[1] * frame_height
    rx2 = roi_norm[2] * frame_width
    ry2 = roi_norm[3] * frame_height

    centers_x = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) * 0.5
    centers_y = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) * 0.5
    return (centers_x >= rx1) & (centers_x <= rx2) & (centers_y >= ry1) & (centers_y <= ry2)


def evaluate_face_orientation(
    landmarks: np.ndarray,
    max_yaw_ratio: float = 0.55,
) -> tuple[bool, float]:
    """
    Dùng hình học NumPy trên 5 điểm mốc YuNet (mắt phải, mắt trái, mũi, miệng phải, miệng trái)
    để xác định khuôn mặt có đang hướng về phía màn hình hay chỉ quay nghiêng / đi ngang qua.
    Trả về (facing_screen, yaw_ratio).
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.shape != (5, 2):
        return False, 1.0

    right_eye, left_eye, nose, right_mouth, left_mouth = pts
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 4.0:
        return False, 1.0

    eye_mid = 0.5 * (right_eye + left_eye)
    mouth_mid = 0.5 * (right_mouth + left_mouth)

    # Độ lệch ngang của mũi so với trung điểm 2 mắt (chuẩn hóa theo khoảng cách 2 mắt)
    yaw_ratio = abs(float(nose[0] - eye_mid[0])) / eye_dist
    # Kiểm tra hợp lý theo trục dọc: mũi nằm giữa đường mắt và đường miệng
    vertical_ok = (nose[1] >= eye_mid[1] - 0.15 * eye_dist) and (
        nose[1] <= mouth_mid[1] + 0.25 * eye_dist
    )
    facing = bool(vertical_ok and yaw_ratio <= max_yaw_ratio)
    return facing, round(yaw_ratio, 3)


def _box_area(bbox: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _point_in_box(px: float, py: float, bbox: tuple[int, int, int, int], pad: float = 12.0) -> bool:
    x1, y1, x2, y2 = bbox
    return (x1 - pad) <= px <= (x2 + pad) and (y1 - pad) <= py <= (y2 + pad)


def analyze_peeking_scene(
    detections: list[DetectionRecord],
    faces: list[FaceRecord],
    require_face_facing: bool = True,
    away_mode: bool = False,
) -> dict[str, Any]:
    """
    Phân tích khung hình để phân biệt:
    - Chế độ thường (`away_mode=False`):
      + Chủ máy (owner): người/khuôn mặt lớn nhất (gần webcam nhất).
      + Người nhìn lén (peeker): người thứ 2 trở đi có mặt hướng về màn hình (khi bật `require_face_facing`),
        hoặc bất kỳ người thứ 2 trở đi nào khi tắt chế độ kiểm tra hướng mặt.
      + Người đi lướt qua (passerby): mặt quay ngang không nhìn vào màn hình -> không kích hoạt cảnh báo.
    - Chế độ Vắng chủ (`away_mode=True`):
      + Không có chủ máy: bất kỳ ai (từ 1 người trở lên) hướng mặt vào màn hình đều bị coi là `peeker`.
    """
    person_indices = [i for i, d in enumerate(detections) if d.label == "person"]
    owner_person_idx: int | None = None
    if person_indices and not away_mode:
        owner_person_idx = max(person_indices, key=lambda i: _box_area(detections[i].bbox))
        for i in person_indices:
            detections[i].role = "owner" if i == owner_person_idx else ""
    else:
        for i in person_indices:
            detections[i].role = ""

    facing_indices = [i for i, f in enumerate(faces) if f.facing_screen]
    owner_face_idx: int | None = None
    if not away_mode:
        if facing_indices:
            owner_face_idx = max(facing_indices, key=lambda i: _box_area(faces[i].bbox))
        elif faces:
            owner_face_idx = max(range(len(faces)), key=lambda i: _box_area(faces[i].bbox))

    peeker_face_indices: list[int] = []
    peeker_person_indices: list[int] = []

    if require_face_facing:
        for i, face in enumerate(faces):
            if not away_mode and i == owner_face_idx:
                # Nếu có >=2 người và khuôn mặt duy nhất đang nhìn màn hình lại nằm trong khung của người phụ
                # (trường hợp chủ máy đang cúi nhìn bàn phím còn người phía sau nhìn màn hình) -> vẫn là peeker
                if (
                    len(person_indices) >= 2
                    and owner_person_idx is not None
                    and face.facing_screen
                    and len(facing_indices) == 1
                ):
                    fx = 0.5 * (face.bbox[0] + face.bbox[2])
                    fy = 0.5 * (face.bbox[1] + face.bbox[3])
                    in_owner = _point_in_box(fx, fy, detections[owner_person_idx].bbox)
                    in_secondary = any(
                        _point_in_box(fx, fy, detections[p_idx].bbox)
                        for p_idx in person_indices
                        if p_idx != owner_person_idx
                    )
                    if in_secondary and not in_owner:
                        face.role = "peeker"
                        peeker_face_indices.append(i)
                        continue
                face.role = "owner"
            elif face.facing_screen:
                face.role = "peeker"
                peeker_face_indices.append(i)
            else:
                face.role = "passerby"

        # Gắn nhãn "peeker" cho các khung person chứa khuôn mặt đang nhìn lén
        for p_idx in person_indices:
            if not away_mode and p_idx == owner_person_idx:
                continue
            p_box = detections[p_idx].bbox
            for f_idx in peeker_face_indices:
                fb = faces[f_idx].bbox
                fx = 0.5 * (fb[0] + fb[2])
                fy = 0.5 * (fb[1] + fb[3])
                if _point_in_box(fx, fy, p_box):
                    detections[p_idx].role = "peeker"
                    peeker_person_indices.append(p_idx)
                    break

        peeker_count = len(peeker_face_indices)
        peeking_detected = peeker_count > 0
    else:
        for i, face in enumerate(faces):
            if not away_mode and i == owner_face_idx:
                face.role = "owner"
            else:
                face.role = "peeker"
                peeker_face_indices.append(i)

        for p_idx in person_indices:
            if away_mode or p_idx != owner_person_idx:
                detections[p_idx].role = "peeker"
                peeker_person_indices.append(p_idx)

        peeker_count = max(len(peeker_person_indices), len(peeker_face_indices))
        peeking_detected = peeker_count > 0

    return {
        "peekingDetected": peeking_detected,
        "peekerCount": peeker_count,
        "personCount": len(person_indices),
        "faceCount": len(faces),
        "facingFaceCount": len(facing_indices),
    }


class TelemetryAnomalyDetector:
    """
    Bộ phát hiện bất thường nhẹ bằng Scikit-learn Pipeline (StandardScaler + OneClassSVM RBF)
    trên cửa sổ trượt telemetry.
    Đầu vào mỗi mẫu gồm 3 đặc trưng: [tổng số đối tượng, số đối tượng trong ROI, độ trễ suy luận (ms)].
    """

    def __init__(self, min_samples: int = 20, window_size: int = 200, nu: float = 0.08) -> None:
        self.min_samples = min_samples
        self.nu = nu
        self._history: deque[list[float]] = deque(maxlen=window_size)
        self._model: Pipeline | None = None
        self._steps_since_fit = 0

    def observe(self, total_objects: int, roi_objects: int, latency_ms: float) -> tuple[bool, float]:
        sample = [float(total_objects), float(roi_objects), float(latency_ms)]
        self._history.append(sample)
        self._steps_since_fit += 1

        if len(self._history) < self.min_samples:
            return False, 0.0

        # Huấn luyện lại định kỳ mỗi 10 khung hình trên lịch sử trước mẫu hiện tại
        if self._model is None or self._steps_since_fit >= 10:
            X = np.asarray(self._history, dtype=np.float64)
            train_X = X[:-1] if len(X) > self.min_samples else X
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("detector", OneClassSVM(nu=self.nu, kernel="rbf", gamma="scale")),
                ]
            )
            model.fit(train_X)
            self._model = model
            self._steps_since_fit = 0

        arr = np.asarray([sample], dtype=np.float64)
        pred = int(self._model.predict(arr)[0])  # -1 = bất thường, 1 = bình thường
        score = float(self._model.decision_function(arr)[0])
        return pred == -1, round(score, 4)


class TelemetryLogger:
    """Ghi và tổng hợp dữ liệu giám sát theo khung hình bằng Pandas & NumPy."""

    COLUMNS = [
        "timestamp",
        "frame_id",
        "label",
        "confidence",
        "in_roi",
        "fps",
        "latency_ms",
        "is_anomaly",
        "peeking_alert",
    ]

    def __init__(self, csv_path: Path, max_recent_events: int = 40) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._fps_window: deque[float] = deque(maxlen=60)
        self._latency_window: deque[float] = deque(maxlen=60)
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=max_recent_events)
        self._rows_buffer: list[dict[str, Any]] = []
        self._ensure_csv_schema()

    def _ensure_csv_schema(self) -> None:
        """Tự động nâng cấp header CSV nếu file log cũ có số cột khác schema hiện tại."""
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return
        try:
            with self.csv_path.open("r", encoding="utf-8") as f:
                first_line = f.readline().strip()
            expected_header = ",".join(self.COLUMNS)
            if first_line == expected_header:
                return
            old_df = pd.read_csv(self.csv_path, on_bad_lines="skip")
            for col in self.COLUMNS:
                if col not in old_df.columns:
                    old_df[col] = False if col == "peeking_alert" else ""
            old_df = old_df[self.COLUMNS]
            old_df.to_csv(self.csv_path, index=False)
        except Exception:
            # Nếu file log cũ bị lỗi định dạng nghiêm trọng, tạo mới sạch để không chặn hệ thống
            self.csv_path.write_text(",".join(self.COLUMNS) + "\n", encoding="utf-8")

    def record_frame(
        self,
        frame_id: int,
        detections: list[DetectionRecord],
        fps: float,
        latency_ms: float,
        is_anomaly: bool,
        peeking_alert: bool = False,
    ) -> None:
        self._fps_window.append(fps)
        self._latency_window.append(latency_ms)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        for det in detections:
            row = {
                "timestamp": now_iso,
                "frame_id": frame_id,
                "label": det.label,
                "confidence": round(det.confidence, 3),
                "in_roi": det.in_roi,
                "fps": round(fps, 2),
                "latency_ms": round(latency_ms, 2),
                "is_anomaly": is_anomaly,
                "peeking_alert": peeking_alert,
            }
            self._rows_buffer.append(row)
            self._recent_events.appendleft(row)

        if len(self._rows_buffer) >= 10:
            self.flush_csv()

    def flush_csv(self) -> None:
        if not self._rows_buffer:
            return
        df = pd.DataFrame(self._rows_buffer, columns=self.COLUMNS)
        write_header = not self.csv_path.exists()
        df.to_csv(self.csv_path, mode="a", index=False, header=write_header)
        self._rows_buffer.clear()

    def get_summary(self) -> dict[str, Any]:
        self.flush_csv()
        fps_arr = np.asarray(self._fps_window, dtype=np.float64)
        lat_arr = np.asarray(self._latency_window, dtype=np.float64)

        avg_fps = round(float(np.mean(fps_arr)), 2) if fps_arr.size else 0.0
        avg_lat = round(float(np.mean(lat_arr)), 2) if lat_arr.size else 0.0
        p95_lat = round(float(np.percentile(lat_arr, 95)), 2) if lat_arr.size else 0.0

        counts_by_label: dict[str, int] = {}
        total_events = 0
        roi_intrusion_events = 0
        peeking_events = 0
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            df = pd.read_csv(self.csv_path, on_bad_lines="skip")
            total_events = int(len(df))
            if "in_roi" in df.columns:
                roi_intrusion_events = int(df["in_roi"].astype(bool).sum())
            if "peeking_alert" in df.columns:
                peeking_events = int(df["peeking_alert"].astype(bool).sum())
            if "label" in df.columns and total_events > 0:
                counts_by_label = {str(k): int(v) for k, v in df["label"].value_counts().items()}

        return {
            "avgFps": avg_fps,
            "avgLatencyMs": avg_lat,
            "p95LatencyMs": p95_lat,
            "totalLoggedEvents": total_events,
            "roiIntrusionEvents": roi_intrusion_events,
            "peekingEvents": peeking_events,
            "countsByLabel": counts_by_label,
            "recentEvents": list(self._recent_events)[:15],
        }
