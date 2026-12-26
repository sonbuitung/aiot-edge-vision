"""
Tác dụng của file: Xử lý toán học, phân tích dữ liệu telemetry và phát hiện bất thường cho hệ thống AIoT.
- NumPy: Tính tâm bounding box, kiểm tra xâm nhập vùng ROI, thống kê FPS và độ trễ (mean, p95).
- Pandas: Ghi nhật ký sự kiện ra file CSV, đọc và tổng hợp thống kê theo nhãn đối tượng.
- Scikit-learn: Dùng IsolationForest phát hiện bất thường (anomaly) về mật độ đối tượng/độ trễ.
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
    ]

    def __init__(self, csv_path: Path, max_recent_events: int = 40) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._fps_window: deque[float] = deque(maxlen=60)
        self._latency_window: deque[float] = deque(maxlen=60)
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=max_recent_events)
        self._rows_buffer: list[dict[str, Any]] = []

    def record_frame(
        self,
        frame_id: int,
        detections: list[DetectionRecord],
        fps: float,
        latency_ms: float,
        is_anomaly: bool,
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
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            df = pd.read_csv(self.csv_path)
            total_events = int(len(df))
            if "in_roi" in df.columns:
                roi_intrusion_events = int(df["in_roi"].astype(bool).sum())
            if "label" in df.columns and total_events > 0:
                counts_by_label = {str(k): int(v) for k, v in df["label"].value_counts().items()}

        return {
            "avgFps": avg_fps,
            "avgLatencyMs": avg_lat,
            "p95LatencyMs": p95_lat,
            "totalLoggedEvents": total_events,
            "roiIntrusionEvents": roi_intrusion_events,
            "countsByLabel": counts_by_label,
            "recentEvents": list(self._recent_events)[:15],
        }
