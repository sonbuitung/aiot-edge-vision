"""
Tác dụng của file: Kiểm thử đơn vị cho pipeline AIoT Edge Vision Monitor.
Kiểm tra tính toán vùng ROI bằng NumPy, ghi & tổng hợp log CSV bằng Pandas,
và phát hiện điểm bất thường bằng Scikit-learn IsolationForest.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from app.analytics import (
    DetectionRecord,
    TelemetryAnomalyDetector,
    TelemetryLogger,
    check_boxes_in_roi,
)
from app.config import VisionConfig
from app.vision import EdgeVisionEngine


def test_numpy_roi_detection_geometry() -> None:
    # Vùng ROI [0.2..0.8] trên ảnh 100x100 => [20..80]
    boxes = np.array(
        [
            [40, 40, 60, 60],  # Tâm (50, 50) -> nằm trong ROI
            [0, 0, 10, 10],    # Tâm (5, 5)   -> ngoài ROI
            [85, 85, 95, 95],  # Tâm (90, 90) -> ngoài ROI
        ],
        dtype=np.float64,
    )
    flags = check_boxes_in_roi(boxes, 100, 100, (0.2, 0.2, 0.8, 0.8))
    assert flags.tolist() == [True, False, False]


def test_pandas_telemetry_logger_and_csv_summary() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        csv_file = Path(tmp) / "detections.csv"
        logger = TelemetryLogger(csv_file)
        logger.record_frame(
            frame_id=1,
            detections=[
                DetectionRecord(label="person", confidence=0.91, bbox=(100, 100, 200, 300), in_roi=True),
                DetectionRecord(label="laptop", confidence=0.82, bbox=(10, 10, 80, 70), in_roi=False),
            ],
            fps=15.0,
            latency_ms=22.5,
            is_anomaly=False,
        )
        summary = logger.get_summary()
        assert csv_file.exists()
        assert summary["totalLoggedEvents"] == 2
        assert summary["roiIntrusionEvents"] == 1
        assert summary["countsByLabel"] == {"person": 1, "laptop": 1}
        assert summary["avgFps"] == 15.0


def test_sklearn_one_class_svm_flags_spike_anomaly() -> None:
    detector = TelemetryAnomalyDetector(min_samples=20, nu=0.05)
    # Nạp 25 mẫu bình thường (1-2 đối tượng, độ trễ ~15ms)
    for i in range(25):
        detector.observe(total_objects=1 + (i % 2), roi_objects=0, latency_ms=14.0 + (i % 3))

    # Gửi 1 điểm đột biến lớn (15 đối tượng trong ROI, độ trễ 180ms) -> phải gắn cờ bất thường
    is_anomaly, score = detector.observe(total_objects=15, roi_objects=12, latency_ms=180.0)
    assert is_anomaly is True
    assert score < 0.0


def test_demo_vision_engine_runs_without_hardware_camera() -> None:
    cfg = VisionConfig(video_source="demo", confidence_threshold=0.5)
    engine = EdgeVisionEngine(cfg)
    frame_id, _jpeg, detections, latency_ms = engine.process_next_frame()
    assert frame_id == 1
    assert len(detections) == 2
    assert latency_ms >= 0.0
    engine.release()
