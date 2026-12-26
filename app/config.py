"""
Tác dụng của file: Quản lý cấu hình trung tâm cho hệ thống AIoT Edge Vision Monitor.
Cho phép tùy chỉnh nguồn camera (Webcam thật, file video hoặc chế độ mô phỏng),
ngưỡng tin cậy YOLOv8, các lớp đối tượng cần giám sát và vùng giám sát ROI (Region of Interest).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "logs"
CSV_LOG_PATH = LOGS_DIR / "detections.csv"


@dataclass
class VisionConfig:
    """Cấu hình vận hành cho pipeline nhận diện & giám sát thời gian thực."""

    # "demo" (khung hình mô phỏng không cần webcam), "0" (webcam mặc định), hoặc đường dẫn file .mp4
    video_source: str = os.getenv("AIOT_VIDEO_SOURCE", "0")
    model_name: str = os.getenv("AIOT_YOLO_MODEL", "yolov8n.pt")
    confidence_threshold: float = float(os.getenv("AIOT_CONF_THRESHOLD", "0.45"))
    target_classes: list[str] = field(
        default_factory=lambda: ["person", "cell phone", "laptop", "bottle", "chair"]
    )
    # Vùng giám sát ROI theo tọa độ chuẩn hóa (x1, y1, x2, y2) trong [0..1]
    roi_box: tuple[float, float, float, float] = (0.20, 0.20, 0.80, 0.85)
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 12
