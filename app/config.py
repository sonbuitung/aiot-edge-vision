"""
Tác dụng của file: Quản lý cấu hình trung tâm cho hệ thống AIoT Edge Vision Monitor
& Privacy Shield (Chống nhìn lén màn hình).
Cho phép tùy chỉnh nguồn camera (Webcam thật, file video hoặc chế độ mô phỏng),
ngưỡng tin cậy YOLOv8, mô hình khuôn mặt OpenCV YuNet, vùng giám sát ROI
và các tham số cảnh báo + làm tối dần màn hình.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"
CSV_LOG_PATH = LOGS_DIR / "detections.csv"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SNAPSHOTS_DIR = LOGS_DIR / "snapshots"


@dataclass
class VisionConfig:
    """Cấu hình vận hành cho pipeline nhận diện & chống nhìn lén thời gian thực."""

    # "demo" (khung hình mô phỏng không cần webcam), "0" (webcam mặc định), hoặc đường dẫn file .mp4
    video_source: str = os.getenv("AIOT_VIDEO_SOURCE", "0")
    model_name: str = os.getenv("AIOT_YOLO_MODEL", "yolov8n.pt")
    face_model_path: str = os.getenv("AIOT_FACE_MODEL", str(YUNET_MODEL_PATH))
    confidence_threshold: float = float(os.getenv("AIOT_CONF_THRESHOLD", "0.45"))
    face_score_threshold: float = float(os.getenv("AIOT_FACE_CONF", "0.60"))
    target_classes: list[str] = field(
        default_factory=lambda: ["person", "cell phone", "laptop", "bottle", "chair"]
    )
    # Vùng giám sát ROI theo tọa độ chuẩn hóa (x1, y1, x2, y2) trong [0..1]
    roi_box: tuple[float, float, float, float] = (0.20, 0.20, 0.80, 0.85)
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 12

    # Cấu hình Privacy Shield (Chống nhìn lén màn hình)
    privacy_enabled: bool = os.getenv("AIOT_PRIVACY_ENABLED", "true").lower() != "false"
    hardware_dim_enabled: bool = os.getenv("AIOT_HW_DIM_ENABLED", "true").lower() != "false"
    require_face_facing: bool = os.getenv("AIOT_REQUIRE_FACE_FACING", "true").lower() != "false"
    # Chế độ Vắng chủ (Away Mode): >=1 người nhìn màn hình là cảnh báo + tối dần (cũng rất tiện test 1 mình)
    away_mode: bool = os.getenv("AIOT_AWAY_MODE", "false").lower() == "true"
    # Tỉ lệ lệch ngang của mũi so với trung điểm 2 mắt (nhỏ = nhìn thẳng vào màn hình)
    max_face_yaw_ratio: float = float(os.getenv("AIOT_MAX_FACE_YAW", "0.55"))
    peeking_trigger_delay_sec: float = float(os.getenv("AIOT_PEEK_TRIGGER_SEC", "0.5"))
    peeking_hold_delay_sec: float = float(os.getenv("AIOT_PEEK_HOLD_SEC", "1.0"))
    dim_ramp_sec: float = float(os.getenv("AIOT_DIM_RAMP_SEC", "2.5"))
    recover_ramp_sec: float = float(os.getenv("AIOT_RECOVER_RAMP_SEC", "1.5"))
    min_brightness: int = int(os.getenv("AIOT_MIN_BRIGHTNESS", "10"))
    max_overlay_dim: float = float(os.getenv("AIOT_MAX_OVERLAY_DIM", "0.88"))
    #Chống chụp trộm màn hình bằng điện thoại & lưu ảnh bằng chứng
    
