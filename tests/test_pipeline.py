"""
Tác dụng của file: Kiểm thử đơn vị cho pipeline AIoT Edge Vision Monitor & Privacy Shield.
- Kiểm tra tính toán vùng ROI bằng NumPy.
- Kiểm tra phân tích hướng khuôn mặt (head yaw) & phát hiện người nhìn lén vs người đi ngang qua.
- Kiểm tra máy trạng thái làm tối dần mượt mà & hồi sáng (PrivacyShieldController).
- Kiểm tra ghi & tổng hợp log CSV bằng Pandas và phát hiện bất thường bằng Scikit-learn OneClassSVM.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from app.analytics import (
    DetectionRecord,
    FaceRecord,
    TelemetryAnomalyDetector,
    TelemetryLogger,
    analyze_peeking_scene,
    check_boxes_in_roi,
    evaluate_face_orientation,
)
from app.config import VisionConfig
from app.privacy import PrivacyShieldController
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


def test_face_orientation_distinguishes_frontal_vs_passerby() -> None:
    # Mặt nhìn thẳng: mũi ở chính giữa 2 mắt
    frontal_lm = np.array(
        [
            [100.0, 100.0],  # mắt phải
            [140.0, 100.0],  # mắt trái
            [121.0, 120.0],  # mũi
            [106.0, 138.0],  # miệng phải
            [134.0, 138.0],  # miệng trái
        ]
    )
    facing, yaw = evaluate_face_orientation(frontal_lm, max_yaw_ratio=0.55)
    assert facing is True
    assert yaw < 0.1

    # Mặt quay nghiêng mạnh (người đi ngang qua): mũi lệch hẳn sang một bên
    profile_lm = np.array(
        [
            [100.0, 100.0],
            [130.0, 100.0],
            [145.0, 118.0],
            [108.0, 135.0],
            [128.0, 135.0],
        ]
    )
    facing_side, yaw_side = evaluate_face_orientation(profile_lm, max_yaw_ratio=0.55)
    assert facing_side is False
    assert yaw_side > 0.55


def test_peeking_scene_detects_peeker_and_ignores_side_passerby() -> None:
    owner_det = DetectionRecord("person", 0.92, (120, 120, 320, 440), True)
    second_det = DetectionRecord("person", 0.85, (360, 100, 500, 360), True)

    owner_face = FaceRecord((180, 140, 260, 230), 0.95, (), 0.05, True)
    peeker_face = FaceRecord((400, 120, 460, 190), 0.89, (), 0.14, True)

    res_peek = analyze_peeking_scene([owner_det, second_det], [owner_face, peeker_face], require_face_facing=True)
    assert res_peek["peekingDetected"] is True
    assert res_peek["peekerCount"] == 1
    assert owner_face.role == "owner"
    assert peeker_face.role == "peeker"
    assert second_det.role == "peeker"

    # Nếu người thứ 2 quay mặt đi (không nhìn vào màn hình) -> không cảnh báo nhìn lén
    owner_det2 = DetectionRecord("person", 0.92, (120, 120, 320, 440), True)
    passer_det = DetectionRecord("person", 0.85, (360, 100, 500, 360), True)
    owner_face2 = FaceRecord((180, 140, 260, 230), 0.95, (), 0.05, True)
    passer_face = FaceRecord((400, 120, 460, 190), 0.84, (), 0.85, False)

    res_safe = analyze_peeking_scene([owner_det2, passer_det], [owner_face2, passer_face], require_face_facing=True)
    assert res_safe["peekingDetected"] is False
    assert passer_face.role == "passerby"


def test_away_mode_flags_single_person_and_ignores_side_turn() -> None:
    # Chế độ Vắng chủ (away_mode=True): chỉ 1 người nhìn vào màn hình đã bị coi là peeker
    single_person = DetectionRecord("person", 0.90, (120, 120, 320, 440), True)
    frontal_face = FaceRecord((180, 140, 260, 230), 0.95, (), 0.06, True)
    res_away = analyze_peeking_scene([single_person], [frontal_face], require_face_facing=True, away_mode=True)
    assert res_away["peekingDetected"] is True
    assert res_away["peekerCount"] == 1
    assert single_person.role == "peeker"
    assert frontal_face.role == "peeker"

    # Quay mặt đi (facing_screen=False) -> không báo nhìn lén
    single_person2 = DetectionRecord("person", 0.90, (120, 120, 320, 440), True)
    turned_face = FaceRecord((180, 140, 260, 230), 0.91, (), 0.80, False)
    res_turned = analyze_peeking_scene([single_person2], [turned_face], require_face_facing=True, away_mode=True)
    assert res_turned["peekingDetected"] is False
    assert turned_face.role == "passerby"


def test_privacy_shield_test_trigger_dims_and_recovers() -> None:
    cfg = VisionConfig(
        peeking_trigger_delay_sec=0.2,
        peeking_hold_delay_sec=0.2,
        dim_ramp_sec=1.0,
        recover_ramp_sec=0.5,
        min_brightness=10,
    )
    ctrl = PrivacyShieldController(cfg, actuator=None)
    ctrl.update(False, now=0.0)
    ctrl.trigger_test_peeking(duration_sec=2.0, now=0.0)
    ctrl.update(False, now=0.5)
    s_mid = ctrl.update(False, now=1.2)
    assert s_mid["testPeekingActive"] is True
    assert s_mid["peekingDetected"] is True
    assert s_mid["dimLevel"] >= 0.5

    # Sau khi hết 2.0s test + hold + recover -> tự hồi sáng về an toàn
    ctrl.update(False, now=2.1)
    ctrl.update(False, now=2.4)
    s_done = ctrl.update(False, now=3.2)
    assert s_done["testPeekingActive"] is False
    assert s_done["state"] == "safe"
    assert s_done["dimLevel"] == 0.0


def test_privacy_shield_gradual_dimming_and_recovery() -> None:
    cfg = VisionConfig(
        peeking_trigger_delay_sec=0.5,
        peeking_hold_delay_sec=0.5,
        dim_ramp_sec=2.0,
        recover_ramp_sec=1.0,
        min_brightness=10,
    )
    ctrl = PrivacyShieldController(cfg, actuator=None)

    # Khởi tạo an toàn
    s0 = ctrl.update(False, now=0.0)
    assert s0["state"] == "safe"
    assert s0["dimLevel"] == 0.0
    assert s0["currentBrightness"] == 100

    # Trong ngưỡng debounce (< 0.5s): mới cảnh báo nhẹ, chưa giảm sáng
    s1 = ctrl.update(True, now=0.2)
    assert s1["state"] == "warning"
    assert s1["dimLevel"] == 0.0

    # Sau debounce: bắt đầu tối dần mượt mà
    ctrl.update(True, now=0.75)
    s2 = ctrl.update(True, now=1.75)  # +1.0s trên ramp 2.0s => dimLevel ~ 0.5..0.75
    assert s2["state"] == "dimming"
    assert 0.4 <= s2["dimLevel"] < 1.0
    assert s2["currentBrightness"] < 70

    # Tiếp tục nhìn lén -> đạt tối cực đại (shielded)
    ctrl.update(True, now=2.5)
    s3 = ctrl.update(True, now=3.5)
    assert s3["state"] == "shielded"
    assert s3["dimLevel"] == 1.0
    assert s3["currentBrightness"] == 10

    # Người nhìn lén rời đi -> sau hold_delay (0.5s) hồi sáng dần về 0.0
    ctrl.update(False, now=3.6)
    ctrl.update(False, now=4.2)  # quá 0.5s hold -> bắt đầu hồi sáng
    s4 = ctrl.update(False, now=4.7)
    assert s4["state"] == "recovering"
    assert s4["dimLevel"] < 1.0

    s5 = ctrl.update(False, now=5.5)
    assert s5["state"] == "safe"
    assert s5["dimLevel"] == 0.0
    assert s5["currentBrightness"] == 100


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
            peeking_alert=True,
        )
        summary = logger.get_summary()
        assert csv_file.exists()
        assert summary["totalLoggedEvents"] == 2
        assert summary["roiIntrusionEvents"] == 1
        assert summary["peekingEvents"] == 2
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
    assert engine.last_peeking_analysis["peekingDetected"] is True
    owner_dets = [d for d in detections if d.role == "owner"]
    assert len(owner_dets) == 1
    assert owner_dets[0].in_roi is False
    engine.release()
