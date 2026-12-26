# AIoT Edge Vision Monitor

Hệ thống giám sát thị giác máy tính thời gian thực hướng **AIoT (Artificial Intelligence of Things)**: nhận diện đối tượng từ Webcam/Video bằng **OpenCV + YOLOv8**, tính toán vùng cảnh báo ROI bằng **NumPy**, ghi log & xuất báo cáo CSV bằng **Pandas**, phát hiện bất thường mật độ/độ trễ bằng **Scikit-learn (`IsolationForest`)**, và phát trực tiếp lên Dashboard qua **FastAPI + WebSocket**.

## Kiến trúc & Vai trò từng thư viện

| Thành phần | Thư viện | Vai trò thực tế trong code |
|---|---|---|
| Thu nhận & Vẽ khung hình | **OpenCV (`cv2`)** | Đọc frame từ Webcam/Video (hoặc chế độ `demo` mô phỏng), vẽ bounding box, vùng ROI và mã hóa luồng MJPEG (`/api/stream`) |
| Nhận diện đối tượng biên | **YOLOv8 (`ultralytics`)** | Chạy mô hình `yolov8n.pt` nhẹ tối ưu cho thiết bị biên, lọc theo ngưỡng confidence động |
| Toán học & Hình học ROI | **NumPy** | Tính tâm bounding box dạng vector (`check_boxes_in_roi`), thống kê cửa sổ trượt FPS & độ trễ p95 |
| Nhật ký & Xuất dữ liệu | **Pandas** | Lưu chuỗi sự kiện ra `logs/detections.csv`, tổng hợp thống kê theo nhãn (`value_counts`) và xuất CSV (`/api/export/csv`) |
| Phát hiện bất thường | **Scikit-learn** | Huấn luyện định kỳ `Pipeline(StandardScaler + OneClassSVM)` trên vector `[total_objects, roi_objects, latency_ms]` để cảnh báo đột biến |
| Giao tiếp thời gian thực | **FastAPI + WebSocket** | Đẩy gói telemetry JSON qua `/ws/telemetry`, stream MJPEG và chỉnh ngưỡng confidence trực tiếp từ Dashboard |

## Cách cài đặt & chạy nhanh

```bash
cd aiot-edge-vision
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Chạy với Webcam thật (mặc định AIOT_VIDEO_SOURCE=0)
uvicorn app.main:app --reload --port 8001

# Hoặc chạy chế độ mô phỏng khi máy không có Webcam:
# PowerShell: $env:AIOT_VIDEO_SOURCE="demo"; uvicorn app.main:app --port 8001
```

Mở trình duyệt tại `http://127.0.0.1:8001` để xem trực tiếp Dashboard & tải file CSV.

## Chạy kiểm thử đơn vị (Pytest)

```bash
pytest -v
```
