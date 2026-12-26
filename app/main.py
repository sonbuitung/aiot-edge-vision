"""
Tác dụng của file: Máy chủ FastAPI + WebSocket cho hệ thống AIoT Edge Vision Monitor.
- Stream video MJPEG đã vẽ khung nhận diện tại `/api/stream`.
- Phát telemetry & cảnh báo thời gian thực qua WebSocket `/ws/telemetry`.
- Cung cấp REST API xem thống kê (`/api/stats`), chỉnh ngưỡng confidence (`/api/config`) và tải log CSV (`/api/export/csv`).
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from app.analytics import TelemetryAnomalyDetector, TelemetryLogger
from app.config import BASE_DIR, CSV_LOG_PATH, VisionConfig
from app.vision import EdgeVisionEngine

config = VisionConfig()
engine = EdgeVisionEngine(config)
anomaly_detector = TelemetryAnomalyDetector()
telemetry_logger = TelemetryLogger(CSV_LOG_PATH)

_latest_jpeg: bytes = b""
_latest_packet: dict[str, Any] = {}
_ws_clients: set[WebSocket] = set()


# Vòng lặp nền đọc từng khung hình, chạy YOLOv8/OpenCV, phân tích bất thường và phát WebSocket
async def _vision_loop(stop_event: asyncio.Event) -> None:
    global _latest_jpeg, _latest_packet
    frame_interval = 1.0 / max(config.target_fps, 1)
    prev_ts = time.perf_counter()

    while not stop_event.is_set():
        loop_start = time.perf_counter()
        frame_id, jpeg_bytes, detections, latency_ms = await asyncio.to_thread(engine.process_next_frame)

        now = time.perf_counter()
        fps = 1.0 / max(now - prev_ts, 1e-3)
        prev_ts = now

        roi_count = sum(1 for d in detections if d.in_roi)
        is_anomaly, anomaly_score = anomaly_detector.observe(len(detections), roi_count, latency_ms)
        telemetry_logger.record_frame(frame_id, detections, fps, latency_ms, is_anomaly)

        if jpeg_bytes:
            _latest_jpeg = jpeg_bytes

        _latest_packet = {
            "frameId": frame_id,
            "mode": engine.mode_label,
            "fps": round(fps, 1),
            "latencyMs": round(latency_ms, 2),
            "totalObjects": len(detections),
            "roiObjects": roi_count,
            "roiAlert": roi_count > 0,
            "isAnomaly": is_anomaly,
            "anomalyScore": anomaly_score,
            "confidenceThreshold": config.confidence_threshold,
            "detections": [
                {"label": d.label, "confidence": round(d.confidence, 2), "inRoi": d.in_roi}
                for d in detections
            ],
            "summary": telemetry_logger.get_summary(),
        }

        for ws in list(_ws_clients):
            try:
                await ws.send_json(_latest_packet)
            except Exception:
                _ws_clients.discard(ws)

        elapsed = time.perf_counter() - loop_start
        await asyncio.sleep(max(frame_interval - elapsed, 0.01))


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    stop_event = asyncio.Event()
    task = asyncio.create_task(_vision_loop(stop_event))
    try:
        yield
    finally:
        stop_event.set()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        telemetry_logger.flush_csv()
        engine.release()


app = FastAPI(title="AIoT Edge Vision Monitor", version="1.0.0", lifespan=_lifespan)


@app.get("/", response_class=HTMLResponse)
def dashboard_page() -> str:
    html_path = Path(BASE_DIR) / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {"status": "ok", "mode": engine.mode_label, "confidence": config.confidence_threshold}


@app.get("/api/stats")
def get_stats() -> dict[str, Any]:
    return _latest_packet or {"summary": telemetry_logger.get_summary()}


@app.patch("/api/config")
def update_config(payload: dict[str, Any]) -> dict[str, Any]:
    if "confidenceThreshold" in payload:
        val = float(payload["confidenceThreshold"])
        config.confidence_threshold = min(max(val, 0.1), 0.95)
    return {"confidenceThreshold": config.confidence_threshold}


@app.get("/api/export/csv")
def export_csv() -> FileResponse:
    telemetry_logger.flush_csv()
    if not CSV_LOG_PATH.exists():
        CSV_LOG_PATH.write_text(",".join(TelemetryLogger.COLUMNS) + "\n", encoding="utf-8")
    return FileResponse(path=CSV_LOG_PATH, media_type="text/csv", filename="aiot_detections.csv")


@app.get("/api/stream")
async def mjpeg_stream() -> StreamingResponse:
    async def _gen() -> AsyncIterator[bytes]:
        while True:
            if _latest_jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + _latest_jpeg + b"\r\n"
            await asyncio.sleep(1.0 / max(config.target_fps, 1))

    return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws/telemetry")
async def telemetry_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    _ws_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        _ws_clients.discard(websocket)
