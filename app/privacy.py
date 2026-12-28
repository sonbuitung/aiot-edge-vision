"""
Tác dụng của file: Bộ điều khiển chống nhìn lén (Privacy Shield) & làm tối dần màn hình.
- State machine mượt theo thời gian thực: SAFE -> WARNING (debounce) -> DIMMING (tối dần) -> SHIELDED -> RECOVERING (hồi sáng dần).
- Tích hợp điều khiển độ sáng phần cứng màn hình Laptop Windows (qua WMI / screen-brightness-control)
  chạy trên luồng nền riêng (khởi tạo COM an toàn) để không làm tụt FPS và luôn khôi phục độ sáng gốc khi tắt.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from app.config import VisionConfig

try:
    import screen_brightness_control as sbc  # type: ignore[import-not-found]

    SBC_AVAILABLE = True
except Exception:
    sbc = None  # type: ignore[assignment]
    SBC_AVAILABLE = False


class SystemBrightnessActuator:
    """
    Điều khiển độ sáng màn hình thật trên Windows theo chế độ bất đồng bộ (non-blocking).
    Tự động đọc độ sáng ban đầu (baseline) và đảm bảo khôi phục khi an toàn hoặc khi tắt ứng dụng.
    """

    def __init__(self, enabled: bool = True) -> None:
        self._supported = False
        self._baseline_brightness = 100
        self._current_brightness = 100
        self._last_sent_brightness: int | None = None
        self._last_sent_ts = 0.0
        self._queue: queue.Queue[int | None] = queue.Queue()
        self._ready_event = threading.Event()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

        if enabled and SBC_AVAILABLE:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="brightness-actuator",
                daemon=True,
            )
            self._worker.start()
            self._ready_event.wait(timeout=2.5)

    @property
    def supported(self) -> bool:
        return self._supported

    @property
    def baseline_brightness(self) -> int:
        with self._lock:
            return self._baseline_brightness

    @property
    def current_brightness(self) -> int:
        with self._lock:
            return self._current_brightness

    def _init_com(self) -> Any:
        try:
            import pythoncom  # type: ignore[import-not-found]

            pythoncom.CoInitialize()
            return pythoncom
        except Exception:
            return None

    def _read_hw_brightness(self) -> int | None:
        if not SBC_AVAILABLE or sbc is None:
            return None
        try:
            vals = sbc.get_brightness(display=0)
            if isinstance(vals, list) and vals:
                return int(vals[0])
            if isinstance(vals, (int, float)):
                return int(vals)
        except Exception:
            try:
                vals = sbc.get_brightness()
                if isinstance(vals, list) and vals:
                    return int(vals[0])
            except Exception:
                return None
        return None

    def _write_hw_brightness(self, value: int) -> bool:
        if not SBC_AVAILABLE or sbc is None:
            return False
        clamped = max(0, min(100, int(value)))
        try:
            sbc.set_brightness(clamped, display=0)
            return True
        except Exception:
            try:
                sbc.set_brightness(clamped)
                return True
            except Exception:
                return False

    def _worker_loop(self) -> None:
        pythoncom = self._init_com()
        try:
            initial = self._read_hw_brightness()
            if initial is not None:
                with self._lock:
                    self._supported = True
                    self._baseline_brightness = max(20, min(100, initial))
                    self._current_brightness = initial
                    self._last_sent_brightness = initial
            self._ready_event.set()

            while True:
                target = self._queue.get()
                if target is None:
                    # Trước khi dừng thread, luôn khôi phục về độ sáng gốc
                    if self._supported:
                        base = self.baseline_brightness
                        if self._write_hw_brightness(base):
                            with self._lock:
                                self._current_brightness = base
                                self._last_sent_brightness = base
                    break

                # Gom các yêu cầu tồn đọng, chỉ áp dụng giá trị mới nhất để tránh trễ hàng đợi
                while not self._queue.empty():
                    nxt = self._queue.get_nowait()
                    if nxt is None:
                        target = None
                        break
                    target = nxt

                if target is None:
                    if self._supported:
                        base = self.baseline_brightness
                        if self._write_hw_brightness(base):
                            with self._lock:
                                self._current_brightness = base
                                self._last_sent_brightness = base
                    break

                if self._supported and self._write_hw_brightness(target):
                    with self._lock:
                        self._current_brightness = target
                        self._last_sent_brightness = target
        finally:
            self._ready_event.set()
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def apply_dim(
        self,
        dim_level: float,
        enabled: bool,
        min_brightness: int,
        now: float | None = None,
    ) -> int:
        """Ánh xạ mức tối [0..1] sang độ sáng [baseline -> min_brightness] và gửi xuống phần cứng."""
        ts = time.monotonic() if now is None else now
        base = self.baseline_brightness
        floor_val = max(5, min(base, int(min_brightness)))

        if not enabled or dim_level <= 0.001:
            target = base
        else:
            clamped_dim = max(0.0, min(1.0, float(dim_level)))
            target = int(round(base - clamped_dim * (base - floor_val)))
            target = max(floor_val, min(base, target))

        if not self._supported:
            with self._lock:
                self._current_brightness = target
            return target

        with self._lock:
            last = self._last_sent_brightness
            elapsed = ts - self._last_sent_ts

        is_boundary = target in (base, floor_val)
        changed_enough = last is None or abs(target - last) >= 2 or (is_boundary and target != last)
        if changed_enough and (elapsed >= 0.12 or is_boundary):
            with self._lock:
                self._last_sent_ts = ts
                self._current_brightness = target
            self._queue.put(target)
        return self.current_brightness

    def restore_now(self) -> None:
        """Khôi phục ngay độ sáng gốc."""
        base = self.baseline_brightness
        with self._lock:
            self._last_sent_ts = 0.0
            self._current_brightness = base
        if self._supported:
            self._queue.put(base)

    def shutdown(self) -> None:
        """Dừng worker và đảm bảo khôi phục độ sáng gốc trước khi thoát."""
        if self._worker is not None and self._worker.is_alive():
            self._queue.put(None)
            self._worker.join(timeout=2.0)


class PrivacyShieldController:
    """
    Máy trạng thái làm tối dần & hồi sáng mượt mà khi phát hiện có người nhìn lén màn hình.
    - Tránh nhấp nháy nhờ ngưỡng debounce (`peeking_trigger_delay_sec`) và thời gian giữ (`peeking_hold_delay_sec`).
    - Điều phối đồng thời mức tối Dashboard (`dim_level`, `overlay_opacity`) và độ sáng phần cứng Laptop.
    """

    def __init__(
        self,
        config: VisionConfig,
        actuator: SystemBrightnessActuator | None = None,
    ) -> None:
        self.config = config
        self.actuator = actuator
        self.dim_level: float = 0.0
        self.state: str = "safe"
        self._last_ts: float | None = None
        self._peeking_since: float | None = None
        self._clear_since: float | None = None
        self._test_peek_until: float = 0.0
        self._alert_count: int = 0
        self._was_dimming: bool = False

    def trigger_test_peeking(self, duration_sec: float = 5.0, now: float | None = None) -> None:
        """Giả lập có người nhìn lén trong `duration_sec` giây để tự test cảnh báo & tối dần."""
        ts = time.monotonic() if now is None else float(now)
        self._test_peek_until = ts + max(1.0, float(duration_sec))

    def restore_immediately(self) -> None:
        """Đưa ngay về trạng thái an toàn và hồi sáng màn hình lập tức."""
        self.dim_level = 0.0
        self.state = "safe" if self.config.privacy_enabled else "disabled"
        self._peeking_since = None
        self._clear_since = None
        self._test_peek_until = 0.0
        self._was_dimming = False
        if self.actuator is not None:
            self.actuator.restore_now()

    def shutdown(self) -> None:
        if self.actuator is not None:
            self.actuator.shutdown()

    def update(self, peeking_detected: bool, now: float | None = None) -> dict[str, Any]:
        ts = time.monotonic() if now is None else float(now)
        dt = 0.0 if self._last_ts is None else max(0.0, min(ts - self._last_ts, 1.0))
        self._last_ts = ts
        test_active = ts < self._test_peek_until
        effective_peeking = bool(peeking_detected or test_active)

        if not self.config.privacy_enabled:
            self.dim_level = 0.0
            self.state = "disabled"
            self._peeking_since = None
            self._clear_since = None
            self._test_peek_until = 0.0
            self._was_dimming = False
            hw_val = self._sync_hardware(ts)
            return self._build_status(False, hw_val, test_active=False)

        if effective_peeking:
            self._clear_since = None
            if self._peeking_since is None:
                self._peeking_since = ts

            held_peek = ts - self._peeking_since
            if held_peek < self.config.peeking_trigger_delay_sec and self.dim_level <= 0.0:
                self.state = "warning"
            else:
                effective_dt = dt
                if not self._was_dimming:
                    self._alert_count += 1
                    self._was_dimming = True
                    effective_dt = min(dt, max(0.0, held_peek - self.config.peeking_trigger_delay_sec))
                ramp = max(self.config.dim_ramp_sec, 0.2)
                self.dim_level = min(1.0, self.dim_level + (effective_dt / ramp))
                self.state = "shielded" if self.dim_level >= 0.995 else "dimming"
        else:
            self._peeking_since = None
            if self.dim_level > 0.0:
                if self._clear_since is None:
                    self._clear_since = ts
                clear_elapsed = ts - self._clear_since
                if clear_elapsed >= self.config.peeking_hold_delay_sec:
                    effective_dt = min(dt, max(0.0, clear_elapsed - self.config.peeking_hold_delay_sec))
                    recover = max(self.config.recover_ramp_sec, 0.2)
                    self.dim_level = max(0.0, self.dim_level - (effective_dt / recover))
                    self.state = "recovering" if self.dim_level > 0.005 else "safe"
                else:
                    self.state = "shielded" if self.dim_level >= 0.995 else "dimming"
            else:
                self.dim_level = 0.0
                self.state = "safe"
                self._was_dimming = False

        if self.dim_level <= 0.001:
            self.dim_level = 0.0
            if not effective_peeking:
                self.state = "safe"
                self._was_dimming = False

        hw_val = self._sync_hardware(ts)
        return self._build_status(effective_peeking, hw_val, test_active=test_active)

    def _sync_hardware(self, ts: float) -> int:
        if self.actuator is None:
            base = 100
            floor_val = max(5, min(base, self.config.min_brightness))
            if not self.config.privacy_enabled or not self.config.hardware_dim_enabled:
                return base
            return int(round(base - self.dim_level * (base - floor_val)))
        return self.actuator.apply_dim(
            dim_level=self.dim_level,
            enabled=self.config.privacy_enabled and self.config.hardware_dim_enabled,
            min_brightness=self.config.min_brightness,
            now=ts,
        )

    def _build_status(
        self,
        peeking_detected: bool,
        current_brightness: int,
        test_active: bool = False,
    ) -> dict[str, Any]:
        overlay_opacity = round(self.dim_level * self.config.max_overlay_dim, 3)
        return {
            "enabled": self.config.privacy_enabled,
            "peekingDetected": bool(peeking_detected and self.config.privacy_enabled),
            "testPeekingActive": test_active,
            "awayMode": self.config.away_mode,
            "state": self.state,
            "dimLevel": round(self.dim_level, 3),
            "dimPercent": int(round(self.dim_level * 100)),
            "overlayOpacity": overlay_opacity,
            "hardwareDimEnabled": self.config.hardware_dim_enabled,
            "hardwareSupported": self.actuator.supported if self.actuator is not None else False,
            "currentBrightness": current_brightness,
            "baselineBrightness": self.actuator.baseline_brightness if self.actuator is not None else 100,
            "minBrightness": self.config.min_brightness,
            "requireFaceFacing": self.config.require_face_facing,
            "alertCount": self._alert_count,
        }
