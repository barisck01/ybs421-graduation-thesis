import logging
import threading
import time
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

try:
    import obd

    OBD_AVAILABLE = True
except ImportError:
    obd = None  # type: ignore[assignment]
    OBD_AVAILABLE = False
    logger.info("python-obd not installed; OBD features disabled")


class OBDReader:

    def __init__(self, port: Optional[str] = None) -> None:
        self._port = port
        self._connection: Optional[object] = None
        self._lock = threading.Lock()
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._latest_data: Dict[str, Optional[float]] = {}

    def connect(self) -> bool:
        if not OBD_AVAILABLE:
            logger.warning("Cannot connect: python-obd is not installed")
            return False

        with self._lock:
            try:
                if self._port:
                    self._connection = obd.OBD(self._port)
                else:
                    self._connection = obd.OBD()

                if self._connection.is_connected():
                    logger.info("OBD-II connected on %s", self._connection.port_name())
                    return True

                logger.warning("OBD-II adapter found but not connected")
                self._connection = None
                return False
            except Exception as exc:
                logger.error("OBD-II connection failed: %s", exc)
                self._connection = None
                return False

    @property
    def is_connected(self) -> bool:
        with self._lock:
            if self._connection is None or not OBD_AVAILABLE:
                return False
            return self._connection.is_connected()

    def _query(self, cmd: "obd.commands") -> Optional[float]:
        with self._lock:
            if self._connection is None or not OBD_AVAILABLE:
                return None
            try:
                response = self._connection.query(cmd)
                if response.is_null():
                    return None
                return float(response.value.magnitude)
            except Exception as exc:
                logger.debug("OBD query %s failed: %s", cmd.name, exc)
                return None

    def read_speed(self) -> Optional[float]:
        if not OBD_AVAILABLE:
            return None
        return self._query(obd.commands.SPEED)

    def read_rpm(self) -> Optional[float]:
        if not OBD_AVAILABLE:
            return None
        return self._query(obd.commands.RPM)

    def read_throttle(self) -> Optional[float]:
        if not OBD_AVAILABLE:
            return None
        return self._query(obd.commands.THROTTLE_POS)

    def read_steering_angle(self) -> Optional[float]:
        if not OBD_AVAILABLE:
            return None
        try:
            cmd = obd.commands["STEERING_ANGLE"]
            return self._query(cmd)
        except (KeyError, AttributeError):
            return None

    def get_all_data(self) -> Dict[str, Optional[float]]:
        return {
            "speed_kmh": self.read_speed(),
            "rpm": self.read_rpm(),
            "throttle_pct": self.read_throttle(),
            "steering_angle": self.read_steering_angle(),
        }

    def get_risk_factor(self) -> float:
        speed = self.read_speed()
        if speed is None:
            return 0.5

        if speed < 30:
            return 0.2
        if speed < 80:
            return 0.5
        if speed < 120:
            return 0.8
        return 1.0

    def start_monitoring(
        self, callback: Callable[[Dict[str, Optional[float]]], None], interval: float = 1.0
    ) -> None:
        if self._monitoring:
            logger.warning("OBD monitoring already running")
            return

        self._monitoring = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, args=(callback, interval), daemon=True
        )
        self._monitor_thread.start()
        logger.info("OBD monitoring started (interval=%.1fs)", interval)

    def _monitor_loop(
        self, callback: Callable[[Dict[str, Optional[float]]], None], interval: float
    ) -> None:
        while self._monitoring:
            data = self.get_all_data()
            self._latest_data = data
            try:
                callback(data)
            except Exception as exc:
                logger.error("OBD monitor callback error: %s", exc)
            time.sleep(interval)

    def stop_monitoring(self) -> None:
        self._monitoring = False
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=5.0)
            self._monitor_thread = None
            logger.info("OBD monitoring stopped")

    def release(self) -> None:
        self.stop_monitoring()
        with self._lock:
            if self._connection is not None and OBD_AVAILABLE:
                try:
                    self._connection.close()
                except Exception:
                    pass
                self._connection = None
                logger.info("OBD-II connection closed")
