import logging
import os
import threading
import time
from enum import Enum
from typing import Optional

import numpy as np

from config import (
    ALARM_COOLDOWN_SECONDS,
    ALARM_SOUND_PATH,
    PREDICTION_ALARM_COOLDOWN_SECONDS,
    PREDICTION_CHIME_PATH,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    SEVERITY_PREDICTION,
    TTS_COOLDOWN_SECONDS,
    TTS_ENABLED,
    TTS_LANGUAGE,
    TTS_RATE,
)
from utils.tts_engine import TTSEngine

logger = logging.getLogger(__name__)

try:
    import pygame
    import pygame.mixer

    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    logger.warning(
        "pygame not installed -- alarm sounds will be disabled. "
        "Install with: pip install pygame"
    )

try:
    from scipy.io import wavfile as scipy_wavfile

    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logger.warning(
        "scipy not installed -- cannot generate alarm.wav programmatically. "
        "Install with: pip install scipy"
    )


class AlarmSeverity(Enum):
    PREDICTION = SEVERITY_PREDICTION  # soft early warning
    LOW = SEVERITY_LOW
    MEDIUM = SEVERITY_MEDIUM
    HIGH = SEVERITY_HIGH


SAMPLE_RATE = 44100


def _sine_wave(frequency: float, duration: float, volume: float = 0.8) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    wave = volume * np.sin(2 * np.pi * frequency * t)
    fade_samples = min(int(SAMPLE_RATE * 0.005), len(wave) // 4)
    if fade_samples > 0:
        fade_in = np.linspace(0, 1, fade_samples)
        fade_out = np.linspace(1, 0, fade_samples)
        wave[:fade_samples] *= fade_in
        wave[-fade_samples:] *= fade_out
    return (wave * 32767).astype(np.int16)


def _silence(duration: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * duration), dtype=np.int16)


def generate_alarm_sound(output_path: Optional[str] = None) -> str:
    if not SCIPY_AVAILABLE:
        raise RuntimeError(
            "scipy is required to generate alarm sounds. "
            "Install with: pip install scipy"
        )

    if output_path is None:
        output_path = ALARM_SOUND_PATH

    if not os.path.isabs(output_path):
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), output_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    parts = [
        _sine_wave(880, 0.15, 0.7),
        _silence(0.08),
        _sine_wave(1100, 0.15, 0.8),
        _silence(0.08),
        _sine_wave(1400, 0.20, 0.9),
        _silence(0.30),
        _sine_wave(880, 0.15, 0.7),
        _silence(0.08),
        _sine_wave(1100, 0.15, 0.8),
        _silence(0.08),
        _sine_wave(1400, 0.20, 0.9),
        _silence(0.30),
    ]
    audio = np.concatenate(parts)

    scipy_wavfile.write(output_path, SAMPLE_RATE, audio)
    logger.info("Generated alarm sound: %s", output_path)
    return output_path


def generate_prediction_chime(output_path: Optional[str] = None) -> str:
    """Generate a softer, lower-frequency single chime for prediction alerts."""
    if not SCIPY_AVAILABLE:
        raise RuntimeError(
            "scipy is required to generate alarm sounds. "
            "Install with: pip install scipy"
        )

    if output_path is None:
        output_path = PREDICTION_CHIME_PATH

    if not os.path.isabs(output_path):
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), output_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Single soft tone: 440Hz, 0.2s, volume 0.5
    audio = _sine_wave(440, 0.2, 0.5)

    scipy_wavfile.write(output_path, SAMPLE_RATE, audio)
    logger.info("Generated prediction chime: %s", output_path)
    return output_path


class AlarmManager:

    def __init__(self, sound_path: Optional[str] = None):
        self._lock = threading.Lock()
        self._enabled = True
        self._volume = 0.8
        self._playing = False
        self._play_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_trigger_time = 0.0
        self._current_severity: Optional[AlarmSeverity] = None
        self._mixer_ready = False

        self._tts_engine = TTSEngine(
            enabled=TTS_ENABLED,
            language=TTS_LANGUAGE,
            rate=TTS_RATE,
            cooldown_seconds=TTS_COOLDOWN_SECONDS,
        )

        self._sound_path = sound_path or ALARM_SOUND_PATH
        if not os.path.isabs(self._sound_path):
            self._sound_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), self._sound_path
            )

        if not os.path.isfile(self._sound_path):
            try:
                generate_alarm_sound(self._sound_path)
            except RuntimeError:
                logger.warning(
                    "Could not generate alarm sound (scipy missing). "
                    "Alarm will run without audio."
                )

        # Generate prediction chime if missing
        self._prediction_chime_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), PREDICTION_CHIME_PATH
        )
        if not os.path.isfile(self._prediction_chime_path):
            try:
                generate_prediction_chime(self._prediction_chime_path)
            except RuntimeError:
                logger.warning(
                    "Could not generate prediction chime (scipy missing). "
                    "Prediction alarm will run without audio."
                )

        self._init_mixer()

    def _init_mixer(self) -> None:
        if not PYGAME_AVAILABLE:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=1024)
            pygame.mixer.music.set_volume(self._volume)
            self._mixer_ready = True
            logger.info("pygame mixer initialised successfully.")
        except Exception as exc:
            logger.warning("Failed to initialise pygame mixer: %s", exc)
            self._mixer_ready = False

    def _play_sound_once(self) -> None:
        if not self._mixer_ready or not os.path.isfile(self._sound_path):
            return
        try:
            pygame.mixer.music.load(self._sound_path)
            pygame.mixer.music.set_volume(self._volume)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy() and not self._stop_event.is_set():
                time.sleep(0.05)
        except Exception as exc:
            logger.error("Error playing alarm sound: %s", exc)

    def _alarm_loop_prediction(self) -> None:
        """Single soft chime for prediction. No repeat."""
        if self._mixer_ready:
            try:
                chime_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), PREDICTION_CHIME_PATH)
                if os.path.isfile(chime_path):
                    pygame.mixer.music.load(chime_path)
                    pygame.mixer.music.set_volume(self._volume * 0.6)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy() and not self._stop_event.is_set():
                        time.sleep(0.05)
            except Exception as exc:
                logger.error("Error playing prediction chime: %s", exc)
        with self._lock:
            self._playing = False

    def _alarm_loop_low(self) -> None:
        for _ in range(2):
            if self._stop_event.is_set():
                return
            self._play_sound_once()
            if self._stop_event.is_set():
                return
            time.sleep(0.5)
        with self._lock:
            self._playing = False

    def _alarm_loop_medium(self) -> None:
        while not self._stop_event.is_set():
            self._play_sound_once()
            if self._stop_event.is_set():
                return
            self._stop_event.wait(0.2)
        with self._lock:
            self._playing = False

    def _alarm_loop_high(self) -> None:
        if self._mixer_ready:
            try:
                pygame.mixer.music.set_volume(min(1.0, self._volume * 1.25))
            except Exception:
                pass
        while not self._stop_event.is_set():
            self._play_sound_once()
        with self._lock:
            self._playing = False

    def trigger(self, severity: str) -> None:
        with self._lock:
            if not self._enabled:
                return

            now = time.time()

            try:
                sev = AlarmSeverity(severity)
            except ValueError:
                logger.warning("Unknown alarm severity '%s', defaulting to LOW", severity)
                sev = AlarmSeverity.LOW

            # Use prediction-specific cooldown for PREDICTION severity
            cooldown = (
                PREDICTION_ALARM_COOLDOWN_SECONDS
                if sev == AlarmSeverity.PREDICTION
                else ALARM_COOLDOWN_SECONDS
            )
            if now - self._last_trigger_time < cooldown:
                return

            severity_order = {
                AlarmSeverity.PREDICTION: 0,
                AlarmSeverity.LOW: 1,
                AlarmSeverity.MEDIUM: 2,
                AlarmSeverity.HIGH: 3,
            }
            if self._playing and self._current_severity is not None:
                if severity_order.get(sev, 0) <= severity_order.get(self._current_severity, 0):
                    return

            self._last_trigger_time = now
            self._current_severity = sev

        self._stop_internal()

        loop_fn = {
            AlarmSeverity.PREDICTION: self._alarm_loop_prediction,
            AlarmSeverity.LOW: self._alarm_loop_low,
            AlarmSeverity.MEDIUM: self._alarm_loop_medium,
            AlarmSeverity.HIGH: self._alarm_loop_high,
        }[sev]

        with self._lock:
            self._playing = True
            self._stop_event.clear()

        self._play_thread = threading.Thread(target=loop_fn, daemon=True, name="alarm-player")
        self._play_thread.start()
        logger.info("Alarm triggered: severity=%s", sev.value)

        self._tts_engine.speak_alert(sev.value)

    def stop(self) -> None:
        with self._lock:
            was_playing = self._playing
        self._stop_internal()
        if was_playing:
            logger.info("Alarm stopped.")

    def _stop_internal(self) -> None:
        self._stop_event.set()
        if self._mixer_ready:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        if self._play_thread is not None and self._play_thread.is_alive():
            self._play_thread.join(timeout=2.0)
        with self._lock:
            self._playing = False
            self._current_severity = None

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled
        if not enabled:
            self.stop()
        logger.info("Alarm %s.", "enabled" if enabled else "disabled")

    def set_volume(self, volume: float) -> None:
        volume = max(0.0, min(1.0, volume))
        with self._lock:
            self._volume = volume
        if self._mixer_ready:
            try:
                pygame.mixer.music.set_volume(volume)
            except Exception:
                pass
        logger.debug("Alarm volume set to %.2f", volume)

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def tts_enabled(self) -> bool:
        return self._tts_engine.enabled

    @tts_enabled.setter
    def tts_enabled(self, value: bool) -> None:
        self._tts_engine.set_enabled(value)

    def cleanup(self) -> None:
        self.stop()
        if self._mixer_ready:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self._mixer_ready = False
        logger.info("AlarmManager cleaned up.")


def _ensure_default_sound() -> None:
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, ALARM_SOUND_PATH)
    if not os.path.isfile(path):
        try:
            generate_alarm_sound(path)
        except RuntimeError:
            logger.debug("Skipping alarm sound generation (scipy not available).")

    chime_path = os.path.join(base, PREDICTION_CHIME_PATH)
    if not os.path.isfile(chime_path):
        try:
            generate_prediction_chime(chime_path)
        except RuntimeError:
            logger.debug("Skipping prediction chime generation (scipy not available).")


_ensure_default_sound()


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    print("Generating alarm sound...")
    p = generate_alarm_sound()
    print(f"Alarm sound written to: {p}")

    mgr = AlarmManager()
    print("Playing LOW alarm (2 beeps)...")
    mgr.trigger(SEVERITY_LOW)
    time.sleep(4)

    print("Playing MEDIUM alarm (repeating pattern)...")
    mgr.trigger(SEVERITY_MEDIUM)
    time.sleep(4)
    mgr.stop()

    print("Playing HIGH alarm (continuous)...")
    mgr.trigger(SEVERITY_HIGH)
    time.sleep(3)
    mgr.stop()

    mgr.cleanup()
    print("Done.")
