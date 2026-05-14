import logging
import subprocess
import threading
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)

MESSAGES = {
    "en": {
        "low": "Please take a break soon, you seem tired.",
        "medium": "Warning! Your eyes are closing. Stay alert!",
        "high": "DANGER! Pull over immediately! You are falling asleep!",
        "micro_sleep": "EMERGENCY! Micro-sleep detected! Stop driving NOW!",
    },
    "tr": {
        "low": "Lutfen yakinda mola verin, yorgun gorunuyorsunuz.",
        "medium": "Uyari! Gozleriniz kapaniyor. Dikkatli olun!",
        "high": "TEHLIKE! Derhal kenara cekin! Uyuyorsunuz!",
        "micro_sleep": "ACIL! Mikro uyku tespit edildi! Hemen durun!",
    },
}


class TTSEngine:

    def __init__(
        self,
        enabled: bool = True,
        language: str = "en",
        rate: int = 180,
        cooldown_seconds: float = 10.0,
    ):
        self._lock = threading.Lock()
        self._enabled = enabled
        self._language = language
        self._rate = rate
        self._cooldown_seconds = cooldown_seconds

        self._last_speak_times: Dict[str, float] = {}

        self._pyttsx3_engine = None
        self._backend = "none"
        self._init_pyttsx3()

        if self._backend == "none":
            self._init_macos_say()

        if self._backend == "none":
            logger.warning(
                "No TTS backend available. Voice alerts will be logged only. "
                "Install pyttsx3 (pip install pyttsx3) or run on macOS for `say` fallback."
            )
        else:
            logger.info("TTS engine initialised with backend: %s", self._backend)

    def _init_pyttsx3(self) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            self._pyttsx3_engine = engine
            self._backend = "pyttsx3"
        except Exception as exc:
            logger.debug("pyttsx3 not available: %s", exc)

    def _init_macos_say(self) -> None:
        try:
            result = subprocess.run(
                ["which", "say"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                self._backend = "macos_say"
        except Exception as exc:
            logger.debug("macOS say command not available: %s", exc)

    def speak(self, text: str, blocking: bool = False) -> None:
        with self._lock:
            if not self._enabled:
                return

        if blocking:
            self._do_speak(text)
        else:
            t = threading.Thread(
                target=self._do_speak, args=(text,), daemon=True, name="tts-speak"
            )
            t.start()

    def _do_speak(self, text: str) -> None:
        backend = self._backend

        if backend == "pyttsx3":
            try:
                self._pyttsx3_engine.say(text)
                self._pyttsx3_engine.runAndWait()
            except Exception as exc:
                logger.error("pyttsx3 speak error: %s", exc)
        elif backend == "macos_say":
            try:
                cmd = ["say"]
                if self._language == "tr":
                    cmd.extend(["-v", "Yelda"])
                cmd.extend(["-r", str(self._rate), text])
                subprocess.run(cmd, capture_output=True, timeout=30)
            except Exception as exc:
                logger.error("macOS say error: %s", exc)
        else:
            logger.info("TTS (no backend): %s", text)

    def speak_alert(self, severity: str, language: Optional[str] = None) -> None:
        with self._lock:
            if not self._enabled:
                return

            now = time.time()
            last = self._last_speak_times.get(severity, 0.0)
            if now - last < self._cooldown_seconds:
                return
            self._last_speak_times[severity] = now

        lang = language or self._language
        messages = MESSAGES.get(lang, MESSAGES["en"])
        text = messages.get(severity)
        if text is None:
            logger.warning("No TTS message for severity '%s'", severity)
            return

        logger.info("TTS alert [%s/%s]: %s", severity, lang, text)
        self.speak(text, blocking=False)

    def set_language(self, lang: str) -> None:
        with self._lock:
            self._language = lang
        logger.info("TTS language set to: %s", lang)

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = enabled
        logger.info("TTS %s.", "enabled" if enabled else "disabled")

    def set_rate(self, rate: int) -> None:
        with self._lock:
            self._rate = rate
        if self._pyttsx3_engine is not None:
            try:
                self._pyttsx3_engine.setProperty("rate", rate)
            except Exception:
                pass
        logger.info("TTS rate set to: %d wpm", rate)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def language(self) -> str:
        with self._lock:
            return self._language

    @property
    def backend(self) -> str:
        return self._backend
