import time
import threading
import numpy as np
from loguru import logger
from config.config_loader import get_config
import sounddevice as sd


class TimingSync:
    def __init__(self):
        cfg = get_config()
        self.sample_rate = cfg["audio"]["sample_rate"]
        self.channels = cfg["audio"].get("channels", 1)
        self.response_delay_ms = cfg["timing"]["response_delay_ms"]
        self.max_hold_ms = cfg["timing"]["max_hold_ms"]
        self.output_device = cfg["audio"]["output_device"]
        self.volume = cfg["output"]["volume"]

        self._buffer_lock = threading.Lock()
        self._pending: list[np.ndarray] = []
        self._had_content_last_note: bool = False
        self._last_onset_perf: float = 0.0

        self._current_tempo_bpm: float = 0.0
        self._stream: sd.OutputStream | None = None
        self._running = False

    def start(self):
        self._running = True
        self._pending = []
        self._had_content_last_note = False
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            device=self.output_device,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        logger.info("TimingSync output stream started")

    def stop(self):
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                logger.debug(f"TimingSync stream close error (non-fatal): {e}")
            self._stream = None
        logger.info("TimingSync stopped")

    def update_tempo(self, bpm: float):
        self._current_tempo_bpm = bpm

    def schedule(self, audio: np.ndarray, action: str):
        if action == "rest":
            return

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.reshape(-1)

        max_samples = int(self.max_hold_ms / 1000.0 * self.sample_rate)

        with self._buffer_lock:
            backlog = sum(len(c) for c in self._pending)
            if backlog + len(audio) > max_samples:
                logger.debug("Playback backlog too large, dropping incoming chunk")
                return

            is_new_onset = (action == "sing") or not self._had_content_last_note
            if is_new_onset:
                delay_s = self._compute_onset_delay_s()
                if delay_s > 0:
                    self._pending.append(np.zeros(int(delay_s * self.sample_rate), dtype=np.float32))
                self._last_onset_perf = time.perf_counter() + delay_s

            self._pending.append(audio)
            self._had_content_last_note = True

    def _compute_onset_delay_s(self) -> float:
        base = self.response_delay_ms / 1000.0
        if self._current_tempo_bpm <= 0 or self._last_onset_perf <= 0:
            return base

        beat_dur = 60.0 / self._current_tempo_bpm
        elapsed = time.perf_counter() - self._last_onset_perf
        phase = elapsed % beat_dur
        remaining = beat_dur - phase

        if remaining < beat_dur * 0.25:
            return remaining
        if remaining > beat_dur * 0.75:
            return beat_dur - phase
        return base

    def _callback(self, outdata, frames, time_info, status):
        if status:
            logger.debug(f"TimingSync stream status: {status}")

        out = np.zeros(frames, dtype=np.float32)
        filled = 0
        with self._buffer_lock:
            while filled < frames and self._pending:
                chunk = self._pending[0]
                take = min(len(chunk), frames - filled)
                out[filled:filled + take] = chunk[:take]
                filled += take
                if take < len(chunk):
                    self._pending[0] = chunk[take:]
                else:
                    self._pending.pop(0)
            if not self._pending:
                self._had_content_last_note = False

        if self.channels == 1:
            outdata[:, 0] = out
        else:
            outdata[:] = np.tile(out.reshape(-1, 1), (1, self.channels))

    def flush(self):
        with self._buffer_lock:
            self._pending.clear()
            self._had_content_last_note = False
