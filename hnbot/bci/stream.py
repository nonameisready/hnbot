"""EEG sources: the NeuroNode EEG through BrainFlow, or a simulator.

NeuroNode EEG (ADS1299) speaks the OpenBCI protocol, so BrainFlow drives it
with the Cyton board ids:
  8 ch   -> cyton         (USB dongle, --serial-port)
  16 ch  -> cyton_daisy   (USB dongle, --serial-port)
  Wi-Fi  -> cyton_wifi / cyton_daisy_wifi (--ip-address of the amplifier)
If the amplifier firmware is set to stream LSL instead, point OpenBCI GUI /
the vendor tool at LSL and use board "streaming" or adapt `LSLSource`.
"""
from __future__ import annotations

import threading
import time
from typing import Optional, Sequence

import numpy as np

from .ssvep import synth_ssvep

BOARDS = {
    "synthetic": "SYNTHETIC_BOARD",
    "cyton": "CYTON_BOARD",
    "cyton_daisy": "CYTON_DAISY_BOARD",
    "cyton_wifi": "CYTON_WIFI_BOARD",
    "cyton_daisy_wifi": "CYTON_DAISY_WIFI_BOARD",
}


class Source:
    fs: float
    channels: int

    def start(self) -> None: ...
    def window(self, n: int) -> Optional[np.ndarray]:
        """Latest n samples as samples × channels, or None if not enough yet."""
    def stop(self) -> None: ...


class BrainFlowSource(Source):
    def __init__(self, board: str = "cyton", serial_port: str = "", ip_address: str = "",
                 ip_port: int = 0, channels: Optional[Sequence[int]] = None):
        from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

        if board not in BOARDS:
            raise ValueError(f"board must be one of {', '.join(BOARDS)}")
        self.board_id = getattr(BoardIds, BOARDS[board]).value
        p = BrainFlowInputParams()
        p.serial_port, p.ip_address = serial_port, ip_address
        if ip_port:
            p.ip_port = ip_port
        self.shim = BoardShim(self.board_id, p)
        self.fs = float(BoardShim.get_sampling_rate(self.board_id))
        eeg = BoardShim.get_eeg_channels(self.board_id)
        # `channels` are 0-based indices into the EEG channel list (e.g. the
        # electrodes you placed on O1/Oz/O2/PO3/POz/PO4). Default: all.
        self.rows = [eeg[i] for i in channels] if channels else list(eeg)
        self.channels = len(self.rows)

    def start(self) -> None:
        self.shim.prepare_session()
        self.shim.start_stream(45000)

    def window(self, n: int) -> Optional[np.ndarray]:
        data = self.shim.get_current_board_data(n)
        if data.shape[1] < n:
            return None
        return data[self.rows].T

    def stop(self) -> None:
        try:
            self.shim.stop_stream()
        finally:
            self.shim.release_session()


class SimSource(Source):
    """Continuous synthetic EEG. Set `.gaze` to a frequency (or None) to
    pretend the user is looking at that tile."""

    def __init__(self, fs: float = 250.0, channels: int = 8, snr: float = 0.6, seed: Optional[int] = None):
        self.fs, self.channels, self.snr = fs, channels, snr
        self.gaze: Optional[float] = None
        self._buf = np.zeros((0, channels))
        self._t = 0.0
        self._last = None
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(seed)
        self._phase = float(self._rng.uniform(0, 6.28))

    def start(self) -> None:
        self._last = time.monotonic()

    def _pump(self):
        now = time.monotonic()
        dt = now - (self._last or now)
        n = int(dt * self.fs)
        if n <= 0:
            return
        self._last += n / self.fs
        chunk = synth_ssvep(self.gaze, self.fs, n / self.fs, self.channels, self.snr,
                            seed=int(self._rng.integers(1 << 31)), t0=self._t, phase=self._phase)
        self._t += n / self.fs
        self._buf = np.vstack([self._buf, chunk])[-int(self.fs * 10):]

    def window(self, n: int) -> Optional[np.ndarray]:
        with self._lock:
            self._pump()
            return self._buf[-n:].copy() if len(self._buf) >= n else None

    def stop(self) -> None:
        pass
