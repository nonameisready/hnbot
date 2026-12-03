"""SSVEP decoding with CCA (canonical correlation analysis).

The user looks at one of several tiles flickering at different frequencies;
the visual cortex (occipital electrodes O1/Oz/O2, PO3/POz/PO4) follows that
frequency. For each candidate frequency we correlate the EEG window with
sine/cosine references (plus harmonics) and pick the best match. No
per-user training is needed.

A `Decider` adds the safety layer a robot needs: a command only fires when the
same target wins several windows in a row with a clear margin, and then a
refractory period prevents double triggers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import signal


def references(freqs: Sequence[float], fs: float, n: int, harmonics: int = 3) -> list[np.ndarray]:
    t = np.arange(n) / fs
    out = []
    for f in freqs:
        cols = []
        for h in range(1, harmonics + 1):
            cols += [np.sin(2 * np.pi * h * f * t), np.cos(2 * np.pi * h * f * t)]
        out.append(np.column_stack(cols))
    return out


def cca_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Largest canonical correlation between column spaces of x (n×c) and y (n×k)."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    qx, _ = np.linalg.qr(x)
    qy, _ = np.linalg.qr(y)
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(s[0], 0.0, 1.0))


@dataclass
class Preprocessor:
    fs: float
    band: tuple[float, float] = (6.0, 45.0)
    notch: Optional[float] = 50.0  # mains (use 60 in the US)

    def __post_init__(self):
        nyq = self.fs / 2
        hi = min(self.band[1], nyq * 0.9)
        self.sos = signal.butter(4, [self.band[0] / nyq, hi / nyq], btype="band", output="sos")
        self.notch_ba = None
        if self.notch and self.notch < nyq:
            self.notch_ba = signal.iirnotch(self.notch, 30, self.fs)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: samples × channels."""
        y = signal.sosfiltfilt(self.sos, x, axis=0)
        if self.notch_ba is not None:
            y = signal.filtfilt(*self.notch_ba, y, axis=0)
        return y


@dataclass
class SSVEPClassifier:
    freqs: Sequence[float]
    fs: float
    window_s: float = 2.0
    harmonics: int = 3
    filter: bool = True

    def __post_init__(self):
        self.n = int(round(self.window_s * self.fs))
        self.refs = references(self.freqs, self.fs, self.n, self.harmonics)
        self.pre = Preprocessor(self.fs) if self.filter else None

    def scores(self, window: np.ndarray) -> np.ndarray:
        """window: samples × channels (at least `n` samples; the last n are used)."""
        x = np.asarray(window, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if self.pre is not None:
            x = self.pre(x)
        x = x[-self.n:]
        if len(x) < self.n:
            raise ValueError(f"need {self.n} samples, got {len(x)}")
        return np.array([cca_corr(x, r) for r in self.refs])

    def classify(self, window: np.ndarray) -> tuple[int, np.ndarray]:
        s = self.scores(window)
        return int(np.argmax(s)), s


@dataclass
class Decider:
    """Debounce: fire when the same target wins `hold` consecutive windows with
    corr >= `threshold` and a margin >= `margin` over the runner-up. After a
    command fires, the same tile can only fire again once the user has looked
    away (no more repeat orders from one long stare)."""

    threshold: float = 0.35
    margin: float = 0.08
    hold: int = 3
    refractory_s: float = 3.0
    _streak_idx: int = field(default=-1, init=False)
    _streak: int = field(default=0, init=False)
    _last_fire: float = field(default=-1e9, init=False)
    _blocked: int = field(default=-1, init=False)  # last fired target, until the user looks away

    def update(self, scores: np.ndarray, now: float) -> Optional[int]:
        if now - self._last_fire < self.refractory_s:  # don't build a streak while cooling down
            self._streak, self._streak_idx = 0, -1
            return None
        order = np.argsort(scores)[::-1]
        best, second = int(order[0]), float(scores[order[1]]) if len(scores) > 1 else 0.0
        confident = scores[best] >= self.threshold and scores[best] - second >= self.margin
        if not confident or best != self._blocked:
            self._blocked = -1
        if best == self._blocked:  # still staring at the tile that just fired
            return None
        if not confident:
            self._streak, self._streak_idx = 0, -1
            return None
        if best == self._streak_idx:
            self._streak += 1
        else:
            self._streak_idx, self._streak = best, 1
        if self._streak >= self.hold:
            self._last_fire = now
            self._streak, self._streak_idx = 0, -1
            self._blocked = best
            return best
        return None


def synth_ssvep(freq: Optional[float], fs: float, seconds: float, channels: int = 8,
                snr: float = 0.6, seed: Optional[int] = None, t0: float = 0.0,
                phase: Optional[float] = None) -> np.ndarray:
    """Synthetic EEG (pink-ish noise + alpha) with an optional SSVEP at `freq`
    on the occipital channels (last 3). Used by tests and the simulator."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    t = t0 + np.arange(n) / fs
    white = rng.standard_normal((n, channels))
    b, a = signal.butter(1, 0.3)
    noise = signal.lfilter(b, a, white, axis=0) * 2 + white * 0.5
    ph = rng.uniform(0, 6.28) if phase is None else phase
    noise += 0.8 * np.sin(2 * np.pi * 10.3 * t + ph)[:, None] * np.linspace(0.4, 1.0, channels)
    if freq:
        ssvep = np.sin(2 * np.pi * freq * t + ph) + 0.4 * np.sin(2 * np.pi * 2 * freq * t + ph)
        gains = np.zeros(channels)
        gains[-3:] = snr * 2.0
        gains[:-3] = snr * 0.3
        noise += ssvep[:, None] * gains
    return noise * 10.0  # µV-ish
