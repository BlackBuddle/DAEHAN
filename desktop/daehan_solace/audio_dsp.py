# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Core: Pure-Python audio DSP for full-duplex voice interaction.

Includes:
- `AdaptiveRoomFloor` (3-second 150-block rolling 7th-lowest RMS noise floor)
- `is_only_hiss` (lag-1 autocorrelation <= 0.30 broadband hiss gate)
- `is_voiced_pitch` (85..340 Hz pitch-band autocorrelation detector)
- `PartitionedFdafEchoCanceller` (TF-2 25-partition Soo-Pang PBFDAF + Ochiai dual-filter
  promotion/divergence rollback + linear gain ramp + NaN circuit breaker)
- `strip_tts_self_echo` (`difflib.SequenceMatcher` self-echo stripper + KO/EN stop-word detector)

Zero OS, UI, HTTP, mmap, socket, ctypes, or subprocess imports.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import difflib
import math
import re
import struct
from typing import Sequence

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure-Python fallback verified identically
    _np = None

PCM_SAMPLE_RATE: int = 16_000
STOP_WORDS_KO_EN: tuple[str, ...] = (
    "잠깐", "멈춰", "중지", "취소", "그만", "stop", "wait", "cancel",
)
_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]+")


def pcm16_to_floats(pcm16: bytes | bytearray | Sequence[int] | Sequence[float]) -> list[float]:
    """Decode s16le bytes or numeric samples into normalized floats in [-1.0, 1.0]."""
    if isinstance(pcm16, (bytes, bytearray, memoryview)):
        n = len(pcm16) // 2
        if n <= 0:
            return []
        raw = struct.unpack(f"<{n}h", pcm16[: n * 2])
        return [s / 32768.0 for s in raw]
    out: list[float] = []
    for v in pcm16:
        fv = float(v)
        if not math.isfinite(fv):
            fv = 0.0
        elif abs(fv) > 1.5:
            fv = max(-1.0, min(1.0, fv / 32768.0))
        out.append(fv)
    return out


def compute_rms(samples: Sequence[float]) -> float:
    """Return finite RMS amplitude of normalized samples."""
    if not samples:
        return 0.0
    acc = 0.0
    for s in samples:
        if math.isfinite(s):
            acc += s * s
    return math.sqrt(acc / float(len(samples)))


class AdaptiveRoomFloor:
    """3-second (150 x 20 ms) rolling 7th-lowest RMS noise floor estimator."""

    def __init__(
        self,
        window_blocks: int = 150,
        percentile_rank: int = 7,
        min_floor: float = 0.002,
        speech_ratio: float = 2.6,
        min_speech_rms: float = 0.014,
    ) -> None:
        self._window_blocks = max(10, int(window_blocks))
        self._rank = max(1, int(percentile_rank))
        self._min_floor = max(1e-5, float(min_floor))
        self._speech_ratio = max(1.2, float(speech_ratio))
        self._min_speech_rms = max(self._min_floor, float(min_speech_rms))
        self._history: deque[float] = deque(maxlen=self._window_blocks)
        self._floor_rms: float = self._min_floor

    @property
    def floor_rms(self) -> float:
        return self._floor_rms

    @property
    def speech_threshold(self) -> float:
        return max(self._min_speech_rms, self._floor_rms * self._speech_ratio)

    def reset(self) -> None:
        self._history.clear()
        self._floor_rms = self._min_floor

    def update(self, rms: float) -> float:
        val = float(rms) if math.isfinite(rms) and rms >= 0.0 else 0.0
        self._history.append(val)
        if len(self._history) < self._rank:
            quiet_vals = [v for v in self._history if v < self._min_speech_rms]
            if quiet_vals:
                self._floor_rms = max(self._min_floor, min(quiet_vals))
            return self._floor_rms
        ordered = sorted(self._history)
        self._floor_rms = max(self._min_floor, ordered[self._rank - 1])
        return self._floor_rms

    def is_above_floor(self, rms: float) -> bool:
        return math.isfinite(rms) and rms >= self.speech_threshold


def is_only_hiss(
    pcm16: bytes | bytearray | Sequence[int] | Sequence[float],
    sample_rate: int = PCM_SAMPLE_RATE,
    max_lag1_corr: float = 0.30,
) -> bool:
    """Return True when broadband signal has lag-1 autocorrelation <= 0.30 (fan/hiss)."""
    _ = sample_rate
    xs = pcm16_to_floats(pcm16)
    n = len(xs)
    if n < 4:
        return True
    mean = sum(xs) / float(n)
    centered = [x - mean for x in xs]
    energy = sum(v * v for v in centered)
    if energy <= 1e-12:
        return True
    lag1 = sum(centered[i] * centered[i - 1] for i in range(1, n))
    r1 = lag1 / energy
    return r1 <= max_lag1_corr


def is_voiced_pitch(
    pcm16: bytes | bytearray | Sequence[int] | Sequence[float],
    sample_rate: int = PCM_SAMPLE_RATE,
    fmin_hz: float = 85.0,
    fmax_hz: float = 340.0,
    min_corr: float = 0.38,
) -> bool:
    """Return True when normalized autocorrelation exhibits periodicity in 85..340 Hz."""
    xs = pcm16_to_floats(pcm16)
    n = len(xs)
    sr = max(4000, int(sample_rate))
    min_lag = max(2, int(sr / max(1.0, float(fmax_hz))))
    max_lag = min(n - 2, int(sr / max(1.0, float(fmin_hz))))
    if max_lag <= min_lag or n < min_lag + 8:
        return False
    mean = sum(xs) / float(n)
    c = [x - mean for x in xs]
    total_e = sum(v * v for v in c)
    if total_e <= 1e-10:
        return False
    best_r = 0.0
    for lag in range(min_lag, max_lag + 1):
        span = n - lag
        num = 0.0
        e0 = 0.0
        e1 = 0.0
        for i in range(span):
            a = c[i]
            b = c[i + lag]
            num += a * b
            e0 += a * a
            e1 += b * b
        denom = math.sqrt(e0 * e1) + 1e-12
        r = num / denom
        if r > best_r:
            best_r = r
            if best_r >= min_corr:
                return True
    return best_r >= min_corr


# ---------------------------------------------------------------------------
# Pure-Python Radix-2 FFT (exact parity with TF-2 run_tf_probes.py) + optional numpy
# ---------------------------------------------------------------------------
def _fft_radix2(a: list[complex]) -> list[complex]:
    n = len(a)
    if n <= 1:
        return a
    even = _fft_radix2(a[0::2])
    odd = _fft_radix2(a[1::2])
    out = [0j] * n
    half = n // 2
    for k in range(half):
        ang = -2.0 * math.pi * k / n
        tw = complex(math.cos(ang), math.sin(ang)) * odd[k]
        out[k] = even[k] + tw
        out[k + half] = even[k] - tw
    return out


def _rfft_real(x: list[float]) -> list[complex]:
    if _np is not None:
        return [complex(v) for v in _np.fft.rfft(x).tolist()]
    return _fft_radix2([complex(v, 0.0) for v in x])[: len(x) // 2 + 1]


def _irfft_real(spec: list[complex], n: int) -> list[float]:
    if _np is not None:
        return [float(v) for v in _np.fft.irfft(spec, n=n).tolist()]
    full = list(spec) + [spec[i].conjugate() for i in range(n // 2 - 1, 0, -1)]
    res = _fft_radix2([v.conjugate() for v in full])
    return [v.real / n for v in res]


class PartitionedFdafEchoCanceller:
    """TF-2 Soo-Pang PBFDAF + Ochiai dual-filter acoustic echo canceller.

    Defaults: `block_size=256`, `partitions=25` (0.4 s @ 16 kHz, 512-pt RFFT), `step=0.5`.
    Uses `numpy.fft.rfft`/`irfft` when numpy is installed, else pure-Python radix-2 FFT.
    """

    def __init__(self, block_size: int = 256, partitions: int = 25, step: float = 0.5) -> None:
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2, got {block_size}")
        self.block_size: int = int(block_size)
        self.fft_size: int = self.block_size * 2
        self.bins: int = self.block_size + 1
        self.partitions: int = max(1, int(partitions))
        self.step: float = float(step)
        self.reset()

    def reset(self) -> None:
        self.x_prev: list[float] = [0.0] * self.block_size
        self.x_hist: list[list[complex]] = [[0j] * self.bins for _ in range(self.partitions)]
        self.w_best: list[list[complex]] = [[0j] * self.bins for _ in range(self.partitions)]
        self.w_learn: list[list[complex]] = [[0j] * self.bins for _ in range(self.partitions)]
        self.leak: float = 0.1
        self.prev_gain: float = 1.0
        self.nan_trips: int = 0
        self.promotions: int = 0
        self.rollbacks: int = 0

    def diagnostics_snapshot(self) -> dict[str, int]:
        return {"nan_trips": self.nan_trips, "promotions": self.promotions, "rollbacks": self.rollbacks}

    def process_block(self, mic: Sequence[float], ref: Sequence[float]) -> list[float]:
        b = self.block_size
        mic_list = [float(v) for v in mic]
        ref_list = [float(v) for v in ref]
        if len(mic_list) != b or len(ref_list) != b:
            return mic_list
        if not all(math.isfinite(v) for v in mic_list) or not all(math.isfinite(v) for v in ref_list):
            self.nan_trips += 1
            return [0.0 if not math.isfinite(v) else v for v in mic_list]

        x_win = self.x_prev + ref_list
        self.x_prev = list(ref_list)
        x_spec = _rfft_real(x_win)
        self.x_hist.pop()
        self.x_hist.insert(0, x_spec)

        echo_b = [0j] * self.bins
        echo_l = [0j] * self.bins
        power = [0.0] * self.bins
        for p in range(self.partitions):
            xp = self.x_hist[p]
            wb = self.w_best[p]
            wl = self.w_learn[p]
            for k in range(self.bins):
                xv = xp[k]
                echo_b[k] += wb[k] * xv
                echo_l[k] += wl[k] * xv
                power[k] += xv.real * xv.real + xv.imag * xv.imag

        y_best = _irfft_real(echo_b, self.fft_size)[b:]
        y_learn = _irfft_real(echo_l, self.fft_size)[b:]
        rest_best = [mic_list[i] - y_best[i] for i in range(b)]
        rest_learn = [mic_list[i] - y_learn[i] for i in range(b)]

        e_mic = sum(v * v for v in mic_list) + 1e-12
        e_best = sum(v * v for v in rest_best)
        e_learn = sum(v * v for v in rest_learn)
        e_echo = sum(v * v for v in y_best)

        mean_pow = sum(power) / self.bins
        err_spec = _rfft_real([0.0] * b + rest_learn)
        reg = 0.01 * mean_pow + 1e-6
        for p in range(self.partitions):
            xp = self.x_hist[p]
            grad_spec = [(xp[k].conjugate() * err_spec[k]) / (power[k] + reg) for k in range(self.bins)]
            grad_t = _irfft_real(grad_spec, self.fft_size)
            u_spec = _rfft_real(grad_t[:b] + [0.0] * b)
            wl = self.w_learn[p]
            for k in range(self.bins):
                upd = wl[k] + self.step * u_spec[k]
                if not (math.isfinite(upd.real) and math.isfinite(upd.imag)):
                    self.nan_trips += 1
                    self.w_learn = [list(row) for row in self.w_best]
                    break
                wl[k] = upd

        # Ochiai dual-filter promotion / divergence rollback
        if not math.isfinite(e_best) or e_best > 1.5 * e_mic + 1e-6:
            self.w_best = [[0j] * self.bins for _ in range(self.partitions)]
            e_best = e_mic
            rest_best = list(mic_list)
            self.rollbacks += 1
        elif math.isfinite(e_learn) and e_learn < min(0.9 * e_best, 0.35 * e_mic):
            self.w_best = [list(row) for row in self.w_learn]
            e_best = e_learn
            rest_best = rest_learn
            self.promotions += 1
        elif not math.isfinite(e_learn) or e_learn > 2.0 * e_best + 1e-6:
            self.w_learn = [list(row) for row in self.w_best]
            self.rollbacks += 1

        # Residual echo suppression with smooth linear gain ramp
        if math.isfinite(e_echo) and e_echo > 1e-6:
            est = max(0.01, min(1.0, e_best / (e_echo + 1e-12)))
            self.leak = min(est, self.leak * 1.005)
        target_gain = max(0.05, min(1.0, 1.0 - 4.0 * self.leak * e_echo / (e_best + 1e-12)))
        if not math.isfinite(target_gain):
            target_gain = 1.0
            self.nan_trips += 1
        out: list[float] = []
        for i in range(b):
            g = self.prev_gain + (target_gain - self.prev_gain) * ((i + 1) / b)
            val = rest_best[i] * g
            out.append(val if math.isfinite(val) else 0.0)
        self.prev_gain = target_gain
        return out


@dataclass(frozen=True)
class SelfEchoStripResult:
    cleaned_text: str
    is_self_echo: bool
    echo_share: float
    stop_word_detected: bool
    matched_stop_word: str | None


def detect_stop_word(text: str) -> str | None:
    """Detect explicit KO/EN barge-in cancellation stop-words."""
    low = text.strip().lower()
    if not low:
        return None
    tokens = _WORD_RE.findall(low)
    for sw in STOP_WORDS_KO_EN:
        if sw in tokens or (len(sw) >= 2 and any(tok.startswith(sw) for tok in tokens)):
            return sw
    return None


def strip_tts_self_echo(
    heard_text: str,
    active_tts_text: str,
    share_threshold: float = 0.60,
) -> SelfEchoStripResult:
    """Strip TTS self-echo using `difflib.SequenceMatcher` while preserving genuine stop-words."""
    heard = heard_text.strip()
    tts = active_tts_text.strip()
    if not heard:
        return SelfEchoStripResult("", True, 1.0, False, None)
    if not tts:
        sw = detect_stop_word(heard)
        return SelfEchoStripResult(heard, False, 0.0, sw is not None, sw)

    heard_low = heard.lower()
    tts_low = tts.lower()
    matcher = difflib.SequenceMatcher(None, heard_low, tts_low, autojunk=False)
    matched_chars = 0
    keep_chunks: list[str] = []
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            matched_chars += (i2 - i1)
        else:
            chunk = heard[i1:i2].strip(" ,.!?;:")
            if chunk:
                keep_chunks.append(chunk)

    echo_share = matched_chars / float(max(1, len(heard_low)))
    residual = " ".join(keep_chunks).strip()
    sw = detect_stop_word(residual) if residual else None
    if sw is not None:
        return SelfEchoStripResult(residual, False, echo_share, True, sw)
    is_echo = (echo_share >= float(share_threshold)) or (not residual)
    return SelfEchoStripResult(
        cleaned_text="" if is_echo else residual,
        is_self_echo=is_echo,
        echo_share=echo_share,
        stop_word_detected=False,
        matched_stop_word=None,
    )
