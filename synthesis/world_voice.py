from __future__ import annotations

import math
import numpy as np

try:
    import pyworld as _pw
    HAS_WORLD = True
except Exception:  # pragma: no cover
    _pw = None
    HAS_WORLD = False

FRAME_PERIOD_MS = 5.0

SLOW_S = 0.40

DEV_KEEP = 0.6
DEV_MAX_CENTS = 30.0

F0_FLOOR_RATIO = 0.45
F0_CEIL_RATIO = 2.2

SEAM_FADE_S = 0.008

PORTAMENTO_S = 0.05

LF_CUT_HZ = 90.0


def _moving_average(vals: np.ndarray, win: int) -> np.ndarray:
    win = max(1, int(win))
    if win <= 1 or vals.size <= 1:
        return vals.copy()
    pad = win // 2
    padded = np.pad(vals, (pad, pad), mode="edge")
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(padded, kernel, mode="valid")[:vals.size]

def analyze_performance(take: np.ndarray, sr: int, register_hz: float = 0.0):
    if not HAS_WORLD:
        return None
    x = np.ascontiguousarray(np.asarray(take, dtype=np.float64))
    if x.size < int(0.25 * sr) or not np.any(np.isfinite(x)):
        return None
    nyq = 0.5 * float(sr)
    if register_hz and register_hz > 0:
        floor = max(50.0, float(register_hz) * F0_FLOOR_RATIO)
        ceil = min(nyq * 0.90, float(register_hz) * F0_CEIL_RATIO)
        if ceil <= floor * 1.25:
            ceil = min(nyq * 0.90, floor * 1.25)
    else:
        floor, ceil = 65.0, min(nyq * 0.90, 1200.0)
    try:
        f0, t = _pw.harvest(x, sr, f0_floor=float(floor), f0_ceil=float(ceil),
                            frame_period=FRAME_PERIOD_MS)
        f0 = np.ascontiguousarray(_pw.stonemask(x, f0, t, sr), dtype=np.float64)
        sp = np.ascontiguousarray(_pw.cheaptrick(x, f0, t, sr), dtype=np.float64)
        ap = np.ascontiguousarray(_pw.d4c(x, f0, t, sr), dtype=np.float64)
    except Exception:
        return None
    n = int(len(f0))
    if n < 4 or sp.size == 0 or ap.size == 0:
        return None

    voiced = np.isfinite(f0) & (f0 > 0)
    hz = np.where(voiced, f0, 0.0)
    dev = np.zeros(n, dtype=np.float64)
    if int(voiced.sum()) >= 4:
        idx = np.arange(n)
        filled = np.interp(idx, idx[voiced], hz[voiced])
        slow = _moving_average(filled, int(round(SLOW_S * 1000.0 / FRAME_PERIOD_MS)))
        fast = 1200.0 * np.log2(np.maximum(filled, 1e-6) / np.maximum(slow, 1e-6))
        dev = np.clip(fast * DEV_KEEP, -DEV_MAX_CENTS, DEV_MAX_CENTS)
        dev[~voiced] = 0.0

    frame_period_s = FRAME_PERIOD_MS / 1000.0
    return {
        "f0": hz,
        "sp": sp,
        "ap": ap,
        "dev_cents": dev,
        "voiced": voiced,
        "n_frames": n,
        "frame_period_s": frame_period_s,
        "register_hz": float(register_hz or 0.0),
        "f0_floor": float(floor),
        "f0_ceil": float(ceil),
    }

def _high_pass(x: np.ndarray, sr: int, cut_hz: float = LF_CUT_HZ) -> np.ndarray:
    try:
        from scipy.signal import butter, sosfiltfilt
    except Exception:  # pragma: no cover
        return x
    nyq = 0.5 * float(sr)
    if not (0.0 < cut_hz < nyq * 0.9) or x.size < 64:
        return x
    try:
        sos = butter(4, cut_hz / nyq, btype="highpass", output="sos")
        return sosfiltfilt(sos, x)
    except Exception:  # pragma: no cover
        return x

def sing_along(perf: dict, sr: int, n_samples: int, base_hz: float,
               curve_cents: np.ndarray | None = None) -> np.ndarray:
    sr_f = float(sr)
    frame_period_s = float(perf["frame_period_s"])
    frame_len = max(1, int(round(sr_f * frame_period_s)))
    n_frames = max(1, int(math.ceil(n_samples / frame_len)))
    take_n = int(perf["n_frames"])
    sp_take = perf["sp"]
    ap_take = perf["ap"]

    if take_n <= 0 or sp_take.size == 0:
        return np.zeros(n_samples, dtype=np.float32)

    idx = np.arange(n_frames, dtype=np.int64) % take_n
    sp = np.ascontiguousarray(sp_take[idx], dtype=np.float64)
    ap = np.ascontiguousarray(ap_take[idx], dtype=np.float64)
    voiced = perf["voiced"][idx]
    dev = perf["dev_cents"][idx]

    target = np.full(n_frames, float(base_hz) if base_hz > 0 else 0.0, dtype=np.float64)
    if curve_cents is not None:
        cents = np.asarray(curve_cents, dtype=np.float64)
        if cents.size != n_frames:
            cents = np.interp(np.linspace(0.0, 1.0, n_frames),
                              np.linspace(0.0, 1.0, max(cents.size, 1)), cents)
        target = target * np.exp2(_moving_average(cents, int(round(PORTAMENTO_S / frame_period_s))) / 1200.0)
    target = target * np.exp2(dev / 1200.0)
    f0 = np.where(voiced & (target > 0), target, 0.0)
    f0 = np.ascontiguousarray(f0, dtype=np.float64)

    if not np.any(f0 > 0):
        return np.zeros(n_samples, dtype=np.float32)

    try:
        y = _pw.synthesize(f0, sp, ap, int(sr), frame_period=FRAME_PERIOD_MS)
    except Exception:
        return np.zeros(n_samples, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)[:n_samples]
    if y.size < n_samples:
        y = np.pad(y, (0, n_samples - y.size))

    sung = f0[f0 > 0]
    cut = LF_CUT_HZ
    if sung.size:
        low = float(np.percentile(sung, 5))
        if low < 100.0:
            cut = max(30.0, low * 0.6)
    y = _high_pass(y, int(round(sr_f)), cut_hz=cut)

    fade = int(round(SEAM_FADE_S * sr_f))
    if fade > 1 and n_frames > take_n:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        for seam in range(take_n, n_frames, take_n):
            a = seam * frame_len
            b = min(n_samples, a + fade)
            if b > a:
                y[a:b] *= ramp[: b - a]
            a0 = max(0, a - fade)
            if a > a0:
                y[a0:a] *= ramp[: a - a0][::-1]
    return y.astype(np.float32)

def describe(perf: dict) -> str:
    if not perf:
        return "no WORLD analysis"
    voiced = int(np.count_nonzero(perf["voiced"]))
    hz = perf["f0"][perf["voiced"]]
    med = float(np.median(hz)) if hz.size else 0.0
    return (f"{perf['n_frames']} frames, {voiced} voiced, take {med:.0f} Hz, "
            f"detector window {perf['f0_floor']:.0f}-{perf['f0_ceil']:.0f} Hz")
