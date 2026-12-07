import json
import math
import os
import tkinter as tk
from collections import deque
from tkinter import ttk, messagebox

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    from scipy import signal as sig
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

BLOCK = 480
CEIL = 0.89
MODES = [
    {"make": 0.30, "drive": 1.1, "thr": 0.87, "trim": 0.98, "exc": 0.08, "lift": 4.0},
    {"make": 0.40, "drive": 1.4, "thr": 0.84, "trim": 1.02, "exc": 0.12, "lift": 6.0},
    {"make": 0.52, "drive": 1.7, "thr": 0.80, "trim": 1.08, "exc": 0.16, "lift": 8.0},
    {"make": 0.62, "drive": 1.9, "thr": 0.79, "trim": 1.12, "exc": 0.20, "lift": 8.0},
    {"make": 0.62, "drive": 1.9, "thr": 0.79, "trim": 1.12, "exc": 0.20, "lift": 8.0},
    {"make": 0.62, "drive": 1.9, "thr": 0.79, "trim": 1.12, "exc": 0.20, "lift": 8.0},
]


def peak_sos(f, q, db, sr):
    a = 10 ** (db / 40)
    w = 2 * math.pi * f / sr
    al = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = np.array([1 + al * a, -2 * c, 1 - al * a])
    aa = np.array([1 + al / a, -2 * c, 1 - al / a])
    return (b / aa[0], aa / aa[0])


def shelf_sos(f, db, sr):
    a = 10 ** (db / 40)
    w = 2 * math.pi * f / sr
    al = math.sin(w) / 2 * math.sqrt(2)
    c = math.cos(w)
    s = 2 * math.sqrt(a) * al
    b = np.array([a * ((a + 1) - (a - 1) * c + s), 2 * a * ((a - 1) - (a + 1) * c), a * ((a + 1) - (a - 1) * c - s)])
    aa = np.array([(a + 1) + (a - 1) * c + s, -2 * ((a - 1) + (a + 1) * c), (a + 1) + (a - 1) * c - s])
    return (b / aa[0], aa / aa[0])


def allpass_sos(f, q, sr):
    w = 2 * math.pi * f / sr
    al = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = np.array([1 - al, -2 * c, 1 + al])
    aa = np.array([1 + al, -2 * c, 1 - al])
    return (b / aa[0], aa / aa[0])


def to_sos(pairs):
    out = []
    for b, a in pairs:
        row = np.zeros(6)
        row[:3] = b
        row[3:] = a
        out.append(row)
    return np.array(out, dtype=np.float64)


def k_sos(sr):
    if sr == 48000:
        return np.array([
            [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
            [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
        ])
    hp = sig.butter(2, 38, btype="highpass", fs=sr, output="sos")
    sh = to_sos([shelf_sos(1682, 4.0, sr)])
    return np.vstack([sh, hp])


class Clip:
    def __init__(self):
        self.hist = 128
        self.tail = None

    def reset(self):
        self.tail = None

    def process(self, x, drive, thr):
        if not HAVE_SCIPY:
            y = np.tanh(x * drive) / math.tanh(drive)
            return np.clip(y, -thr, thr).astype(np.float32)
        if self.tail is None:
            self.tail = np.zeros(self.hist)
        ext = np.concatenate([self.tail, x.astype(np.float64)])
        up = sig.resample_poly(ext, 2, 1)
        y = np.tanh(up * drive) / math.tanh(drive)
        y = np.clip(y, -thr, thr)
        dn = sig.resample_poly(y, 1, 2)
        out = dn[self.hist:self.hist + len(x)]
        self.tail = ext[-self.hist:].copy()
        if out.size != len(x):
            tmp = np.zeros(len(x))
            n = min(out.size, len(x))
            tmp[:n] = out[:n]
            out = tmp
        return out.astype(np.float32)


class Limiter:
    def __init__(self, sr):
        self.sr = sr
        self.look = 72
        self.gain = 1.0
        self.reset()

    def reset(self):
        self.delay = np.zeros(self.look)
        self.gain = 1.0
        if HAVE_SCIPY:
            a = math.exp(-1.0 / (0.080 * self.sr))
            self.lb = np.array([1 - a])
            self.la = np.array([1.0, -a])
            self.zi = sig.lfilter_zi(self.lb, self.la) * 1.0
        else:
            self.blk_gain = 1.0

    def process(self, y):
        y = np.asarray(y, dtype=np.float64)
        n = y.size
        if n == 0:
            return y.astype(np.float32)
        if not HAVE_SCIPY:
            buf = np.concatenate([self.delay, y])
            d = buf[:n]
            self.delay = buf[n:]
            peak = float(np.max(np.abs(y))) + 1e-9
            want = min(1.0, CEIL / peak)
            if want < self.blk_gain:
                self.blk_gain = want
            else:
                self.blk_gain = self.blk_gain * 0.9 + want * 0.1
            self.gain = float(self.blk_gain)
            return np.clip(d * self.blk_gain, -CEIL, CEIL).astype(np.float32)
        buf = np.concatenate([self.delay, y])
        d = buf[:n]
        self.delay = buf[n:].copy()
        ab = np.abs(buf)
        if ab.size >= self.look + 1:
            win = np.lib.stride_tricks.sliding_window_view(ab, self.look + 1)
            wmax = win.max(axis=1)[:n]
        else:
            wmax = np.full(n, float(ab.max()) if ab.size else 0.0)
        target = np.minimum(1.0, CEIL / np.maximum(wmax, 1e-9))
        sm, self.zi = sig.lfilter(self.lb, self.la, target, zi=self.zi)
        g = np.minimum(target, sm)
        self.gain = float(g[-1])
        return np.clip(d * g, -CEIL, CEIL).astype(np.float32)


class Meter:
    def __init__(self, sr):
        self.sr = sr
        self.lufs = -70.0
        self.crest = 0.0
        self.blocks = deque()
        self.sum = 0.0
        self.cnt = 0
        if HAVE_SCIPY:
            self.sos = k_sos(sr)
            self.zi = sig.sosfilt_zi(self.sos) * 0.0
        else:
            self.sos = None

    def push(self, out):
        if out.size == 0:
            return
        peak = float(np.max(np.abs(out)))
        rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) + 1e-9
        if peak > 0.01:
            c = 20 * math.log10(peak / rms)
            self.crest = self.crest * 0.8 + c * 0.2 if self.crest > 0 else c
        if self.sos is not None:
            k, self.zi = sig.sosfilt(self.sos, out.astype(np.float64), zi=self.zi)
            s = float(np.sum(k * k))
        else:
            s = float(np.sum(out.astype(np.float64) ** 2))
        self.blocks.append((s, out.size))
        self.sum += s
        self.cnt += out.size
        lim = int(0.4 * self.sr)
        while self.cnt > lim and len(self.blocks) > 1:
            s0, n0 = self.blocks.popleft()
            self.sum -= s0
            self.cnt -= n0
        if self.cnt > 0 and self.sum > 0:
            self.lufs = -0.691 + 10 * math.log10(self.sum / self.cnt)


class Voice:
    def __init__(self, sr=48000):
        self.sr = sr
        self.mode = 7
        self.gate_on = True
        self.in_lv = 0.0
        self.out_lv = 0.0
        self.out_rms = 0.0
        self.clip = Clip()
        self.limiter = Limiter(sr)
        self.meter = Meter(sr)
        if HAVE_SCIPY:
            self.build()
        self.reset_state()

    def build(self):
        sr = self.sr
        cap = sr * 0.45
        hp = sig.butter(2, 80, btype="highpass", fs=sr, output="sos")
        lp = sig.butter(2, min(12000.0, cap), btype="lowpass", fs=sr, output="sos")
        rot = to_sos([allpass_sos(360, 0.7, sr), allpass_sos(360, 0.7, sr), allpass_sos(360, 1.2, sr), allpass_sos(360, 1.2, sr)])
        eq = to_sos([shelf_sos(200, -3, sr), peak_sos(400, 1.0, -2, sr), peak_sos(min(3200.0, cap), 0.8, 4, sr), peak_sos(min(5500.0, cap), 1.0, 2, sr)])
        self.main_sos = np.vstack([hp, rot, eq, lp])
        self.lp250 = sig.butter(2, 250, btype="lowpass", fs=sr, output="sos")
        self.hp2500 = sig.butter(2, min(2500.0, cap), btype="highpass", fs=sr, output="sos")
        self.hp5000 = sig.butter(2, min(5000.0, cap), btype="highpass", fs=sr, output="sos")
        self.hp_exc = sig.butter(2, min(2500.0, cap), btype="highpass", fs=sr, output="sos")
        self.d_hp = sig.butter(2, 100, btype="highpass", fs=sr, output="sos")
        self.d_bp = sig.butter(2, [min(400.0, cap * 0.4), min(6000.0, cap)], btype="bandpass", fs=sr, output="sos")

    def reset_state(self):
        if HAVE_SCIPY:
            self.zi_main = sig.sosfilt_zi(self.main_sos) * 0.0
            self.zi_lp = sig.sosfilt_zi(self.lp250) * 0.0
            self.zi_hp = sig.sosfilt_zi(self.hp2500) * 0.0
            self.zi_5k = sig.sosfilt_zi(self.hp5000) * 0.0
            self.zi_exc = sig.sosfilt_zi(self.hp_exc) * 0.0
            self.zi_dhp = sig.sosfilt_zi(self.d_hp) * 0.0
            self.zi_dbp = sig.sosfilt_zi(self.d_bp) * 0.0
        self.ph = 0
        self.tenv = 0.0
        self.gap = 0
        self.pbuf = np.zeros(2048)
        self.f_cur = 3000.0
        self.hang = 0
        self.oph = 0.0
        self.level_gain = 1.0
        self.level_db = -20.0
        self.gate_gain = 1.0
        self.gate_open = False
        self.gate_hold = 0
        self.band_gain = np.ones(3)
        self.deess_gain = 1.0
        self.make_gain = 1.0
        self.clip.reset()
        self.limiter.reset()

    def band(self, x, active):
        low, self.zi_lp = sig.sosfilt(self.lp250, x, zi=self.zi_lp)
        high, self.zi_hp = sig.sosfilt(self.hp2500, x, zi=self.zi_hp)
        sib, self.zi_5k = sig.sosfilt(self.hp5000, x, zi=self.zi_5k)
        mid = x - low - high
        bands = [low.astype(np.float64), mid.astype(np.float64), high.astype(np.float64)]
        rmss = [float(np.sqrt(np.mean(b * b))) + 1e-9 for b in bands]
        sib_rms = float(np.sqrt(np.mean(sib.astype(np.float64) ** 2))) + 1e-9
        sib_db = 20 * math.log10(sib_rms)
        tot_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9
        ratio = sib_rms / tot_rms
        want_deess = 1.0
        if sib_db > -30.0 and ratio > 0.55:
            want_deess = max(0.5, 1.0 - (ratio - 0.55) * 0.9)
        self.deess_gain = self.deess_gain * 0.6 + want_deess * 0.4
        if active:
            thr = [-24.0, -22.0, -26.0]
            ratio = [3.0, 4.0, 3.0]
            lift_max = MODES[self.mode]["lift"]
            target = np.ones(3)
            for i in range(3):
                db = 20 * math.log10(rmss[i])
                g = 0.0
                if db > thr[i]:
                    g = -(db - thr[i]) * (1 - 1 / ratio[i])
                elif db < -40.0:
                    g = min((-40.0 - db) * 0.5, lift_max)
                target[i] = 10 ** (g / 20)
            self.band_gain = self.band_gain * 0.6 + target * 0.4
        out = bands[0] * self.band_gain[0] + bands[1] * self.band_gain[1] + bands[2] * self.band_gain[2] * self.deess_gain
        return out.astype(np.float32)

    def _crush(self, x):
        y = x.astype(np.float64)
        if HAVE_SCIPY:
            y, self.zi_dhp = sig.sosfilt(self.d_hp, y, zi=self.zi_dhp)
        rms = float(np.sqrt(np.mean(y * y))) + 1e-9
        db = 20 * math.log10(rms)
        if self.gate_on and db < -55.0:
            out = np.zeros(x.size, dtype=np.float32)
            if HAVE_SCIPY:
                _, self.zi_dbp = sig.sosfilt(self.d_bp, out.astype(np.float64), zi=self.zi_dbp)
            return out, False
        g = min(300.0, 0.9 / rms)
        b = y * g
        b = np.sign(b) * np.power(np.abs(b), 0.125)
        b = np.clip(b * 1.5, -1.0, 1.0)
        b = np.sign(b) * np.power(np.abs(b), 0.25)
        b = np.clip(b, -0.99, 0.99)
        if HAVE_SCIPY:
            band, self.zi_dbp = sig.sosfilt(self.d_bp, b, zi=self.zi_dbp)
            b = np.clip(b + band * 0.35, -0.99, 0.99)
        return b.astype(np.float32), True

    def _finish(self, out):
        self.meter.push(out)
        self.out_lv = float(np.max(np.abs(out))) if out.size else 0.0
        self.out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) if out.size else 0.0
        return out

    def destroy(self, x):
        out, _active = self._crush(x)
        return self._finish(out)

    def urusai(self, x):
        c, active = self._crush(x)
        tt = (self.ph + np.arange(x.size, dtype=np.float64)) / self.sr
        self.ph += x.size
        tones = np.sin(2 * np.pi * 3000 * tt) + np.sin(2 * np.pi * 3180 * tt)
        if not active:
            self.gap += 1
            if self.gap <= 5 and self.tenv > 0.15:
                out = (tones * 0.30 * self.tenv).astype(np.float32)
            else:
                out = np.zeros(x.size, dtype=np.float32)
            self.tenv *= 0.9
            return self._finish(out)
        self.gap = 0
        return self._finish(self._color(c, tt).astype(np.float32))

    def _color(self, c, tt):
        cd = c.astype(np.float64)
        brms = float(np.sqrt(np.mean(cd * cd)))
        if brms <= 1e-6:
            self.tenv *= 0.6
            return np.zeros(cd.shape)
        self.tenv = self.tenv * 0.6 + min(1.0, brms / 0.6) * 0.4
        tones = np.sin(2 * np.pi * 3000 * tt) + np.sin(2 * np.pi * 3180 * tt)
        y = cd * 0.55 + cd * np.sin(2 * np.pi * 1800 * tt) * 0.5
        y = y + tones * 0.30 * self.tenv
        y = y * (0.2 + 0.8 * (0.5 + 0.5 * np.sin(2 * np.pi * 70 * tt)))
        for _ in range(2):
            r = float(np.sqrt(np.mean(y * y))) + 1e-9
            y = y * (0.88 / r)
            y = np.sign(y) * np.power(np.abs(y), 0.5)
        r = float(np.sqrt(np.mean(y * y))) + 1e-9
        return np.clip(y * (0.88 / r), -0.99, 0.99)

    def choetsu(self, x):
        c, active = self._crush(x)
        tt = (self.ph + np.arange(x.size, dtype=np.float64)) / self.sr
        self.ph += x.size
        if active:
            return self._finish(self._color(c, tt).astype(np.float32))
        fill = np.sign(np.sin(2 * np.pi * 3000 * tt)) * 0.62 + np.sign(np.sin(2 * np.pi * 3180 * tt)) * 0.38
        fill = fill * (0.55 + 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * 70 * tt)))
        fill = np.sign(fill) * np.power(np.abs(fill), 0.6)
        return self._finish((fill * 0.95).astype(np.float32))

    def siren(self, x):
        xd = x.astype(np.float64)
        self.pbuf = np.concatenate([self.pbuf[x.size:], xd])
        rms = float(np.sqrt(np.mean(xd * xd))) + 1e-9
        db = 20 * math.log10(rms)
        if db > (-50.0 if self.gate_on else -75.0):
            self.hang = 30
            seg = self.pbuf[-1024:] * np.hanning(1024)
            ac = np.correlate(seg, seg, mode="full")[1023:]
            ac0 = float(ac[0])
            ac[:int(self.sr / 400)] = 0
            hi = int(self.sr / 70)
            lag = int(np.argmax(ac[:hi])) + 1
            if lag > 0 and ac[lag] > 0.25 * ac0:
                f0 = self.sr / lag
                f_t = 3000.0 * (f0 / 120.0) ** 0.7
                self.f_cur = self.f_cur * 0.5 + float(min(4200.0, max(2400.0, f_t))) * 0.5
        elif self.hang > 0:
            self.hang -= 1
        if self.hang <= 0:
            return self._finish(np.zeros(x.size, dtype=np.float32))
        idx = np.arange(x.size, dtype=np.float64)
        p = self.oph + 2 * np.pi * self.f_cur * idx / self.sr
        y = np.sign(np.sin(p)) * 0.97
        self.oph = float((p[-1] + 2 * np.pi * self.f_cur / self.sr) % (2 * np.pi)) if x.size else self.oph
        return self._finish(y.astype(np.float32))

    def process(self, x):
        try:
            self.mode = max(0, min(7, int(self.mode)))
        except (TypeError, ValueError):
            self.mode = 7
        x = np.asarray(x, dtype=np.float32)
        if x.size == 0:
            return x
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = np.clip(x, -2.0, 2.0)
        self.in_lv = float(np.max(np.abs(x)))
        if self.mode == 7:
            return self.siren(x)
        if self.mode == 6:
            return self.choetsu(x)
        if self.mode == 5:
            return self.urusai(x)
        if self.mode == 4:
            return self.destroy(x)
        y = x.astype(np.float32)
        if HAVE_SCIPY:
            y, self.zi_main = sig.sosfilt(self.main_sos, y, zi=self.zi_main)
            y = y.astype(np.float32)
            if not np.isfinite(y).all():
                keep_mode = self.mode
                keep_gate = self.gate_on
                self.reset_state()
                self.mode = keep_mode
                self.gate_on = keep_gate
                y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-9
        db = 20 * math.log10(rms)
        active = db > -55.0
        if self.gate_on:
            if db > -48.0:
                self.gate_open = True
                self.gate_hold = 15
            elif db < -55.0:
                if self.gate_hold > 0:
                    self.gate_hold -= 1
                else:
                    self.gate_open = False
            want_g = 1.0 if self.gate_open else 0.25
        else:
            want_g = 1.0
        g0 = self.gate_gain
        self.gate_gain = self.gate_gain * 0.7 + want_g * 0.3
        y = y * np.linspace(g0, self.gate_gain, y.size, dtype=np.float32)
        if active:
            self.level_db = self.level_db * 0.92 + db * 0.08
            lg = 10 ** (max(-12.0, min(12.0, -20.0 - self.level_db)) / 20)
            g0 = self.level_gain
            self.level_gain = self.level_gain * 0.85 + lg * 0.15
            y = y * np.linspace(g0, self.level_gain, y.size, dtype=np.float32)
        else:
            y = y * np.float32(self.level_gain)
        if HAVE_SCIPY:
            y = self.band(y, active)
            exc, self.zi_exc = sig.sosfilt(self.hp_exc, y, zi=self.zi_exc)
            y = y + np.tanh(exc * 2.5).astype(np.float32) * MODES[self.mode]["exc"]
        if active:
            cur = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-9
            want = MODES[self.mode]["make"] / cur
            want = max(0.4, min([9.0, 12.0, 15.0, 20.0][self.mode], want))
            g0 = self.make_gain
            self.make_gain = self.make_gain * 0.55 + want * 0.45
            y = y * np.linspace(g0, self.make_gain, y.size, dtype=np.float32)
        p = MODES[self.mode]
        y = self.clip.process(y, p["drive"], p["thr"])
        y = y * np.float32(p["trim"])
        out = self.limiter.process(y)
        if not np.isfinite(out).all():
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        self.meter.push(out)
        self.out_lv = float(np.max(np.abs(out))) if out.size else 0.0
        self.out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) if out.size else 0.0
        return out


voice = Voice()


def set_rate(sr):
    global voice
    if voice.sr == sr:
        return
    mode = voice.mode
    gate = voice.gate_on
    voice = Voice(sr)
    voice.mode = mode
    voice.gate_on = gate


def cfg_file():
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        base = os.getcwd()
    return os.path.join(base, "bakuon_config.json")


def load_cfg():
    try:
        with open(cfg_file(), "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_cfg(d):
    try:
        with open(cfg_file(), "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
    except Exception:
        pass


def cfg_int(d, key, default, lo, hi):
    try:
        v = int(d.get(key, default))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def cfg_bool(d, key, default):
    v = d.get(key, default)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


def cb(indata, outdata, frames, time_info, status):
    try:
        if indata.ndim > 1 and indata.shape[1] > 1:
            r = np.sqrt(np.mean(indata.astype(np.float64) ** 2, axis=0))
            x = indata[:, int(np.argmax(r))]
        elif indata.ndim > 1:
            x = indata[:, 0]
        else:
            x = indata
        y = voice.process(np.array(x, dtype=np.float32))
        if y.size != outdata.shape[0]:
            tmp = np.zeros(outdata.shape[0], dtype=np.float32)
            n = min(y.size, tmp.size)
            tmp[:n] = y[:n]
            y = tmp
        if outdata.ndim > 1:
            for ch in range(outdata.shape[1]):
                outdata[:, ch] = y
        else:
            outdata[:] = y
    except Exception:
        try:
            outdata[:] = 0
        except Exception:
            pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ばくおん")
        self.geometry("500x560")
        self.configure(bg="#101010")
        self.resizable(False, False)
        self.stream = None
        self.rate = 48000
        self.cfg = load_cfg()
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure("TCombobox", fieldbackground="#1c1c1c", background="#1c1c1c", foreground="white")
        tk.Label(self, text="ばくおん", font=("Yu Gothic UI", 22, "bold"), bg="#101010", fg="#ff2a2a").pack(pady=(12, 0))
        tk.Label(self, text="小さい声も子音も持ち上げる。相手の最小音量でも残るやつ", font=("Yu Gothic UI", 9), bg="#101010", fg="#999999").pack(pady=(0, 10))
        f = tk.Frame(self, bg="#101010")
        f.pack(fill="x", padx=18)
        tk.Label(f, text="マイク", bg="#101010", fg="white", font=("Yu Gothic UI", 10, "bold")).pack(anchor="w")
        self.in_box = ttk.Combobox(f, state="readonly", width=60)
        self.in_box.pack(fill="x", pady=(2, 8))
        tk.Label(f, text="出すとこ（Discordなら CABLE Input）", bg="#101010", fg="white", font=("Yu Gothic UI", 10, "bold")).pack(anchor="w")
        self.out_box = ttk.Combobox(f, state="readonly", width=60)
        self.out_box.pack(fill="x", pady=(2, 4))
        tk.Button(f, text="一覧更新", command=self.reload, bg="#242424", fg="white", relief="flat", font=("Yu Gothic UI", 9)).pack(anchor="e")
        self.ins = []
        self.outs = []
        self.reload()
        self.apply_cfg()
        tk.Label(self, text="つよさ", bg="#101010", fg="white", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w", padx=18, pady=(8, 0))
        mf = tk.Frame(self, bg="#101010")
        mf.pack(fill="x", padx=18, pady=4)
        self.mode_v = tk.IntVar(value=cfg_int(self.cfg, "mode", 7, 0, 7))
        for i, name in enumerate(["おとなしめ", "ふつう強", "かなり強", "最大", "限界", "うるさい", "超越", "サイレン"]):
            tk.Radiobutton(mf, text=name, variable=self.mode_v, value=i, command=self.set_mode, bg="#101010", fg="#ff5533", selectcolor="#1c1c1c", activebackground="#101010", activeforeground="#ff5533", font=("Yu Gothic UI", 9, "bold")).pack(side="left", padx=2)
        self.set_mode()
        self.gate_v = tk.BooleanVar(value=cfg_bool(self.cfg, "gate", True))
        tk.Checkbutton(self, text="無音のとこは閉じる（息とか部屋の音を持ち上げない）", variable=self.gate_v, command=self.set_gate, bg="#101010", fg="white", selectcolor="#1c1c1c", activebackground="#101010", font=("Yu Gothic UI", 9)).pack(anchor="w", padx=18, pady=(6, 0))
        self.set_gate()
        self.lv = tk.Label(self, text="RMS: ---", bg="#101010", fg="#00e67a", font=("Consolas", 10, "bold"))
        self.lv.pack(pady=(10, 0))
        self.lv2 = tk.Label(self, text="", bg="#101010", fg="#999999", font=("Consolas", 9))
        self.lv2.pack(pady=(0, 2))
        self.cv = tk.Canvas(self, width=460, height=20, bg="#181818", highlightthickness=1, highlightbackground="#333333")
        self.cv.pack(padx=18)
        self.bar = self.cv.create_rectangle(0, 0, 0, 20, fill="#ff2a2a", outline="")
        self.btn = tk.Button(self, text="開始", command=self.toggle, bg="#ff2a2a", fg="white", font=("Yu Gothic UI", 14, "bold"), relief="flat", height=2)
        self.btn.pack(fill="x", padx=18, pady=12)
        tk.Label(self, text="Discord側は必ず: 自動音量調整OFF / エコー除去OFF / ノイズ抑制なし\n（ONだとDiscordがこっちの音圧を戻したり声をノイズ扱いして消す）\nDiscordの入力デバイスは CABLE Output にする\nおとなしめ = ノイズ抑制を切れない時用（音圧ひかえめ・声の形を残す）", bg="#101010", fg="#888888", font=("Yu Gothic UI", 8), justify="left").pack(padx=18, anchor="w")
        self.after(80, self.tick)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def apply_cfg(self):
        for box, key in [(self.in_box, "in_name"), (self.out_box, "out_name")]:
            name = self.cfg.get(key)
            if not name:
                continue
            for p, v in enumerate(box["values"]):
                if v.split(": ", 1)[-1] == name:
                    box.current(p)
                    break

    def reload(self):
        if self.stream is not None:
            messagebox.showinfo("再生中", "止めてから一覧更新して")
            return
        if sd is None:
            messagebox.showerror("ない", "sounddevice が入ってない。起動.bat から開いて")
            return
        try:
            devs = sd.query_devices()
        except Exception as e:
            messagebox.showerror("だめだった", str(e))
            return
        cur_in = self.in_box.get()
        cur_out = self.out_box.get()
        self.ins = [(i, d) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
        self.outs = [(i, d) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
        self.in_box["values"] = [str(i) + ": " + d["name"] for i, d in self.ins]
        self.out_box["values"] = [str(i) + ": " + d["name"] for i, d in self.outs]
        picked_in = False
        for p, v in enumerate(self.in_box["values"]):
            if v == cur_in:
                self.in_box.current(p)
                picked_in = True
        if not picked_in and self.ins:
            self.in_box.current(0)
        picked_out = False
        for p, v in enumerate(self.out_box["values"]):
            if v == cur_out:
                self.out_box.current(p)
                picked_out = True
        if not picked_out:
            for p, (i, d) in enumerate(self.outs):
                if "cable" in d["name"].lower():
                    self.out_box.current(p)
                    picked_out = True
                    break
            if not picked_out and self.outs:
                self.out_box.current(0)

    def set_mode(self):
        voice.mode = max(0, min(7, int(self.mode_v.get())))
        voice.reset_state()

    def set_gate(self):
        voice.gate_on = bool(self.gate_v.get())

    def toggle(self):
        if self.stream is None:
            self.start()
        else:
            self.stop()

    def try_stream(self, ii, oo, rate, ch):
        s = sd.Stream(samplerate=rate, blocksize=BLOCK, dtype="float32", channels=ch, device=(ii, oo), callback=cb, latency="low")
        try:
            s.start()
        except Exception:
            try:
                s.close()
            except Exception:
                pass
            raise
        return s

    def start(self):
        if sd is None:
            messagebox.showerror("ない", "sounddevice が入ってない。起動.bat から開いて")
            return
        ip = self.in_box.current()
        op = self.out_box.current()
        if ip < 0 or op < 0 or ip >= len(self.ins) or op >= len(self.outs):
            messagebox.showwarning("選んで", "マイクと出力先を選んで")
            return
        ii, din = self.ins[ip]
        oo, dout = self.outs[op]
        rates = [48000]
        for d in (din, dout):
            r = int(d.get("default_samplerate") or 0)
            if r and r not in rates:
                rates.append(r)
        if 44100 not in rates:
            rates.append(44100)
        last = None
        for rate in rates:
            set_rate(rate)
            for ch in (1, 2):
                try:
                    s = self.try_stream(ii, oo, rate, ch)
                except Exception as e:
                    last = e
                    continue
                self.stream = s
                self.rate = rate
                self.btn.config(text="止める", bg="#333333")
                self.cfg.update({"in_name": din["name"], "out_name": dout["name"], "mode": int(self.mode_v.get()), "gate": bool(self.gate_v.get())})
                save_cfg(self.cfg)
                return
        messagebox.showerror("だめだった", "どの設定でも開けなかった。\n最後のエラー: " + str(last))

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.btn.config(text="開始", bg="#ff2a2a")

    def tick(self):
        if self.stream is not None:
            try:
                alive = self.stream.active
            except Exception:
                alive = True
            if not alive:
                self.stream = None
                self.btn.config(text="開始", bg="#ff2a2a")
                messagebox.showwarning("切れた", "デバイスが切れたみたい。選び直して開始して")
        self.lv.config(text="RMS: " + format(voice.out_rms, ".2f") + "   LUFS: " + format(voice.meter.lufs, ".1f"))
        gr = 20 * math.log10(max(voice.limiter.gain, 1e-4))
        self.lv2.config(text="crest: " + format(voice.meter.crest, ".1f") + " dB   limiter: " + format(gr, ".1f") + " dB   " + str(voice.sr // 1000) + "kHz")
        self.cv.coords(self.bar, 0, 0, int(460 * min(voice.out_rms, 1.0)), 20)
        self.after(80, self.tick)

    def close(self):
        self.cfg.update({"mode": int(self.mode_v.get()), "gate": bool(self.gate_v.get())})
        ip = self.in_box.current()
        op = self.out_box.current()
        if 0 <= ip < len(self.ins):
            self.cfg["in_name"] = self.ins[ip][1]["name"]
        if 0 <= op < len(self.outs):
            self.cfg["out_name"] = self.outs[op][1]["name"]
        save_cfg(self.cfg)
        self.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
