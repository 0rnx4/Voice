import importlib.util
import os
import tempfile
import time
import warnings

import numpy as np

spec = importlib.util.spec_from_file_location("b", "bakuon.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

sr = 48000
tt = np.arange(sr) / sr
speech = (0.25 * np.sin(2 * np.pi * 200 * tt) + 0.12 * np.sin(2 * np.pi * 1200 * tt)).astype(np.float32)
t3 = np.arange(sr * 3) / sr
env = np.zeros_like(t3)
for s, e, a in [(0.1, 0.6, 0.22), (0.7, 0.85, 0.03), (0.9, 1.4, 0.3), (1.5, 1.65, 0.02), (1.7, 2.2, 0.18), (2.3, 2.8, 0.26)]:
    k = (t3 >= s) & (t3 < e)
    env[k] = a * (0.7 + 0.3 * np.sin(2 * np.pi * 5 * t3[k]))
x = (env * (0.6 * np.sin(2 * np.pi * 170 * t3) + 0.3 * np.sin(2 * np.pi * 850 * t3) + 0.18 * np.sin(2 * np.pi * 2600 * t3))).astype(np.float32)


def aw(sig, rate=48000):
    s = np.fft.rfft(sig * np.hanning(len(sig)))
    f = np.maximum(np.fft.rfftfreq(len(sig), 1 / rate), 1.0)
    f2 = f * f
    w = (12194.0 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    w = w / np.max(w)
    y = np.fft.irfft(s * w, n=len(sig))
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))


def run(v, sig, blk=480):
    return np.concatenate([v.process(sig[i:i + blk].copy()) for i in range(0, len(sig), blk)])


def rms(sig):
    return float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))


for mode in range(8):
    v = m.Voice()
    v.mode = mode
    st = time.time()
    out = run(v, x)
    ms = (time.time() - st) / (len(x) / 480) * 1000
    print("mode", mode, "rms", round(rms(out), 3), "A", round(aw(out), 3), "peak", round(float(np.max(np.abs(out))), 3), "crest", round(v.meter.crest, 1), "lufs", round(v.meter.lufs, 1), "ms", round(ms, 2))
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= (0.991 if mode >= 4 else 0.90)
    assert ms < 3.0, "重すぎ"
v0 = m.Voice()
v0.mode = 0
o0 = run(v0, x)
v3 = m.Voice()
v3.mode = 3
o3 = run(v3, x)
v4 = m.Voice()
v4.mode = 4
o4 = run(v4, x)
assert rms(o3) > rms(o0) > rms(x) * 3
assert aw(o3) > aw(x) * 8
assert rms(o4) > rms(o3) + 0.1, "限界が最大より強くない"
print("限界 rms", round(rms(o4), 3), "A", round(aw(o4), 3))
v5 = m.Voice()
v5.mode = 5
o5 = run(v5, x)
assert aw(o5) > aw(o4), "うるさいが限界より耳に刺さらない"
print("うるさい rms", round(rms(o5), 3), "A", round(aw(o5), 3))
gap_sig = np.concatenate([speech[:480 * 50], np.zeros(480 * 50, dtype=np.float32), speech[:480 * 50]])
v6 = m.Voice()
v6.mode = 6
o6 = run(v6, gap_sig)
mid = o6[480 * 60:480 * 90]
v4b = m.Voice()
v4b.mode = 4
o4b = run(v4b, gap_sig)
mid4 = o4b[480 * 60:480 * 90]
print("超越 無音区間 rms", round(rms(mid), 3), "限界 無音区間 rms", round(rms(mid4), 3))
assert rms(mid) > 0.3, "超越が無音区間を埋めてない"
assert rms(mid4) < 0.01
v7 = m.Voice()
v7.mode = 7
o7 = run(v7, x)
print("サイレン rms", round(rms(o7), 3), "A", round(aw(o7), 3))
assert aw(o7) > aw(o4), "サイレンが限界より耳に届いてない"
assert rms(o7) > 0.7

from scipy import signal as sg
rot = m.to_sos([m.allpass_sos(360, 0.7, sr), m.allpass_sos(360, 0.7, sr), m.allpass_sos(360, 1.2, sr), m.allpass_sos(360, 1.2, sr)])
for f in [100, 300, 1000, 3000, 8000]:
    s = (0.5 * np.sin(2 * np.pi * f * tt)).astype(np.float64)
    y, _ = sg.sosfilt(rot, s, zi=sg.sosfilt_zi(rot) * 0.0)
    g = 20 * np.log10(rms(y[12000:]) / rms(s[12000:]))
    assert abs(g) < 0.3, (f, g)
print("位相回転は音量変えない ok")


def fold(mode_os, freq=5000):
    s = (0.9 * np.sin(2 * np.pi * freq * tt)).astype(np.float32)
    if mode_os:
        c = m.Clip()
        out = np.concatenate([c.process(s[i:i + 480], 1.9, 0.79) for i in range(0, len(s), 480)])
    else:
        y = np.tanh(s.astype(np.float64) * 1.9) / np.tanh(1.9)
        out = np.clip(y, -0.79, 0.79).astype(np.float32)
    seg = out[12000:36000].astype(np.float64)
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fq = np.fft.rfftfreq(len(seg), 1 / sr)

    def e_at(f0):
        i = int(np.argmin(np.abs(fq - f0)))
        return S[max(0, i - 2):i + 3].max() ** 2
    return float(np.sqrt(sum(e_at(f0) for f0 in [3000, 13000, 23000, 7000, 17000]) / np.sum(S ** 2)))


fp, fo = fold(False), fold(True)
print("折り返し plain", round(fp, 4), "oversample", round(fo, 4))
assert fo < fp * 0.6

lim = m.Limiter(sr)
imp = np.zeros(sr, dtype=np.float32)
imp[24000] = 2.0
imp[30000:31200] = 1.5
out = np.concatenate([lim.process(imp[i:i + 480]) for i in range(0, len(imp), 480)])
assert out.size == imp.size
assert float(np.max(np.abs(out))) <= 0.90
seg = out[24000 - 72 - 480:24000 - 72]
assert float(np.max(np.abs(seg))) <= 0.90
print("リミッター ok, gain", round(lim.gain, 3))

mt = m.Meter(sr)
sine = (0.999 * np.sin(2 * np.pi * 997 * tt)).astype(np.float32)
for i in range(0, len(sine), 480):
    mt.push(sine[i:i + 480])
print("1kHz full LUFS", round(mt.lufs, 2))
assert abs(mt.lufs - (-3.0)) < 1.2

v = m.Voice()
v.mode = 3
sib = (0.02 * np.sin(2 * np.pi * 200 * tt) + 0.30 * np.sin(2 * np.pi * 8000 * tt)).astype(np.float32)
run(v, sib)
print("deess gain", round(float(v.deess_gain), 2))
assert float(v.deess_gain) < 0.92

v = m.Voice()
v.mode = 3
run(v, speech[:480 * 30])
g_before = float(v.gate_gain)
dip = np.zeros(480 * 10, dtype=np.float32)
run(v, dip)
print("gate hold中", round(float(v.gate_gain), 2))
assert float(v.gate_gain) > 0.8, "短い無音でゲート閉じた"
run(v, np.zeros(480 * 120, dtype=np.float32))
print("gate 1.2秒無音後", round(float(v.gate_gain), 2))
assert float(v.gate_gain) < 0.45

v = m.Voice()
for junk in [np.nan, np.inf, -np.inf]:
    v.process(np.full(480, junk, dtype=np.float32))
    v.process(np.full(480, 1e30, dtype=np.float32))
out = run(v, speech)
assert np.all(np.isfinite(out)) and rms(out) > 0.3
print("異常入力 ok")

v = m.Voice()
v.mode = 3
run(v, np.zeros(sr * 3, dtype=np.float32))
print("無音3秒 level", round(float(v.level_gain), 2), "band", np.round(v.band_gain, 2), "make", round(float(v.make_gain), 2))
assert abs(float(v.level_gain) - 1.0) < 0.35
assert np.all(np.abs(v.band_gain - 1.0) < 0.25)
assert abs(float(v.make_gain) - 1.0) < 0.35

m.voice = m.Voice()
fi = np.zeros((480, 2), dtype=np.float32)
fo2 = np.zeros((480, 2), dtype=np.float32)
for i in range(40):
    fi[:, 0] = 0.0
    fi[:, 1] = speech[i * 480:(i + 1) * 480]
    m.cb(fi, fo2, 480, None, None)
assert rms(fo2) > 0.1
orig = m.voice.process
m.voice.process = lambda a: (_ for _ in ()).throw(RuntimeError("x"))
fo2[:] = 1.0
m.cb(fi, fo2, 480, None, None)
assert np.all(fo2 == 0)
m.voice.process = orig
print("cb ok")

v = m.Voice()
for blk in [1, 7, 128, 256, 1024, 2048]:
    o = run(v, speech[:blk * 4], blk)
    assert np.all(np.isfinite(o)) and float(np.max(np.abs(o))) <= 0.991
print("可変ブロック ok")

for rate in [32000, 44100, 48000]:
    m.set_rate(rate)
    assert m.voice.sr == rate
    o = run(m.voice, speech[:480 * 10])
    assert np.all(np.isfinite(o)) and float(np.max(np.abs(o))) <= 0.991
m.set_rate(48000)
print("サンプルレート ok")

rng = np.random.default_rng(7)
v = m.Voice()
v.mode = 3
for n in range(500):
    kind = n % 5
    if kind == 0:
        blk = rng.normal(0, 0.4, 480).astype(np.float32)
    elif kind == 1:
        blk = rng.normal(0, 0.01, 480).astype(np.float32)
    elif kind == 2:
        blk = np.zeros(480, dtype=np.float32)
        blk[::37] = 3.0
    elif kind == 3:
        blk = speech[n * 13 % 40000:n * 13 % 40000 + 480].copy()
        if blk.size < 480:
            blk = np.pad(blk, (0, 480 - blk.size))
    else:
        blk = (rng.random(480) * 2 - 1).astype(np.float32)
    o = v.process(blk)
    assert np.all(np.isfinite(o)), n
    assert float(np.max(np.abs(o))) <= 0.90, n
print("fuzz 500 ok")

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "c.json")
    old = m.cfg_file
    m.cfg_file = lambda: p
    m.save_cfg({"in_name": "mic A", "mode": 2, "gate": False})
    got = m.load_cfg()
    m.cfg_file = old
    assert got["in_name"] == "mic A" and got["mode"] == 2 and got["gate"] is False
print("設定保存 ok")

v = m.Voice()
v.mode = 3
st = time.time()
peak_all = 0.0
for n in range(180):
    seg = speech if n % 3 else np.zeros(sr // 2, dtype=np.float32)
    o = run(v, seg)
    assert np.all(np.isfinite(o))
    peak_all = max(peak_all, float(np.max(np.abs(o))))
print("長回し peak", round(peak_all, 3), "time", round(time.time() - st, 1))
assert peak_all <= 0.90

rng = np.random.default_rng(0)
v = m.Voice()
v.mode = 7
blk = rng.normal(0, 0.2, 480).astype(np.float32)
for _ in range(60):
    v.process(blk.copy())
print("サイレン 無声音で f_cur", round(float(v.f_cur), 1))
assert float(v.f_cur) == 3000.0, "ノイズでサイレンの音程が漂った"
v7t = m.Voice()
v7t.mode = 7
tt7 = np.arange(480 * 60) / sr
tone7 = (0.25 * np.sin(2 * np.pi * 120 * tt7)).astype(np.float32)
run(v7t, tone7)
print("サイレン 120Hzで f_cur", round(float(v7t.f_cur), 1))
assert 2400.0 <= float(v7t.f_cur) <= 4200.0 and abs(float(v7t.f_cur) - 3000.0) > 50, "有声音で音程追従してない"

for bad in (8, -1, 99):
    vb = m.Voice()
    vb.mode = bad
    ob = run(vb, speech[:480 * 10])
    assert np.all(np.isfinite(ob)), bad
print("範囲外モード ok")

assert m.cfg_int({"mode": None}, "mode", 7, 0, 7) == 7
assert m.cfg_int({"mode": "abc"}, "mode", 7, 0, 7) == 7
assert m.cfg_int({"mode": 99}, "mode", 7, 0, 7) == 7
assert m.cfg_int({"mode": "3"}, "mode", 7, 0, 7) == 3
assert m.cfg_bool({"gate": "false"}, "gate", True) is False
assert m.cfg_bool({"gate": "0"}, "gate", True) is False
assert m.cfg_bool({"gate": 1}, "gate", False) is True
print("設定サニタイズ ok")

for mode in (5, 6):
    v = m.Voice()
    v.mode = mode
    v.gate_on = False
    loud = run(v, speech)
    assert rms(loud) > 0.3
    sil = run(v, np.zeros(sr * 3, dtype=np.float32))
    print("ゲートOFF無音 mode", mode, "rms", round(rms(sil[-sr:]), 4))
    assert rms(sil[-sr:]) < 0.05, "ゲートOFFの無音でトーンが鳴り続けた"
print("ゲートOFF無音 ok")

v = m.Voice()
v.mode = 7
v.gate_on = False
sil = run(v, np.zeros(sr * 2, dtype=np.float32))
print("サイレン ゲートOFF純無音 rms", round(rms(sil), 4))
assert rms(sil) < 0.05, "ゲートOFFのサイレンが無音でも鳴った"
loud = run(v, speech)
assert rms(loud) > 0.7, "ゲートOFFのサイレンが声に反応しない"
print("サイレンゲートOFF ok")

for rate in (8000, 16000, 22050, 24000):
    for mode in range(8):
        v = m.Voice(rate)
        v.mode = mode
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            o = run(v, speech[:480 * 10])
        assert not [w for w in ws if issubclass(w.category, RuntimeWarning)], (rate, mode, [str(w.message) for w in ws])
        assert np.all(np.isfinite(o)), (rate, mode)
        assert float(np.max(np.abs(o))) <= 0.991, (rate, mode)
print("低レート生成 ok")
m.set_rate(22050)
assert m.voice.sr == 22050
o = run(m.voice, speech[:480 * 10])
assert np.all(np.isfinite(o)) and float(np.max(np.abs(o))) <= 0.991
m.set_rate(48000)
print("低レート set_rate ok")
print("ok")
