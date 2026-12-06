import importlib.util
import time

import numpy as np

spec = importlib.util.spec_from_file_location("b", "bakuon.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

sr = 48000
t = np.arange(sr * 3) / sr
env = np.zeros_like(t)
for s, e, a in [(0.1, 0.6, 0.22), (0.7, 0.85, 0.03), (0.9, 1.4, 0.3), (1.5, 1.65, 0.02), (1.7, 2.2, 0.18), (2.3, 2.8, 0.26)]:
    k = (t >= s) & (t < e)
    env[k] = a * (0.7 + 0.3 * np.sin(2 * np.pi * 5 * t[k]))
x = (env * (0.6 * np.sin(2 * np.pi * 170 * t) + 0.3 * np.sin(2 * np.pi * 850 * t) + 0.18 * np.sin(2 * np.pi * 2600 * t))).astype(np.float32)


def aw(sig):
    s = np.fft.rfft(sig * np.hanning(len(sig)))
    f = np.maximum(np.fft.rfftfreq(len(sig), 1 / sr), 1.0)
    f2 = f * f
    w = (12194.0 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    w = w / np.max(w)
    y = np.fft.irfft(s * w, n=len(sig))
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))


def run(mode):
    v = m.Voice()
    v.mode = mode
    out = []
    st = time.time()
    for i in range(0, len(x), 480):
        out.append(v.process(x[i:i + 480].copy()))
    el = (time.time() - st) / (len(x) / 480) * 1000
    return np.concatenate(out), el


print("input rms", round(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 3), "A", round(aw(x), 3))
for mode, name in [(0, "ふつう強"), (1, "かなり強"), (2, "最大")]:
    out, ms = run(mode)
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(out)))
    crest = 20 * np.log10(peak / max(rms, 1e-9))
    print(name, "rms", round(rms, 3), "A", round(aw(out), 3), "peak", round(peak, 3), "crest dB", round(float(crest), 1), "ms/block", round(ms, 2))
    assert peak <= 0.90
    assert ms < 3.0, "重すぎ"

out, ms = run(2)
active = out[int(0.2 * sr):int(0.55 * sr)]
rms_a = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
print("最大モード 発声区間rms", round(rms_a, 3))
assert rms_a > 0.55
assert aw(out) > aw(x) * 6

v = m.Voice()
v.mode = 2
sil = np.zeros(480 * 20, dtype=np.float32)
o = np.concatenate([v.process(sil[i:i + 480].copy()) for i in range(0, len(sil), 480)])
print("無音出力 peak", float(np.max(np.abs(o))))
assert float(np.max(np.abs(o))) < 0.05
print("ok")
