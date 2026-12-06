import numpy as np, sys
sys.path.insert(0, '.')
# GUI を起動せずコアだけテスト
import importlib.util
spec = importlib.util.spec_from_file_location("b", "bakuon.py")
# tkinter import はあるが App は作らないので安全
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

sr = 48000
t = np.arange(sr) / sr
# 小さい声を模擬: ピーク0.2のサイン波 (普通に喋る声のRMSはこれ以下)
sine = (0.2 * np.sin(2*np.pi*200*t)).astype(np.float32)
rms_in = float(np.sqrt(np.mean(sine.astype(np.float64)**2)))
print(f"input  peak={np.max(np.abs(sine)):.3f} rms={rms_in:.3f}")

for mode, name in [(0,"爆音"),(1,"超爆音"),(2,"核爆音")]:
    core = m.BakuonCore(); core.mode = mode; core.gain_db = 36
    # ブロック処理を模擬 (AGC収束のため複数ブロック流す)
    out = np.concatenate([core.process(sine[i:i+512]) for i in range(0, len(sine), 512)])
    rms_out = float(np.sqrt(np.mean(out.astype(np.float64)**2)))
    peak_out = float(np.max(np.abs(out)))
    print(f"{name}: peak={peak_out:.3f} rms={rms_out:.3f}  倍率(RMS)={rms_out/max(rms_in,1e-9):.1f}x  0.99超え={peak_out>0.991}")
    assert peak_out <= 0.991, "ピーク超過"
    assert rms_out > rms_in * 2, "爆音になってない"

# 核爆音は RMS 0.85 以上 (矩形波に近い) を要求
core = m.BakuonCore(); core.mode = 2
out = np.concatenate([core.process(sine[i:i+512]) for i in range(0, len(sine), 512)])
rms_out = float(np.sqrt(np.mean(out.astype(np.float64)**2)))
assert rms_out >= 0.85, f"核爆音RMS不足 {rms_out}"
print(f"核爆音 RMS={rms_out:.3f} OK -> 相手音量1%でも通常声10%相当以上")
print("ALL PASS")
