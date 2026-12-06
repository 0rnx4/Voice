import math
import tkinter as tk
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

SR = 48000
BLOCK = 480
CEIL = 0.89


def peak_sos(f, q, db):
    a = 10 ** (db / 40)
    w = 2 * math.pi * f / SR
    al = math.sin(w) / (2 * q)
    c = math.cos(w)
    b = np.array([1 + al * a, -2 * c, 1 - al * a])
    aa = np.array([1 + al / a, -2 * c, 1 - al / a])
    return (b / aa[0], aa / aa[0])


def shelf_sos(f, db):
    a = 10 ** (db / 40)
    w = 2 * math.pi * f / SR
    al = math.sin(w) / 2 * math.sqrt(2)
    c = math.cos(w)
    s = 2 * math.sqrt(a) * al
    b = np.array([a * ((a + 1) - (a - 1) * c + s), 2 * a * ((a - 1) - (a + 1) * c), a * ((a + 1) - (a - 1) * c - s)])
    aa = np.array([(a + 1) + (a - 1) * c + s, -2 * ((a - 1) + (a + 1) * c), (a + 1) + (a - 1) * c - s])
    return (b / aa[0], aa / aa[0])


def to_sos(pairs):
    out = []
    for b, a in pairs:
        row = np.zeros(6)
        row[:3] = b
        row[3:] = a
        out.append(row)
    return np.array(out, dtype=np.float64)


class Voice:
    def __init__(self):
        self.mode = 2
        self.on = True
        self.gate_on = True
        self.in_lv = 0.0
        self.out_lv = 0.0
        self.out_rms = 0.0
        self.level_gain = 1.0
        self.level_db = -60.0
        self.gate_gain = 1.0
        self.band_gain = np.ones(3)
        self.make_gain = 1.0
        self.lim_gain = 1.0
        self.delay = np.zeros(72, dtype=np.float32)
        if HAVE_SCIPY:
            hp = sig.butter(2, 80, btype="highpass", fs=SR, output="sos")
            lp = sig.butter(2, 12000, btype="lowpass", fs=SR, output="sos")
            eq = to_sos([shelf_sos(200, -3), peak_sos(400, 1.0, -2), peak_sos(3200, 0.8, 4), peak_sos(5500, 1.0, 2)])
            self.main_sos = np.vstack([hp, eq, lp])
            self.zi_main = sig.sosfilt_zi(self.main_sos) * 0.0
            self.lp250 = sig.butter(2, 250, btype="lowpass", fs=SR, output="sos")
            self.hp2500 = sig.butter(2, 2500, btype="highpass", fs=SR, output="sos")
            self.zi_lp = sig.sosfilt_zi(self.lp250) * 0.0
            self.zi_hp = sig.sosfilt_zi(self.hp2500) * 0.0
            self.hp_exc = sig.butter(2, 2500, btype="highpass", fs=SR, output="sos")
            self.zi_exc = sig.sosfilt_zi(self.hp_exc) * 0.0

    def band(self, x):
        low, self.zi_lp = sig.sosfilt(self.lp250, x, zi=self.zi_lp)
        high, self.zi_hp = sig.sosfilt(self.hp2500, x, zi=self.zi_hp)
        mid = x - low - high
        bands = [low.astype(np.float64), mid.astype(np.float64), high.astype(np.float64)]
        rmss = [float(np.sqrt(np.mean(b * b))) + 1e-9 for b in bands]
        thr = [-24.0, -22.0, -26.0]
        ratio = [3.0, 4.0, 3.0]
        lift_max = [4.0, 6.0, 8.0][self.mode]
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
        out = bands[0] * self.band_gain[0] + bands[1] * self.band_gain[1] + bands[2] * self.band_gain[2]
        return out.astype(np.float32)

    def process(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.size == 0:
            return x
        self.in_lv = float(np.max(np.abs(x)))
        if not self.on:
            self.out_lv = self.in_lv
            self.out_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
            return x
        y = x.astype(np.float32)
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-9
        db = 20 * math.log10(rms)
        if HAVE_SCIPY:
            y, self.zi_main = sig.sosfilt(self.main_sos, y, zi=self.zi_main)
            y = y.astype(np.float32)
            rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-9
            db = 20 * math.log10(rms)
        if self.gate_on and db < -50.0:
            want = 0.25
        else:
            want = 1.0
        g0 = self.gate_gain
        self.gate_gain = self.gate_gain * 0.7 + want * 0.3
        y = y * np.linspace(g0, self.gate_gain, y.size, dtype=np.float32)
        self.level_db = self.level_db * 0.92 + db * 0.08
        lg = 10 ** (max(-12.0, min(12.0, -20.0 - self.level_db)) / 20)
        g0 = self.level_gain
        self.level_gain = self.level_gain * 0.85 + lg * 0.15
        y = y * np.linspace(g0, self.level_gain, y.size, dtype=np.float32)
        if HAVE_SCIPY:
            y = self.band(y)
            exc, self.zi_exc = sig.sosfilt(self.hp_exc, y, zi=self.zi_exc)
            y = y + np.tanh(exc * 2.5).astype(np.float32) * [0.10, 0.16, 0.20][self.mode]
        if db > -50.0:
            cur = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-9
            want = [0.34, 0.48, 0.62][self.mode] / cur
            want = max(0.4, min(9.0, want))
            g0 = self.make_gain
            self.make_gain = self.make_gain * 0.55 + want * 0.45
            y = y * np.linspace(g0, self.make_gain, y.size, dtype=np.float32)
        drive = [1.2, 1.5, 1.9][self.mode]
        y = np.tanh(y * drive) / math.tanh(drive)
        y = np.clip(y, -[0.89, 0.84, 0.79][self.mode], [0.89, 0.84, 0.79][self.mode])
        y = y * [1.0, 1.06, 1.12][self.mode]
        buf = np.concatenate([self.delay, y])
        self.delay = buf[-72:].copy()
        delayed = buf[:y.size]
        peak = float(np.max(np.abs(y))) + 1e-9
        want_lim = min(1.0, CEIL / peak)
        if want_lim < self.lim_gain:
            self.lim_gain = want_lim
        else:
            self.lim_gain = self.lim_gain * 0.90 + want_lim * 0.10
        out = np.clip(delayed * self.lim_gain, -CEIL, CEIL)
        self.out_lv = float(np.max(np.abs(out)))
        self.out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
        return out.astype(np.float32)


voice = Voice()


def cb(indata, outdata, frames, time_info, status):
    x = indata[:, 0] if indata.ndim > 1 else indata
    y = voice.process(x.copy())
    if outdata.ndim > 1:
        for ch in range(outdata.shape[1]):
            outdata[:, ch] = y
    else:
        outdata[:] = y


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ばくおん")
        self.geometry("500x520")
        self.configure(bg="#101010")
        self.resizable(False, False)
        self.stream = None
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
        tk.Label(self, text="つよさ", bg="#101010", fg="white", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w", padx=18, pady=(8, 0))
        mf = tk.Frame(self, bg="#101010")
        mf.pack(fill="x", padx=18, pady=4)
        self.mode_v = tk.IntVar(value=2)
        for i, name in enumerate(["ふつう強", "かなり強", "最大"]):
            tk.Radiobutton(mf, text=name, variable=self.mode_v, value=i, command=self.set_mode, bg="#101010", fg="#ff5533", selectcolor="#1c1c1c", activebackground="#101010", activeforeground="#ff5533", font=("Yu Gothic UI", 11, "bold")).pack(side="left", padx=8)
        self.gate_v = tk.BooleanVar(value=True)
        tk.Checkbutton(self, text="無音のとこは閉じる（息とか部屋の音を持ち上げない）", variable=self.gate_v, command=self.set_gate, bg="#101010", fg="white", selectcolor="#1c1c1c", activebackground="#101010", font=("Yu Gothic UI", 9)).pack(anchor="w", padx=18, pady=(6, 0))
        self.lv = tk.Label(self, text="出力RMS: ---", bg="#101010", fg="#00e67a", font=("Consolas", 11, "bold"))
        self.lv.pack(pady=(12, 2))
        self.cv = tk.Canvas(self, width=460, height=20, bg="#181818", highlightthickness=1, highlightbackground="#333333")
        self.cv.pack(padx=18)
        self.bar = self.cv.create_rectangle(0, 0, 0, 20, fill="#ff2a2a", outline="")
        self.btn = tk.Button(self, text="開始", command=self.toggle, bg="#ff2a2a", fg="white", font=("Yu Gothic UI", 14, "bold"), relief="flat", height=2)
        self.btn.pack(fill="x", padx=18, pady=12)
        tk.Label(self, text="Discord側は必ず: 自動音量調整OFF / エコー除去OFF / ノイズ抑制なし\n（ONだとDiscordがこっちの音圧を戻したり声をノイズ扱いして消す）\nDiscordの入力デバイスは CABLE Output にする", bg="#101010", fg="#888888", font=("Yu Gothic UI", 8), justify="left").pack(padx=18, anchor="w")
        self.after(80, self.tick)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def reload(self):
        if sd is None:
            messagebox.showerror("ない", "sounddevice が入ってない。起動.bat から開いて")
            return
        devs = sd.query_devices()
        self.ins = [(i, d) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
        self.outs = [(i, d) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
        self.in_box["values"] = [str(i) + ": " + d["name"] for i, d in self.ins]
        self.out_box["values"] = [str(i) + ": " + d["name"] for i, d in self.outs]
        for p, (i, d) in enumerate(self.outs):
            if "cable" in d["name"].lower():
                self.out_box.current(p)
                break
        else:
            if self.outs:
                self.out_box.current(0)
        if self.ins:
            self.in_box.current(0)

    def set_mode(self):
        voice.mode = int(self.mode_v.get())

    def set_gate(self):
        voice.gate_on = bool(self.gate_v.get())

    def toggle(self):
        if self.stream is None:
            self.start()
        else:
            self.stop()

    def start(self):
        if sd is None or not self.ins or not self.outs:
            return
        ii = self.ins[self.in_box.current()][0]
        oo = self.outs[self.out_box.current()][0]
        try:
            self.stream = sd.Stream(samplerate=SR, blocksize=BLOCK, dtype="float32", channels=1, device=(ii, oo), callback=cb, latency="low")
            self.stream.start()
        except Exception:
            try:
                self.stream = sd.Stream(samplerate=SR, blocksize=BLOCK, dtype="float32", channels=2, device=(ii, oo), callback=cb, latency="low")
                self.stream.start()
            except Exception as e:
                self.stream = None
                messagebox.showerror("だめだった", str(e))
                return
        self.btn.config(text="止める", bg="#333333")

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
        self.lv.config(text="出力RMS: " + format(voice.out_rms, ".2f") + "（ふつうの声は 0.1 くらい）")
        self.cv.coords(self.bar, 0, 0, int(460 * min(voice.out_rms, 1.0)), 20)
        self.after(80, self.tick)

    def close(self):
        self.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
