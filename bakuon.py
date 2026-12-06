#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
爆音ボイスチェンジャー for PC (Windows)
コンセプト: 相手側で音量を最小にしてもうるさい

仕組み:
  普通の声 = 波形に山と谷があり RMS(実効音量) が小さい。ピーク 1.0 でも RMS は約 0.1-0.2
  本アプリ = ハードクリップで波形を矩形波(四角)に近づける + AGCで常時最大化
            → RMS が 0.95 前後まで上がる = 同じピークでも体感 5〜10倍うるさい
            → 相手が音量を 1% にしても、普通の声の 10% 相当が鳴る

依存: sounddevice, numpy  (pip install sounddevice numpy)
出力先に VB-Audio Virtual Cable を選べば Discord / OBS / ゲームに流せる
"""
import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

SR = 48000
BLOCK = 512  # 約10ms 低遅延

# ---------------- 爆音コア ----------------
class BakuonCore:
    def __init__(self):
        self.mode = 2            # 0:爆音 1:超爆音 2:核爆音
        self.gain_db = 36.0      # プリゲイン
        self.enabled = True
        self.voice_only = True   # 無音時はゲートで閉じる
        # AGC 状態
        self.env = 0.0
        self.agc_gain = 1.0
        # メーター用
        self.in_level = 0.0
        self.out_level = 0.0
        self.out_rms = 0.0

    # モード別パラメータ: (clip_threshold, drive, agc_target_rms)
    # threshold が小さいほど四角くなり RMS が上がる
    PRESETS = [
        (0.35, 4.0, 0.70),   # 爆音: まだ声として聞ける
        (0.12, 10.0, 0.90),  # 超爆音: かなり歪む、RMS 0.9
        (0.03, 30.0, 0.99),  # 核爆音: ほぼ矩形波、RMS 0.99 = 理論最大
    ]

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        mono_in_peak = float(np.max(np.abs(x)))
        self.in_level = mono_in_peak

        if not self.enabled:
            self.out_level = mono_in_peak
            self.out_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0
            return x

        thr, drive, target_rms = self.PRESETS[self.mode]
        gain = 10.0 ** (self.gain_db / 20.0)

        y = x.astype(np.float32, copy=True)

        # 1) ゲート: 本当に無音なら出力も無音 (ノイズ爆音化防止)
        rms_in = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if y.size else 0.0
        if self.voice_only and rms_in < 0.002:
            self.env *= 0.9
            if self.env < 0.01:
                self.out_level = 0.0
                self.out_rms = 0.0
                return np.zeros_like(y)

        # 2) AGC: 小さい声も大きい声も同じ RMS に揃える (囁き声でも爆音)
        #    ブロック単位の高速 AGC
        if rms_in > 1e-6:
            desired = target_rms / max(rms_in * gain, 1e-6)
            # 0.2〜50倍の範囲で追従、急激な変化を少しだけ抑える
            desired = float(np.clip(desired, 0.2, 50.0))
            self.agc_gain = self.agc_gain * 0.65 + desired * 0.35
        y = y * (gain * self.agc_gain * 0.25)

        # 3) ドライブ (tanh でまず太くする)
        y = np.tanh(y * drive) / np.tanh(1.0) if drive > 1 else y

        # 4) ハードクリップ → 矩形波化 (ここが本命: RMS をピークに近づける)
        y = np.clip(y, -thr, thr)
        if thr > 1e-6:
            y = y / thr  # クリップ後にピーク 1.0 まで再増幅

        # 5) 最終リミッター: ピーク 0.99 固定、絶対に 0dBFS を超えない
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0.99:
            y = y * (0.99 / peak)
        elif 0.01 < peak < 0.99:
            # 矩形化で既にピークは 1.0 近いはずだが保険で持ち上げる
            y = y * (0.99 / peak)

        self.out_level = float(np.max(np.abs(y))) if y.size else 0.0
        self.out_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if y.size else 0.0
        return y.astype(np.float32)


core = BakuonCore()
audio_q = queue.Queue(maxsize=4)


def audio_callback(indata, outdata, frames, time_info, status):
    # indata: (frames, in_ch) / outdata: (frames, out_ch)
    x = indata[:, 0] if indata.ndim > 1 else indata
    y = core.process(x.copy())
    # 出力チャンネル数に合わせて複製
    if outdata.ndim > 1:
        for ch in range(outdata.shape[1]):
            outdata[:, ch] = y
    else:
        outdata[:] = y


# ---------------- GUI ----------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("爆音ボイスチェンジャー")
        self.geometry("520x560")
        self.configure(bg="#0a0a0a")
        self.resizable(False, False)
        self.stream = None

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TCombobox", fieldbackground="#1a1a1a", background="#1a1a1a", foreground="white")
        style.configure("TLabel", background="#0a0a0a", foreground="white")

        tk.Label(self, text="爆音ボイスチェンジャー", font=("Yu Gothic UI", 20, "bold"),
                 bg="#0a0a0a", fg="#ff2222").pack(pady=(14, 2))
        tk.Label(self, text="相手が音量を最小にしてもうるさい矩形波化ボイチェン",
                 font=("Yu Gothic UI", 9), bg="#0a0a0a", fg="#aaaaaa").pack(pady=(0, 10))

        # デバイス
        frame = tk.Frame(self, bg="#0a0a0a")
        frame.pack(fill="x", padx=20)
        tk.Label(frame, text="マイク (入力)", bg="#0a0a0a", fg="white",
                 font=("Yu Gothic UI", 10, "bold")).pack(anchor="w")
        self.in_combo = ttk.Combobox(frame, state="readonly", width=62)
        self.in_combo.pack(fill="x", pady=(2, 8))
        tk.Label(frame, text="出力先 (Discordで使うなら CABLE Input)", bg="#0a0a0a", fg="white",
                 font=("Yu Gothic UI", 10, "bold")).pack(anchor="w")
        self.out_combo = ttk.Combobox(frame, state="readonly", width=62)
        self.out_combo.pack(fill="x", pady=(2, 4))
        tk.Button(frame, text="デバイス再読み込み", command=self.refresh_devices,
                  bg="#222222", fg="white", relief="flat", font=("Yu Gothic UI", 9)).pack(anchor="e", pady=(0, 6))

        self.in_devices, self.out_devices = [], []
        self.refresh_devices()

        # モード
        tk.Label(self, text="爆音モード", bg="#0a0a0a", fg="white",
                 font=("Yu Gothic UI", 11, "bold")).pack(anchor="w", padx=20)
        mode_frame = tk.Frame(self, bg="#0a0a0a")
        mode_frame.pack(fill="x", padx=20, pady=4)
        self.mode_var = tk.IntVar(value=2)
        for i, (name, color) in enumerate([("爆音", "#ff8800"), ("超爆音", "#ff4400"), ("核爆音", "#ff0000")]):
            tk.Radiobutton(mode_frame, text=name, variable=self.mode_var, value=i,
                           command=self.on_mode, bg="#0a0a0a", fg=color,
                           selectcolor="#1a1a1a", activebackground="#0a0a0a",
                           activeforeground=color, font=("Yu Gothic UI", 11, "bold")).pack(side="left", padx=8)

        # ゲイン
        tk.Label(self, text="プリゲイン (小さい声を拾う量)", bg="#0a0a0a", fg="white",
                 font=("Yu Gothic UI", 10)).pack(anchor="w", padx=20, pady=(8, 0))
        self.gain_var = tk.DoubleVar(value=36.0)
        tk.Scale(self, from_=0, to=60, resolution=1, orient="horizontal",
                 variable=self.gain_var, command=self.on_gain,
                 bg="#0a0a0a", fg="white", troughcolor="#222222",
                 highlightthickness=0, length=480).pack(padx=20)

        self.gate_var = tk.BooleanVar(value=True)
        tk.Checkbutton(self, text="無音時は閉じる (息・ノイズを爆音化しない)", variable=self.gate_var,
                       command=self.on_gate, bg="#0a0a0a", fg="white",
                       selectcolor="#1a1a1a", activebackground="#0a0a0a",
                       font=("Yu Gothic UI", 9)).pack(anchor="w", padx=20)

        # メーター
        self.meter_label = tk.Label(self, text="出力RMS: ---", bg="#0a0a0a", fg="#00ff88",
                                    font=("Consolas", 11, "bold"))
        self.meter_label.pack(pady=(10, 2))
        self.canvas = tk.Canvas(self, width=480, height=22, bg="#111111", highlightthickness=1,
                                highlightbackground="#333333")
        self.canvas.pack(padx=20)
        self.bar = self.canvas.create_rectangle(0, 0, 0, 22, fill="#ff2222", outline="")

        # 開始ボタン
        self.btn = tk.Button(self, text="● 爆音 開始", command=self.toggle,
                             bg="#ff2222", fg="white", font=("Yu Gothic UI", 14, "bold"),
                             relief="flat", height=2)
        self.btn.pack(fill="x", padx=20, pady=14)

        tk.Label(self, text="使い方: Discord設定→音声・ビデオ→入力デバイスを「CABLE Output」に変更\n"
                            "モニターしたい時は出力先をスピーカー/ヘッドホンにしてね(ハウリング注意)",
                 bg="#0a0a0a", fg="#888888", font=("Yu Gothic UI", 8), justify="left").pack(padx=20, anchor="w")

        self.after(80, self.update_meter)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def refresh_devices(self):
        if sd is None:
            messagebox.showerror("エラー", "sounddevice が無い。起動.bat から起動してね")
            return
        try:
            devs = sd.query_devices()
        except Exception as e:
            messagebox.showerror("エラー", f"デバイス取得失敗: {e}")
            return
        self.in_devices = [(i, d) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
        self.out_devices = [(i, d) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
        self.in_combo["values"] = [f"{i}: {d['name']}" for i, d in self.in_devices]
        self.out_combo["values"] = [f"{i}: {d['name']}" for i, d in self.out_devices]
        # 既定: CABLE があれば優先選択
        for pos, (i, d) in enumerate(self.out_devices):
            if "cable" in d["name"].lower():
                self.out_combo.current(pos)
                break
        else:
            if self.out_devices:
                self.out_combo.current(0)
        if self.in_devices:
            self.in_combo.current(0)

    def on_mode(self):
        core.mode = int(self.mode_var.get())

    def on_gain(self, _=None):
        core.gain_db = float(self.gain_var.get())

    def on_gate(self):
        core.voice_only = bool(self.gate_var.get())

    def toggle(self):
        if self.stream is None:
            self.start()
        else:
            self.stop()

    def start(self):
        if sd is None:
            return
        if not self.in_devices or not self.out_devices:
            messagebox.showwarning("警告", "デバイスが選ばれてない")
            return
        in_idx = self.in_devices[self.in_combo.current()][0]
        out_idx = self.out_devices[self.out_combo.current()][0]
        try:
            self.stream = sd.Stream(samplerate=SR, blocksize=BLOCK, dtype="float32",
                                    channels=1, device=(in_idx, out_idx),
                                    callback=audio_callback, latency="low")
            # 出力がステレオ専用デバイスの場合に備え、失敗したら2chで再試行
            self.stream.start()
        except Exception:
            try:
                self.stream = sd.Stream(samplerate=SR, blocksize=BLOCK, dtype="float32",
                                        channels=2, device=(in_idx, out_idx),
                                        callback=self._cb_stereo, latency="low")
                self.stream.start()
            except Exception as e:
                self.stream = None
                messagebox.showerror("開始失敗", f"{e}\n\n入力=モノラル/出力の対応形式を確認してね")
                return
        core.enabled = True
        self.btn.config(text="■ 停止", bg="#333333")

    def _cb_stereo(self, indata, outdata, frames, time_info, status):
        x = indata[:, 0] if indata.ndim > 1 else indata
        y = core.process(x.copy())
        for ch in range(outdata.shape[1]):
            outdata[:, ch] = y

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.btn.config(text="● 爆音 開始", bg="#ff2222")

    def update_meter(self):
        rms = core.out_rms
        self.meter_label.config(text=f"出力RMS: {rms:.2f}  (通常の声は約0.10〜0.20 / 1.00が理論最大)")
        self.canvas.coords(self.bar, 0, 0, int(480 * min(rms, 1.0)), 22)
        self.after(80, self.update_meter)

    def on_close(self):
        self.stop()
        self.destroy()


if __name__ == "__main__":
    if sd is None:
        print("sounddevice が必要: pip install sounddevice numpy")
    App().mainloop()
