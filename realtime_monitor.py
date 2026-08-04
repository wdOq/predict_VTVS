"""
即時 ECG 監測器 (Real-Time ECG Monitor) — v3 真實串流版
==========================================================
模擬真實情境:訊號從硬體一路串進來,模型一邊收一邊推論。
模型只能看到「目前已經到達」的資料,絕不偷看未來。

🌟 v3 核心差異:
  - v1/v2: 一次跑完整個檔案,再用動畫播放 (適合事後分析)
  - v3   : 用 VTSStreamer 模擬封包到達,每收到一個 packet 就立刻推論
           → 跟接真實硬體(serial / TCP / 共享記憶體)的程式邏輯一致

🌟 .vts 規格 (對齊主 GUI 程式):
  - Header = 200 bytes
  - 資料 = little-endian uint16
  - 取樣率 fs = 303 Hz
  - 1 個 packet = 240 sample (≈ 0.79 秒)

執行方式:
    python realtime_monitor.py

需要套件:
    pip install torch numpy matplotlib
"""

import os
import re
import time
from collections import deque
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle


# ==========================================
# 🌟 1. 模型架構 (與訓練時完全相同)
# ==========================================
class SingleLeadECGNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ==========================================
# 🌟 2. VTS 規格常數
# ==========================================
HEADER_BYTES   = 200
FS             = 303
POINTS_PER_PKT = 240


# ==========================================
# 🌟 3. 串流模擬器
# ==========================================
class VTSStreamer:
    """
    把 .vts 檔案模擬成「即時資料源」。
    每次呼叫 next_packet() 就吐出下一個 240 點的封包,
    完全模仿真實硬體一個 packet 一個 packet 進來的情境。

    未來要接真實硬體時,只要把這個類別換成:
      - serial: pyserial 每次讀 480 bytes
      - TCP socket
      - 廠商 SDK 的 callback
    其他程式碼完全不用動。
    """
    def __init__(self, vts_path):
        if not os.path.isfile(vts_path):
            raise FileNotFoundError(vts_path)

        # memmap → 不會把 60 分鐘的檔案全載入 RAM
        self._signal = np.memmap(vts_path, dtype=np.uint16,
                                 mode="r", offset=HEADER_BYTES)
        self.total_packets = len(self._signal) // POINTS_PER_PKT
        self.cursor = 0   # 下一個要吐出的 packet 編號

        # 從檔名解析開始時間
        m = re.search(r"_(\d{14})", os.path.basename(vts_path))
        self.record_start = (
            datetime.strptime(m.group(1), "%Y%m%d%H%M%S") if m
            else datetime(2000, 1, 1)
        )
        self.vts_path = vts_path

    def has_more(self):
        return self.cursor < self.total_packets

    def next_packet(self):
        """回傳 (packet_index, samples_240, timestamp_sec)。沒有資料時回傳 None。"""
        if not self.has_more():
            return None
        s = self.cursor * POINTS_PER_PKT
        e = s + POINTS_PER_PKT
        samples = np.asarray(self._signal[s:e], dtype=np.float32)
        t_sec = e / FS   # packet 結束時的時間
        pk = self.cursor
        self.cursor += 1
        return pk, samples, t_sec

    def reset(self):
        self.cursor = 0


# ==========================================
# 🌟 4. 即時推論器 (單筆推論版)
# ==========================================
class ECGInferencer:
    """
    💡 標準化策略 (per-window Z-score):
       訓練時用全資料集 mean/std;
       即時情境無法事先知道整段統計量,因此每個 packet 自己標準化。
       這也是工業界即時 ECG 系統的標準做法,對 baseline wander 比較穩定。
    """
    LABEL_NAMES  = ["Normal", "VT", "VF"]
    LABEL_COLORS = ["#2ecc71", "#f39c12", "#e74c3c"]

    def __init__(self, model_path, device=None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = SingleLeadECGNet(num_classes=3).to(self.device)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型權重檔: {model_path}")
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )
        self.model.eval()
        print(f"✅ 模型已載入到 {self.device}")

    def predict_packet(self, samples_240):
        """即時推論一個 packet,回傳 (label, probs, inference_ms)"""
        t0 = time.perf_counter()
        seg = np.asarray(samples_240, dtype=np.float32)
        m, s = seg.mean(), seg.std()
        seg = (seg - m) / (s + 1e-8)
        x = torch.from_numpy(seg).view(1, 1, -1).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        ms = (time.perf_counter() - t0) * 1000
        return int(np.argmax(probs)), probs, ms


# ==========================================
# 🌟 5. 串流監測主程式
# ==========================================
def run_streaming_monitor(
    vts_path,
    model_path,
    display_sec=8.0,
    playback_speed=8.0,
    show_alert_panel=True,
):
    """
    參數:
      display_sec     : 畫面顯示最近幾秒的訊號 (滾動視窗)
      playback_speed  : 1.0 = 真實時間 (60 分鐘),8.0 = 8 倍快轉
      show_alert_panel: 是否顯示「最近異常事件列表」
    """
    # ---------- 建立串流源與模型 ----------
    print(f"🔍 開啟串流源: {vts_path}")
    streamer = VTSStreamer(vts_path)
    print(f"   總共 {streamer.total_packets} 個 packet "
          f"(約 {streamer.total_packets * POINTS_PER_PKT / FS / 60:.2f} 分鐘)")
    print(f"   開始時間: {streamer.record_start}")

    inferencer = ECGInferencer(model_path)

    # ---------- 滾動緩衝區 (只存「已經到達」的資料) ----------
    display_n = int(display_sec * FS)
    sig_buf = deque(maxlen=display_n)   # 顯示用波形
    t_buf   = deque(maxlen=display_n)   # 對應時間 (秒)

    # 預測結果累積區 (給 timeline 用,只放已經跑過的)
    pred_pkts   = []       # packet index
    pred_labels = []       # 0/1/2
    pred_probs  = []       # (3,)

    # 最近異常事件 (給右側 alert panel 用)
    recent_alerts = deque(maxlen=8)

    # 統計
    inf_times = deque(maxlen=200)   # 最近 200 次推論的毫秒

    # ---------- 畫面 ----------
    plt.style.use("dark_background")
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC",
                                       "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(15, 8.5))
    if show_alert_panel:
        gs = fig.add_gridspec(3, 2,
                              height_ratios=[3, 1, 1.2],
                              width_ratios=[4, 1],
                              hspace=0.5, wspace=0.15,
                              left=0.06, right=0.97,
                              top=0.92, bottom=0.07)
        ax_ecg   = fig.add_subplot(gs[0, 0])
        ax_alert = fig.add_subplot(gs[0, 1])
        ax_prob  = fig.add_subplot(gs[1, :])
        ax_hist  = fig.add_subplot(gs[2, :])
    else:
        gs = fig.add_gridspec(3, 1,
                              height_ratios=[3, 1, 1.2],
                              hspace=0.5,
                              left=0.06, right=0.97,
                              top=0.92, bottom=0.07)
        ax_ecg  = fig.add_subplot(gs[0, 0])
        ax_prob = fig.add_subplot(gs[1, 0])
        ax_hist = fig.add_subplot(gs[2, 0])
        ax_alert = None

    fig.suptitle("Real-Time ECG Monitor — Streaming Mode "
                 "(model sees only past data)",
                 fontsize=14, fontweight="bold", y=0.97)

    # --- 主 ECG 波形 ---
    line, = ax_ecg.plot([], [], color="#00ff9c", lw=1.2)
    # 高亮目前剛分析完的 packet (右側 1 個 packet 寬)
    fill_patch = Rectangle((0, 0), 1, 1, alpha=0.18, color="#2ecc71")
    ax_ecg.add_patch(fill_patch)
    label_text = ax_ecg.text(0.02, 0.92, "  Waiting...  ",
                             transform=ax_ecg.transAxes,
                             fontsize=22, fontweight="bold", color="#888888",
                             bbox=dict(facecolor="black", edgecolor="#888888",
                                       boxstyle="round,pad=0.4"))
    time_text  = ax_ecg.text(0.98, 0.92, "",
                             transform=ax_ecg.transAxes,
                             fontsize=10, color="#aaaaaa",
                             ha="right", va="center")
    perf_text  = ax_ecg.text(0.02, 0.04, "",
                             transform=ax_ecg.transAxes,
                             fontsize=9, color="#888888",
                             ha="left", va="bottom",
                             family="monospace")
    ax_ecg.set_xlabel("Time (s)")
    ax_ecg.set_ylabel("ECG (ADC)")
    ax_ecg.grid(alpha=0.2, linestyle="--")
    ax_ecg.set_xlim(0, display_sec)
    ax_ecg.set_ylim(0, 255)

    # --- 機率條 ---
    bar_x = np.arange(3)
    bars = ax_prob.bar(bar_x, [0, 0, 0],
                       color=ECGInferencer.LABEL_COLORS,
                       edgecolor="white", lw=1)
    ax_prob.set_xticks(bar_x)
    ax_prob.set_xticklabels(ECGInferencer.LABEL_NAMES, fontsize=11)
    ax_prob.set_ylim(0, 1.05)
    ax_prob.set_ylabel("Probability")
    ax_prob.set_title("Latest Packet Confidence", fontsize=10, pad=6)
    ax_prob.grid(alpha=0.2, axis="y")
    bar_texts = [ax_prob.text(i, 0.02, "", ha="center", va="bottom",
                              color="white", fontsize=10, fontweight="bold")
                 for i in bar_x]

    # --- 預測時間軸 (只畫已經跑過的 packet) ---
    ax_hist.set_title("Prediction Timeline (filled as data arrives →)",
                      fontsize=10, pad=6)
    total_sec = streamer.total_packets * POINTS_PER_PKT / FS
    ax_hist.set_xlim(0, total_sec)
    ax_hist.set_ylim(0, 1)
    ax_hist.set_yticks([])
    ax_hist.set_xlabel("Time (s)")
    # 時間軸上的彩色片段用 bar collection 動態加
    # (每幀只 append 新的,不重畫所有)
    hist_collection = []   # 存最近畫的 bar,用於管理
    cursor = ax_hist.axvline(0, color="white", lw=2)

    # --- Alert panel ---
    if ax_alert is not None:
        ax_alert.set_title("Recent Alerts", fontsize=10, pad=6)
        ax_alert.set_xlim(0, 1); ax_alert.set_ylim(0, 1)
        ax_alert.set_xticks([]); ax_alert.set_yticks([])
        for spine in ax_alert.spines.values():
            spine.set_color("#444444")
        alert_texts = []
        for i in range(8):
            t = ax_alert.text(0.05, 0.95 - i * 0.115, "",
                              transform=ax_alert.transAxes,
                              fontsize=9, color="#cccccc",
                              ha="left", va="top",
                              family="monospace")
            alert_texts.append(t)

    # ---------- 串流動畫 ----------
    # 「真實時間」每個 packet ≈ 0.792s,playback_speed=8 → 每幀約 99ms
    pkt_sec = POINTS_PER_PKT / FS
    interval_ms = max(15, int(pkt_sec / playback_speed * 1000))

    state = {"finished": False}

    def update(_frame):
        if not streamer.has_more():
            if not state["finished"]:
                print(f"\n🏁 串流結束。共處理 {len(pred_pkts)} 個 packet")
                if inf_times:
                    print(f"   推論時間 平均 {np.mean(inf_times):.2f} ms / "
                          f"最大 {np.max(inf_times):.2f} ms")
                state["finished"] = True
                ani.event_source.stop()
            return []

        # 1. 「收到」新的 packet
        pk, samples, t_end = streamer.next_packet()

        # 2. 餵給模型 (只用這個 packet 的資料,絕不偷看未來)
        lab, pr, ms = inferencer.predict_packet(samples)
        inf_times.append(ms)

        # 3. 把樣本塞入滾動緩衝區
        t_start_pkt = t_end - pkt_sec
        ts = t_start_pkt + np.arange(POINTS_PER_PKT) / FS
        sig_buf.extend(samples.tolist())
        t_buf.extend(ts.tolist())

        # 4. 累積預測結果
        pred_pkts.append(pk)
        pred_labels.append(lab)
        pred_probs.append(pr)

        # 5. 如果偵測到異常,加進 alert log
        if lab != 0:
            real_time = streamer.record_start + timedelta(seconds=t_start_pkt)
            recent_alerts.appendleft({
                "pkt": pk,
                "label": lab,
                "name": ECGInferencer.LABEL_NAMES[lab],
                "color": ECGInferencer.LABEL_COLORS[lab],
                "conf": float(pr[lab]),
                "t_sec": t_start_pkt,
                "time_str": real_time.strftime("%H:%M:%S"),
            })

        # ---- 畫面更新 ----
        # 主 ECG (滾動視窗)
        t_arr = np.fromiter(t_buf, dtype=np.float32)
        s_arr = np.fromiter(sig_buf, dtype=np.float32)
        line.set_data(t_arr, s_arr)

        x_right = t_arr[-1]
        x_left  = max(0, x_right - display_sec)
        ax_ecg.set_xlim(x_left, x_right)
        ymin, ymax = float(s_arr.min()), float(s_arr.max())
        pad = max(5.0, (ymax - ymin) * 0.15)
        ax_ecg.set_ylim(ymin - pad, ymax + pad)

        # 高亮剛分析完的 packet (在最右側)
        color = ECGInferencer.LABEL_COLORS[lab]
        fill_patch.set_xy((t_end - pkt_sec, ymin - pad))
        fill_patch.set_width(pkt_sec)
        fill_patch.set_height((ymax + pad) - (ymin - pad))
        fill_patch.set_color(color)

        # 標籤
        name = ECGInferencer.LABEL_NAMES[lab]
        label_text.set_text(f"  {name}  ")
        label_text.set_color(color)
        label_text.get_bbox_patch().set_edgecolor(color)

        # 時間
        real_time = streamer.record_start + timedelta(seconds=t_end)
        time_text.set_text(
            f"pkt #{pk} / {streamer.total_packets}   "
            f"t = {t_end:7.2f}s ({t_end/60:5.2f} min)   "
            f"{real_time.strftime('%H:%M:%S')}   @ {playback_speed:.1f}×"
        )

        # 效能指標
        progress = (pk + 1) / streamer.total_packets * 100
        avg_ms = np.mean(inf_times) if inf_times else 0
        perf_text.set_text(
            f"inference: {ms:5.1f} ms (avg {avg_ms:5.1f} ms)   "
            f"progress: {progress:5.1f}%"
        )

        # 機率條
        for b, p, txt in zip(bars, pr, bar_texts):
            b.set_height(float(p))
            txt.set_text(f"{p*100:.1f}%")
            txt.set_y(float(p) + 0.03)

        # 時間軸:在 timeline 上多加一格 (只畫新的,不重畫舊的 → 高效)
        bar = ax_hist.bar(t_start_pkt, 1, width=pkt_sec, align="edge",
                          color=color, linewidth=0)
        hist_collection.append(bar)
        cursor.set_xdata([t_end, t_end])

        # Alert panel
        if ax_alert is not None:
            for i, txt in enumerate(alert_texts):
                if i < len(recent_alerts):
                    a = recent_alerts[i]
                    txt.set_text(
                        f"[{a['time_str']}] {a['name']:<7}\n"
                        f"   pkt #{a['pkt']:<5d} conf={a['conf']*100:5.1f}%"
                    )
                    txt.set_color(a["color"])
                else:
                    txt.set_text("")

        return [line, label_text, time_text, perf_text, fill_patch,
                cursor, *bars, *bar_texts]

    total_frames = streamer.total_packets
    sim_duration_sec = total_frames * interval_ms / 1000
    print(f"\n🎬 串流開始 (每幀 {interval_ms} ms,~{playback_speed}× 速)")
    print(f"   預計 {sim_duration_sec:.0f} 秒 ≈ {sim_duration_sec/60:.1f} 分鐘看完")
    print("   關閉視窗即可停止\n")

    ani = animation.FuncAnimation(
        fig, update, frames=total_frames,
        interval=interval_ms, blit=False, repeat=False, cache_frame_data=False,
    )
    plt.show()
    return ani


# ==========================================
# 🌟 6. 入口點
# ==========================================
if __name__ == "__main__":
    VTS_FILE      = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\7359837-vtvf_20260429114947.vts"
    MODEL_WEIGHTS = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\single_lead_vtvf_model.pth"

    # playback_speed 建議值:
    #   1.0  → 真實時間 (60 分鐘),最像實際病房監視器
    #   4.0  → 15 分鐘看完
    #   8.0  → 7~8 分鐘看完 (預設,適合 demo)
    #   16.0 → 約 4 分鐘看完 (適合快速檢查整段)
    # 注意:speed 太高可能會卡 (matplotlib 渲染速度跟不上),
    #      若每幀 < 30ms 開始掉幀,代表你的電腦極限到了
    run_streaming_monitor(
        vts_path         = VTS_FILE,
        model_path       = MODEL_WEIGHTS,
        display_sec      = 8.0,
        playback_speed   = 8.0,
        show_alert_panel = True,
    )
