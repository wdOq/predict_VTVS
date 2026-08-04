# """
# 3-Packet 模型長訊號掃描 (流暢互動顯示版)
# =============================================
# 🌟 核心特色:
#   - X 軸使用真實 Sample Index。
#   - 修正時間 Bug，推論極速。
#   - ax1 與 ax2 開啟點陣化 (rasterized=True)，拖曳極度滑順。
#   - 支援在中間圖表 (ax2) 拖曳滑鼠，動態放大上方波形 (ax1)。
# """

# import os
# import numpy as np
# import torch
# import torch.nn as nn

# # 🌟 讓系統自動選擇最佳的互動式視窗後台 (移除 Agg)
# import matplotlib.pyplot as plt
# from matplotlib.widgets import SpanSelector
# from matplotlib.patches import Patch
# from scipy.signal import resample

# plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC", "Arial", "DejaVu Sans"]
# plt.rcParams["axes.unicode_minus"] = False


# # ==========================================
# # 🌟 模型架構
# # ==========================================
# class MultiPktECGNet(nn.Module):
#     def __init__(self, num_classes=3):
#         super().__init__()
#         self.conv1 = nn.Sequential(nn.Conv1d(1, 16, 15, padding=7), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2))
#         self.conv2 = nn.Sequential(nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
#         self.conv3 = nn.Sequential(nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
#         self.conv4 = nn.Sequential(nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
#         self.avg_pool = nn.AdaptiveAvgPool1d(1)
#         self.max_pool = nn.AdaptiveMaxPool1d(1)
#         self.classifier = nn.Sequential(
#             nn.Dropout(0.5), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, num_classes)
#         )

#     def forward(self, x):
#         x = self.conv1(x); x = self.conv2(x)
#         x = self.conv3(x); x = self.conv4(x)
#         feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
#         return self.classifier(feat)


# # ==========================================
# # 🌟 常數設定
# # ==========================================
# PKT_LENGTH = 240
# NUM_PKTS = 3
# WINDOW_N = PKT_LENGTH * NUM_PKTS
# PKT_SEC = 0.78
# WINDOW_SEC = PKT_SEC * NUM_PKTS
# LABEL_NAMES = {0: "Normal", 1: "VT", 2: "VF"}
# LABEL_COLORS = {0: None, 1: "#ff8c00", 2: "#e74c3c"}


# # ==========================================
# # 🌟 核心掃描功能
# # ==========================================
# def scan_long_signal(file_path, model_path, source_fs=300, batch_size=128):
#     sig = np.fromfile(file_path, dtype=np.float64).astype(np.float32)
#     n_samples = len(sig)
#     duration_sec = n_samples / source_fs 

#     print(f"📄 處理檔案: {os.path.basename(file_path)}")
#     print(f"   總計: {n_samples} 點 @ {source_fs}Hz = {duration_sec:.1f} 秒")

#     window_src_n = int(round(WINDOW_SEC * source_fs))
#     stride_src_n = int(round(PKT_SEC * source_fs))

#     starts = np.arange(0, n_samples - window_src_n + 1, stride_src_n)
#     if not len(starts) or starts[-1] != n_samples - window_src_n:
#         starts = np.append(starts, n_samples - window_src_n)
#     print(f"   預計掃描 {len(starts)} 個視窗...")

#     import warnings
#     warnings.filterwarnings("ignore", category=FutureWarning)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model = MultiPktECGNet(num_classes=3).to(device)
#     model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
#     model.eval()

#     window_probs = np.zeros((len(starts), 3), dtype=np.float32)
#     with torch.no_grad():
#         for i in range(0, len(starts), batch_size):
#             chunk_starts = starts[i:i + batch_size]
#             raw_chunk = np.stack([sig[s:s + window_src_n] for s in chunk_starts])
            
#             if window_src_n != WINDOW_N:
#                 chunk = np.array([resample(c, WINDOW_N) for c in raw_chunk], dtype=np.float32)
#             else:
#                 chunk = raw_chunk
                
#             chunk = (chunk - chunk.mean(axis=1, keepdims=True)) / (chunk.std(axis=1, keepdims=True) + 1e-8)
#             probs = torch.softmax(model(torch.from_numpy(chunk).unsqueeze(1).to(device)), dim=1)
#             window_probs[i:i + batch_size] = probs.cpu().numpy()

#     n_seconds = int(duration_sec) + 1
#     sec_sum = np.zeros((n_seconds, 3), dtype=np.float32)
#     sec_cnt = np.zeros(n_seconds, dtype=np.int32)

#     for w_idx, w_start in enumerate(starts):
#         sec_s, sec_e = int(w_start // source_fs), int((w_start + window_src_n) // source_fs)
#         for s in range(sec_s, min(sec_e, n_seconds)):
#             sec_sum[s] += window_probs[w_idx]
#             sec_cnt[s] += 1
#     sec_cnt[sec_cnt == 0] = 1
#     return sig, source_fs, sec_sum / sec_cnt[:, None]


# # ==========================================
# # 🌟 生成互動式報告圖
# # ==========================================
# def visualize_scan_interactive(file_path, model_path, source_fs=300, initial_view_sec=15.0, downsample_factor=50):
#     sig, fs, sec_probs = scan_long_signal(file_path, model_path, source_fs)
#     n_samples = len(sig)
#     total_sec = n_samples / fs

#     # 判定標籤與區段
#     labels = np.array([np.argmax(p) if max(p) >= 0.5 else 0 for p in sec_probs])
    
#     blocks = []
#     i = 0
#     while i < len(labels):
#         if labels[i] != 0:
#             j = i
#             while j < len(labels) and labels[j] == labels[i]: j += 1
#             if j - i >= 2: # 最短事件 2 秒
#                 blocks.append((int(i * fs), min(int(j * fs), n_samples), labels[i]))
#             i = j
#         else:
#             i += 1

#     print("\n📊 互動視窗準備中...")
#     for idx, (s, e, lab) in enumerate(blocks[:10], 1):
#         print(f"   [{idx:2d}] {LABEL_NAMES[lab]:>6}: Sample {s:6d} ~ {e:6d}")

#     # --- 開始畫圖 ---
#     fig = plt.figure(figsize=(16, 9))
#     gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 0.6], hspace=0.4)
#     ax1 = fig.add_subplot(gs[0])
#     ax2 = fig.add_subplot(gs[1])
#     ax3 = fig.add_subplot(gs[2])

#     fig.suptitle(f"Interactive ECG Scan: {os.path.basename(file_path)}", fontsize=14, fontweight="bold")
#     x_axis = np.arange(n_samples)

#     # 1. 放大波形圖 (ax1) - 🌟 開啟 rasterized=True 確保拖曳滑順
#     ax1.plot(x_axis, sig, color="#1f77b4", linewidth=0.7, rasterized=True)
    
#     seen = set()
#     for s_samp, e_samp, lab in blocks:
#         col = LABEL_COLORS[lab]
#         lbl = LABEL_NAMES[lab] if lab not in seen else "_nolegend_"
#         seen.add(lab)
#         ax1.axvspan(s_samp, e_samp, color=col, alpha=0.30, label=lbl)
#         ax2.axvspan(s_samp, e_samp, color=col, alpha=0.55)

#     init_end_sample = min(int(initial_view_sec * fs), n_samples)
#     ax1.set_xlim(0, init_end_sample)
    
#     init_chunk = sig[:init_end_sample]
#     if len(init_chunk) > 0:
#         pad = (init_chunk.max() - init_chunk.min()) * 0.1
#         ax1.set_ylim(init_chunk.min() - pad, init_chunk.max() + pad)
        
#     ax1.set_ylabel("Amplitude")
#     ax1.set_title(f"Zoomed View (Drag on the middle plot to pan/zoom)", fontsize=11)
#     ax1.grid(alpha=0.3)
#     if seen:
#         ax1.legend(loc="upper right")

#     # 2. 全局波形圖 (ax2) - 🌟 降採樣 + 點陣化
#     ax2.plot(x_axis[::downsample_factor], sig[::downsample_factor], color="gray", linewidth=0.5, rasterized=True)
#     ax2.set_xlim(0, n_samples)
#     ax2.set_title(f"Full Recording ({n_samples} Samples) - Interactive Area", fontsize=11)
#     ax2.grid(alpha=0.3)

#     # 3. 底部預測帶 (ax3) - 🌟 極致優化繪圖邏輯
#     ax3.set_facecolor("#cccccc")
#     for s_samp, e_samp, lab in blocks:
#         if lab in [1, 2]:
#             ax3.axvspan(s_samp, e_samp, color=LABEL_COLORS[lab], alpha=0.7, linewidth=0)
                    
#     ax3.set_xlim(0, n_samples)
#     ax3.set_ylim(0, 1); ax3.set_yticks([])
#     ax3.set_xlabel("Sample Index", fontsize=11)
#     ax3.set_title("Prediction Map (Grey=Normal, Orange=VT, Red=VF)", fontsize=11)

#     # ----- 🌟 互動邏輯 (SpanSelector) -----
#     def on_select(vmin, vmax):
#         if vmax <= vmin: return
#         ax1.set_xlim(vmin, vmax)
#         s_idx, e_idx = max(0, int(vmin)), min(n_samples - 1, int(vmax))
#         if e_idx > s_idx:
#             chunk = sig[s_idx:e_idx]
#             pad = (chunk.max() - chunk.min()) * 0.1
#             if pad == 0: pad = 1
#             ax1.set_ylim(chunk.min() - pad, chunk.max() + pad)
#         fig.canvas.draw_idle()

#     # 綁定滑鼠拖曳事件到 ax2
#     span = SpanSelector(ax2, on_select, "horizontal", useblit=True,
#                         props=dict(alpha=0.3, facecolor="mediumseagreen"),
#                         interactive=True, drag_from_anywhere=True)
    
#     # 避免 span 被垃圾回收機制清掉
#     ax2._span = span 

#     plt.tight_layout(rect=[0, 0.0, 1, 0.95])
#     print("🚀 視窗啟動中... (若視窗未跳出，請檢查工作列)")
    
#     # 🌟 強制顯示視窗
#     plt.show(block=True)


# # ==========================================
# # 🌟 入口
# # ==========================================
# if __name__ == "__main__":
#     FILE_PATH = r"D:\User\Adison\download\cu-ventricular-tachyarrhythmia-database-1.0.0\cu-ventricular-tachyarrhythmia-database-1.0.0\cu03.dat"
#     MODEL_WEIGHTS = r"best_kernel15_3pkt_model.pth"
#     SOURCE_FS = 300

#     visualize_scan_interactive(FILE_PATH, MODEL_WEIGHTS, SOURCE_FS)

"""
3-Packet 模型長訊號掃描 (支援 .dat/.raw/.npy)
=============================================
🌟 新增: 支援 PhysioNet WFDB .dat 格式 (用 wfdb 套件)
  - 自動讀 .hea (取樣率、增益)
  - 自動除增益 → 真實 mV
  - 多通道自動選第一導程 (可改 CHANNEL)
🌟 保留 .raw / .npy 相容
"""

import os
import numpy as np
import torch
import torch.nn as nn

import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector
from matplotlib.patches import Patch
from scipy.signal import resample

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# 🌟 模型架構
# ==========================================
class MultiPktECGNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(1, 16, 15, padding=7), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2))
        self.conv2 = nn.Sequential(nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        self.conv3 = nn.Sequential(nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        self.conv4 = nn.Sequential(nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x)
        x = self.conv3(x); x = self.conv4(x)
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.classifier(feat)


# ==========================================
# 🌟 常數設定
# ==========================================
PKT_LENGTH = 240
NUM_PKTS = 3
WINDOW_N = PKT_LENGTH * NUM_PKTS
PKT_SEC = 0.78
WINDOW_SEC = PKT_SEC * NUM_PKTS
LABEL_NAMES = {0: "Normal", 1: "VT", 2: "VF"}
LABEL_COLORS = {0: None, 1: "#ff8c00", 2: "#e74c3c"}

CHANNEL = 0   # .dat 多通道時用哪一個導程 (0 = 第一個)


# ==========================================
# 🌟 讀檔: 自動判斷 .dat / .raw / .npy
# ==========================================
def load_signal(file_path, source_fs=300):
    """
    回傳 (sig, fs)
    - .dat → 用 wfdb 讀,fs 自動從 .hea 取得 (忽略傳入的 source_fs)
    - .raw → np.fromfile float64,fs 用傳入的 source_fs
    - .npy → np.load,fs 用傳入的 source_fs
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".dat":
        import wfdb
        # wfdb 要「不含副檔名」的 record 名
        record_name = os.path.splitext(file_path)[0]
        print(f"📄 用 wfdb 讀 WFDB record: {os.path.basename(record_name)}")
        record = wfdb.rdrecord(record_name)
        sig_all = record.p_signal       # (N, channels), 已除增益,單位 mV
        fs = int(record.fs)             # 取樣率自動從 .hea 讀

        n_ch = sig_all.shape[1]
        ch = min(CHANNEL, n_ch - 1)
        sig = sig_all[:, ch].astype(np.float32)
        print(f"   通道數: {n_ch}, 使用第 {ch} 導程")
        print(f"   取樣率 (從 .hea): {fs} Hz")
        # 處理 NaN (WFDB 有時有缺值)
        if np.isnan(sig).any():
            n_nan = int(np.isnan(sig).sum())
            sig = np.nan_to_num(sig, nan=np.nanmean(sig))
            print(f"   ⚠️  填補了 {n_nan} 個 NaN")
        return sig, fs

    elif ext == ".raw":
        sig = np.fromfile(file_path, dtype=np.float64).astype(np.float32)
        print(f"📄 讀 .raw: {os.path.basename(file_path)}")
        print(f"   取樣率 (手動指定): {source_fs} Hz")
        return sig, source_fs

    elif ext == ".npy":
        sig = np.load(file_path).astype(np.float32)
        if sig.ndim > 1:
            sig = sig.flatten()
        print(f"📄 讀 .npy: {os.path.basename(file_path)}")
        print(f"   取樣率 (手動指定): {source_fs} Hz")
        return sig, source_fs

    else:
        raise ValueError(f"不支援的格式: {ext} (只支援 .dat/.raw/.npy)")


# ==========================================
# 🌟 核心掃描功能
# ==========================================
def scan_long_signal(file_path, model_path, source_fs=300, batch_size=128):
    sig, fs = load_signal(file_path, source_fs)   # ★ 用新的讀檔函式
    source_fs = fs                                # 後面都用實際 fs
    n_samples = len(sig)
    duration_sec = n_samples / source_fs

    print(f"   總計: {n_samples} 點 @ {source_fs}Hz = {duration_sec:.1f} 秒")

    window_src_n = int(round(WINDOW_SEC * source_fs))
    stride_src_n = int(round(PKT_SEC * source_fs))

    starts = np.arange(0, n_samples - window_src_n + 1, stride_src_n)
    if not len(starts) or starts[-1] != n_samples - window_src_n:
        starts = np.append(starts, n_samples - window_src_n)
    print(f"   預計掃描 {len(starts)} 個視窗...")

    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiPktECGNet(num_classes=3).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    window_probs = np.zeros((len(starts), 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            chunk_starts = starts[i:i + batch_size]
            raw_chunk = np.stack([sig[s:s + window_src_n] for s in chunk_starts])

            if window_src_n != WINDOW_N:
                chunk = np.array([resample(c, WINDOW_N) for c in raw_chunk], dtype=np.float32)
            else:
                chunk = raw_chunk

            chunk = (chunk - chunk.mean(axis=1, keepdims=True)) / (chunk.std(axis=1, keepdims=True) + 1e-8)
            probs = torch.softmax(model(torch.from_numpy(chunk).unsqueeze(1).to(device)), dim=1)
            window_probs[i:i + batch_size] = probs.cpu().numpy()

    n_seconds = int(duration_sec) + 1
    sec_sum = np.zeros((n_seconds, 3), dtype=np.float32)
    sec_cnt = np.zeros(n_seconds, dtype=np.int32)

    for w_idx, w_start in enumerate(starts):
        sec_s, sec_e = int(w_start // source_fs), int((w_start + window_src_n) // source_fs)
        for s in range(sec_s, min(sec_e, n_seconds)):
            sec_sum[s] += window_probs[w_idx]
            sec_cnt[s] += 1
    sec_cnt[sec_cnt == 0] = 1
    return sig, source_fs, sec_sum / sec_cnt[:, None]


# ==========================================
# 🌟 生成互動式報告圖
# ==========================================
def visualize_scan_interactive(file_path, model_path, source_fs=300, initial_view_sec=15.0, downsample_factor=50):
    sig, fs, sec_probs = scan_long_signal(file_path, model_path, source_fs)
    n_samples = len(sig)
    total_sec = n_samples / fs

    labels = np.array([np.argmax(p) if max(p) >= 0.5 else 0 for p in sec_probs])

    blocks = []
    i = 0
    while i < len(labels):
        if labels[i] != 0:
            j = i
            while j < len(labels) and labels[j] == labels[i]: j += 1
            if j - i >= 2:
                blocks.append((int(i * fs), min(int(j * fs), n_samples), labels[i]))
            i = j
        else:
            i += 1

    print("\n📊 互動視窗準備中...")
    for idx, (s, e, lab) in enumerate(blocks[:10], 1):
        print(f"   [{idx:2d}] {LABEL_NAMES[lab]:>6}: Sample {s:6d} ~ {e:6d}")

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 0.6], hspace=0.4)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    fig.suptitle(f"Interactive ECG Scan: {os.path.basename(file_path)}", fontsize=14, fontweight="bold")
    x_axis = np.arange(n_samples)

    ax1.plot(x_axis, sig, color="#1f77b4", linewidth=0.7, rasterized=True)

    seen = set()
    for s_samp, e_samp, lab in blocks:
        col = LABEL_COLORS[lab]
        lbl = LABEL_NAMES[lab] if lab not in seen else "_nolegend_"
        seen.add(lab)
        ax1.axvspan(s_samp, e_samp, color=col, alpha=0.30, label=lbl)
        ax2.axvspan(s_samp, e_samp, color=col, alpha=0.55)

    init_end_sample = min(int(initial_view_sec * fs), n_samples)
    ax1.set_xlim(0, init_end_sample)

    init_chunk = sig[:init_end_sample]
    if len(init_chunk) > 0:
        pad = (init_chunk.max() - init_chunk.min()) * 0.1
        ax1.set_ylim(init_chunk.min() - pad, init_chunk.max() + pad)

    ax1.set_ylabel("Amplitude")
    ax1.set_title(f"Zoomed View (Drag on the middle plot to pan/zoom)", fontsize=11)
    ax1.grid(alpha=0.3)
    if seen:
        ax1.legend(loc="upper right")

    ax2.plot(x_axis[::downsample_factor], sig[::downsample_factor], color="gray", linewidth=0.5, rasterized=True)
    ax2.set_xlim(0, n_samples)
    ax2.set_title(f"Full Recording ({n_samples} Samples) - Interactive Area", fontsize=11)
    ax2.grid(alpha=0.3)

    ax3.set_facecolor("#cccccc")
    for s_samp, e_samp, lab in blocks:
        if lab in [1, 2]:
            ax3.axvspan(s_samp, e_samp, color=LABEL_COLORS[lab], alpha=0.7, linewidth=0)

    ax3.set_xlim(0, n_samples)
    ax3.set_ylim(0, 1); ax3.set_yticks([])
    ax3.set_xlabel("Sample Index", fontsize=11)
    ax3.set_title("Prediction Map (Grey=Normal, Orange=VT, Red=VF)", fontsize=11)

    def on_select(vmin, vmax):
        if vmax <= vmin: return
        ax1.set_xlim(vmin, vmax)
        s_idx, e_idx = max(0, int(vmin)), min(n_samples - 1, int(vmax))
        if e_idx > s_idx:
            chunk = sig[s_idx:e_idx]
            pad = (chunk.max() - chunk.min()) * 0.1
            if pad == 0: pad = 1
            ax1.set_ylim(chunk.min() - pad, chunk.max() + pad)
        fig.canvas.draw_idle()

    span = SpanSelector(ax2, on_select, "horizontal", useblit=True,
                        props=dict(alpha=0.3, facecolor="mediumseagreen"),
                        interactive=True, drag_from_anywhere=True)
    ax2._span = span

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    print("🚀 視窗啟動中... (若視窗未跳出，請檢查工作列)")
    plt.show(block=True)


# ==========================================
# 🌟 入口
# ==========================================
if __name__ == "__main__":
    # .dat 範例 (不用寫副檔名也可以,寫了程式會自動處理)
    FILE_PATH = r"D:\User\Adison\download\cu-ventricular-tachyarrhythmia-database-1.0.0\cu-ventricular-tachyarrhythmia-database-1.0.0\cu04.dat"
    MODEL_WEIGHTS = r"best_kernel15_3pkt_model.pth"
    SOURCE_FS = 300   # 只對 .raw/.npy 有效; .dat 會用 .hea 裡的 fs

    visualize_scan_interactive(FILE_PATH, MODEL_WEIGHTS, SOURCE_FS)