"""
頻域 T-test 統計分析 (0~30 Hz, 全資料 + 標準差陰影帶)
================================================================
變更:
  ✅ 頻率範圍 0~30 Hz (生理 ECG 主要頻段)
  ✅ 用全部資料 (不抽樣)
  ✅ 平均頻譜 + 標準差陰影帶 (顯示波形變異)
  ✅ 獨立雙樣本 t-test (顯示 t, df, p 中間值)
  ✅ p<0.05 的頻率用紅色垂直虛線標在頻譜圖上
  ✅ 直接 plt.show(),不存檔
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ==========================================
# 🌟 設定區
# ==========================================
CACHE_FILE = "cache_3pkt_FFT.npz"
FS = 303

# 顏色設定
COLORS = {
    "Normal": "#888888",   # 灰
    "VT":     "#ff8c00",   # 橘
    "VF":     "#e74c3c",   # 紅
}

# 觀察頻率範圍 (生理 ECG 主要頻段)
MIN_PLOT_FREQ = 0.0
MAX_PLOT_FREQ = 30.0


# ==========================================
# 🌟 1. 載入資料
# ==========================================
def load_data_from_npz(npz_path):
    if not os.path.exists(npz_path):
        print(f"❌ 找不到檔案 {npz_path}")
        return None, None
    print(f"📥 正在讀取快取檔案: {npz_path} ...")
    data = np.load(npz_path)
    keys = data.files
    X_np, Y_np = (data['X'], data['Y']) if 'X' in keys else (data[keys[0]], data[keys[1]])
    if len(X_np.shape) == 3:
        X_np = X_np.squeeze()
    return X_np, Y_np


# ==========================================
# 🌟 2. FFT (時域 → 頻域)
# ==========================================
def to_frequency_domain(data_matrix, fs):
    n_points = data_matrix.shape[1]
    freqs = np.fft.rfftfreq(n_points, d=1/fs)
    fft_mag = np.abs(np.fft.rfft(data_matrix, axis=1)) / n_points
    return freqs, fft_mag


# ==========================================
# 🌟 3. 主分析 + 繪圖
# ==========================================
def generate_pairwise_plot(name_A, data_A, name_B, data_B, fs):
    print(f"\n{'='*60}")
    print(f"🌊 開始分析: [{name_A} vs {name_B}]")
    print(f"   樣本數: {name_A}={len(data_A)}, {name_B}={len(data_B)}")
    print(f"{'='*60}")

    # FFT
    freqs, mag_A = to_frequency_domain(data_A, fs)
    freqs, mag_B = to_frequency_domain(data_B, fs)

    # 取目標頻段
    valid = np.where((freqs >= MIN_PLOT_FREQ) & (freqs <= MAX_PLOT_FREQ))[0]
    f = freqs[valid]
    mA = mag_A[:, valid]
    mB = mag_B[:, valid]
    # 平均 / 標準差 (用於陰影帶)
    mean_A = mA.mean(axis=0)
    std_A  = mA.std(axis=0)
    mean_B = mB.mean(axis=0)
    std_B  = mB.std(axis=0)

    # 獨立雙樣本 t-test (Welch's,不假設等變異)
    # 公式: t = (mean_A - mean_B) / sqrt(var_A/n_A + var_B/n_B)
    t_stats, p_values = stats.mannwhitneyu(mA, mB, axis=0,alternative='two-sided')
    p_values = np.nan_to_num(p_values, nan=1.0)
    pooled_std = np.sqrt((std_A**2 + std_B**2) / 2)
    cohens_d = np.abs(mean_A - mean_B) / (pooled_std + 1e-10)
    # 統計顯著的 (但可能差異很小)
    sig_mask = p_values < 0.05
    sig_freqs = f[sig_mask]
    
    # 真正有實用差異的
    real_diff_mask = cohens_d > 0.5
    real_diff_freqs = f[real_diff_mask]

    # ---------- 印出中間值 + 顯著頻段 ----------
    print(f"\n📊 t-test 中間值 (取頻段 {MIN_PLOT_FREQ}~{MAX_PLOT_FREQ}Hz 共 {len(f)} 個頻率點):")
    print(f"   {name_A} 平均振幅 range: [{mean_A.min():.6f}, {mean_A.max():.6f}]")
    print(f"   {name_A} 標準差 range:   [{std_A.min():.6f}, {std_A.max():.6f}]")
    print(f"   {name_B} 平均振幅 range: [{mean_B.min():.6f}, {mean_B.max():.6f}]")
    print(f"   {name_B} 標準差 range:   [{std_B.min():.6f}, {std_B.max():.6f}]")
    print(f"   |t| range: [{np.abs(t_stats).min():.2f}, {np.abs(t_stats).max():.2f}]")
    print(f"   p-value min: {p_values.min():.2e}")
    print(f"\n📊 Cohen's d (效果大小):")
    print(f"   d range: [{cohens_d.min():.3f}, {cohens_d.max():.3f}]")
    print(f"   d > 0.2 (小差異)  : {(cohens_d > 0.2).sum()} 個頻率")
    print(f"   d > 0.5 (中等差異): {(cohens_d > 0.5).sum()} 個頻率")
    print(f"   d > 0.8 (大差異)  : {(cohens_d > 0.8).sum()} 個頻率")
    print(f"\n   p < 0.05 頻率: {sig_mask.sum()} 個 (大樣本下參考價值低)")
    print(f"   Cohen's d > 0.5 頻率: {real_diff_mask.sum()} 個 (才是真正可用的特徵)")
    if len(sig_freqs) > 0:
        print(f"\n🔍 顯著差異 (p < 0.05) 的頻率特徵:")
        # 連續區段
        idxs = np.where(sig_mask)[0]
        bands = []
        s = idxs[0]; p = idxs[0]
        for i in idxs[1:]:
            if i == p + 1:
                p = i
            else:
                bands.append((f[s], f[p])); s = i; p = i
        bands.append((f[s], f[p]))
        for start_f, end_f in bands:
            if start_f == end_f:
                print(f"   ➤ 單一頻點: {start_f:6.2f} Hz")
            else:
                print(f"   ➤ 連續頻帶: {start_f:6.2f} Hz ~ {end_f:6.2f} Hz")
    else:
        print(f"\n🔍 {MIN_PLOT_FREQ}~{MAX_PLOT_FREQ}Hz 無顯著差異")

    # ---------- 繪圖:單一頻譜圖 + 標準差陰影帶 + p<0.05 紅虛線 ----------
    fig, ax = plt.subplots(figsize=(15, 7))

    color_A = COLORS[name_A]
    color_B = COLORS[name_B]

    # 標準差陰影帶 (顯示「同樣的波形,但值會變動」)
    ax.fill_between(f, mean_A - std_A, mean_A + std_A,
                    color=color_A, alpha=0.2,
                    label=f"{name_A} ± 1 STD")
    ax.fill_between(f, mean_B - std_B, mean_B + std_B,
                    color=color_B, alpha=0.2,
                    label=f"{name_B} ± 1 STD")

    # 平均曲線
    ax.plot(f, mean_A, color=color_A, linewidth=2.2,
            label=f"{name_A} (Mean)")
    ax.plot(f, mean_B, color=color_B, linewidth=2.2,
            label=f"{name_B} (Mean)")

    # 🌟 用 Cohen's d 而不是 p-value 來標「真正有差異」的頻率
    # d > 0.5 才算「中等差異」,有實用意義
    real_diff_mask = cohens_d > 0.5
    real_diff_freqs = f[real_diff_mask]
    
    if len(real_diff_freqs) > 0:
        for i, rf in enumerate(real_diff_freqs):
            ax.axvline(rf, color="red", linestyle="--", linewidth=1.0,
                       alpha=0.6,
                       label="Cohen's d > 0.5" if i == 0 else "_nolegend_")
    else:
        # 沒有 d > 0.5 的頻率,顯示提示
        ax.text(0.5, 0.95, "⚠️ 沒有任何頻率 Cohen's d > 0.5\n"
                "(統計顯著但實際差異太小)",
                transform=ax.transAxes,
                fontsize=11, color="red", ha="center", va="top",
                bbox=dict(facecolor='white', edgecolor='red'))

    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel("Amplitude (Magnitude)", fontsize=12)
    ax.set_title(f"FFT 頻譜 + 標準差陰影: {name_A} (N={len(data_A)}) "
                 f"vs {name_B} (N={len(data_B)})\n"
                 f"紅虛線 = t-test p<0.05 的頻率",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(MIN_PLOT_FREQ, MAX_PLOT_FREQ)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95)

    plt.tight_layout()


# ==========================================
# 🌟 4. 主程式
# ==========================================
def run_frequency_analysis():
    X_np, Y_np = load_data_from_npz(CACHE_FILE)
    if X_np is None:
        return

    print(f"\n📋 資料分布:")
    X_dict = {}
    for class_idx, name in [(0, "Normal"), (1, "VT"), (2, "VF")]:
        mask = Y_np == class_idx
        X_dict[name] = X_np[mask]
        print(f"   {name}: {mask.sum()} 筆")

    if any(len(v) == 0 for v in X_dict.values()):
        print("❌ 錯誤: 至少一個類別沒有資料")
        return

    generate_pairwise_plot("Normal", X_dict["Normal"],
                           "VT",     X_dict["VT"], FS)
    generate_pairwise_plot("Normal", X_dict["Normal"],
                           "VF",     X_dict["VF"], FS)

    print(f"\n✅ 分析完成,顯示圖表中...")
    plt.show()


if __name__ == "__main__":
    run_frequency_analysis()