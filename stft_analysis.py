"""
STFT 時頻域統計比較 (stft_stats.py)
=====================================
對 STFT 時頻圖的「每一格 (頻率 × 時間)」做統計檢定,
比較 Normal vs VT、Normal vs VF,
把「真正有差異」的時頻點用紅圈標出來。

🌟 統計方法:
  - 獨立雙樣本 t-test (Welch's,不假設等變異)
  - 篩選條件:p < 0.05 「且」 Cohen's d > 0.5
    (兩個都要,才能避免大樣本「處處顯著」的假象)

🌟 紅圈 = 該時頻點 (某時間, 某頻率) 兩類有真正的顯著差異

依賴: numpy, scipy, matplotlib
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# 🌟 設定區
# ==========================================
CACHE_FILE = "cache_3pkt.npz"
FS = 303

# STFT 參數
NPERSEG = 64
NOVERLAP = 48

MAX_FREQ_SHOW = 100        # 只看 0~40 Hz

# 統計門檻
P_THRESHOLD = 0.05
COHEN_D_THRESHOLD = 0.5   # effect size 門檻 (只圈真正有差異的)

# 每類最多用幾個樣本做統計 (None = 全部用)
# 全部用會很慢 (時頻點數 × 樣本數),建議先用幾千個
MAX_SAMPLES_PER_CLASS = 3000

CLASS_NAMES = {0: "Normal", 1: "VT", 2: "VF"}
RANDOM_SEED = 42


# ==========================================
# 🌟 載入資料
# ==========================================
def load_data(npz_path):
    if not os.path.exists(npz_path):
        print(f"❌ 找不到 {npz_path}")
        return None, None
    data = np.load(npz_path)
    keys = data.files
    X = data['X'] if 'X' in keys else data[keys[0]]
    Y = data['Y'] if 'Y' in keys else data[keys[1]]
    if len(X.shape) == 3:
        X = X.squeeze(1)
    return X, Y


# ==========================================
# 🌟 對一批訊號算 STFT,回傳 (N, 頻率, 時間)
# ==========================================
def batch_stft(signals, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    """
    把多個訊號各自做 STFT,堆疊成 3D。
    回傳:
      f       : 頻率軸
      t       : 時間軸
      mag_all : (N, n_freq, n_time) 振幅
    """
    f, t, Zxx = stft(signals[0], fs=fs, nperseg=nperseg, noverlap=noverlap)
    n_freq, n_time = Zxx.shape

    mag_all = np.zeros((len(signals), n_freq, n_time), dtype=np.float32)
    for i, sig in enumerate(signals):
        _, _, Zxx = stft(sig, fs=fs, nperseg=nperseg, noverlap=noverlap)
        mag_all[i] = np.abs(Zxx)
    return f, t, mag_all


# ==========================================
# 🌟 時頻點統計比較
# ==========================================
def compare_tf(mag_A, mag_B):
    """
    對每一個時頻點 (頻率, 時間) 做 Mann-Whitney U + Cohen's d。
    mag_A: (N_A, n_freq, n_time)
    mag_B: (N_B, n_freq, n_time)
    回傳:
      p_values : (n_freq, n_time)
      cohens_d : (n_freq, n_time)
    """
    n_freq, n_time = mag_A.shape[1], mag_A.shape[2]

    p_values = np.ones((n_freq, n_time), dtype=np.float64)
    cohens_d = np.zeros((n_freq, n_time), dtype=np.float64)

    for fi in range(n_freq):
        for ti in range(n_time):
            a = mag_A[:, fi, ti]
            b = mag_B[:, fi, ti]

            # 獨立雙樣本 t-test (Welch's,不假設等變異)
            try:
                _, p = stats.ttest_ind(a, b, equal_var=False)
            except ValueError:
                p = 1.0
            if np.isnan(p):
                p = 1.0      # 兩組完全相同會是 nan
            p_values[fi, ti] = p

            # Cohen's d
            pooled_std = np.sqrt((a.var() + b.var()) / 2)
            cohens_d[fi, ti] = abs(a.mean() - b.mean()) / (pooled_std + 1e-10)

    return p_values, cohens_d


# ==========================================
# 🌟 抽樣
# ==========================================
def sample_class(X, Y, cls_idx, max_n, rng):
    idxs = np.where(Y == cls_idx)[0]
    if len(idxs) == 0:
        return None
    n = min(max_n, len(idxs)) if max_n else len(idxs)
    picked = rng.choice(idxs, n, replace=False)
    return X[picked]


# ==========================================
# 🌟 畫一組比較 (Normal vs 某類)
# ==========================================
def plot_comparison(ax, f, t, mag_normal, mag_other, other_name):
    """
    背景: Normal 平均時頻圖
    紅圈: p<0.05 且 Cohen's d>0.5 的時頻點
    """
    print(f"\n🧮 計算 Normal vs {other_name} 的時頻統計...")
    p_values, cohens_d = compare_tf(mag_normal, mag_other)

    # 篩選: 兩個條件都要滿足
    sig_mask = (p_values < P_THRESHOLD) & (cohens_d > COHEN_D_THRESHOLD)

    # 限制頻率範圍
    freq_mask = f <= MAX_FREQ_SHOW
    f_show = f[freq_mask]

    # 背景: 用 other 類的平均時頻圖
    mag_avg = mag_other.mean(axis=0)[freq_mask, :]
    mag_db = 20 * np.log10(mag_avg + 1e-8)
    im = ax.pcolormesh(t, f_show, mag_db, shading='gouraud', cmap='jet')

    # 畫紅圈: 顯著的時頻點
    sig_show = sig_mask[freq_mask, :]
    n_sig = 0
    for fi in range(len(f_show)):
        for ti in range(len(t)):
            if sig_show[fi, ti]:
                ax.plot(t[ti], f_show[fi], 'o',
                        markerfacecolor='none', markeredgecolor='red',
                        markersize=10, markeredgewidth=1.8)
                n_sig += 1

    ax.set_title(f"Normal vs {other_name}\n"
                 f"紅圈 = p<{P_THRESHOLD} 且 |d|>{COHEN_D_THRESHOLD} "
                 f"({n_sig} 個時頻點)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_ylim(0, MAX_FREQ_SHOW)

    print(f"   顯著時頻點: {n_sig} 個 "
          f"(p<{P_THRESHOLD} 的有 {int((p_values<P_THRESHOLD).sum())} 個, "
          f"|d|>{COHEN_D_THRESHOLD} 的有 {int((cohens_d>COHEN_D_THRESHOLD).sum())} 個)")

    return im


# ==========================================
# 🌟 主程式
# ==========================================
def run_stft_stats():
    X, Y = load_data(CACHE_FILE)
    if X is None:
        return

    print(f"📥 資料: X={X.shape}")
    print(f"⚙️  STFT: nperseg={NPERSEG}, noverlap={NOVERLAP}")
    print(f"📐 統計: Welch's t-test, 篩選 p<{P_THRESHOLD} 且 |d|>{COHEN_D_THRESHOLD}")

    rng = np.random.RandomState(RANDOM_SEED)

    # 抽樣
    normal = sample_class(X, Y, 0, MAX_SAMPLES_PER_CLASS, rng)
    vt     = sample_class(X, Y, 1, MAX_SAMPLES_PER_CLASS, rng)
    vf     = sample_class(X, Y, 2, MAX_SAMPLES_PER_CLASS, rng)

    if normal is None:
        print("❌ 沒有 Normal 資料")
        return

    print(f"\n   Normal: {len(normal)} 個")
    if vt is not None: print(f"   VT: {len(vt)} 個")
    if vf is not None: print(f"   VF: {len(vf)} 個")

    # STFT
    print(f"\n🌊 計算 STFT...")
    f, t, mag_normal = batch_stft(normal)
    print(f"   時頻圖大小: {mag_normal.shape[1]} 頻率 × {mag_normal.shape[2]} 時間 "
          f"= {mag_normal.shape[1]*mag_normal.shape[2]} 個時頻點")

    # 要比較的類別
    comparisons = []
    if vt is not None:
        _, _, mag_vt = batch_stft(vt)
        comparisons.append(("VT", mag_vt))
    if vf is not None:
        _, _, mag_vf = batch_stft(vf)
        comparisons.append(("VF", mag_vf))

    # 畫圖
    fig, axes = plt.subplots(1, len(comparisons),
                             figsize=(7*len(comparisons), 5.5))
    if len(comparisons) == 1:
        axes = [axes]

    for ax, (name, mag_other) in zip(axes, comparisons):
        im = plot_comparison(ax, f, t, mag_normal, mag_other, name)
        fig.colorbar(im, ax=ax, label="Magnitude (dB)")

    fig.suptitle("STFT 時頻統計比較 (背景=該類平均時頻圖, 紅圈=與Normal顯著差異)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


if __name__ == "__main__":
    run_stft_stats()