"""
FFT 資料集轉換工具 (make_fft_dataset.py)
=========================================
把時域 .npy 資料集轉成 FFT 振幅 (magnitude) 資料集,
保留原本的 Normal/VT/VF 資料夾結構,一個原始 .npy 對一個 FFT .npy。

🌟 處理:
  - 逐檔讀時域 .npy
  - FFT → 取振幅 (magnitude)
  - 存成同名 .npy 到 _FFT 資料夾

🌟 輸入 / 輸出:
  Training_Dataset/{Normal,VT,VF}/*.npy   (時域)
      ↓
  Training_Dataset_FFT/{Normal,VT,VF}/*.npy  (頻域振幅)

  Test_Dataset/...  →  Test_Dataset_FFT/...

依賴: numpy
"""

import os
import glob
import numpy as np
from scipy.signal import resample


# ==========================================
# 🌟 設定區
# ==========================================
# 🌟 統一時域長度:做 FFT 前先把每個 packet resample 到這個點數
#    這樣不同資料來源 (VTS/cuDB/vfDB) 的 FFT 長度才會一致!
PKT_LENGTH = 240
# 要轉換的資料集 (來源 → 輸出)
DATASETS = [
    (r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Training_Dataset",
     r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Training_Dataset_FFT"),
    (r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Test_Dataset",
     r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Test_Dataset_FFT"),
]

FS = 303    # 取樣率 (VTS 基準)

# 是否只保留某個頻率範圍 (Hz)。設 None 保留全部 (0 ~ Nyquist)
# 例如只想保留 0~30 Hz 的話設 (0, 30)
FREQ_RANGE = (0, 30)


# ==========================================
# 🌟 FFT 轉換 (單一訊號)
# ==========================================
def signal_to_fft_magnitude(sig, fs=FS, freq_range=FREQ_RANGE):
    """
    把一段時域訊號轉成 FFT 振幅。
    回傳: (magnitude,) 1D array
    """
    n = len(sig)
    # rfft: 只算正頻率 (實數訊號對稱,負頻率不用算)
    fft_mag = np.abs(np.fft.rfft(sig)) / n     # 標準化
    freqs = np.fft.rfftfreq(n, d=1/fs)

    if freq_range is not None:
        low, high = freq_range
        mask = (freqs >= low) & (freqs <= high)
        fft_mag = fft_mag[mask]

    return fft_mag.astype(np.float32)


# ==========================================
# 🌟 轉換一個資料集
# ==========================================
def convert_dataset(src_dir, dst_dir):
    print(f"\n{'='*60}")
    print(f"📂 來源: {src_dir}")
    print(f"📂 輸出: {dst_dir}")
    print(f"{'='*60}")

    if not os.path.isdir(src_dir):
        print(f"   ⚠️  找不到來源資料夾,跳過")
        return 0

    total_converted = 0
    sample_shape = None

    for label_folder in ["Normal", "VT", "VF"]:
        src_folder = os.path.join(src_dir, label_folder)
        dst_folder = os.path.join(dst_dir, label_folder)

        if not os.path.isdir(src_folder):
            print(f"   ⚠️  缺 {label_folder}/,跳過")
            continue

        os.makedirs(dst_folder, exist_ok=True)
        files = glob.glob(os.path.join(src_folder, "*.npy"))

        count = 0
        for f in files:
            try:
                sig = np.load(f).astype(np.float32)
                # ★ 先統一到 PKT_LENGTH 點,再 FFT (確保各類別 FFT 長度一致)
                if len(sig) != PKT_LENGTH:
                    sig = resample(sig, PKT_LENGTH).astype(np.float32)
                fft_mag = signal_to_fft_magnitude(sig)

                if sample_shape is None:
                    sample_shape = (len(sig), len(fft_mag))

                # 存成同名檔
                fname = os.path.basename(f)
                np.save(os.path.join(dst_folder, fname), fft_mag)
                count += 1
            except Exception as e:
                print(f"   ⚠️  {os.path.basename(f)}: {e}")

        total_converted += count
        print(f"   {label_folder:>6}: {count} 個檔轉換完成")

    if sample_shape:
        print(f"\n   📐 轉換: 時域 {sample_shape[0]} 點 → 頻域 {sample_shape[1]} 點")
    print(f"   ✅ 共 {total_converted} 個檔")
    return total_converted


# ==========================================
# 🌟 主程式
# ==========================================
def main():
    print("🌊 FFT 資料集轉換工具")
    print(f"   取樣率: {FS} Hz")
    if FREQ_RANGE:
        print(f"   保留頻段: {FREQ_RANGE[0]}~{FREQ_RANGE[1]} Hz")
    else:
        print(f"   保留頻段: 全部 (0~{FS/2:.0f} Hz)")

    grand_total = 0
    for src, dst in DATASETS:
        grand_total += convert_dataset(src, dst)

    print(f"\n{'='*60}")
    print(f"🎉 全部完成! 共轉換 {grand_total} 個檔")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()