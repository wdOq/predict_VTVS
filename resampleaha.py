"""
ahaDB Resample 工具 (resample_aha.py)
========================================
把 ahaDB 的 250 Hz .raw 檔重新採樣到 300 Hz,讓它能跟 cuDB/vfDB
混合訓練。

原理:
  - 訊號的「物理時間長度」不變(都是 11 秒)
  - 只是把「採樣密度」從 250 Hz 升到 300 Hz
  - 2750 個點 → 3300 個點
  - 用 scipy.signal.resample (Fourier 插值,對 ECG 失真極小)

使用方法:
  1. 把 ahaDB 切好的 .raw 檔放進 INPUT_DIR
  2. 跑 python resample_aha.py
  3. 升頻完的 .raw 檔會輸出到 OUTPUT_DIR (3300 點,跟 cuDB/vfDB 一致)
  4. 把這些檔案搬到 Training_Dataset_AHA/{Normal,VT,VF}/ 對應子資料夾

需要套件:
  pip install scipy numpy
"""

import os
import glob
import numpy as np
from scipy.signal import resample


# ==========================================
# 🌟 設定區
# ==========================================
SOURCE_RATE = 250          # ahaDB 原始取樣率
TARGET_RATE = 300          # 目標取樣率 (跟 cuDB/vfDB 對齊)
WINDOW_SECONDS = 11        # 每個檔案的時間長度

SOURCE_LENGTH = SOURCE_RATE * WINDOW_SECONDS    # 250 × 11 = 2750 點
TARGET_LENGTH = TARGET_RATE * WINDOW_SECONDS    # 300 × 11 = 3300 點


# ==========================================
# 🌟 路徑設定
# ==========================================
# 輸入:你切好但還是 250 Hz 的 ahaDB 檔
INPUT_DIR = r"C:\Users\inter001\Desktop\ahadb整理"

# 輸出:resample 完的 300 Hz 檔
OUTPUT_DIR = r"C:\Users\inter001\Desktop\ahadb整理_300Hz"

# 是否也順便處理子資料夾 (Normal / VT / VF)
# True  → 會自動處理 INPUT_DIR/Normal/*.raw → OUTPUT_DIR/Normal/*.raw 等
# False → 只處理 INPUT_DIR 根目錄下的 .raw
PROCESS_SUBFOLDERS = True


# ==========================================
# 🌟 核心 resample 函式
# ==========================================
def resample_one_file(input_path, output_path,
                      source_length=SOURCE_LENGTH,
                      target_length=TARGET_LENGTH):
    """
    處理單一 .raw 檔:讀進來 → resample → 存出去
    回傳:('ok' / 'wrong_length' / 'error', detail)
    """
    try:
        # 讀 float64
        seg = np.fromfile(input_path, dtype=np.float64)

        # 長度檢查
        if len(seg) != source_length:
            return ("wrong_length",
                    f"{len(seg)} 點 (期望 {source_length})")

        # 🌟 Fourier-domain resample
        # 自動處理:抗鋸齒、相位、邊界,適合 ECG
        new_seg = resample(seg, target_length)

        # 結果還是 float64,存出去
        new_seg.astype(np.float64).tofile(output_path)

        return ("ok", f"{len(seg)} → {len(new_seg)} 點")
    except Exception as e:
        return ("error", str(e))


# ==========================================
# 🌟 主程式
# ==========================================
def main():
    print(f"🌟 ahaDB Resample 工具")
    print(f"   {SOURCE_RATE} Hz → {TARGET_RATE} Hz")
    print(f"   {SOURCE_LENGTH} 點 → {TARGET_LENGTH} 點 (時間長度都是 {WINDOW_SECONDS} 秒)")
    print(f"\n📂 輸入: {INPUT_DIR}")
    print(f"📂 輸出: {OUTPUT_DIR}")

    if not os.path.isdir(INPUT_DIR):
        print(f"\n❌ 找不到輸入資料夾!")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---- 收集所有要處理的 (input, output) 路徑對 ----
    tasks = []   # list of (input_path, output_path, subfolder)

    if PROCESS_SUBFOLDERS:
        # 找 Normal / VT / VF 子資料夾
        for sub in ["Normal", "VT", "VF"]:
            sub_in  = os.path.join(INPUT_DIR, sub)
            sub_out = os.path.join(OUTPUT_DIR, sub)
            if os.path.isdir(sub_in):
                os.makedirs(sub_out, exist_ok=True)
                for f in glob.glob(os.path.join(sub_in, "*.raw")):
                    out_path = os.path.join(sub_out, os.path.basename(f))
                    tasks.append((f, out_path, sub))

    # 處理根目錄下的 .raw (如果有)
    for f in glob.glob(os.path.join(INPUT_DIR, "*.raw")):
        out_path = os.path.join(OUTPUT_DIR, os.path.basename(f))
        tasks.append((f, out_path, "(root)"))

    if not tasks:
        print(f"\n❌ 沒找到任何 .raw 檔!")
        print(f"   檢查路徑是否正確,或把 PROCESS_SUBFOLDERS 改成 False")
        return

    print(f"\n🔍 找到 {len(tasks)} 個 .raw 檔要處理\n")

    # ---- 統計 ----
    stats = {"ok": 0, "wrong_length": 0, "error": 0}
    by_subfolder = {}

    for i, (in_path, out_path, sub) in enumerate(tasks, 1):
        status, detail = resample_one_file(in_path, out_path)
        stats[status] += 1
        by_subfolder.setdefault(sub, {"ok": 0, "skip": 0})
        if status == "ok":
            by_subfolder[sub]["ok"] += 1
        else:
            by_subfolder[sub]["skip"] += 1

        # 每 20 個印一次進度
        if i % 20 == 0 or i == len(tasks):
            print(f"   進度: {i}/{len(tasks)}  "
                  f"(✅ {stats['ok']}  ⚠️ {stats['wrong_length']}  "
                  f"❌ {stats['error']})")

        # 前幾個異常的詳細列出來
        if status != "ok" and stats["wrong_length"] + stats["error"] <= 5:
            print(f"     [{status}] {os.path.basename(in_path)}: {detail}")

    # ---- 總結 ----
    print(f"\n{'=' * 60}")
    print(f"🎉 完成!")
    print(f"   成功處理: {stats['ok']}")
    print(f"   長度不符跳過: {stats['wrong_length']}")
    print(f"   其他錯誤: {stats['error']}")

    if by_subfolder:
        print(f"\n   依資料夾統計:")
        for sub, s in by_subfolder.items():
            print(f"     {sub:>8}: ✅ {s['ok']}  ⚠️ {s['skip']}")

    print(f"\n📂 輸出位置: {OUTPUT_DIR}")
    print(f"\n下一步:")
    print(f"   把 {OUTPUT_DIR} 裡的 Normal/VT/VF 子資料夾")
    print(f"   合併到 Training_Dataset_AHA/{{Normal,VT,VF}}/ 即可訓練")


# ==========================================
# 🌟 入口
# ==========================================
if __name__ == "__main__":
    main()