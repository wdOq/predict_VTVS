"""
.raw 自動歸檔工具 (classify_to_dataset.py)
=============================================
根據檔名關鍵字,把 .raw 檔自動分類到 Training_Dataset_AHA 的
Normal / VT / VF 子資料夾。

🌟 檔名分類規則 (依優先順序):
  - 含 "_Normal_"  → Normal
  - 含 "_(VFL_" 或 "_(VF_"  → VF
  - 含 "_V_" / "_[_" / "_]_" / "_(VT_"  → VT
  - 其他  → 跳過 (列入未分類報告)

範例:
  8209_V_484870.raw       → VT
  8210_Normal_482625.raw  → Normal
  8206_[_388216.raw       → VT
  8206_]_581579.raw       → VT
  420__VT_429046.raw      → VT
  418_(VF_272653.raw      → VF

🌟 模式 (預設為 copy):
  - copy: 複製檔案(原檔保留)←  推薦,出錯可以重來
  - move: 搬移檔案(原檔消失)←  確認規則對之後再用
"""

import os
import re
import glob
import shutil
from collections import defaultdict


# ==========================================
# 🌟 設定區
# ==========================================
INPUT_DIR  = r"C:\Users\inter001\Desktop\vfdb整理3"
OUTPUT_DIR = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Training_Dataset"

# 'copy' 或 'move'
MODE = "copy"

# 是否掃描子資料夾 (False = 只看根目錄;True = 也找 Normal/VT/VF 子資料夾)
SCAN_SUBFOLDERS = True

# 🌟 同名檔處理:
#   False = 跳過,不覆蓋 (安全,但新檔不會進去)
#   True  = 直接覆蓋舊檔 (新檔會蓋掉舊檔)
OVERWRITE = True


# ==========================================
# 🌟 分類規則
# ==========================================
def classify_filename(filename):
    """
    根據檔名判斷分類。回傳 'Normal' / 'VT' / 'VF' / None。

    用 underscore 隔開的 token 來判斷,避免誤判
    (例如某個 patient ID 剛好是 "V123" 會被 _V_ 規則誤抓)。
    """
    # 把檔名拆成 tokens (用 . 跟 _ 都當分隔)
    base = filename.lower()
    # 移除副檔名
    base = os.path.splitext(base)[0]
    # 用底線切
    tokens = base.split("_")

    # ---- Normal 規則 (優先檢查) ----
    if "normal" in tokens:
        return "Normal"

    # ---- VF 規則 ----
    # 注意:tokens 切完 "_(VF_" 會變成 "(vf",所以兩種版本都收
    for tok in tokens:
        if tok in ("vf", "vfl", "(vf", "(vfl"):
            return "VF"

    # ---- VT 規則 ----
    # 含 "vt" 跟 "(vt" 兩種寫法,以及 V 標記、[、]
    for tok in tokens:
        if tok in ("v", "vt", "[", "]", "(vt" ,"start", "end"):
            return "VT"

    return None


# ==========================================
# 🌟 主程式
# ==========================================
def main():
    print(f"🌟 .raw 自動分類工具")
    print(f"   模式: {MODE.upper()}")
    print(f"📂 輸入: {INPUT_DIR}")
    print(f"📂 輸出: {OUTPUT_DIR}\n")

    if not os.path.isdir(INPUT_DIR):
        print(f"❌ 找不到輸入資料夾!")
        return

    # ---- 收集所有 .raw 檔 ----
    raw_files = []
    if SCAN_SUBFOLDERS:
        for root, dirs, files in os.walk(INPUT_DIR):
            for f in files:
                if f.lower().endswith(".npy"):
                    raw_files.append(os.path.join(root, f))
    else:
        raw_files = glob.glob(os.path.join(INPUT_DIR, "*.npy"))

    if not raw_files:
        print(f"❌ 沒找到任何 .raw 檔!")
        return

    print(f"🔍 找到 {len(raw_files)} 個 .raw 檔\n")

    # ---- 建立輸出資料夾 ----
    for cls in ["Normal", "VT", "VF"]:
        os.makedirs(os.path.join(OUTPUT_DIR, cls), exist_ok=True)

    # ---- 逐個分類 ----
    stats = defaultdict(int)
    unclassified = []
    overwritten = []   # 紀錄哪些檔被覆蓋了

    for src in raw_files:
        fname = os.path.basename(src)
        cls = classify_filename(fname)

        if cls is None:
            unclassified.append(fname)
            stats["跳過(未分類)"] += 1
            continue

        # 目標路徑
        dst = os.path.join(OUTPUT_DIR, cls, fname)

        # 🌟 同名檔處理
        if os.path.exists(dst):
            # 如果 src 跟 dst 是同一個檔 (例如重跑) → 跳過
            try:
                if os.path.samefile(src, dst):
                    stats["跳過(同檔)"] += 1
                    continue
            except OSError:
                pass

            if OVERWRITE:
                # 直接刪掉舊的,後面 shutil.copy2/move 會建新的
                try:
                    os.remove(dst)
                    overwritten.append((fname, cls))
                except Exception as e:
                    print(f"   ⚠️  無法刪除舊檔 {fname}: {e}")
                    stats["錯誤"] += 1
                    continue
            else:
                # 不覆蓋 → 跳過
                stats["跳過(已存在)"] += 1
                continue

        # 執行
        try:
            if MODE == "copy":
                shutil.copy2(src, dst)
            elif MODE == "move":
                shutil.move(src, dst)
            else:
                print(f"❌ 不認識的模式: {MODE}")
                return
            stats[cls] += 1
        except Exception as e:
            print(f"   ⚠️  {fname}: {e}")
            stats["錯誤"] += 1

    # ---- 總結報告 ----
    print(f"{'=' * 60}")
    print(f"🎉 完成 (模式: {MODE}, OVERWRITE={OVERWRITE})\n")
    print(f"   分類統計:")
    for k in ["Normal", "VT", "VF",
              "跳過(未分類)", "跳過(已存在)", "跳過(同檔)", "錯誤"]:
        if stats.get(k, 0) > 0:
            print(f"     {k:>14}: {stats[k]:5d}")

    if overwritten:
        print(f"\n♻️  覆蓋了 {len(overwritten)} 個舊檔 (新檔已蓋上)")

    # 未分類的列出來
    if unclassified:
        print(f"\n⚠️  未分類 (檔名沒符合任何規則) — 前 10 個:")
        for f in unclassified[:10]:
            print(f"     {f}")
        if len(unclassified) > 10:
            print(f"     ... 另外還有 {len(unclassified)-10} 個")
        print(f"   → 若這些檔該分類,請告訴我檔名長相,我幫你加規則")

    print(f"\n📂 輸出資料夾:")
    for cls in ["Normal", "VT", "VF"]:
        d = os.path.join(OUTPUT_DIR, cls)
        n = len(glob.glob(os.path.join(d, "*.raw")))
        print(f"     {d}: {n} 個 .raw")


if __name__ == "__main__":
    main()