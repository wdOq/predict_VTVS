"""
資料集安全切分程式 (split_test_dataset.py)
=============================================
功能: 以「事件 (Event)」為單位，從 Training_Dataset 隨機抽取 20%
      搬移到 Test_Dataset 中，確保 3-packet 拼接不會斷裂。
"""

import os
import glob
import re
import random
import shutil
from collections import defaultdict

# 🌟 設定區
TRAIN_DIR = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Training_Dataset"
TEST_DIR = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Test_Dataset"
TEST_RATIO = 0.10
RANDOM_SEED = 42

FILENAME_PATTERN = re.compile(r"^(?P<patient>[^_]+)_(?P<klass>[^_]+)_(?P<start>\d+)_pkt(?P<pkt>\d+)\.npy$")

def split_dataset():
    random.seed(RANDOM_SEED)
    print(f"🚀 開始切分 {TEST_RATIO*100}% 的資料至測試集...")

    for label in ["Normal", "VT", "VF"]:
        train_sub = os.path.join(TRAIN_DIR, label)
        test_sub = os.path.join(TEST_DIR, label)
        os.makedirs(test_sub, exist_ok=True)

        if not os.path.exists(train_sub):
            continue

        # 1. 掃描所有檔案並以「事件」分組
        # event_key 格式: (patient, start_time)
        event_groups = defaultdict(list)
        files = glob.glob(os.path.join(train_sub, "*.npy"))
        
        for fpath in files:
            fname = os.path.basename(fpath)
            match = FILENAME_PATTERN.match(fname)
            if match:
                event_key = f"{match.group('patient')}_{match.group('start')}"
                event_groups[event_key].append(fpath)

        # 2. 隨機抽取 20% 的事件
        all_events = list(event_groups.keys())
        random.shuffle(all_events)
        
        n_test = int(len(all_events) * TEST_RATIO)
        test_events = all_events[:n_test]

        print(f"📂 {label:<6} | 總事件數: {len(all_events)} | 抽出測試事件: {n_test}")

        # 3. 將抽中的事件檔案搬移到 Test_Dataset
        moved_files_count = 0
        for ev in test_events:
            for fpath in event_groups[ev]:
                fname = os.path.basename(fpath)
                dest_path = os.path.join(test_sub, fname)
                shutil.move(fpath, dest_path) # 🌟 使用 move 搬移
                moved_files_count += 1
                
        print(f"   ➤ 成功搬移 {moved_files_count} 個 .npy 封包至 Test_Dataset\n")

if __name__ == "__main__":
    split_dataset()
    print("✅ 資料集切分完畢！您可以去確認 Test_Dataset 資料夾了。")