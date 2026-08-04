# import numpy as np
# import glob, os

# fft_dir = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Training_Dataset_FFT"

# for cls in ["Normal", "VT", "VF"]:
#     files = glob.glob(os.path.join(fft_dir, cls, "*.npy"))
#     if not files:
#         print(f"{cls}: 沒檔案")
#         continue
#     # 看前 10 個檔的長度,找出有幾種不同長度
#     lengths = [len(np.load(f)) for f in files[:50]]
#     unique_lengths = set(lengths)
#     print(f"{cls}: 長度種類 = {unique_lengths} (看前50檔)")

# import numpy as np
# import glob, os

# # 你的時域資料夾 (注意:沒有 _FFT)
# time_dir = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Training_Dataset"

# print("=== 時域原始資料長度檢查 ===")
# for cls in ["Normal", "VT", "VF"]:
#     files = glob.glob(os.path.join(time_dir, cls, "*.npy"))
#     if not files:
#         print(f"{cls}: 沒檔案")
#         continue
#     # 看前 50 個檔,找出有幾種長度
#     lengths = [len(np.load(f)) for f in files[:50]]
#     unique = set(lengths)
#     print(f"{cls}: 長度種類 = {unique}  (檢查 {len(files)} 個檔的前 50 個)")

# import numpy as np

# data = np.load("cache_3pkt.npz")
# X = data["X"]
# print(f"cache X 形狀: {X.shape}")
# print(f"每筆長度: {X.shape[-1]} (應該全部 720)")

import numpy as np
import glob, os
from collections import Counter

time_dir = r"C:\Users\inter001\Desktop\生訊實習predict_VTVS\Training_Dataset"

print("=== 各類別「全部檔案」長度分布 ===")
for cls in ["Normal", "VT", "VF"]:
    files = glob.glob(os.path.join(time_dir, cls, "*.npy"))
    if not files:
        print(f"{cls}: 沒檔案")
        continue
    # 看全部 (或抽樣多一點,例如 2000 個分散抽)
    # 為了快,從頭中尾各抽一些
    sample_files = files[::max(1, len(files)//8000)]  # 均勻抽約 2000 個
    lengths = [len(np.load(f)) for f in sample_files]
    dist = Counter(lengths)
    print(f"{cls}: 長度分布 = {dict(dist)} (抽樣 {len(sample_files)}/{len(files)})")