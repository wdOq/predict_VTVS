import numpy as np
import matplotlib.pyplot as plt
import glob, os

folder = "Training_Dataset/VT"   # 看漏判的 VT"Misclassified/VT_Normal"

files = glob.glob(os.path.join(folder, "*.npy"))

for f in files[:10]:   # 看前 10 個
    sig = np.load(f)
    plt.figure(figsize=(12, 3))
    plt.plot(sig)
    plt.title(os.path.basename(f), fontsize=9)
    plt.tight_layout()
    plt.show()