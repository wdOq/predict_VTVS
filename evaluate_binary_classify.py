"""
FFT 模型「折疊成 2 類」評估 (evaluate_fft_fold2.py)
=====================================================
🌟 不重新訓練! 用原本的 3 類 FFT 模型 (best_3pkt_model_FFT.pth)
   evaluation 時把結果折疊成 2 類:Normal vs 異常(VT/VF)

🌟 重點: 漏判分析
   - 真實異常 (VT/VF) 但模型判 Normal → 漏判 (FN),醫療最危險
   - 把這些漏判樣本列出來 + 存檔

🌟 FFT 模式不 resize (FFT 振幅長度固定)
"""

import os
import re
import glob
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import resample
from collections import Counter, defaultdict
from sklearn.metrics import confusion_matrix, classification_report

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# 設定區
# ==========================================
TEST_DIR   = r"Test_Dataset"
MODEL_PATH = r"best_3pkt_model.pth"   # ★ 時域 3 類模型
NUM_PKTS   = 3
SAVE_MISSED = True   # 是否把漏判樣本存檔


# ==========================================
# 模型架構 (3 類,跟原本訓練一致)
# ==========================================
class MultiPktECGNet(nn.Module):
    def __init__(self, num_classes=3):       # ★ 維持 3 類
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), #原本是 kernel_size=7
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2))
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, 5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        self.conv4 = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU())
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, num_classes))

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x)
        x = self.conv3(x); x = self.conv4(x)
        feat = torch.cat([self.avg_pool(x).flatten(1),
                          self.max_pool(x).flatten(1)], dim=1)
        return self.classifier(feat)


FILENAME_PATTERN = re.compile(
    r"^(?P<patient>[^_]+)_(?P<klass>[^_]+)_(?P<start>\d+)_pkt(?P<pkt>\d+)\.npy$"
)


def parse_filename(filename):
    m = FILENAME_PATTERN.match(os.path.basename(filename))
    if not m:
        return None
    return (m.group("patient"), m.group("klass"),
            int(m.group("start")), int(m.group("pkt")))


def klass_to_label(k):
    """3 類 label (跟原本訓練一致): Start/End → VT"""
    k = k.upper()
    if k in ("V", "VT", "[", "]", "START", "END"):
        return 1
    if k in ("VF", "VFL"):
        return 2
    if k in ("NORMAL",):
        return 0
    return None


def fold_to_binary(label_3class):
    """折疊: 0→0 (Normal), 1/2→1 (異常)"""
    return 0 if label_3class == 0 else 1


def load_test_data(test_dir):
    print(f"掃描測試資料夾: {test_dir} (時域, resize 到 240)")
    if not os.path.isdir(test_dir):
        print(f"找不到資料夾: {test_dir}")
        return None, None, None

    groups = defaultdict(dict)
    total_files = 0

    for label_folder in ["Normal", "VT", "VF"]:
        folder = os.path.join(test_dir, label_folder)
        if not os.path.exists(folder):
            continue
        for f in glob.glob(os.path.join(folder, "*.npy")):
            total_files += 1
            parsed = parse_filename(f)
            if parsed is None:
                continue
            patient, klass, start, pkt = parsed
            label = klass_to_label(klass)
            if label is None:
                continue
            groups[(patient, label, start)][pkt] = f

    print(f"   找到 {total_files} 個 .npy 檔")

    X_list, Y_list, meta_list = [], [], []
    stats = Counter()
    for (patient, label, start), pkts in groups.items():
        pkt_ids = sorted(pkts.keys())
        for p in pkt_ids:
            wanted = list(range(p, p + NUM_PKTS))
            if all(w in pkts for w in wanted):
                try:
                    segs = [np.load(pkts[w]).astype(np.float32) for w in wanted]
                    # ★ 時域模式: resize 到 240 (跟訓練一致!)
                    for j, seg in enumerate(segs):
                        if len(seg) != 240:
                            segs[j] = resample(seg, 240).astype(np.float32)
                    concat = np.concatenate(segs)
                    m, s = concat.mean(), concat.std()
                    concat = (concat - m) / (s + 1e-8)
                    X_list.append(concat)
                    Y_list.append(label)
                    meta_list.append(f"{patient}_{label}_{start}_pkt{p}")
                    stats[label] += 1
                except Exception as e:
                    print(f"{patient}_{label}_{start}_pkt{p}: {e}")

    if not X_list:
        print("沒有任何連續組")
        return None, None, None

    lengths = set(len(x) for x in X_list)
    if len(lengths) > 1:
        print(f"⚠️ 長度不一致 {lengths}! 請用新版 make_fft_dataset 重做")
        return None, None, None
    print(f"   每樣本長度: {list(lengths)[0]} 點")
    print(f"   Normal={stats.get(0,0)}, VT={stats.get(1,0)}, VF={stats.get(2,0)}")

    X = np.array(X_list, dtype=np.float32)[:, np.newaxis, :]
    Y = np.array(Y_list, dtype=np.int64)
    return torch.tensor(X), torch.tensor(Y), meta_list


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用裝置: {device}\n")

    X_tensor, Y_tensor, meta_list = load_test_data(TEST_DIR)
    if X_tensor is None:
        return

    print(f"\n載入 3 類模型: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"找不到模型: {MODEL_PATH}")
        return
    model = MultiPktECGNet(num_classes=3).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device,
                                       weights_only=True))
    model.eval()

    print("批次推論...")
    dataset = torch.utils.data.TensorDataset(X_tensor, Y_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)

    preds_3, labels_3, probs_3 = [], [], []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(device)
            out = model(bx)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            preds_3.extend(probs.argmax(1))
            probs_3.extend(probs)
            labels_3.extend(by.numpy())
    preds_3 = np.array(preds_3)
    labels_3 = np.array(labels_3)
    probs_3 = np.array(probs_3)

    # ★ 折疊成 2 類
    preds_2  = np.array([fold_to_binary(p) for p in preds_3])
    labels_2 = np.array([fold_to_binary(l) for l in labels_3])

    # ==========================================
    # 2 類評估報告
    # ==========================================
    print("\n" + "="*55)
    print("折疊成 2 類評估 (Normal vs 異常)")
    print("="*55)
    print(classification_report(labels_2, preds_2,
                                 target_names=["Normal", "異常"],
                                 digits=4, zero_division=0))

    tp = int(((preds_2==1)&(labels_2==1)).sum())   # 真異常,判異常
    fp = int(((preds_2==1)&(labels_2==0)).sum())   # 真Normal,判異常
    tn = int(((preds_2==0)&(labels_2==0)).sum())   # 真Normal,判Normal
    fn = int(((preds_2==0)&(labels_2==1)).sum())   # ★ 真異常,判Normal = 漏判!
    sens = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0

    print("="*55)
    print("異常偵測表現")
    print("="*55)
    print(f"Sensitivity (抓到異常比例): {sens:.4%}")
    print(f"Specificity (排除Normal比例): {spec:.4%}")
    print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"\n★ 漏判 (FN): {fn} 個 — 真實是異常(VT/VF),但模型判成 Normal")

    # ==========================================
    # ★ 漏判細節分析: 漏判的原本是 VT 還是 VF?
    # ==========================================
    print("\n" + "="*55)
    print("★ 漏判分析 (模型判 Normal,但真實是異常)")
    print("="*55)

    # 找出所有漏判: 真實異常(label 1或2) 但 模型預測 Normal(0)
    missed_mask = (labels_3 != 0) & (preds_3 == 0)
    missed_idx = np.where(missed_mask)[0]

    missed_vt = int(((labels_3 == 1) & (preds_3 == 0)).sum())
    missed_vf = int(((labels_3 == 2) & (preds_3 == 0)).sum())
    print(f"   漏判的 VT: {missed_vt} 個 (真實VT被判Normal)")
    print(f"   漏判的 VF: {missed_vf} 個 (真實VF被判Normal)")

    # 看這些漏判樣本,模型給 Normal 的機率多高 (判斷是borderline還是完全認錯)
    if len(missed_idx) > 0:
        print(f"\n   漏判樣本的機率分布 (前 15 個):")
        print(f"   {'樣本':<30} {'真實':<6} {'N機率':<8}{'VT機率':<8}{'VF機率'}")
        for idx in missed_idx[:15]:
            true_name = {1:"VT", 2:"VF"}[labels_3[idx]]
            pn, pvt, pvf = probs_3[idx]
            border = " (borderline)" if pn < 0.6 else ""
            print(f"   {meta_list[idx]:<30} {true_name:<6} "
                  f"{pn:.3f}   {pvt:.3f}   {pvf:.3f}{border}")

        # borderline 統計
        missed_probs_n = probs_3[missed_idx][:, 0]
        n_border = int((missed_probs_n < 0.6).sum())
        print(f"\n   borderline (Normal機率<0.6): {n_border}/{len(missed_idx)} 個")
        print(f"   → borderline 多 = 調門檻可救; 都很高 = 模型完全認錯")

    # ==========================================
    # 存漏判樣本
    # ==========================================
    if SAVE_MISSED and len(missed_idx) > 0:
        MISS_DIR = "Missed_Abnormal"
        os.makedirs(MISS_DIR, exist_ok=True)
        X_np = X_tensor.numpy().squeeze(1)
        for idx in missed_idx:
            true_name = {1:"VT", 2:"VF"}[labels_3[idx]]
            pn, pvt, pvf = probs_3[idx]
            fname = f"{meta_list[idx]}__true{true_name}_N{pn:.2f}.npy"
            np.save(os.path.join(MISS_DIR, fname), X_np[idx])
        print(f"\n   漏判樣本已存到 {MISS_DIR}/ ({len(missed_idx)} 個)")

    # ==========================================
    # 2 類混淆矩陣
    # ==========================================
    cm = confusion_matrix(labels_2, preds_2, labels=[0, 1])
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal","異常"], yticklabels=["Normal","異常"],
                annot_kws={"size": 16})
    plt.title("預測 Normal vs 異常(VT/VF) 混淆矩陣",
              fontsize=14, fontweight="bold")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("Fold2_Confusion_Matrix.png", dpi=300)
    print(f"\n   混淆矩陣已存 Fold2_Confusion_Matrix_noneFFT.png")

    plt.show()


if __name__ == "__main__":
    evaluate()