"""
模型綜合評估程式 (evaluate_model.py)
=============================================
修正:
  問題3: 加 IS_FFT 開關,FFT 模式不做 resize (避免把 FFT 振幅拉壞)
  問題4: 拿掉評估時的 VT 門檻 (避免跟訓練的 VT_BOOST 疊加)
  問題5: Start/End 歸 VT (跟 classify_to_dataset 一致)
"""

import os
import re
import glob
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc)
from sklearn.preprocessing import label_binarize
from scipy.signal import resample

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# 設定區
# ==========================================
# 評估時域 model 還是 FFT model? 改這裡就好
IS_FFT = False

if IS_FFT:
    TEST_DIR   = r"Test_Dataset_FFT"
    MODEL_PATH = r"best_3pkt_model_FFT.pth"
else:
    TEST_DIR   = r"Test_Dataset"
    MODEL_PATH = r"best_kernel15_3pkt_model.pth"

PKT_LENGTH      = 240
NUM_PKTS        = 3
PKT_SEC         = 0.79207
SAMPLE_SEC      = PKT_SEC * NUM_PKTS


class MultiPktECGNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, 15, padding=3),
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
    base = os.path.basename(filename)
    m = FILENAME_PATTERN.match(base)
    if not m:
        return None
    return (m.group("patient"), m.group("klass"),
            int(m.group("start")), int(m.group("pkt")))


def klass_to_label(k):
    """問題5修正: Start/End 歸 VT"""
    k = k.upper()
    if k in ("V", "VT", "[", "]", "START", "END"):
        return 1
    if k in ("VF", "VFL"):
        return 2
    if k in ("NORMAL",):
        return 0
    return None


def load_test_data(test_dir):
    print(f"掃描測試資料夾: {test_dir}")
    print(f"模式: {'FFT (不 resize)' if IS_FFT else '時域 (resize 到 240)'}")
    if not os.path.isdir(test_dir):
        print(f"找不到資料夾: {test_dir}")
        return None, None, None

    groups = defaultdict(dict)
    unparseable = []
    total_files = 0

    for label_folder in ["Normal", "VT", "VF"]:
        folder = os.path.join(test_dir, label_folder)
        if not os.path.exists(folder):
            print(f"   缺 {folder}/")
            continue
        for f in glob.glob(os.path.join(folder, "*.npy")):
            total_files += 1
            parsed = parse_filename(f)
            if parsed is None:
                unparseable.append(os.path.basename(f))
                continue
            patient, klass, start, pkt = parsed
            label = klass_to_label(klass)
            if label is None:
                unparseable.append(os.path.basename(f))
                continue
            groups[(patient, label, start)][pkt] = f

    print(f"   找到 {total_files} 個 .npy 檔")
    print(f"   解析成功: {total_files - len(unparseable)}")
    print(f"   檔名異常 (跳過): {len(unparseable)}")

    print(f"\n建立 {NUM_PKTS}-packet 連續組...")
    X_list, Y_list, meta_list = [], [], []
    stats = Counter()

    for key, pkts in groups.items():
        patient, label, start = key
        pkt_ids = sorted(pkts.keys())
        for p in pkt_ids:
            wanted = list(range(p, p + NUM_PKTS))
            if all(w in pkts for w in wanted):
                try:
                    segments = [np.load(pkts[w]).astype(np.float32)
                                for w in wanted]
                    # 問題3修正: 只有時域模式才 resize
                    if not IS_FFT:
                        for j, seg in enumerate(segments):
                            if len(seg) != PKT_LENGTH:
                                segments[j] = resample(seg, PKT_LENGTH).astype(np.float32)
                    concat = np.concatenate(segments)
                    m, s = concat.mean(), concat.std()
                    concat = (concat - m) / (s + 1e-8)
                    X_list.append(concat)
                    Y_list.append(label)
                    meta_list.append(f"{patient}_{label}_{start}_pkt{p}")
                    stats[label] += 1
                except Exception as e:
                    print(f"{patient}_{label}_{start}_pkt{p}: {e}")

    if not X_list:
        print("沒有任何連續組可評估")
        return None, None, None

    lengths = set(len(x) for x in X_list)
    if len(lengths) > 1:
        print(f"警告: 樣本長度不一致 {lengths}!")
        print(f"   FFT 模式請確認 Test_Dataset_FFT 是「先 resize 到 240 再 FFT」產生的")
        return None, None, None
    print(f"   每個樣本長度: {list(lengths)[0]} 點")

    n = len(X_list)
    print(f"\n測試樣本統計:")
    label_names = {0: "Normal", 1: "VT", 2: "VF"}
    for c in [0, 1, 2]:
        cnt = stats.get(c, 0)
        pct = cnt / n * 100 if n else 0
        print(f"     {label_names[c]:>6}: {cnt:5d} 組 ({pct:5.1f}%)")

    X_array = np.array(X_list, dtype=np.float32)[:, np.newaxis, :]
    Y_array = np.array(Y_list, dtype=np.int64)
    return torch.tensor(X_array), torch.tensor(Y_array), meta_list


def evaluate_model():
    classes = ["Normal", "VT", "VF"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用裝置: {device}\n")

    X_tensor, Y_tensor, meta_list = load_test_data(TEST_DIR)
    if X_tensor is None:
        return
    print(f"\n載入完成: X={tuple(X_tensor.shape)}, Y={tuple(Y_tensor.shape)}")

    print(f"\n載入模型: {MODEL_PATH}")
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

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(device)
            out = model(bx)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            # 問題4修正: 單純 argmax,不加額外 VT 門檻
            preds = probs.argmax(1)
            all_probs.extend(probs); all_preds.extend(preds)
            all_labels.extend(by.numpy())
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 存誤判樣本
    print("\n正在歸檔誤判樣本...")
    MISCLASS_DIR = "Misclassified"
    class_names = {0: "Normal", 1: "VT", 2: "VF"}
    X_np = X_tensor.numpy().squeeze(1)

    misclass_count = Counter()
    for i in range(len(all_labels)):
        if all_labels[i] == all_preds[i]:
            continue
        pred_name = class_names[all_preds[i]]
        true_name = class_names[all_labels[i]]
        folder = os.path.join(MISCLASS_DIR, f"{pred_name}_{true_name}")
        os.makedirs(folder, exist_ok=True)
        meta = meta_list[i]
        prob_str = f"N{all_probs[i][0]:.2f}_VT{all_probs[i][1]:.2f}_VF{all_probs[i][2]:.2f}"
        np.save(os.path.join(folder, f"{meta}__{prob_str}.npy"), X_np[i])
        misclass_count[f"{pred_name}_{true_name}"] += 1

    print(f"   誤判樣本已存到 {MISCLASS_DIR}/")
    print(f"   共 {sum(misclass_count.values())} 個誤判:")
    for combo, cnt in sorted(misclass_count.items(), key=lambda x: -x[1]):
        pred_n, true_n = combo.split("_")
        print(f"     {combo:>15}: {cnt:4d} 個 (預測 {pred_n}, 實際 {true_n})")

    print("\n" + "="*55)
    print("機器學習評估報告")
    print("="*55)
    print(classification_report(all_labels, all_preds,
                                 target_names=classes,
                                 digits=4, zero_division=0))

    print("="*55)
    print("醫學標準偵測表現")
    print("="*55)
    POINTS_PER_SAMPLE = X_tensor.shape[-1]

    for class_idx, name in [(1, "VT"), (2, "VF")]:
        ref_samples     = int(np.sum(all_labels == class_idx))
        overlap_samples = int(np.sum((all_labels == class_idx) &
                                      (all_preds == class_idx)))
        duration_ref     = ref_samples * POINTS_PER_SAMPLE
        duration_overlap = overlap_samples * POINTS_PER_SAMPLE
        sensitivity = overlap_samples / ref_samples if ref_samples > 0 else 0.0

        tp = int(((all_preds == class_idx) & (all_labels == class_idx)).sum())
        fp = int(((all_preds == class_idx) & (all_labels != class_idx)).sum())
        tn = int(((all_preds != class_idx) & (all_labels != class_idx)).sum())
        fn = int(((all_preds != class_idx) & (all_labels == class_idx)).sum())
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

        print(f"\n【 {name} 偵測表現 】")
        print(f"Duration of Reference : {duration_ref:9d} 點 (Samples)")
        print(f"Duration of Overlap   : {duration_overlap:9d} 點 (Samples)")
        print(f"Sensitivity (敏感度,真陽率): {sensitivity:.4%}")
        print(f"Specificity (特異度,真陰率): {specificity:.4%}")
        print(f"PPV (陽性預測值)           : {ppv:.4%}")
        print(f"NPV (陰性預測值)           : {npv:.4%}")
        print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")

    print("\n產生 Confusion Matrix...")
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                annot_kws={"size": 14})
    plt.title("Confusion Matrix (Test Set)", fontsize=16, fontweight="bold")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("Evaluation_Confusion_Matrix_6_9改進nonFFT.png", dpi=300)

    print("產生 ROC 曲線...")
    present_classes = [c for c in [0, 1, 2] if (all_labels == c).any()]
    if len(present_classes) >= 2:
        y_bin = label_binarize(all_labels, classes=[0, 1, 2])
        colors = {0: 'gray', 1: '#ff8c00', 2: '#e74c3c'}
        plt.figure(figsize=(10, 8))
        for i in range(3):
            if (all_labels == i).sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
            plt.plot(fpr, tpr, color=colors[i], lw=2.5,
                     label=f'{classes[i]} (AUC = {auc(fpr, tpr):.4f})')
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
        plt.title('ROC Curve (Test Set)', fontsize=16, fontweight="bold")
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("Evaluation_ROC_Curve_6_9改進noneFFT.png", dpi=300)

    print("\n評估完成,圖表已存")
    plt.show()


if __name__ == "__main__":
    evaluate_model()