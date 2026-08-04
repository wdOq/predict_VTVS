"""
兩階段串聯分類評估 (cascade_evaluate.py)
=============================================
🌟 架構:
  第一階段 (FFT model):   判斷 Normal vs 非Normal(VT/VF)
                          - 若判 Normal → 最終答案 Normal
                          - 若判 VT/VF  → 進第二階段
  第二階段 (時域 model):  區分 VT vs VF
                          - 比較時域 model 的 VT/VF 機率,大的勝出

🌟 兩個 model 都是 MultiPktECGNet (3類),只是:
  - FFT model 吃 FFT 振幅 (Test_Dataset_FFT)
  - 時域 model 吃時域訊號 (Test_Dataset)
  兩資料集檔名一一對應,用檔名配對同一個樣本

依賴: torch, numpy, scipy, scikit-learn, matplotlib, seaborn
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
from sklearn.metrics import confusion_matrix, classification_report
from scipy.signal import resample

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang SC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# 🌟 設定區
# ==========================================
TIME_DIR        = r"Test_Dataset"        # 時域測試資料
FFT_DIR         = r"Test_Dataset_FFT"    # FFT 測試資料
TIME_MODEL      = r"best_3pkt_model.pth" # 時域 model
FFT_MODEL       = r"best_fft_model.pth"  # FFT model

PKT_LENGTH      = 240
NUM_PKTS        = 3
INPUT_LENGTH    = PKT_LENGTH * NUM_PKTS   # 720

CLASS_NAMES     = {0: "Normal", 1: "VT", 2: "VF"}


# ==========================================
# 🌟 模型架構 (時域跟 FFT 共用)
# ==========================================
class MultiPktECGNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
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


# ==========================================
# 🌟 檔名解析 + 連號組建立
# ==========================================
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
    """Start/End 歸 VT (跟 classify_to_dataset 一致)"""
    k = k.upper()
    if k in ("V", "VT", "[", "]", "START", "END"):
        return 1
    if k in ("VF", "VFL"):
        return 2
    if k in ("NORMAL",):
        return 0
    return None


def build_groups(data_dir, target_length):
    """
    掃資料夾,建立 3-packet 連續組。
    回傳: dict { sample_id: (concat_array, label) }
    sample_id = "patient_label_start_pktP" (用來跨資料集配對)
    """
    groups = defaultdict(dict)
    for label_folder in ["Normal", "VT", "VF"]:
        folder = os.path.join(data_dir, label_folder)
        if not os.path.isdir(folder):
            continue
        for f in glob.glob(os.path.join(folder, "*.npy")):
            parsed = parse_filename(f)
            if parsed is None:
                continue
            patient, klass, start, pkt = parsed
            label = klass_to_label(klass)
            if label is None:
                continue
            groups[(patient, label, start)][pkt] = f

    samples = {}
    for (patient, label, start), pkts in groups.items():
        pkt_ids = sorted(pkts.keys())
        for p in pkt_ids:
            wanted = list(range(p, p + NUM_PKTS))
            if all(w in pkts for w in wanted):
                try:
                    segs = [np.load(pkts[w]).astype(np.float32) for w in wanted]
                    for j, s in enumerate(segs):
                        if len(s) != target_length:
                            segs[j] = resample(s, target_length).astype(np.float32)
                    concat = np.concatenate(segs)
                    m, sd = concat.mean(), concat.std()
                    concat = (concat - m) / (sd + 1e-8)
                    sample_id = f"{patient}_{label}_{start}_pkt{p}"
                    samples[sample_id] = (concat, label)
                except Exception:
                    pass
    return samples


# ==========================================
# 🌟 推論
# ==========================================
def run_model(model, X, device, batch_size=128):
    """回傳 (N, 3) 機率"""
    model.eval()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            chunk = X[i:i+batch_size]
            x = torch.from_numpy(chunk).unsqueeze(1).to(device)
            out = model(x)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            probs_all.append(probs)
    return np.concatenate(probs_all, axis=0)


# ==========================================
# 🌟 主流程
# ==========================================
def cascade_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 裝置: {device}\n")

    # ---- 載入兩個資料集 ----
    print("📥 載入時域測試資料...")
    # FFT 資料的「目標長度」要看你 FFT 後的點數;這裡假設 FFT 檔已經是正確長度
    # 時域組: 拼接 720 點
    time_samples = build_groups(TIME_DIR, PKT_LENGTH)
    print(f"   時域樣本: {len(time_samples)} 個")

    print("📥 載入 FFT 測試資料...")
    # FFT 資料夾裡的 .npy 已經是 FFT 振幅,長度不是 240
    # 先偵測 FFT 單檔長度,當作 target_length (不 resample)
    fft_len = _detect_fft_length(FFT_DIR)
    print(f"   FFT 單檔長度: {fft_len}")
    fft_samples = build_groups_fft(FFT_DIR, fft_len)
    print(f"   FFT 樣本: {len(fft_samples)} 個")

    # ---- 配對 (用 sample_id) ----
    common_ids = sorted(set(time_samples.keys()) & set(fft_samples.keys()))
    print(f"\n🔗 兩資料集共同樣本: {len(common_ids)} 個")
    if not common_ids:
        print("❌ 沒有共同樣本! 檢查兩資料夾檔名是否一致")
        return

    # 組成對齊的陣列
    X_time = np.stack([time_samples[sid][0] for sid in common_ids])
    X_fft  = np.stack([fft_samples[sid][0] for sid in common_ids])
    Y_true = np.array([time_samples[sid][1] for sid in common_ids])

    # ---- 載入兩個 model ----
    print(f"\n🧠 載入 FFT model: {FFT_MODEL}")
    fft_model = MultiPktECGNet(3).to(device)
    fft_model.load_state_dict(torch.load(FFT_MODEL, map_location=device,
                                          weights_only=True))

    print(f"🧠 載入時域 model: {TIME_MODEL}")
    time_model = MultiPktECGNet(3).to(device)
    time_model.load_state_dict(torch.load(TIME_MODEL, map_location=device,
                                           weights_only=True))

    # ---- 各自推論 ----
    print(f"\n⚡ FFT model 推論...")
    fft_probs = run_model(fft_model, X_fft, device)
    print(f"⚡ 時域 model 推論...")
    time_probs = run_model(time_model, X_time, device)

    # ==========================================
    # 🌟 串聯邏輯
    # ==========================================
    print(f"\n🔀 套用兩階段串聯...")
    final_preds = np.zeros(len(common_ids), dtype=np.int64)

    for i in range(len(common_ids)):
        # 第一階段: FFT model 判 Normal vs 非Normal
        fft_pred = fft_probs[i].argmax()

        if fft_pred == 0:
            # 判 Normal → 結束
            final_preds[i] = 0
        else:
            # 判 異常 → 第二階段: 時域 model 比 VT vs VF
            vt_p = time_probs[i][1]
            vf_p = time_probs[i][2]
            final_preds[i] = 1 if vt_p >= vf_p else 2

    # ==========================================
    # 🌟 評估報告
    # ==========================================
    print("\n" + "="*55)
    print("📊 兩階段串聯分類報告")
    print("="*55)
    print(classification_report(Y_true, final_preds,
                                 target_names=["Normal", "VT", "VF"],
                                 digits=4, zero_division=0))

    # 第一階段單獨表現 (Normal vs 非Normal)
    print("="*55)
    print("🔍 第一階段 (FFT model): Normal vs 非Normal")
    print("="*55)
    stage1_true = (Y_true != 0).astype(int)        # 0=Normal, 1=異常
    stage1_pred = (fft_probs.argmax(1) != 0).astype(int)
    tp = int(((stage1_pred==1)&(stage1_true==1)).sum())
    fp = int(((stage1_pred==1)&(stage1_true==0)).sum())
    tn = int(((stage1_pred==0)&(stage1_true==0)).sum())
    fn = int(((stage1_pred==0)&(stage1_true==1)).sum())
    sens = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    print(f"   異常偵測 Sensitivity: {sens:.4%} (真異常抓到的比例)")
    print(f"   異常偵測 Specificity: {spec:.4%} (真Normal正確排除的比例)")
    print(f"   TP={tp} FP={fp} TN={tn} FN={fn}")

    # ---- Confusion Matrix ----
    print(f"\n🎨 產生混淆矩陣...")
    cm = confusion_matrix(Y_true, final_preds, labels=[0,1,2])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal","VT","VF"],
                yticklabels=["Normal","VT","VF"], annot_kws={"size":14})
    plt.title("Cascade Confusion Matrix", fontsize=15, fontweight="bold")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("Cascade_Confusion_Matrix.png", dpi=300)
    print(f"   已存 Cascade_Confusion_Matrix.png")

    plt.show()


# ==========================================
# 🌟 FFT 專用輔助函式
# ==========================================
def _detect_fft_length(fft_dir):
    """偵測 FFT 單檔的長度"""
    for cls in ["Normal", "VT", "VF"]:
        files = glob.glob(os.path.join(fft_dir, cls, "*.npy"))
        if files:
            return len(np.load(files[0]))
    return None


def build_groups_fft(data_dir, fft_len):
    """
    FFT 版的連號組建立。
    FFT 檔已經是頻域振幅,拼接 3 個 → 3×fft_len。
    不做 resample (FFT 長度本來就固定),不做 Z-score
    (因為 FFT model 訓練時用的就是原始 FFT 振幅)。
    """
    groups = defaultdict(dict)
    for label_folder in ["Normal", "VT", "VF"]:
        folder = os.path.join(data_dir, label_folder)
        if not os.path.isdir(folder):
            continue
        for f in glob.glob(os.path.join(folder, "*.npy")):
            parsed = parse_filename(f)
            if parsed is None:
                continue
            patient, klass, start, pkt = parsed
            label = klass_to_label(klass)
            if label is None:
                continue
            groups[(patient, label, start)][pkt] = f

    samples = {}
    for (patient, label, start), pkts in groups.items():
        pkt_ids = sorted(pkts.keys())
        for p in pkt_ids:
            wanted = list(range(p, p + NUM_PKTS))
            if all(w in pkts for w in wanted):
                try:
                    segs = [np.load(pkts[w]).astype(np.float32) for w in wanted]
                    concat = np.concatenate(segs)
                    # ★ 拼接後整體 Z-score (跟 FFT model 訓練流程完全一致)
                    #   FFT model 訓練: 讀FFT檔 → 拼接363點 → 對整體做一次 Z-score
                    m, sd = concat.mean(), concat.std()
                    concat = (concat - m) / (sd + 1e-8)
                    sample_id = f"{patient}_{label}_{start}_pkt{p}"
                    samples[sample_id] = (concat, label)
                except Exception:
                    pass
    return samples


if __name__ == "__main__":
    cascade_evaluate()