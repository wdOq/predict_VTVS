"""
ECG 10-Fold 交叉驗證 — 3 Packet 連續拼接版 (train_3pkt_10fold.py)
================================================================
🌟 三大升級:
  1. ✅ 加 Early Stopping (連續 N epoch 沒進步就停)
  2. ✅ Macro F1 包含 VF (依資料分布自動選 2 類或 3 類)
  3. ✅ 模型一次看 3 個連續 packet (720 點 ≈ 2.34 秒)
     - 符合 VT 醫學定義「連續 ≥ 3 個寬大畸形 QRS」
     - 連號偵測:同病人 + 同起始 + pkt0,1,2,3...

🌟 檔名格式: <patient>_<class>_<start>_pkt<N>.npy
   例: 2201_V_92016_pkt0.npy  →  patient=2201, class=V, start=92016, pkt=0

依賴:
  pip install torch numpy scipy scikit-learn
cache_3pkt.npz是在這邊創造的
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, Subset
import numpy as np
import os
import re
import glob
import random
from collections import Counter, defaultdict
from scipy.signal import resample
from sklearn.model_selection import StratifiedKFold


# ==========================================
# 🌟 0. 固定隨機種子
# ==========================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 🌟 1. 設定區
# ==========================================
PKT_LENGTH       = 240                  # 單一 packet 長度
NUM_PKTS         = 3                    # 一次看幾個 packet
INPUT_LENGTH     = PKT_LENGTH * NUM_PKTS # 720 點 ≈ 2.34 秒

K_FOLDS          = 3
EPOCHS           = 50
BATCH_SIZE       = 32
EARLY_STOP_PATIENCE = 10


# ==========================================
# 🌟 2. 模型架構 (720 點輸入)
# ==========================================
class MultiPktECGNet(nn.Module):
    """
    為 720 點輸入 (3 個 packet 拼接) 設計的 1D CNN。
    多加一層 Conv 處理長一點的訊號。
    """
    def __init__(self, num_classes=3):
        super().__init__()
        # 720 → 360
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, padding=7), #原本是 kernel_size=7,padding=3
            nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2)
        )
        # 360 → 180
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2)
        )
        # 180 → 90
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2)
        )
        # 90 → 1 (Adaptive 雙路徑 pooling)
        self.conv4 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU()
        )
        # 雙路徑 pooling
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x)
        x = self.conv3(x); x = self.conv4(x)
        avg = self.avg_pool(x).flatten(1)
        mx  = self.max_pool(x).flatten(1)
        feat = torch.cat([avg, mx], dim=1)
        return self.classifier(feat)


# ==========================================
# 🌟 3. 檔名解析
# ==========================================
FILENAME_PATTERN = re.compile(
    r"^(?P<patient>[^_]+)_(?P<klass>[^_]+)_(?P<start>\d+)_pkt(?P<pkt>\d+)\.npy$"
)


def parse_filename(filename):
    """
    從檔名解析出 (patient, class, start, pkt)。
    例: 2201_V_92016_pkt0.npy → ('2201', 'V', 92016, 0)
    例: cu33_Start_121502_pkt4.npy → ('cu33', 'Start', 121502, 4)
    """
    base = os.path.basename(filename)
    m = FILENAME_PATTERN.match(base)
    if not m:
        return None
    return (
        m.group("patient"),
        m.group("klass"),
        int(m.group("start")),
        int(m.group("pkt"))
    )


# ==========================================
# 🌟 4. 載入資料並建立 3-packet 連續組 (含快取)
# ==========================================
CACHE_FILE = "cache_3pkt.npz"   # 快取檔名


def _make_cache_fingerprint(data_dirs):
    """
    產生「資料來源指紋」 — 用來判斷快取是否還有效。
    包含:資料夾路徑、檔案總數、NUM_PKTS、PKT_LENGTH。
    任何一個變了 → 快取失效。
    """
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    fp = {
        "dirs": sorted(data_dirs),
        "num_pkts": NUM_PKTS,
        "pkt_length": PKT_LENGTH,
        "input_length": INPUT_LENGTH,
        "file_counts": {}
    }
    # 計算每個資料夾的檔案總數
    for d in data_dirs:
        total = 0
        for label_folder in ["Normal", "VT", "VF"]:
            folder = os.path.join(d, label_folder)
            if os.path.exists(folder):
                total += len(glob.glob(os.path.join(folder, "*.npy")))
        fp["file_counts"][d] = total
    return fp


def _try_load_cache(data_dirs):
    """
    嘗試載入快取。如果指紋對得起來就回傳 (X, Y, counts);
    否則回傳 None。
    """
    if not os.path.exists(CACHE_FILE):
        return None

    print(f"發現快取檔 {CACHE_FILE},檢查指紋...")
    try:
        cached = np.load(CACHE_FILE, allow_pickle=True)
        cached_fp = cached["fingerprint"].item()
        current_fp = _make_cache_fingerprint(data_dirs)

        if cached_fp != current_fp:
            print(f"指紋不符,重新處理")
            print(f"快取: {cached_fp}")
            print(f"目前: {current_fp}")
            return None

        X = torch.from_numpy(cached["X"])
        Y = torch.from_numpy(cached["Y"])
        counts = Counter(Y.tolist())
        print(f"快取有效,直接載入 (省下處理時間)")
        print(f"   X={X.shape}, Y={Y.shape}")
        return X, Y, counts
    except Exception as e:
        print(f"快取讀取失敗 ({e}),重新處理")
        return None


def _save_cache(X, Y, data_dirs):
    """把處理好的資料存進快取"""
    fp = _make_cache_fingerprint(data_dirs)
    np.savez_compressed(
        CACHE_FILE,
        X=X.numpy(),
        Y=Y.numpy(),
        fingerprint=np.array(fp, dtype=object)
    )
    size_mb = os.path.getsize(CACHE_FILE) / 1024 / 1024
    print(f"快取已存為 {CACHE_FILE} ({size_mb:.1f} MB)")


def load_3pkt_data(data_dirs, use_cache=True):
    """
    掃描資料夾,根據檔名建立「連續 3 packet」的訓練樣本。

    參數:
      use_cache: True = 優先讀快取,沒快取才重新處理
                 False = 強制重新處理 (改了資料夾內容後該用這個)

    回傳:
      X : torch tensor (N, 1, 720) — 拼接後的訊號
      Y : torch tensor (N,)         — 類別
      class_counts : Counter        — 用來決定 F1 策略
    """
    # ★ 先試快取
    if use_cache:
        cached = _try_load_cache(data_dirs)
        if cached is not None:
            return cached

    # ★ 重新處理
    return _process_and_cache(data_dirs, use_cache)


def _process_and_cache(data_dirs, save_cache=True):
    """實際的處理邏輯 (沒快取或快取失效時呼叫)產生cache_3pkt.npz"""
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]

    # 類別關鍵字 → label idx
    def klass_to_label(k):
        k = k.upper()
        if k in ("V", "VT", "[", "]", "START", "END"):
            return 1
        if k in ("VF", "VFL"):
            return 2
        if k in ("NORMAL"):
            return 0
        return None

    print(f"掃描資料夾,解析檔名...")
    groups = defaultdict(dict)
    unparseable = []
    total_files = 0

    for base_dir in data_dirs:
        for label_folder in ["Normal", "VT", "VF"]:
            folder = os.path.join(base_dir, label_folder)
            if not os.path.exists(folder):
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
                key = (patient, label, start)
                groups[key][pkt] = f

    print(f"   找到 {total_files} 個 .npy 檔")
    print(f"   解析成功: {total_files - len(unparseable)} 個")
    print(f"   檔名格式異常: {len(unparseable)} 個 (跳過)")
    if unparseable:
        print(f"   範例: {unparseable[:3]}")

    # ---- 從每組找出「連續 3 個 pkt」的組合 ----
    print(f"\n🔗 建立 {NUM_PKTS}-packet 連續組...")
    X_list, Y_list = [], []
    stats_per_class = Counter()
    stats_skipped = 0
    processed_groups = 0
    total_groups = len(groups)

    for key, pkts in groups.items():
        patient, label, start = key
        pkt_ids = sorted(pkts.keys())

        # 找出所有連續 NUM_PKTS 個的起點
        for i, p in enumerate(pkt_ids):
            wanted = list(range(p, p + NUM_PKTS))
            if all(w in pkts for w in wanted):
                try:
                    segments = [np.load(pkts[w]).astype(np.float32)
                                for w in wanted]
                    for j, seg in enumerate(segments):
                        if len(seg) != PKT_LENGTH:
                            segments[j] = resample(seg, PKT_LENGTH).astype(np.float32)
                    concat = np.concatenate(segments)

                    # Per-window Z-score
                    m, s = concat.mean(), concat.std()
                    concat = (concat - m) / (s + 1e-8)

                    X_list.append(concat)
                    Y_list.append(label)
                    stats_per_class[label] += 1
                except Exception as e:
                    print(f"拼接失敗 {patient}_{label}_{start}_pkt{p}: {e}")

        if not pkt_ids or max(pkt_ids) - min(pkt_ids) + 1 < NUM_PKTS:
            stats_skipped += 1

        # 進度回報
        processed_groups += 1
        if processed_groups % 500 == 0 or processed_groups == total_groups:
            print(f"進度: {processed_groups}/{total_groups} 組事件處理完成")

    if not X_list:
        print("找不到任何連續組!")
        return None, None, None

    print(f"\n訓練樣本統計 (每個樣本 = {NUM_PKTS} 個連續 packet 拼接):")
    n_total = sum(stats_per_class.values())
    label_names = {0: "Normal", 1: "VT", 2: "VF"}
    for c in [0, 1, 2]:
        n = stats_per_class.get(c, 0)
        pct = n/n_total*100 if n_total else 0
        print(f"     {label_names[c]:>6}: {n:5d} 組 ({pct:5.1f}%)")

    if stats_skipped > 0:
        print(f"有 {stats_skipped} 組事件因不足 {NUM_PKTS} 個連續 pkt 被跳過")

    X_array = np.array(X_list, dtype=np.float32)[:, np.newaxis, :]
    Y_array = np.array(Y_list, dtype=np.int64)

    X_tensor = torch.tensor(X_array)
    Y_tensor = torch.tensor(Y_array)

    # 存標準化記錄
    np.save("norm_stats.npy", {
        "method": "per_window",
        "input_length": INPUT_LENGTH,
        "num_pkts": NUM_PKTS,
        "pkt_length": PKT_LENGTH,
        "note": f"Each {NUM_PKTS}-packet group normalized after concatenation"
    })

    # ★ 存快取
    if save_cache:
        _save_cache(X_tensor, Y_tensor, data_dirs)

    return X_tensor, Y_tensor, stats_per_class


# ==========================================
# 🌟 5. 工具
# ==========================================
def compute_class_weights(Y_array, num_classes=3):
    cnt = Counter(Y_array.tolist())
    total = len(Y_array)
    present = sum(1 for c in range(num_classes) if cnt.get(c, 0) > 0)
    return torch.tensor(
        [total / (present * cnt[c]) if cnt.get(c, 0) > 0 else 0.0
         for c in range(num_classes)],
        dtype=torch.float32
    )


def compute_per_class_f1(y_true, y_pred, n_classes=3):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1 = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp == 0:
            f1.append(0.0)
        else:
            prec = tp / (tp + fp); rec = tp / (tp + fn)
            f1.append(2 * prec * rec / (prec + rec))
    return f1


def make_macro_f1_strategy(class_counts):
    """依資料分布決定 macro F1 算法。"""
    n_vf = class_counts.get(2, 0)
    if n_vf >= 500:
        desc = "三類 (Normal+VT+VF) 平均"
        fn = lambda f1: sum(f1) / 3
    else:
        desc = f"Normal+VT 平均 (VF 只有 {n_vf} 組,排除避免雜訊)"
        fn = lambda f1: (f1[0] + f1[1]) / 2
    return fn, desc


# ==========================================
# 🌟 6. 單一 Fold 訓練 (含 Early Stopping)
# ==========================================
def train_single_fold(model, train_loader, val_loader, criterion, optimizer,
                       device, fold_idx, macro_f1_fn,
                       epochs=EPOCHS, patience=EARLY_STOP_PATIENCE):
    best_val_f1 = -1.0
    best_model_state = None
    patience_counter = 0
    best_epoch = 0

    for epoch in range(epochs):
        # -- 訓練 --
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * bx.size(0)
            tr_correct += (out.argmax(1) == by).sum().item()
            tr_total += by.size(0)

        # -- 驗證 --
        model.eval()
        vl_loss, vl_correct, vl_total = 0.0, 0, 0
        preds, labels = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                vl_loss += criterion(out, by).item() * bx.size(0)
                p = out.argmax(1)
                vl_correct += (p == by).sum().item()
                vl_total += by.size(0)
                preds.extend(p.cpu().numpy())
                labels.extend(by.cpu().numpy())

        f1 = compute_per_class_f1(labels, preds)
        macro_f1 = macro_f1_fn(f1)

        improved = macro_f1 > best_val_f1
        marker = "  ⭐" if improved else ""
        # 印進度:每 5 epoch + improved 都印
        if (epoch + 1) % 5 == 0 or epoch == 0 or improved:
            print(f"   Epoch [{epoch+1:02d}/{epochs}] | "
                  f"Tr-loss={tr_loss/tr_total:.3f} acc={tr_correct/tr_total*100:5.1f}% | "
                  f"Vl-loss={vl_loss/vl_total:.3f} acc={vl_correct/vl_total*100:5.1f}% | "
                  f"F1 N={f1[0]:.3f} VT={f1[1]:.3f} VF={f1[2]:.3f}{marker}")

        if improved:
            best_val_f1 = macro_f1
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"   ⏹  Early stop @ epoch {epoch+1} (best @ epoch {best_epoch})")
                break

    print(f"🏁 Fold {fold_idx} 結束 | 最佳 F1 = {best_val_f1:.4f} @ epoch {best_epoch}")
    return best_val_f1, best_model_state


# ==========================================
# 🌟 7. 10-Fold CV 主流程
# ==========================================
def run_10_fold_cv(X, Y, class_counts):
    dataset = TensorDataset(X, Y)
    Y_np = Y.numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 啟動 {K_FOLDS}-Fold CV,裝置: {device}")

    macro_f1_fn, f1_desc = make_macro_f1_strategy(class_counts)
    print(f"📐 Macro F1: {f1_desc}\n")

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)

    fold_results = []
    overall_best = -1.0

    for fold, (tr_idx, vl_idx) in enumerate(skf.split(X.numpy(), Y_np), 1):
        print("=" * 60)
        print(f"🔥 Fold [{fold}/{K_FOLDS}] — Train: {len(tr_idx)}, Val: {len(vl_idx)}")

        tr_cnt = Counter(Y_np[tr_idx].tolist())
        vl_cnt = Counter(Y_np[vl_idx].tolist())
        print(f"   訓練: N={tr_cnt.get(0,0)} VT={tr_cnt.get(1,0)} VF={tr_cnt.get(2,0)}")
        print(f"   驗證: N={vl_cnt.get(0,0)} VT={vl_cnt.get(1,0)} VF={vl_cnt.get(2,0)}")

        tr_loader = DataLoader(Subset(dataset, tr_idx),
                               batch_size=BATCH_SIZE, shuffle=True)
        vl_loader = DataLoader(Subset(dataset, vl_idx),
                               batch_size=BATCH_SIZE, shuffle=False)

        model = MultiPktECGNet(num_classes=3).to(device)
        # 印參數量 (只印第一個 fold)
        if fold == 1:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"模型參數量: {n_params:,}")

        class_weights = compute_class_weights(Y_np[tr_idx])
        VT_BOOST = 1.5          # 1.0=不變, 1.5=加強50%, 2.0=加倍
        class_weights[1] *= VT_BOOST
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

        best_f1, best_state = train_single_fold(
            model, tr_loader, vl_loader, criterion, optimizer,
            device, fold_idx=fold, macro_f1_fn=macro_f1_fn
        )
        fold_results.append(best_f1)

        if best_f1 > overall_best:
            overall_best = best_f1
            torch.save(best_state, "best_kernel15_3pkt_model.pth")
            print(f"   💾 此 Fold 打破紀錄,模型已存")

    # 總結
    print("\n" + "=" * 60)
    print("10-Fold CV 總結")
    print("=" * 60)
    for i, f1 in enumerate(fold_results, 1):
        bar = "█" * int(f1 * 30)
        print(f"   Fold {i:2d}: F1 = {f1:.4f}  {bar}")
    avg, std = np.mean(fold_results), np.std(fold_results)
    print("-" * 60)
    print(f"平均 Macro F1: {avg:.4f} ± {std:.4f}")
    print(f"最佳 Fold F1:  {max(fold_results):.4f}")
    print(f"最強權重: best_kernel15_3pkt_model.pth")
    print(f"標準化方法: norm_stats.npy")

    return fold_results


# ==========================================
# 🌟 入口
# ==========================================
if __name__ == "__main__":
    DATA_DIRS = [
        r"D:\User\Adison\desktop\生訊實習predict_VTVS\生訊實習predict_VTVS\Training_Dataset"
    ]

    X, Y, class_counts = load_3pkt_data(DATA_DIRS)

    if X is not None:
        run_10_fold_cv(X, Y, class_counts)