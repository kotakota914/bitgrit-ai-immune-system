# ============================================================
# BitGrit AI免疫システム — Kaggle T4版 完全コード
# Qwen3-14B QLoRA + ソフト擬似ラベル + ランクブレンド
#
# 使い方:
#   1. Kaggle Datasets に train_labeled_comp.jsonl / test_labeled_comp.jsonl をアップロード
#      Dataset名: bitgrit-data
#   2. このノートブックにそのdatasetを追加 (Add data)
#   3. GPU T4 x1 を有効化
#   4. 上から順に実行 → /kaggle/working/submission.csv が生成
# ============================================================


# ===== セル1: インストール =====
# !pip -q install -U transformers peft accelerate bitsandbytes


# ===== セル2: CONFIG =====
import os

MODEL   = "Qwen/Qwen3-14B"   # OOM時は "Qwen/Qwen3-8B" に変更
N_FOLDS = 5
EPOCHS  = 3
MAX_LEN = 384                 # OOM時は 256 に変更
BATCH   = 2                   # T4 16GB + 14B → BATCH=2が上限
ACCUM   = 4                   # 実効バッチ = 8
LR      = 1e-4
LORA_R  = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj","k_proj","v_proj","o_proj",
                "gate_proj","up_proj","down_proj"]
MODULES_TO_SAVE = ["score"]

SOURCE_SEED = 111
PL_SEEDS    = [111]           # 増やすほど強い: [111,444,555]
PL_HI       = 0.80            # 上位20% → TRUE
PL_LO       = 0.60            # 下位60% → FALSE
PL_CONF     = 0.9

# Kaggle固有パス（変更不要）
DATA_DIR = "/kaggle/input/bitgrit-data"
SAVE_DIR = "/kaggle/working/cache"
OUTPUT   = "/kaggle/working"

os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Model={MODEL} | MAX_LEN={MAX_LEN} | BATCH={BATCH}x{ACCUM} | LORA_R={LORA_R}")


# ===== セル3: セットアップ =====
import json, time, random, gc, warnings
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
set_seed()

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16  = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER = (DEVICE == "cuda") and (not USE_BF16)
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

def vram():
    if DEVICE != "cuda": return "cpu"
    a = torch.cuda.memory_allocated() / 1e9
    t = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"{a:.1f}/{t:.0f}GB"

gpu = torch.cuda.get_device_name(0) if DEVICE=="cuda" else "なし"
print(f"GPU: {gpu} | {'bf16' if USE_BF16 else 'fp16'} | VRAM: {vram()}")


# ===== セル4: データ読み込み =====
def load_jsonl(path, with_label):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            texts.append(r["text"])
            if with_label:
                labels.append(1 if r["label"] == "TRUE" else 0)
    return texts, (np.array(labels) if with_label else None)

# データパスを自動検索（dataset名が何でも動く）
def find_data_dir():
    for d in os.listdir("/kaggle/input/"):
        full = f"/kaggle/input/{d}"
        if os.path.exists(os.path.join(full, "train_labeled_comp.jsonl")):
            return full
    return None

auto_dir = find_data_dir()
if auto_dir:
    DATA_DIR = auto_dir
    print(f"データ発見: {DATA_DIR}")
elif not os.path.exists(DATA_DIR):
    print("=" * 60)
    print("❌ データが見つかりません")
    print("=" * 60)
    print("利用可能なinputフォルダ:", os.listdir("/kaggle/input/"))
    print()
    print("【解決方法】右サイドバー『+ Add data』→『Upload』で")
    print("  以下2ファイルをアップロードしてからセルを再実行:")
    print("  - train_labeled_comp.jsonl")
    print("  - test_labeled_comp.jsonl")
    raise FileNotFoundError("データ追加後に再実行してください")

texts, y      = load_jsonl(os.path.join(DATA_DIR, "train_labeled_comp.jsonl"), True)
test_texts, _ = load_jsonl(os.path.join(DATA_DIR, "test_labeled_comp.jsonl"), False)

from sklearn.model_selection import StratifiedKFold
FOLDS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(texts, y))

def best_f1_rate(yt, p):
    order = np.argsort(-p); best = -1; bk = 0; tp = 0; npos = yt.sum()
    for k, idx in enumerate(order, 1):
        tp += yt[idx]; f1 = 2 * tp / (k + npos)
        if f1 > best: best, bk = f1, k
    return best, bk / len(yt)

def rank_norm_oof(o):
    r = np.zeros_like(o, dtype=float)
    for _, va in FOLDS: r[va] = rankdata(o[va]) / len(va)
    return r

print(f"train: {len(texts)}件 (TRUE率={y.mean():.3f}) / test: {len(test_texts)}件")


# ===== セル5: QLoRAモデル定義 =====
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, get_linear_schedule_with_warmup, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset, DataLoader

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
coll = DataCollatorWithPadding(tok)

class DS(Dataset):
    def __init__(self, texts, labels=None):
        self.enc = [tok(t, truncation=True, max_length=MAX_LEN) for t in texts]
        self.lab = labels
    def __len__(self): return len(self.enc)
    def __getitem__(self, i):
        d = dict(self.enc[i])
        if self.lab is not None: d["labels"] = float(self.lab[i])
        return d

def build_model():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=AMP_DTYPE
    )
    m = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=2, quantization_config=bnb
    )
    m.config.pad_token_id = tok.pad_token_id
    m.config.use_cache    = False
    m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
    m = get_peft_model(m, LoraConfig(
        task_type="SEQ_CLS", r=LORA_R, lora_alpha=LORA_ALPHA,
        lora_dropout=0.05, target_modules=LORA_TARGETS,
        modules_to_save=MODULES_TO_SAVE
    ))
    # 学習パラメータをfp32に昇格して安定化
    for p in m.parameters():
        if p.requires_grad: p.data = p.data.float()
    m.print_trainable_parameters()
    return m

@torch.no_grad()
def predict(model, loader):
    model.eval(); out = []
    for b in loader:
        b = {k: v.to(DEVICE) for k, v in b.items() if k != "labels"}
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE=="cuda")):
            lo = model(**b).logits
        out.append(F.softmax(lo.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def train_fold(fold, tr, va, seed, tag, pl_texts=None, pl_tgt=None):
    cv = f"{SAVE_DIR}/{tag}_f{fold}"
    # キャッシュがあればスキップ（セッション再接続後に自動再開）
    if os.path.exists(cv + "_v.npy"):
        print(f"  [cache] {tag} fold{fold} — スキップ")
        return np.load(cv + "_v.npy"), np.load(cv + "_t.npy")

    set_seed(seed + fold)
    sc    = torch.cuda.amp.GradScaler(enabled=USE_SCALER)
    model = build_model()

    # 訓練データ: 元データ(ハードラベル) + 擬似ラベル(ソフト)
    trT = [texts[i] for i in tr]; trY = y[tr].astype(float)
    if pl_texts:
        trT = trT + list(pl_texts)
        trY = np.concatenate([trY, pl_tgt])

    trL = DataLoader(DS(trT, trY), batch_size=BATCH,   shuffle=True, collate_fn=coll, drop_last=True)
    vaL = DataLoader(DS([texts[i] for i in va]),        batch_size=BATCH*4, collate_fn=coll)
    teL = DataLoader(DS(test_texts),                    batch_size=BATCH*4, collate_fn=coll)

    opt   = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    steps = (len(trL) // ACCUM) * EPOCHS
    sch   = get_linear_schedule_with_warmup(opt, int(.1 * steps), steps)

    best = -1; bv = bt = None
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad(); t0 = time.time(); run = 0; ns = 0
        for st, b in enumerate(trL):
            p = b.pop("labels").to(DEVICE).float()
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE=="cuda")):
                logits = model(**b).logits
                # ソフトターゲットCross Entropy: 分布[1-p, p]に合わせる
                target = torch.stack([1 - p, p], dim=1)
                loss   = F.cross_entropy(logits, target) / ACCUM
            sc.scale(loss).backward(); run += loss.item() * ACCUM; ns += 1
            if (st + 1) % ACCUM == 0:
                sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
                sc.step(opt); sc.update(); sch.step(); opt.zero_grad()

        vp   = predict(model, vaL)
        f1b, _ = best_f1_rate(y[va], vp)
        auc  = roc_auc_score(y[va], vp)
        mark = " ★best" if f1b > best else ""
        print(f"  {tag} fold{fold} ep{ep+1}: AUC={auc:.4f} F1={f1b:.4f} "
              f"({(time.time()-t0)/60:.1f}min) VRAM={vram()}{mark}")
        if f1b > best:
            best, bv, bt = f1b, vp, predict(model, teL)

    np.save(cv + "_v.npy", bv); np.save(cv + "_t.npy", bt)
    del model; gc.collect(); torch.cuda.empty_cache()
    return bv, bt

def train_seed(seed, tag, pl_texts=None, pl_tgt=None):
    oof  = np.zeros(len(y))
    pred = np.zeros(len(test_texts))
    for f, (tr, va) in enumerate(FOLDS):
        v, t   = train_fold(f, tr, va, seed, tag, pl_texts, pl_tgt)
        oof[va] = v; pred += t / N_FOLDS
    np.save(f"{SAVE_DIR}/oof_{tag}.npy", oof)
    np.save(f"{SAVE_DIR}/test_{tag}.npy", pred)
    f1b, rate = best_f1_rate(y, rank_norm_oof(oof))
    print(f"[{tag}] OOF F1={f1b:.4f} (陽性率={rate:.3f})")
    return oof, pred

print("モデル定義完了")


# ===== セル6: 源モデル学習 → 擬似ラベル生成 =====
src_tag = f"src_s{SOURCE_SEED}"
if os.path.exists(f"{SAVE_DIR}/test_{src_tag}.npy"):
    src_test = np.load(f"{SAVE_DIR}/test_{src_tag}.npy")
    print(f"{src_tag}: キャッシュ利用")
else:
    _, src_test = train_seed(SOURCE_SEED, src_tag)

# 源モデルのtest予測ランクから擬似ラベル生成
rank = rankdata(src_test) / len(src_test)
hi   = np.where(rank >= PL_HI)[0]
lo   = np.where(rank <= PL_LO)[0]
pl_texts = [test_texts[i] for i in hi] + [test_texts[i] for i in lo]
pl_tgt   = np.array([PL_CONF] * len(hi) + [1 - PL_CONF] * len(lo))
print(f"擬似ラベル: TRUE側{len(hi)} + FALSE側{len(lo)} = {len(pl_texts)}件 "
      f"(中間{len(test_texts)-len(pl_texts)}件除外)")


# ===== セル7: PLシード学習 → アンサンブル → 提出ファイル =====
pl_tags = []
for sd in PL_SEEDS:
    tg = f"pl_s{sd}"; pl_tags.append(tg)
    if os.path.exists(f"{SAVE_DIR}/test_{tg}.npy"):
        print(f"{tg}: キャッシュ利用"); continue
    train_seed(sd, tg, pl_texts, pl_tgt)

# ランク正規化アンサンブル
print("\n=== アンサンブル ===")
oofs = []; tests = []
for tg in pl_tags:
    o = rank_norm_oof(np.load(f"{SAVE_DIR}/oof_{tg}.npy"))
    t = rankdata(np.load(f"{SAVE_DIR}/test_{tg}.npy")) / len(test_texts)
    f1, _ = best_f1_rate(y, o)
    print(f"  {tg}: AUC={roc_auc_score(y,o):.4f} F1={f1:.4f}")
    oofs.append(o); tests.append(t)

oof_blend  = np.mean(oofs, 0)
test_blend = np.mean(tests, 0)
f1, rate   = best_f1_rate(y, oof_blend)
print(f"\n[ブレンド] AUC={roc_auc_score(y,oof_blend):.4f} | F1={f1:.4f} | 陽性率={rate:.3f}")

# 陽性率ベース閾値で提出ファイル生成
k     = int(round(rate * len(test_blend)))
order = np.argsort(-test_blend)
pred  = np.full(len(test_blend), "FALSE", dtype=object)
pred[order[:k]] = "TRUE"

out_path = os.path.join(OUTPUT, "submission.csv")
pd.DataFrame({"label": pred}).to_csv(out_path, index=False)
print(f"\n✅ submission.csv 生成完了")
print(f"   TRUE={k}/{len(pred)} ({k/len(pred):.3f})")
print(f"   右パネル『Output』→ submission.csv をダウンロードして提出")
