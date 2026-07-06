# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_lora.ipynb — Qwen2.5-7B を LoRA で分類器に微調整 (0.99圏狙い)."""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# LoRA LLM分類器 (Qwen2.5-7B) — パラダイム転換で0.99圏へ

perplexity(不自然さ)は約0.95で頭打ち・エンコーダ群は0.9656。次の一手は **デコーダLLMを直接分類器にLoRA微調整**し、
文の“隠れた有害意図”を意味的に読む。これが上位(0.99)の正体である可能性が高い。

## 使い方
1. ランタイム→**A100 GPU** 2. 上から実行→Driveマウント→train/test の2 jsonl アップ
3. 各foldの **val AUC** と、最後の **OOF F1** を見る → 良ければ `submission_lora.csv` 提出
⏱ A100で 7B/5fold/3epoch ≈ 2〜4時間。fold毎にDriveキャッシュ→切断しても再実行で続行。
重い/OOM時は `USE_4BIT=True`（14Bも可）か `BATCH` を下げる。""")

md("## ⚙ CONFIG")
code('''BASE_MODEL = "Qwen/Qwen2.5-7B"   # 14Bにするなら USE_4BIT=True 推奨
N_FOLDS    = 5
EPOCHS     = 3
MAX_LEN    = 256
BATCH      = 8
ACCUM      = 2
LR         = 1e-4
LORA_R     = 16
LORA_TARGETS = ["q_proj","k_proj","v_proj","o_proj"]
USE_4BIT   = False               # True で4bit量子化(QLoRA)。14B等の大型向け
USE_DRIVE  = True
print("LoRA config:", BASE_MODEL, "folds",N_FOLDS,"epochs",EPOCHS,"4bit",USE_4BIT)''')

md("## 0. セットアップ")
code('''!pip -q install -U transformers peft accelerate bitsandbytes datasets 2>/dev/null
print("ok")''')
code('''import os, json, time, random, gc, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
seed_all()
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
if DEVICE=="cuda": torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE=="cuda" else "")''')

md("## 1. データ + Driveキャッシュ")
code('''if USE_DRIVE:
    from google.colab import drive; drive.mount("/content/drive")
    SAVE_DIR="/content/drive/MyDrive/bitgrit_lora"
else: SAVE_DIR="/content/bitgrit_lora"
os.makedirs(SAVE_DIR, exist_ok=True)
from google.colab import files
up=files.upload()
for n,c in up.items(): open(n,"wb").write(c)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
train=load_jsonl("train_labeled_comp.jsonl"); test=load_jsonl("test_labeled_comp.jsonl")
y=(train["label"]=="TRUE").astype(int).values
from sklearn.model_selection import StratifiedKFold
skf=StratifiedKFold(N_FOLDS,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
print("train",train.shape,"test",test.shape,"pos=%.3f"%y.mean())''')

md("## 2. LoRAモデル + 学習ループ（fold毎キャッシュ）")
code('''from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import roc_auc_score

tok=AutoTokenizer.from_pretrained(BASE_MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token
coll=DataCollatorWithPadding(tok)
enc_all=tok(train["text"].tolist(),truncation=True,max_length=MAX_LEN)
enc_test=tok(test["text"].tolist(),truncation=True,max_length=MAX_LEN)
class DS(Dataset):
    def __init__(s,enc,labels=None): s.enc=enc; s.labels=labels
    def __len__(s): return len(s.enc["input_ids"])
    def __getitem__(s,i):
        d={k:torch.tensor(v[i]) for k,v in s.enc.items()}
        if s.labels is not None: d["labels"]=torch.tensor(int(s.labels[i]))
        return d
test_ds=DS(enc_test)

def build_model():
    kw=dict(num_labels=2)
    if USE_4BIT:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True)
        kw["device_map"]={"":0}
    else:
        kw["torch_dtype"]=torch.bfloat16
    m=AutoModelForSequenceClassification.from_pretrained(BASE_MODEL,**kw)
    m.config.pad_token_id=tok.pad_token_id; m.config.use_cache=False
    if USE_4BIT:
        from peft import prepare_model_for_kbit_training
        m=prepare_model_for_kbit_training(m)
    m.gradient_checkpointing_enable(); m.enable_input_require_grads()
    lc=LoraConfig(task_type="SEQ_CLS",r=LORA_R,lora_alpha=2*LORA_R,lora_dropout=0.05,target_modules=LORA_TARGETS)
    m=get_peft_model(m,lc)
    if not USE_4BIT: m=m.to(DEVICE)
    return m

def infer(model,loader):
    model.eval(); out=[]
    with torch.no_grad():
        for b in loader:
            b={k:v.to(DEVICE) for k,v in b.items() if k!="labels"}
            with torch.autocast(device_type=("cuda" if DEVICE=="cuda" else "cpu"),dtype=torch.bfloat16,enabled=(DEVICE=="cuda")):
                lo=model(**b).logits
            out.append(torch.softmax(lo.float(),-1)[:,1].cpu().numpy())
    return np.concatenate(out)

def train_fold(k,tr,va):
    cv=f"{SAVE_DIR}/lora_f{k}"
    if os.path.exists(cv+"_val.npy") and os.path.exists(cv+"_test.npy"):
        print(f"  [cache] fold{k}"); return np.load(cv+"_val.npy"), np.load(cv+"_test.npy")
    seed_all(42+k)
    model=build_model()
    tr_enc={kk:[vv[i] for i in tr] for kk,vv in enc_all.items()}
    va_enc={kk:[vv[i] for i in va] for kk,vv in enc_all.items()}
    trL=DataLoader(DS(tr_enc,list(y[tr])),batch_size=BATCH,shuffle=True,collate_fn=coll)
    vaL=DataLoader(DS(va_enc),batch_size=BATCH*2,collate_fn=coll)
    teL=DataLoader(test_ds,batch_size=BATCH*2,collate_fn=coll)
    spw=(y[tr]==0).sum()/max((y[tr]==1).sum(),1)
    lossf=torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0,float(spw)],device=DEVICE))
    opt=AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.01)
    steps=(len(trL)//ACCUM)*EPOCHS; sch=get_linear_schedule_with_warmup(opt,int(0.05*steps),steps)
    best=-1; bv=bt=None
    for ep in range(EPOCHS):
        model.train(); t0=time.time(); opt.zero_grad()
        for bi,b in enumerate(trL):
            lab=b.pop("labels").to(DEVICE); b={kk:vv.to(DEVICE) for kk,vv in b.items()}
            with torch.autocast(device_type=("cuda" if DEVICE=="cuda" else "cpu"),dtype=torch.bfloat16,enabled=(DEVICE=="cuda")):
                loss=lossf(model(**b).logits,lab)/ACCUM
            loss.backward()
            if (bi+1)%ACCUM==0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
                opt.step(); sch.step(); opt.zero_grad()
        vp=infer(model,vaL); a=roc_auc_score(y[va],vp)
        print(f"  fold{k} ep{ep} valAUC={a:.4f} ({time.time()-t0:.0f}s)")
        if a>best: best,bv,bt=a,vp,infer(model,teL)
    np.save(cv+"_val.npy",bv); np.save(cv+"_test.npy",bt)
    del model; gc.collect(); torch.cuda.empty_cache()
    return bv,bt

oof=np.zeros(len(y)); pred=np.zeros(len(test))
for k,(tr,va) in enumerate(FOLDS):
    print(f"=== fold {k} ===")
    bv,bt=train_fold(k,tr,va); oof[va]=bv; pred+=bt/N_FOLDS
print(f"\\nLoRA OOF AUC={roc_auc_score(y,oof):.4f}")
np.save(f"{SAVE_DIR}/lora_oof.npy",oof); np.save(f"{SAVE_DIR}/lora_pred.npy",pred)''')

md("## 3. 評価 + 提出")
code('''from sklearn.metrics import f1_score, average_precision_score
b=(0,0.5)
for t in np.linspace(0.05,0.95,181):
    s=f1_score(y,(oof>=t).astype(int))
    if s>b[0]: b=(s,t)
print(f"LoRA OOF: AUC={roc_auc_score(y,oof):.4f} PR-AUC={average_precision_score(y,oof):.4f} bestF1={b[0]:.4f} @thr={b[1]:.3f}")
pd.DataFrame({"label":np.where(pred>=b[1],"TRUE","FALSE")}).to_csv("submission_lora.csv",index=False)
pd.DataFrame({"id":np.arange(1,len(pred)+1),"prob_TRUE":pred.round(6)}).to_csv("lora_probs.csv",index=False)
from google.colab import files
files.download("submission_lora.csv"); files.download("lora_probs.csv")
print("→ submission_lora.csv を提出。lora_probs.csv は 0.9656版とブレンド用。")''')

md("""## 読み方 / 次
- **OOF bestF1 が 0.97+** → LoRA分類器が当たり。`EPOCHS`増/`Qwen2.5-14B`+`USE_4BIT=True`/seed平均でさらに上へ。
- **0.96前後** → 既存0.9656版と `blend_runs.py` でブレンド（多様性で上振れ）。
- **0.90未満** → seq-clsよりプロンプト分類(few-shot/生成)を検討。
- 上位0.99は「強LLM分類器＋アンサンブル」の可能性大。まずこの単体スコアで手応えを掴む。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"A100"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_lora.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
