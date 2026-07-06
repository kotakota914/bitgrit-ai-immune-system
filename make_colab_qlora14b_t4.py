# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_qlora_t4.ipynb — T4(16GB)準拠 QLoRA(4bit)でQwen2.5-7Bを分類器に微調整."""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# QLoRA分類器 (Qwen2.5-**14B** 4bit) — T4(16GB)準拠 / 0.9675(7B)の上を狙う

7BのQLoRA分類器で 0.9675（自己ベスト）。これを **14Bに拡大**して上積みを狙う。
**4bit量子化**なので14BでもT4(16GB)に収まる＝ルール準拠。上位0.99の本命路線。

## 使い方
1. ランタイム→**T4(またはA100)** 2. 上から実行→Driveマウント→2 jsonl アップ
3. 各foldの val AUC と OOF F1 を確認 → 末尾で `submission_qlora.csv`。
⏱ 14Bは重い：T4で 5fold/2epoch ≈ **6〜10時間**。fold毎キャッシュで中断再開可。
⚠ **VRAM表示が16GB近い/OOMなら `BATCH=1, ACCUM=16`** に下げる（A100なら余裕）。""")

md("## ⚙ CONFIG")
code('''BASE_MODEL = "Qwen/Qwen2.5-14B"  # 14B。重い/OOM時は BATCH=1 / "Qwen/Qwen2.5-7B" に
N_FOLDS    = 5
EPOCHS     = 2
MAX_LEN    = 192                 # 14Bは省メモリのため192に
BATCH      = 2                   # 14B-4bitのT4安全設定
ACCUM      = 8                   # 実効batch16
LR         = 1e-4
LORA_R     = 16
LORA_TARGETS = ["q_proj","k_proj","v_proj","o_proj"]
USE_4BIT   = True                # T4はQLoRA必須(4bit)。A100ならFalseでも可
USE_DRIVE  = True
print("QLoRA:", BASE_MODEL, "4bit",USE_4BIT,"folds",N_FOLDS,"epochs",EPOCHS,"batch",BATCH)''')

md("## 0. セットアップ")
code('''!pip -q install -U transformers peft accelerate bitsandbytes 2>/dev/null
print("ok")''')
code('''import os, json, time, random, gc, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
seed_all()
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
USE_BF16=DEVICE=="cuda" and torch.cuda.is_bf16_supported()   # T4=False→fp16
AMP_DTYPE=torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER=(DEVICE=="cuda") and (not USE_BF16)
if DEVICE=="cuda": torch.backends.cuda.matmul.allow_tf32=True
def vram(): return f"{torch.cuda.memory_allocated()/1e9:.1f}/{torch.cuda.get_device_properties(0).total_memory/1e9:.0f}GB" if DEVICE=="cuda" else "cpu"
print("device:", DEVICE, "| precision:", "bf16" if USE_BF16 else "fp16")''')

md("## 1. データ + Driveキャッシュ（認証失敗時は自動でローカルに切替）")
code('''SAVE_DIR="/content/bitgrit_qlora14b"
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=True)
        SAVE_DIR="/content/drive/MyDrive/bitgrit_qlora14b"
        print("✅ Driveマウント成功 → 切断しても再開できます")
    except Exception as e:
        print("⚠ Driveマウント失敗→ローカル保存に切替（再開不可・A100で一気に回すのが安全）:", repr(e)[:120])
os.makedirs(SAVE_DIR, exist_ok=True); print("保存先:", SAVE_DIR)
from google.colab import files
up=files.upload()
for n,c in up.items(): open(n,"wb").write(c)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
train=load_jsonl("train_labeled_comp.jsonl"); test=load_jsonl("test_labeled_comp.jsonl")
y=(train["label"]=="TRUE").astype(int).values
from sklearn.model_selection import StratifiedKFold
skf=StratifiedKFold(N_FOLDS,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
print("train",train.shape,"test",test.shape,"pos=%.3f"%y.mean())''')

md("## 2. QLoRAモデル + 学習ループ（4bit, fp16, 勾配ckpt, fold毎キャッシュ）")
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
    def __init__(s,enc,lab=None): s.enc=enc; s.lab=lab
    def __len__(s): return len(s.enc["input_ids"])
    def __getitem__(s,i):
        d={k:torch.tensor(v[i]) for k,v in s.enc.items()}
        if s.lab is not None: d["labels"]=torch.tensor(int(s.lab[i]))
        return d
test_ds=DS(enc_test)
def build_model():
    kw=dict(num_labels=2)
    if USE_4BIT:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=AMP_DTYPE,bnb_4bit_use_double_quant=True)
        kw["device_map"]={"":0}
    else:
        kw["torch_dtype"]=AMP_DTYPE
    m=AutoModelForSequenceClassification.from_pretrained(BASE_MODEL,**kw)
    m.config.pad_token_id=tok.pad_token_id; m.config.use_cache=False
    if USE_4BIT:
        from peft import prepare_model_for_kbit_training
        m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    else:
        m.gradient_checkpointing_enable(); m.enable_input_require_grads()
    lc=LoraConfig(task_type="SEQ_CLS",r=LORA_R,lora_alpha=2*LORA_R,lora_dropout=0.05,target_modules=LORA_TARGETS)
    m=get_peft_model(m,lc)
    if not USE_4BIT and DEVICE=="cuda": m=m.to(DEVICE)
    return m
def infer(model,loader):
    model.eval(); out=[]
    with torch.no_grad():
        for b in loader:
            b={k:v.to(DEVICE) for k,v in b.items() if k!="labels"}
            with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
                lo=model(**b).logits
            out.append(torch.softmax(lo.float(),-1)[:,1].cpu().numpy())
    return np.concatenate(out)
def train_fold(k,tr,va):
    cv=f"{SAVE_DIR}/ql_f{k}"
    if os.path.exists(cv+"_v.npy"): print(f"  [cache] f{k}"); return np.load(cv+"_v.npy"),np.load(cv+"_t.npy")
    seed_all(42+k); sc=torch.cuda.amp.GradScaler(enabled=USE_SCALER); model=build_model()
    tre={kk:[vv[i] for i in tr] for kk,vv in enc_all.items()}; vae={kk:[vv[i] for i in va] for kk,vv in enc_all.items()}
    trL=DataLoader(DS(tre,list(y[tr])),batch_size=BATCH,shuffle=True,collate_fn=coll)
    vaL=DataLoader(DS(vae),batch_size=BATCH*2,collate_fn=coll); teL=DataLoader(test_ds,batch_size=BATCH*2,collate_fn=coll)
    spw=(y[tr]==0).sum()/max((y[tr]==1).sum(),1)
    lossf=torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0,float(spw)],device=DEVICE))
    opt=AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.01)
    steps=(len(trL)//ACCUM)*EPOCHS; sch=get_linear_schedule_with_warmup(opt,int(.05*steps),steps)
    best=-1; bv=bt=None
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad(); t0=time.time()
        for bi,b in enumerate(trL):
            lab=b.pop("labels").to(DEVICE); b={kk:v.to(DEVICE) for kk,v in b.items()}
            with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
                loss=lossf(model(**b).logits,lab)/ACCUM
            sc.scale(loss).backward()
            if (bi+1)%ACCUM==0:
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
                sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
        vp=infer(model,vaL); a=roc_auc_score(y[va],vp); print(f"  f{k} ep{ep} valAUC={a:.4f} ({time.time()-t0:.0f}s) VRAM {vram()}")
        if a>best: best,bv,bt=a,vp,infer(model,teL)
    np.save(cv+"_v.npy",bv); np.save(cv+"_t.npy",bt); del model; gc.collect(); torch.cuda.empty_cache()
    return bv,bt
oof=np.zeros(len(y)); pred=np.zeros(len(test))
for k,(tr,va) in enumerate(FOLDS):
    print(f"=== fold {k} ===")
    bv,bt=train_fold(k,tr,va); oof[va]=bv; pred+=bt/N_FOLDS
print(f"\\nQLoRA OOF AUC={roc_auc_score(y,oof):.4f}")''')

md("## 3. 評価 + 提出")
code('''from sklearn.metrics import f1_score, average_precision_score
b=(0,.5)
for t in np.linspace(.05,.95,181):
    s=f1_score(y,(oof>=t).astype(int))
    if s>b[0]: b=(s,t)
print(f"QLoRA OOF: AUC={roc_auc_score(y,oof):.4f} PR-AUC={average_precision_score(y,oof):.4f} bestF1={b[0]:.4f} @thr={b[1]:.3f}")
pd.DataFrame({"label":np.where(pred>=b[1],"TRUE","FALSE")}).to_csv("submission_qlora.csv",index=False)
pd.DataFrame({"id":np.arange(1,len(pred)+1),"prob_TRUE":pred.round(6)}).to_csv("qlora_probs.csv",index=False)
from google.colab import files
files.download("submission_qlora.csv"); files.download("qlora_probs.csv")
print("→ submission_qlora.csv 提出。qlora_probs.csv は既存ベストとブレンド用。")''')

md("""## メモ / 読み方
- **OOF bestF1 が 0.97+** → QLoRA分類器が当たり。`EPOCHS`増/`Qwen2.5-14B`(4bit,batch2)/seed平均でさらに上へ。
- **0.96前後** → 既存ppl/エンコーダ版とブレンド（多様性で上振れ）。
- T4で **VRAMが~15GB以下**なら合格。OOMなら `BATCH=2` or `MAX_LEN=192`。
- 4bit-QLoRA＝重みは4bitで読むだけ→T4(16GB)に収まる。API/外部データ不使用＝ルール準拠。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_qlora14b_t4.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
