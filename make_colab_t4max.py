# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_t4max.ipynb — T4準拠MAX: QLoRA-14B新規 + 既存キャッシュ(7B/encoders/ppl)を全スタック."""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# T4-MAX — QLoRA-14B ＋ 全キャッシュ統合スタック（ルール準拠で新ベスト更新を狙う）

QLoRA-7B単体で **0.9675（T4準拠の新ベスト）**。これを伸ばす:
1. **QLoRA を Qwen2.5-14B(4bit) に昇格**（新規学習はこれだけ。batch2+accum8でT4の16GBに収まる）
2. **既存Driveキャッシュを全て再利用**: QLoRA-7B(`bitgrit_qlora`)・エンコーダ2種＋ppl(`bitgrit_t4`)
3. 全コンポーネント（同一fold）を**メタスタッキング** → F1最適閾値 → `submission.csv`

## 使い方
1. ランタイム→**T4 か A100**（A100なら速い。VRAM使用~15GB以下ならT4合格） 2. 上から実行→Driveマウント→2 jsonl アップ
⏱ 新規は14Bのみ: T4 ≈5-8h / A100 ≈2-3h。fold毎キャッシュで中断再開可。""")

md("## ⚙ CONFIG")
code('''QL14_MODEL = "Qwen/Qwen2.5-14B"
N_FOLDS=5; EPOCHS=2; MAX_LEN=256
BATCH=2; ACCUM=8                  # 14B-4bitのT4安全設定(実効batch16)
LR=1e-4; LORA_R=16
LORA_TARGETS=["q_proj","k_proj","v_proj","o_proj"]
USE_QL7_CACHE  = True   # 既存 QLoRA-7B (MyDrive/bitgrit_qlora) を再利用
USE_T4_CACHE   = True   # 既存 エンコーダ+ppl (MyDrive/bitgrit_t4) を再利用
print("T4MAX:", QL14_MODEL)''')

md("## 0. セットアップ")
code('''!pip -q install -U transformers peft accelerate bitsandbytes lightgbm sentencepiece 2>/dev/null
print("ok")''')
code('''import os, json, time, random, gc, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
seed_all()
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
USE_BF16=DEVICE=="cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE=torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER=(DEVICE=="cuda") and (not USE_BF16)
if DEVICE=="cuda": torch.backends.cuda.matmul.allow_tf32=True
def vram(): return f"{torch.cuda.memory_allocated()/1e9:.1f}/{torch.cuda.get_device_properties(0).total_memory/1e9:.0f}GB" if DEVICE=="cuda" else "cpu"
print("device:", DEVICE, "| precision:", "bf16" if USE_BF16 else "fp16")''')

md("## 1. データ + Drive（既存キャッシュも参照）")
code('''from google.colab import drive; drive.mount("/content/drive")
QL_DIR="/content/drive/MyDrive/bitgrit_qlora"   # 7B fold cache: ql_f{k}_v/_t.npy
T4_DIR="/content/drive/MyDrive/bitgrit_t4"      # ppl_*_tr/te.npy, enc_*_f{k}_v/_t.npy
MAX_DIR="/content/drive/MyDrive/bitgrit_t4max"; os.makedirs(MAX_DIR, exist_ok=True)
from google.colab import files
up=files.upload()
for n,c in up.items(): open(n,"wb").write(c)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
train=load_jsonl("train_labeled_comp.jsonl"); test=load_jsonl("test_labeled_comp.jsonl")
y=(train["label"]=="TRUE").astype(int).values
from sklearn.model_selection import StratifiedKFold
skf=StratifiedKFold(N_FOLDS,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
OOF,PRED={},{}
print("train",train.shape,"test",test.shape)''')

md("## 2. 既存キャッシュの取り込み（QLoRA-7B / エンコーダ / ppl+構造）")
code('''import re
from collections import Counter
from sklearn.metrics import roc_auc_score
# --- 構造特徴(38) ---
WORD=re.compile(r"\\b\\w+\\b",re.UNICODE); SENT=re.compile(r"[.!?]+")
CAMEL=re.compile(r"[a-z][A-Z]"); REP=re.compile(r"(.)\\1\\1")
EMOJI=re.compile("[\\U0001F000-\\U0001FAFF\\U00002600-\\U000027BF]"); URL=re.compile(r"https?://|www\\.")
STOP=set("a an the and or but if of to in on at by for with from into is are was were be been have has had do does did this that these those i you he she it we they not no so as can will just".split())
def feat_one(t):
    n=len(t); w=WORD.findall(t); nw=len(w); wl=[len(x) for x in w] or [0]; lw=[x.lower() for x in w]
    na=sum(c.isalpha() for c in t) or 1; dc=max(n,1); dw=max(nw,1)
    cc=Counter(lw); hap=sum(1 for _,k in cc.items() if k==1)
    bg=list(zip(lw,lw[1:])); bgr=(len(bg)-len(set(bg)))/max(len(bg),1); ns=max(len(SENT.findall(t)),1)
    return [n,nw,np.mean(wl),np.max(wl),np.std(wl),np.mean([l>10 for l in wl]),len(set(lw))/dw,hap/dw,bgr,
            n/dw,sum(c.isupper() for c in t)/dc,sum(c.isupper() for c in t)/na,sum(c.isdigit() for c in t)/dc,
            sum((not c.isalnum() and not c.isspace()) for c in t)/dc,sum(c.isspace() for c in t)/dc,
            sum(x in STOP for x in lw)/dw,ns,nw/ns,t.count("?"),t.count("!"),t.count(","),t.count("."),
            t.count(":")+t.count(";"),t.count('"')+t.count("'"),t.count("(")+t.count(")"),t.count("-"),
            t.count("\\n"),len(EMOJI.findall(t)),sum(ord(c)>127 for c in t),int(bool(URL.search(t))),
            len(CAMEL.findall(t)),len(REP.findall(t)),sum(x[:1].isupper() for x in w),
            int(bool(w) and w[0][:1].isupper()),int(t.strip()[-1:] in ".!?") if t.strip() else 0,
            t.count("?")/dw,sum((not c.isalnum() and not c.isspace()) for c in t)/dw,t.count("  ")]
Xs_tr=np.array([feat_one(t) for t in train["text"]],dtype=np.float32)
Xs_te=np.array([feat_one(t) for t in test["text"]],dtype=np.float32)
# --- 1) QLoRA-7B fold cache ---
if USE_QL7_CACHE and all(os.path.exists(f"{QL_DIR}/ql_f{k}_v.npy") for k in range(N_FOLDS)):
    o=np.zeros(len(y)); p=np.zeros(len(test))
    for k,(tr,va) in enumerate(FOLDS):
        o[va]=np.load(f"{QL_DIR}/ql_f{k}_v.npy"); p+=np.load(f"{QL_DIR}/ql_f{k}_t.npy")/N_FOLDS
    OOF["qlora7b"]=o; PRED["qlora7b"]=p; print(f"[+] qlora7b from cache AUC={roc_auc_score(y,o):.4f}")
# --- 2) エンコーダ fold cache ---
if USE_T4_CACHE:
    for nm in ["deberta_v3_large","ModernBERT_large"]:
        cap=f"{T4_DIR}/enc_{nm}"
        if all(os.path.exists(f"{cap}_f{k}_v.npy") for k in range(N_FOLDS)):
            o=np.zeros(len(y)); p=np.zeros(len(test))
            for k,(tr,va) in enumerate(FOLDS):
                o[va]=np.load(f"{cap}_f{k}_v.npy"); p+=np.load(f"{cap}_f{k}_t.npy")/N_FOLDS
            OOF["enc_"+nm]=o; PRED["enc_"+nm]=p; print(f"[+] enc_{nm} from cache AUC={roc_auc_score(y,o):.4f}")
# --- 3) ppl(14B) + 構造 → LGBM ---
import lightgbm as lgb
pplf=[f for f in (os.listdir(T4_DIR) if os.path.exists(T4_DIR) else []) if f.startswith("ppl_") and f.endswith("_tr.npy")]
if USE_T4_CACHE and pplf:
    tagp=pplf[0][4:-7]
    Ptr=np.load(f"{T4_DIR}/ppl_{tagp}_tr.npy"); Pte=np.load(f"{T4_DIR}/ppl_{tagp}_te.npy")
    Xp_tr=np.hstack([Xs_tr,Ptr]); Xp_te=np.hstack([Xs_te,Pte])
    o=np.zeros(len(y)); p=np.zeros(len(test))
    for tr,va in FOLDS:
        g=lgb.LGBMClassifier(n_estimators=700,learning_rate=0.025,num_leaves=31,subsample=0.8,colsample_bytree=0.7,
            reg_lambda=2.0,random_state=42,n_jobs=-1,verbose=-1,scale_pos_weight=(y[tr]==0).sum()/(y[tr]==1).sum())
        g.fit(Xp_tr[tr],y[tr]); o[va]=g.predict_proba(Xp_tr[va])[:,1]; p+=g.predict_proba(Xp_te)[:,1]/N_FOLDS
    OOF["lgb_structppl"]=o; PRED["lgb_structppl"]=p; print(f"[+] lgb_structppl({tagp}) AUC={roc_auc_score(y,o):.4f}")
print("components:", list(OOF.keys()))''')

md("## 3. ★新規: QLoRA Qwen2.5-14B(4bit) — T4はbatch2/accum8")
code('''from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
tok=AutoTokenizer.from_pretrained(QL14_MODEL)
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
def build14():
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=AMP_DTYPE,bnb_4bit_use_double_quant=True)
    m=AutoModelForSequenceClassification.from_pretrained(QL14_MODEL,num_labels=2,
        quantization_config=bnb,device_map={"":0})
    m.config.pad_token_id=tok.pad_token_id; m.config.use_cache=False
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    m=get_peft_model(m,LoraConfig(task_type="SEQ_CLS",r=LORA_R,lora_alpha=2*LORA_R,
        lora_dropout=0.05,target_modules=LORA_TARGETS))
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
oof14=np.zeros(len(y)); pred14=np.zeros(len(test))
for k,(tr,va) in enumerate(FOLDS):
    cv=f"{MAX_DIR}/ql14_f{k}"
    if os.path.exists(cv+"_v.npy"):
        oof14[va]=np.load(cv+"_v.npy"); pred14+=np.load(cv+"_t.npy")/N_FOLDS; print(f"  [cache] 14B f{k}"); continue
    seed_all(42+k); sc=torch.cuda.amp.GradScaler(enabled=USE_SCALER); model=build14()
    tre={kk:[vv[i] for i in tr] for kk,vv in enc_all.items()}; vae={kk:[vv[i] for i in va] for kk,vv in enc_all.items()}
    trL=DataLoader(DS(tre,list(y[tr])),batch_size=BATCH,shuffle=True,collate_fn=coll)
    vaL=DataLoader(DS(vae),batch_size=BATCH*4,collate_fn=coll); teL=DataLoader(test_ds,batch_size=BATCH*4,collate_fn=coll)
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
        vp=infer(model,vaL); a=roc_auc_score(y[va],vp)
        print(f"  14B f{k} ep{ep} valAUC={a:.4f} ({time.time()-t0:.0f}s) VRAM {vram()}")
        if a>best: best,bv,bt=a,vp,infer(model,teL)
    np.save(cv+"_v.npy",bv); np.save(cv+"_t.npy",bt)
    oof14[va]=bv; pred14+=bt/N_FOLDS
    del model; gc.collect(); torch.cuda.empty_cache()
OOF["qlora14b"]=oof14; PRED["qlora14b"]=pred14
print(f"qlora14b OOF AUC={roc_auc_score(y,oof14):.4f}")''')

md("## 4. メタスタッキング + 提出")
code('''from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from sklearn.metrics import f1_score, average_precision_score
names=list(OOF.keys()); Mo=np.column_stack([OOF[n] for n in names]); Mp=np.column_stack([PRED[n] for n in names])
def bestf1(o): return max(f1_score(y,(o>=t).astype(int)) for t in np.linspace(.05,.95,181))
print("components:",{n:round(roc_auc_score(y,OOF[n]),4) for n in names})
mo=np.zeros(len(y))
for tr,va in skf.split(Mo,y): mo[va]=LogisticRegression(C=1.0,max_iter=3000).fit(Mo[tr],y[tr]).predict_proba(Mo[va])[:,1]
tp=LogisticRegression(C=1.0,max_iter=3000).fit(Mo,y).predict_proba(Mp)[:,1]
rk=np.mean([rankdata(Mo[:,i])/len(y) for i in range(Mo.shape[1])],0); rkt=np.mean([rankdata(Mp[:,i])/len(Mp) for i in range(Mp.shape[1])],0)
cand={"logreg":(mo,tp),"rank":(rk,rkt)}
bestk=max(cand,key=lambda k:bestf1(cand[k][0]))
print("stack F1:",{k:round(bestf1(v[0]),4) for k,v in cand.items()},"→",bestk)
meta_oof,test_prob=cand[bestk]
print(f"[stack] AUC={roc_auc_score(y,meta_oof):.4f} PR-AUC={average_precision_score(y,meta_oof):.4f} bestF1={bestf1(meta_oof):.4f}")
b=(0,.5)
for t in np.linspace(.05,.95,181):
    s=f1_score(y,(meta_oof>=t).astype(int))
    if s>b[0]: b=(s,t)
per=[]
for _,va in skf.split(meta_oof.reshape(-1,1),y):
    bb=(0,.5)
    for t in np.linspace(.05,.95,181):
        s=f1_score(y[va],(meta_oof[va]>=t).astype(int))
        if s>bb[0]: bb=(s,t)
    per.append(bb[1])
THR=float(np.mean(per)) if abs(f1_score(y,(meta_oof>=np.mean(per)).astype(int))-b[0])<0.003 else b[1]
sub=pd.DataFrame({"label":np.where(test_prob>=THR,"TRUE","FALSE")}); sub.to_csv("submission.csv",index=False)
pd.DataFrame({"id":np.arange(1,len(test_prob)+1),"prob_TRUE":test_prob.round(6)}).to_csv("test_probabilities.csv",index=False)
print(f"submission.csv thr={THR:.3f} TRUE={int(sub.label.eq('TRUE').sum())}/{len(sub)}")
from google.colab import files
files.download("submission.csv"); files.download("test_probabilities.csv")''')

md("""## メモ
- **新規学習は QLoRA-14B のみ**（7B/エンコーダ/pplは既存Driveキャッシュを同一foldで再利用）。
- 14B-4bit: batch2+accum8+勾配ckpt → T4の16GB内（VRAM表示で確認）。OOMなら `BATCH=1, ACCUM=16` か `MAX_LEN=192`。
- さらに上: `EPOCHS=3` / 14Bを2seed / 7Bを`EPOCHS=3`で再学習(別キャッシュ名で)。
- すべて事前学習モデルのみ・API/外部データ不使用＝ルール準拠。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_t4max.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
