# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_t4.ipynb — T4(16GB)準拠。Qwen2.5-14B(4bit) perplexity 中心。"""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# BitGrit AI免疫 — T4(16GB)準拠版 / Qwen2.5-14B(4bit) perplexity 中心

**コンペ制約に準拠**: VRAM≤16GB(T4) / RAM≤32GB / API禁止 / 外部データ禁止 / 事前学習モデルOK。
- **コア**: Qwen2.5-14B を **4bit量子化(推論のみ)** で perplexity 算出（重み~8GB→16GBに収まる）
- **補助**: T4で微調整できるエンコーダ(DeBERTa-v3-large / ModernBERT-large)＋構造特徴38 をスタック
- 段階ごとにGPUを解放 → **ピークVRAMは常に1モデル分**。fp16(T4はbf16非対応を自動判定)。

## 使い方
1. ランタイム→**T4 GPU**(本番はT4で検証されるため**T4で動作確認推奨**) 2. 上から実行→Driveマウント→2 jsonl アップ
3. 末尾で `submission.csv` 生成。⏱ T4で 14B-ppl ~40-60分＋エンコーダ ~1-2時間。Driveキャッシュで再開可。""")

md("## ⚙ CONFIG")
code('''PPL_MODEL  = "Qwen/Qwen2.5-14B"   # 4bitで推論。重い/OOM時は "Qwen/Qwen2.5-7B" に自動縮退
PPL_BATCH  = 1                     # 14B-4bitはbatch1がT4安全
PPL_MAXLEN = 192
USE_ENCODERS = True                # T4可エンコーダもスタックに加える(精度↑)
ENCODERS   = ["microsoft/deberta-v3-large", "answerdotai/ModernBERT-large"]
N_FOLDS    = 5
EPOCHS     = 3
ENC_BATCH  = 8                     # T4安全(fp16+勾配ckpt)
ENC_ACCUM  = 2
ENC_MAXLEN = 192
LR_LARGE   = 1e-5
USE_DRIVE  = True
print("T4-config:", PPL_MODEL, "encoders" , ENCODERS if USE_ENCODERS else "off")''')

md("## 0. セットアップ")
code('''!pip -q install -U transformers accelerate bitsandbytes lightgbm sentencepiece 2>/dev/null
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
USE_SCALER=(DEVICE=="cuda") and (not USE_BF16)               # fp16はGradScaler必要
if DEVICE=="cuda": torch.backends.cuda.matmul.allow_tf32=True
def vram():
    return f"{torch.cuda.memory_allocated()/1e9:.1f}/{torch.cuda.get_device_properties(0).total_memory/1e9:.0f}GB" if DEVICE=="cuda" else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE=="cuda" else "", "| precision:", "bf16" if USE_BF16 else "fp16")''')

md("## 1. データ + Driveキャッシュ")
code('''if USE_DRIVE:
    from google.colab import drive; drive.mount("/content/drive")
    SAVE_DIR="/content/drive/MyDrive/bitgrit_t4"
else: SAVE_DIR="/content/bitgrit_t4"
os.makedirs(SAVE_DIR, exist_ok=True)
from google.colab import files
up=files.upload()
for n,c in up.items(): open(n,"wb").write(c)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
train=load_jsonl("train_labeled_comp.jsonl"); test=load_jsonl("test_labeled_comp.jsonl")
y=(train["label"]=="TRUE").astype(int).values
from sklearn.model_selection import StratifiedKFold
skf=StratifiedKFold(N_FOLDS,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
OOF,PRED={},{}
print("train",train.shape,"test",test.shape,"pos=%.3f"%y.mean())''')

md("## 2. 構造特徴(38)")
code('''import re
from collections import Counter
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
print("structural",Xs_tr.shape)''')

md("## 3. ★コア: Qwen2.5-14B(4bit) パープレキシティ")
code('''from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
def load_ppl(name):
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=AMP_DTYPE,bnb_4bit_use_double_quant=True)
    tk=AutoTokenizer.from_pretrained(name)
    if tk.pad_token is None: tk.pad_token=tk.eos_token
    m=AutoModelForCausalLM.from_pretrained(name,quantization_config=bnb,device_map={"":0}).eval()
    return tk,m
tag=PPL_MODEL.split("/")[-1]
ptr=f"{SAVE_DIR}/ppl_{tag}_tr.npy"; pte=f"{SAVE_DIR}/ppl_{tag}_te.npy"
if os.path.exists(ptr) and os.path.exists(pte):
    Ptr=np.load(ptr); Pte=np.load(pte); print("cached ppl",Ptr.shape)
else:
    try: tok,lm=load_ppl(PPL_MODEL)
    except Exception as e:
        print("14B読込失敗→Qwen2.5-7Bに縮退:",repr(e)[:120]); PPL_MODEL="Qwen/Qwen2.5-7B"; tok,lm=load_ppl(PPL_MODEL)
    print("ppl model loaded. VRAM", vram())
    @torch.no_grad()
    def ppl_feats(texts,bs=PPL_BATCH,max_len=PPL_MAXLEN):
        out=[]
        for i in range(0,len(texts),bs):
            enc=tok(texts[i:i+bs],return_tensors="pt",truncation=True,max_length=max_len,padding=True)
            ids=enc["input_ids"].to(DEVICE); att=enc["attention_mask"].to(DEVICE)
            logits=lm(input_ids=ids,attention_mask=att).logits[:,:-1]
            tgt=ids[:,1:]; logp=torch.log_softmax(logits.float(),-1)
            ll=logp.gather(-1,tgt.unsqueeze(-1)).squeeze(-1); nll=-ll; mask=att[:,1:].bool()
            for b in range(nll.size(0)):
                v=nll[b][mask[b]].float().cpu().numpy()
                if len(v)==0: v=np.array([0.0])
                m=float(v.mean()); h=v[:max(1,len(v)//2)]; t2=v[max(1,len(v)//2):]
                out.append([m,float(np.exp(min(m,20))),float(v.max()),float(v.min()),float(v.std()),
                            float((v>6).mean()),float((v>10).mean()),float(np.median(v)),
                            float(t2.mean()-h.mean()),float(v[-1])])
            del logits,logp
            if (i//bs)%200==0: print(f"  {i}/{len(texts)} VRAM {vram()}")
        return np.array(out,dtype=np.float32)
    t0=time.time(); Ptr=ppl_feats(train["text"].tolist()); Pte=ppl_feats(test["text"].tolist())
    np.save(ptr,Ptr); np.save(pte,Pte); print("ppl",Ptr.shape,"in %.0fs"%(time.time()-t0))
    del lm; gc.collect(); torch.cuda.empty_cache(); print("freed. VRAM", vram())
# 即診断
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score
import lightgbm as lgb
def quickcv(X,nm):
    g=lgb.LGBMClassifier(n_estimators=500,learning_rate=0.03,num_leaves=31,subsample=0.8,
        colsample_bytree=0.7,random_state=42,n_jobs=-1,verbose=-1,scale_pos_weight=(y==0).sum()/(y==1).sum())
    p=cross_val_predict(g,X,y,cv=skf,method="predict_proba")[:,1]
    print(f"  {nm:18} AUC={roc_auc_score(y,p):.4f} bestF1={max(f1_score(y,(p>=t).astype(int)) for t in np.linspace(.1,.9,81)):.4f}")
    return p
print("=== ppl診断 ===")
oof_sp=quickcv(np.hstack([Xs_tr,Ptr]),"ppl+structural")
OOF["lgb_structppl"]=oof_sp''')

md("## 4. 補助: T4で微調整できるエンコーダ (fp16＋勾配ckpt, ≤16GB)")
code('''if USE_ENCODERS:
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import AdamW
    class DS(Dataset):
        def __init__(s,enc,lab=None): s.enc=enc; s.lab=lab
        def __len__(s): return len(s.enc["input_ids"])
        def __getitem__(s,i):
            d={k:torch.tensor(v[i]) for k,v in s.enc.items()}
            if s.lab is not None: d["labels"]=torch.tensor(int(s.lab[i]))
            return d
    tr_txt=train["text"].tolist(); te_txt=test["text"].tolist()
    def train_enc(model_name):
        cap=f"{SAVE_DIR}/enc_{model_name.split('/')[-1].replace('-','_')}"
        oof=np.zeros(len(y)); pred=np.zeros(len(test))
        tok=AutoTokenizer.from_pretrained(model_name); coll=DataCollatorWithPadding(tok)
        ea=tok(tr_txt,truncation=True,max_length=ENC_MAXLEN); et=tok(te_txt,truncation=True,max_length=ENC_MAXLEN)
        teL=DataLoader(DS(et),batch_size=ENC_BATCH*2,collate_fn=coll)
        for k,(tr,va) in enumerate(FOLDS):
            cv=f"{cap}_f{k}"
            if os.path.exists(cv+"_v.npy"):
                oof[va]=np.load(cv+"_v.npy"); pred+=np.load(cv+"_t.npy")/N_FOLDS; print(f"  [cache] {model_name.split('/')[-1]} f{k}"); continue
            seed_all(42+k); sc=torch.cuda.amp.GradScaler(enabled=USE_SCALER)
            m=AutoModelForSequenceClassification.from_pretrained(model_name,num_labels=2).to(DEVICE)
            m.config.use_cache=False; m.gradient_checkpointing_enable()
            tre={kk:[vv[i] for i in tr] for kk,vv in ea.items()}; vae={kk:[vv[i] for i in va] for kk,vv in ea.items()}
            trL=DataLoader(DS(tre,list(y[tr])),batch_size=ENC_BATCH,shuffle=True,collate_fn=coll)
            vaL=DataLoader(DS(vae),batch_size=ENC_BATCH*2,collate_fn=coll)
            spw=(y[tr]==0).sum()/max((y[tr]==1).sum(),1)
            lossf=torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0,float(spw)],device=DEVICE))
            opt=AdamW(m.parameters(),lr=LR_LARGE,weight_decay=0.01)
            steps=(len(trL)//ENC_ACCUM)*EPOCHS; sch=get_linear_schedule_with_warmup(opt,int(.06*steps),steps)
            def infer(loader):
                m.eval(); o=[]
                with torch.no_grad():
                    for b in loader:
                        b={kk:v.to(DEVICE) for kk,v in b.items() if kk!="labels"}
                        with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")): lo=m(**b).logits
                        o.append(torch.softmax(lo.float(),-1)[:,1].cpu().numpy())
                return np.concatenate(o)
            best=-1; bv=bt=None
            for ep in range(EPOCHS):
                m.train(); opt.zero_grad()
                for bi,b in enumerate(trL):
                    lab=b.pop("labels").to(DEVICE); b={kk:v.to(DEVICE) for kk,v in b.items()}
                    with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")): loss=lossf(m(**b).logits,lab)/ENC_ACCUM
                    sc.scale(loss).backward()
                    if (bi+1)%ENC_ACCUM==0:
                        sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
                vp=infer(vaL); a=roc_auc_score(y[va],vp); print(f"  {model_name.split('/')[-1]} f{k} ep{ep} AUC={a:.4f} VRAM {vram()}")
                if a>best: best,bv,bt=a,vp,infer(teL)
            np.save(cv+"_v.npy",bv); np.save(cv+"_t.npy",bt); oof[va]=bv; pred+=bt/N_FOLDS
            del m; gc.collect(); torch.cuda.empty_cache()
        return oof,pred
    for mn in ENCODERS:
        tagn="enc_"+mn.split("/")[-1].replace("-","_")
        print(f"=== {mn} ===")
        try:
            o,p=train_enc(mn); OOF[tagn]=o; PRED[tagn]=p; print(f"  {tagn} AUC={roc_auc_score(y,o):.4f}")
        except Exception as e: print(f"  [skip] {mn}: {repr(e)[:160]}")
else: print("encoders off")''')

md("## 5. スタッキング + 提出（全てCPU・≤32GB RAM）")
code('''from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from sklearn.metrics import f1_score, average_precision_score
# lgb_structppl の test予測も用意
g=lgb.LGBMClassifier(n_estimators=700,learning_rate=0.025,num_leaves=31,subsample=0.8,colsample_bytree=0.7,
    reg_lambda=2.0,random_state=42,n_jobs=-1,verbose=-1,scale_pos_weight=(y==0).sum()/(y==1).sum())
pr=np.zeros(len(test))
for tr,va in FOLDS:
    g.fit(np.hstack([Xs_tr,Ptr])[tr],y[tr]); pr+=g.predict_proba(np.hstack([Xs_te,Pte]))[:,1]/N_FOLDS
PRED["lgb_structppl"]=pr
names=list(OOF.keys()); Mo=np.column_stack([OOF[n] for n in names]); Mp=np.column_stack([PRED[n] for n in names])
def bestf1(o): return max(f1_score(y,(o>=t).astype(int)) for t in np.linspace(.05,.95,181))
if Mo.shape[1]==1:
    meta_oof=Mo[:,0]; test_prob=Mp[:,0]
else:
    mo=np.zeros(len(y))
    for tr,va in skf.split(Mo,y): mo[va]=LogisticRegression(C=1.0,max_iter=3000).fit(Mo[tr],y[tr]).predict_proba(Mo[va])[:,1]
    tp=LogisticRegression(C=1.0,max_iter=3000).fit(Mo,y).predict_proba(Mp)[:,1]
    rk=np.mean([rankdata(Mo[:,i])/len(y) for i in range(Mo.shape[1])],0); rkt=np.mean([rankdata(Mp[:,i])/len(Mp) for i in range(Mp.shape[1])],0)
    cand={"logreg":(mo,tp),"rank":(rk,rkt)}; bestk=max(cand,key=lambda k:bestf1(cand[k][0]))
    print("stack F1:",{k:round(bestf1(v[0]),4) for k,v in cand.items()},"→",bestk)
    meta_oof,test_prob=cand[bestk]
print("base AUC:",{n:round(roc_auc_score(y,OOF[n]),4) for n in names})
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

md("""## メモ（T4準拠）
- **全工程16GB以内**: 14Bは4bit＋batch1で推論のみ→約9-11GB。エンコーダはfp16＋勾配ckpt＋batch8→約10-12GB。段階ごとに解放。
- 14BがT4でOOMする場合は自動で **Qwen2.5-7B(4bit)** に縮退。さらに不安なら CONFIG で `PPL_MODEL="Qwen/Qwen2.5-7B"`。
- API・外部データ不使用、事前学習モデルのみ＝**ルール準拠**。fold毎キャッシュで中断再開可。
- 提出は `submission.csv`。`PPL_MODEL`/`ENCODERS`/`EPOCHS` で精度↔時間を調整。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_t4.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
