# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_a100_max.ipynb — MAX-score Colab notebook (A100, F1).

Run:  python make_colab_a100_max.py  ->  bitgrit_colab_a100_max.ipynb
"""
import json
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# BitGrit「AI免疫システム」 — A100 FGM版 (敵対的学習で底上げ)

危険発話検出（TRUE/FALSE, 指標=F1）。0.9656のFINAL構成に **FGM敵対的学習** を追加（モデルは足さず質を上げる）:
- **FGM (Fast Gradient Method)**: 学習中に埋め込みを勾配方向へ微小摂動 → ノイズの多いラベルに頑健化（NLP競技の定番, +0.2〜0.5%実績）
1. Transformer **7種**: DeBERTa-v2-xlarge / v3-large / RoBERTa-large / ELECTRA-large / ModernBERT-large / v3-base / RoBERTa-base、各 **2 seed × 5-fold × 4 epoch**（FGMで実質2倍重いのでseedは2に）
2. **Qwen2.5-1.5B パープレキシティ**（最重要シグナルを現代LLMに格上げ。失敗時はgpt2-largeに自動フォールバック）＋ 38構造特徴 → LightGBM
3. MiniLM 文埋め込み
4. **擬似ラベリングを large+base に適用**
5. スタッキング: **LogReg / rank平均 / F1直接最適化ヒルクライム の3候補から OOF-F1最良を自動採用**
6. **F1最適閾値**を per-fold 平均で頑健化 → `submission.csv`
7. **GPU自動最適化**: A100/H100で bf16＋大batch＋TF32

## 使い方
1. ランタイム → **A100 GPU**
2. 上から実行 → `train/test` の2 jsonl をアップロード（Driveマウント承認）
3. 末尾で `submission.csv`（F1最適）を生成・ダウンロード → BitGritへ

⏱ FGMは**ゼロから全モデル再学習**（FGM版は別キャッシュ `bitgrit_cache_fgm`）。A100で**概算8〜12時間**。
切断しても再実行で続行。短縮: `SEEDS=[42]` / `EPOCHS=3` / large系を減らす。
※ FGMで悪化した場合に備え、**0.9656は必ず保持**。最後にFINALとブレンドも有効。""")

md("## ⚙ CONFIG")
code('''# ====== A100 FGM設定（敵対的学習）======
N_FOLDS   = 5
SEEDS     = [42, 1]             # FGMは1ステップ2回backward＝実質2倍重い→seedは2に
PPL_MODEL = "Qwen/Qwen2.5-1.5B" # 失敗時はgpt2-largeに自動フォールバック
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EPOCHS    = 4
USE_FGM   = True                # 敵対的学習ON（bf16のA100で有効。fp16時は自動でOFF）
FGM_EPS   = 0.5                 # 摂動の大きさ

MODEL_LIST = [
    "microsoft/deberta-v2-xlarge",
    "microsoft/deberta-v3-large",
    "roberta-large",
    "google/electra-large-discriminator",
    "answerdotai/ModernBERT-large",         # ← 追加（最新エンコーダ。別系統で多様性UP）
    "microsoft/deberta-v3-base",
    "roberta-base",
]
MODEL_CFG = {
    "default":                            dict(max_len=192, batch=16, accum=1, epochs=EPOCHS, lr=2e-5),
    "microsoft/deberta-v2-xlarge":        dict(max_len=192, batch=8,  accum=2, epochs=EPOCHS, lr=8e-6),
    "microsoft/deberta-v3-large":         dict(max_len=192, batch=16, accum=1, epochs=EPOCHS, lr=1e-5),
    "roberta-large":                      dict(max_len=192, batch=16, accum=1, epochs=EPOCHS, lr=1e-5),
    "google/electra-large-discriminator": dict(max_len=192, batch=16, accum=1, epochs=EPOCHS, lr=1e-5),
    "answerdotai/ModernBERT-large":       dict(max_len=192, batch=16, accum=1, epochs=EPOCHS, lr=1e-5),
}

# 擬似ラベリング（large+base に適用）
USE_PSEUDO    = True
PSEUDO_HI     = 0.97
PSEUDO_LO     = 0.03
PSEUDO_MODELS = ["microsoft/deberta-v3-large", "microsoft/deberta-v3-base"]

USE_DRIVE = True     # foldごとにDriveキャッシュ→中断・再開対応
AUTO_TUNE = True     # GPUのVRAMでbatch/precisionを自動最適化

print(f"A100-FGM | seeds={len(SEEDS)} models={len(MODEL_LIST)} epochs={EPOCHS} FGM={USE_FGM} eps={FGM_EPS}")
print("⚠ FGM版は別キャッシュ(bitgrit_cache_fgm)でゼロから全学習。A100で約8〜12時間。")
print("0.9656(FINAL)は必ず保持。FGMが効かなければFINALとブレンドして使う。")''')

md("## 0. セットアップ")
code('''!pip -q install -U transformers sentence-transformers lightgbm sentencepiece accelerate 2>/dev/null
print("install done")''')

code('''import os, json, time, random, warnings, gc
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
seed_all()
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE=="cuda" else "cpu"
GPU_VRAM = torch.cuda.get_device_properties(0).total_memory/1e9 if DEVICE=="cuda" else 0
USE_BF16 = DEVICE=="cuda" and torch.cuda.is_bf16_supported()      # A100/H100/L4 -> bf16
if DEVICE=="cuda":
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
AMP_DTYPE  = torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER = (DEVICE=="cuda") and (not USE_BF16)                  # fp16のみGradScaler必要
print(f"device={DEVICE} | GPU={GPU_NAME} | VRAM={GPU_VRAM:.0f}GB | precision={'bf16' if USE_BF16 else ('fp16' if DEVICE=='cuda' else 'fp32')}")
if DEVICE!="cuda": print("⚠ ランタイムをA100 GPUにしてください")

# VRAMに応じてbatch/accum/max_lenを自動調整
if AUTO_TUNE and DEVICE=="cuda":
    if   GPU_VRAM>=70: bb,bl,ml,ac = 48,32,192,1     # H100 / A100-80GB
    elif GPU_VRAM>=39: bb,bl,ml,ac = 32,16,192,1     # A100-40GB
    elif GPU_VRAM>=22: bb,bl,ml,ac = 24,12,192,1     # L4 24GB
    else:              bb,bl,ml,ac = 16, 8,160,2     # T4 16GB (OOM回避)
    for kk,vv in MODEL_CFG.items():
        if "xlarge" in kk:  vv.update(batch=max(4,bl//2), accum=max(2,ac), max_len=ml)
        elif "large" in kk: vv.update(batch=bl, accum=ac, max_len=ml)
        elif kk=="default": vv.update(batch=bb, accum=1)
    print("auto-tuned:", {kk:(vv["batch"],vv["accum"],vv["max_len"]) for kk,vv in MODEL_CFG.items()})''')

md("## 1. データ")
code('''from google.colab import files
print("train_labeled_comp.jsonl と test_labeled_comp.jsonl を選択...")
up = files.upload()
for n,c in up.items():
    open(n,"wb").write(c)

def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
train = load_jsonl("train_labeled_comp.jsonl"); test = load_jsonl("test_labeled_comp.jsonl")
y = (train["label"]=="TRUE").astype(int).values
print("train",train.shape,"pos=%.3f"%y.mean(),"| test",test.shape)
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=42)
FOLDS = list(skf.split(train, y))
OOF, PRED = {}, {}''')

md("## 1.5 キャッシュ/Drive（中断・再開対応）")
code('''if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    SAVE_DIR = '/content/drive/MyDrive/bitgrit_cache_fgm'
else:
    SAVE_DIR = '/content/bitgrit_cache_fgm'
os.makedirs(SAVE_DIR, exist_ok=True)
print('cache dir:', SAVE_DIR, '| 既存:', len(os.listdir(SAVE_DIR)), 'files')''')

md("## 2. 構造・統計特徴（38個）")
code('''import re
STOP=set("a an the and or but if then else of to in on at by for with without from into over under again further is are was were be been being have has had do does did doing this that these those i you he she it we they them his her its our your their as not no so than too very can will just dont about above after all am any because before below between both each few more most other some such only own same s t cannot could would should may might must up down out off".split())
FUNCTION=STOP
EMOJI=re.compile("[\\U0001F000-\\U0001FAFF\\U00002600-\\U000027BF\\U0001F1E6-\\U0001F1FF]")
URL=re.compile(r"https?://|www\\.")
WORD=re.compile(r"\\b\\w+\\b",re.UNICODE)
CAMEL=re.compile(r"[a-z][A-Z]")
REP=re.compile(r"(.)\\1\\1")
SENT=re.compile(r"[.!?]+")

def feat_one(t):
    n=len(t); words=WORD.findall(t); nw=len(words); wl=[len(w) for w in words] or [0]
    lw=[w.lower() for w in words]; na=sum(c.isalpha() for c in t) or 1
    nup=sum(c.isupper() for c in t); nd=sum(c.isdigit() for c in t)
    npu=sum((not c.isalnum() and not c.isspace()) for c in t); nsp=sum(c.isspace() for c in t)
    dc=max(n,1); dw=max(nw,1)
    from collections import Counter
    cc=Counter(lw); hapax=sum(1 for w,k in cc.items() if k==1)
    bigrams=list(zip(lw,lw[1:])); bg_rep=(len(bigrams)-len(set(bigrams)))/max(len(bigrams),1)
    n_sent=max(len(SENT.findall(t)),1)
    return {
      "n_chars":n,"n_words":nw,"avg_word_len":np.mean(wl),"max_word_len":np.max(wl),
      "std_word_len":np.std(wl),"long_word_frac":np.mean([l>10 for l in wl]),
      "unique_ratio":len(set(lw))/dw,"hapax_ratio":hapax/dw,"bigram_rep":bg_rep,
      "char_per_word":n/dw,"upper_ratio":nup/dc,"upper_alpha_ratio":nup/na,
      "digit_ratio":nd/dc,"punct_ratio":npu/dc,"space_ratio":nsp/dc,
      "stop_ratio":sum(w in STOP for w in lw)/dw,"func_ratio":sum(w in FUNCTION for w in lw)/dw,
      "n_sent":n_sent,"words_per_sent":nw/n_sent,
      "n_q":t.count("?"),"n_excl":t.count("!"),"n_comma":t.count(","),"n_period":t.count("."),
      "n_colon":t.count(":")+t.count(";"),"n_quote":t.count('"')+t.count("'"),
      "n_paren":t.count("(")+t.count(")"),"n_dash":t.count("-"),"n_newline":t.count("\\n"),
      "n_emoji":len(EMOJI.findall(t)),"n_nonascii":sum(ord(c)>127 for c in t),
      "has_url":int(bool(URL.search(t))),"n_camel":len(CAMEL.findall(t)),"n_repeat":len(REP.findall(t)),
      "n_caps_word":sum(w[:1].isupper() for w in words),"start_cap":int(bool(words) and words[0][:1].isupper()),
      "end_punct":int(t.strip()[-1:] in ".!?") if t.strip() else 0,
      "q_per_word":t.count("?")/dw,"punct_per_word":npu/dw,
    }
def build_feats(texts): return pd.DataFrame([feat_one(t) for t in texts]).fillna(0.0)
Xnum_tr=build_feats(train["text"].tolist()).values.astype(np.float32)
Xnum_te=build_feats(test["text"].tolist()).values.astype(np.float32)
print("structural features:",Xnum_tr.shape)''')

md("## 3. パープレキシティ（Qwen2.5-1.5B ＋ 派生特徴, 失敗時gpt2-largeへ自動フォールバック）")
code('''from transformers import AutoTokenizer, AutoModelForCausalLM
def _load_lm(name):
    tk=AutoTokenizer.from_pretrained(name)
    if tk.pad_token_id is None: tk.pad_token=tk.eos_token
    lm=AutoModelForCausalLM.from_pretrained(name).to(DEVICE).eval()
    return tk,lm
try:
    ptok,plm=_load_lm(PPL_MODEL); print("ppl LM:",PPL_MODEL)
except Exception as e:
    print("ppl LM load失敗→gpt2-largeにフォールバック:",repr(e)[:150]); PPL_MODEL="gpt2-large"
    ptok,plm=_load_lm(PPL_MODEL)

@torch.no_grad()
def ppl_feats(texts,bs=8,max_len=256):
    out=[]
    for i in range(0,len(texts),bs):
        enc=ptok(texts[i:i+bs],return_tensors="pt",truncation=True,max_length=max_len,padding=True)
        ids=enc["input_ids"].to(DEVICE); att=enc["attention_mask"].to(DEVICE)
        with torch.autocast(device_type=("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
            logits=plm(input_ids=ids,attention_mask=att).logits
        lp=torch.log_softmax(logits[:,:-1].float(),-1)
        tgt=ids[:,1:]; tok_ll=lp.gather(-1,tgt.unsqueeze(-1)).squeeze(-1)
        mask=att[:,1:].bool(); nll=-tok_ll
        for b in range(nll.size(0)):
            v=nll[b][mask[b]].float().cpu().numpy()
            if len(v)==0: v=np.array([0.0])
            m=float(v.mean()); h=v[:max(1,len(v)//2)]; t2=v[max(1,len(v)//2):]
            out.append([m,float(np.exp(min(m,20))),float(v.max()),float(v.std()),
                        float((v>6).mean()),float(np.median(v)),
                        float(t2.mean()-h.mean()), float(v[-1]) if len(v)>0 else 0.0])
    return np.array(out,dtype=np.float32)

t0=time.time()
Ptr=ppl_feats(train["text"].tolist()); Pte=ppl_feats(test["text"].tolist())
print("ppl features:",Ptr.shape,"in %.0fs"%(time.time()-t0))
del plm; gc.collect(); torch.cuda.empty_cache()''')

md("## 4. 文埋め込み")
code('''from sentence_transformers import SentenceTransformer
em=SentenceTransformer(EMB_MODEL,device=DEVICE)
Etr=em.encode(train["text"].tolist(),batch_size=128,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True).astype(np.float32)
Ete=em.encode(test["text"].tolist(),batch_size=128,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True).astype(np.float32)
print("emb",Etr.shape); del em; gc.collect(); torch.cuda.empty_cache()''')

md("## 5. 非Transformerベース（TF-IDF / 構造+ppl / 埋め込み）")
code('''from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
tr_txt=train["text"].tolist(); te_txt=test["text"].tolist()
SP_tr=np.hstack([Xnum_tr,Ptr]); SP_te=np.hstack([Xnum_te,Pte])
def add(name,oof,pred): OOF[name]=oof; PRED[name]=pred; print(f"  {name:14} AUC={roc_auc_score(y,oof):.4f}")
o_lr=np.zeros(len(y)); p_lr=np.zeros(len(te_txt)); o_sp=np.zeros(len(y)); p_sp=np.zeros(len(te_txt)); o_eg=np.zeros(len(y)); p_eg=np.zeros(len(te_txt))
for tr,va in FOLDS:
    wv=TfidfVectorizer(analyzer="word",ngram_range=(1,2),min_df=3,sublinear_tf=True,strip_accents="unicode")
    cv=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=3,sublinear_tf=True)
    Xw=wv.fit_transform([tr_txt[i] for i in tr]); Xc=cv.fit_transform([tr_txt[i] for i in tr])
    sc=StandardScaler().fit(Xnum_tr[tr])
    Xtr=hstack([Xw,Xc,csr_matrix(sc.transform(Xnum_tr[tr]))]).tocsr()
    Xva=hstack([wv.transform([tr_txt[i] for i in va]),cv.transform([tr_txt[i] for i in va]),csr_matrix(sc.transform(Xnum_tr[va]))]).tocsr()
    Xte=hstack([wv.transform(te_txt),cv.transform(te_txt),csr_matrix(sc.transform(Xnum_te))]).tocsr()
    m=LogisticRegression(C=4.0,class_weight="balanced",max_iter=2000,solver="liblinear").fit(Xtr,y[tr])
    o_lr[va]=m.predict_proba(Xva)[:,1]; p_lr+=m.predict_proba(Xte)[:,1]/N_FOLDS
    spw=(y[tr]==0).sum()/(y[tr]==1).sum()
    lp=dict(n_estimators=900,learning_rate=0.025,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=3.0,min_child_samples=30,random_state=42,n_jobs=-1,scale_pos_weight=spw,verbose=-1)
    g=lgb.LGBMClassifier(**lp).fit(SP_tr[tr],y[tr],eval_set=[(SP_tr[va],y[va])],eval_metric="auc",callbacks=[lgb.early_stopping(60,verbose=False)])
    o_sp[va]=g.predict_proba(SP_tr[va])[:,1]; p_sp+=g.predict_proba(SP_te)[:,1]/N_FOLDS
    g2=lgb.LGBMClassifier(**{**lp,"colsample_bytree":0.5}).fit(Etr[tr],y[tr],eval_set=[(Etr[va],y[va])],eval_metric="auc",callbacks=[lgb.early_stopping(60,verbose=False)])
    o_eg[va]=g2.predict_proba(Etr[va])[:,1]; p_eg+=g2.predict_proba(Ete)[:,1]/N_FOLDS
print("base:"); add("lr_tfidf",o_lr,p_lr); add("lgb_structppl",o_sp,p_sp); add("emb_lgb",o_eg,p_eg)''')

md("""## 6. Transformer ファインチューン（seedアンサンブル＋foldキャッシュ）
`extra_*` に擬似ラベルを渡せる設計（OOFは原データのみ算出してリーク防止）。""")
code('''from transformers import (AutoModelForSequenceClassification,get_linear_schedule_with_warmup,DataCollatorWithPadding)
from torch.utils.data import Dataset,DataLoader
from torch.optim import AdamW
class DS(Dataset):
    def __init__(s,enc,labels=None): s.enc=enc; s.labels=labels
    def __len__(s): return len(s.enc["input_ids"])
    def __getitem__(s,i):
        d={k:torch.tensor(v[i]) for k,v in s.enc.items()}
        if s.labels is not None: d["labels"]=torch.tensor(int(s.labels[i]))
        return d
def cfg_for(mn): return {**MODEL_CFG["default"],**MODEL_CFG.get(mn,{})}

class FGM:   # 埋め込みを勾配方向に微小摂動して敵対的に頑健化
    def __init__(s,model,eps=0.5): s.model=model; s.eps=eps; s.bak={}
    def attack(s):
        for n,p in s.model.named_parameters():
            if p.requires_grad and p.grad is not None and "embed" in n.lower() and "weight" in n.lower():
                s.bak[n]=p.data.clone(); nm=torch.norm(p.grad)
                if nm!=0 and torch.isfinite(nm): p.data.add_(s.eps*p.grad/nm)
    def restore(s):
        for n,p in s.model.named_parameters():
            if n in s.bak: p.data=s.bak[n]
        s.bak={}

def train_one(model_name,seed,extra_texts=None,extra_labels=None,ckpt_tag="m"):
    c=cfg_for(model_name); oof=np.zeros(len(y)); pred=np.zeros(len(test))
    cks=[f"{SAVE_DIR}/{ckpt_tag}_s{seed}_f{k}" for k in range(N_FOLDS)]
    if all(os.path.exists(ck+"_val.npy") and os.path.exists(ck+"_test.npy") for ck in cks):
        for k,(tr,va) in enumerate(FOLDS):
            oof[va]=np.load(cks[k]+"_val.npy"); pred+=np.load(cks[k]+"_test.npy")/N_FOLDS
        print(f"  [cache] {ckpt_tag} s{seed} 全fold"); return oof,pred
    tok=AutoTokenizer.from_pretrained(model_name); coll=DataCollatorWithPadding(tok)
    enc_all=tok(train["text"].tolist(),truncation=True,max_length=c["max_len"])
    enc_test=tok(test["text"].tolist(),truncation=True,max_length=c["max_len"])
    ex_enc=tok(list(extra_texts),truncation=True,max_length=c["max_len"]) if extra_texts is not None and len(extra_texts)>0 else None
    test_ds=DS(enc_test)
    for k,(tr,va) in enumerate(FOLDS):
        ck=cks[k]
        if os.path.exists(ck+"_val.npy") and os.path.exists(ck+"_test.npy"):
            oof[va]=np.load(ck+"_val.npy"); pred+=np.load(ck+"_test.npy")/N_FOLDS
            print(f"    [cache] {ckpt_tag} s{seed} f{k}"); continue
        seed_all(seed+k); sc=torch.cuda.amp.GradScaler(enabled=USE_SCALER)
        model=AutoModelForSequenceClassification.from_pretrained(model_name,num_labels=2).to(DEVICE)
        tr_enc={kk:[vv[i] for i in tr] for kk,vv in enc_all.items()}; tr_lab=list(y[tr])
        if ex_enc is not None:
            for kk in tr_enc: tr_enc[kk]=tr_enc[kk]+list(ex_enc[kk])
            tr_lab=tr_lab+list(extra_labels)
        va_enc={kk:[vv[i] for i in va] for kk,vv in enc_all.items()}
        trL=DataLoader(DS(tr_enc,tr_lab),batch_size=c["batch"],shuffle=True,collate_fn=coll)
        vaL=DataLoader(DS(va_enc),batch_size=c["batch"]*2,collate_fn=coll)
        teL=DataLoader(test_ds,batch_size=c["batch"]*2,collate_fn=coll)
        yt=np.array(tr_lab); spw=(yt==0).sum()/max((yt==1).sum(),1)
        lossf=torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0,float(spw)],device=DEVICE))
        opt=AdamW(model.parameters(),lr=c["lr"],weight_decay=0.01)
        steps=(len(trL)//c["accum"])*c["epochs"]; sch=get_linear_schedule_with_warmup(opt,int(0.1*steps),steps)
        def infer(loader):
            model.eval(); out=[]
            with torch.no_grad():
                for b in loader:
                    b={kk:vv.to(DEVICE) for kk,vv in b.items() if kk!="labels"}
                    with torch.autocast(device_type=("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")): lo=model(**b).logits
                    out.append(torch.softmax(lo.float(),-1)[:,1].cpu().numpy())
            return np.concatenate(out)
        best=-1; bv=bt=None; fgm=FGM(model,FGM_EPS) if (USE_FGM and not USE_SCALER) else None
        for ep in range(c["epochs"]):
            model.train(); t0=time.time(); opt.zero_grad()
            for bi,b in enumerate(trL):
                lab=b.pop("labels").to(DEVICE); b={kk:vv.to(DEVICE) for kk,vv in b.items()}
                with torch.autocast(device_type=("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")): loss=lossf(model(**b).logits,lab)/c["accum"]
                sc.scale(loss).backward()
                if fgm is not None:                       # FGM: 敵対摂動でもう一度backward
                    fgm.attack()
                    with torch.autocast(device_type=("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")): loss_adv=lossf(model(**b).logits,lab)/c["accum"]
                    loss_adv.backward(); fgm.restore()
                if (bi+1)%c["accum"]==0:
                    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
            vp=infer(vaL); a=roc_auc_score(y[va],vp)
            print(f"    {model_name.split('/')[-1]} s{seed} f{k} ep{ep} AUC={a:.4f} ({time.time()-t0:.0f}s)")
            if a>best: best,bv,bt=a,vp,infer(teL)
        np.save(ck+"_val.npy",bv); np.save(ck+"_test.npy",bt)
        oof[va]=bv; pred+=bt/N_FOLDS
        del model; gc.collect(); torch.cuda.empty_cache()
    return oof,pred

def train_model_seedavg(model_name,extra_texts=None,extra_labels=None,ckpt_tag="m"):
    oofs=[]; preds=[]
    for s in SEEDS:
        o,p=train_one(model_name,s,extra_texts,extra_labels,ckpt_tag=ckpt_tag); oofs.append(o); preds.append(p)
    return np.mean(oofs,0),np.mean(preds,0)

for mn in MODEL_LIST:
    tag="tf_"+mn.split("/")[-1].replace("-","_")
    print(f"=== {mn} (seeds={SEEDS}) ===")
    try:
        o,p=train_model_seedavg(mn,ckpt_tag=tag); OOF[tag]=o; PRED[tag]=p
        print(f"  {tag} AUC={roc_auc_score(y,o):.4f}")
    except Exception as e:
        print(f"  [skip] {mn}: {repr(e)[:200]}")''')

md("## 7. スタッキング（LogReg vs rank平均をOOF-F1で自動選択）")
code('''from sklearn.metrics import f1_score,accuracy_score,average_precision_score
from scipy.stats import rankdata
def _bestf1(oof):
    b=0.0
    for t in np.linspace(0.05,0.95,181):
        s=f1_score(y,(oof>=t).astype(int))
        if s>b: b=s
    return b
def stack(OOF,PRED):
    names=list(OOF.keys()); Mo=np.column_stack([OOF[n] for n in names]); Mp=np.column_stack([PRED[n] for n in names])
    # 候補1: メタLogReg（CVでhonest OOF）
    mo_lr=np.zeros(len(y))
    for tr,va in skf.split(Mo,y):
        mo_lr[va]=LogisticRegression(C=1.0,max_iter=3000).fit(Mo[tr],y[tr]).predict_proba(Mo[va])[:,1]
    tp_lr=LogisticRegression(C=1.0,max_iter=3000).fit(Mo,y).predict_proba(Mp)[:,1]
    # 候補2: rank平均
    mo_rk=np.mean([rankdata(Mo[:,i])/len(y) for i in range(Mo.shape[1])],0)
    tp_rk=np.mean([rankdata(Mp[:,i])/len(Mp) for i in range(Mp.shape[1])],0)
    # 候補3: F1を直接最適化するヒルクライム加重平均（列はtrain基準で[0,1]正規化）
    mn,mx=Mo.min(0),Mo.max(0); Mo_n=(Mo-mn)/(mx-mn+1e-9); Mp_n=(Mp-mn)/(mx-mn+1e-9)
    w=np.ones(Mo.shape[1])/Mo.shape[1]; bestf=_bestf1(Mo_n@w); rng=np.random.default_rng(0)
    for _ in range(400):
        i=rng.integers(len(w)); w2=w.copy(); w2[i]=max(0.0,w2[i]+rng.choice([-0.1,0.1]))
        if w2.sum()==0: continue
        w2=w2/w2.sum(); f=_bestf1(Mo_n@w2)
        if f>bestf: bestf,w=f,w2
    mo_hc=Mo_n@w; tp_hc=Mp_n@w
    cand={"logreg":(mo_lr,tp_lr),"rankmean":(mo_rk,tp_rk),"hillclimb":(mo_hc,tp_hc)}
    best=max(cand,key=lambda k:_bestf1(cand[k][0]))
    print("  stack candidate F1:",{k:round(_bestf1(v[0]),4) for k,v in cand.items()},"-> use",best)
    return cand[best][0],cand[best][1],names
meta_oof,test_prob,names=stack(OOF,PRED)
print("base AUCs:"); [print(f"  {n:24}{roc_auc_score(y,OOF[n]):.4f}") for n in names]
print(f"\\n[stack-1] AUC={roc_auc_score(y,meta_oof):.4f} PR-AUC={average_precision_score(y,meta_oof):.4f} F1max={_bestf1(meta_oof):.4f}")''')

md("""## 8. 擬似ラベリング（self-training, 任意）
test の高確信サンプルに仮ラベルを付け、訓練に加えて `PSEUDO_MODELS` を再学習。
※OOFは常に原データのみで算出するためメタ評価はリークしません。""")
code('''if USE_PSEUDO:
    conf_hi=np.where(test_prob>=PSEUDO_HI)[0]; conf_lo=np.where(test_prob<=PSEUDO_LO)[0]
    idx=np.concatenate([conf_hi,conf_lo]); plab=np.concatenate([np.ones(len(conf_hi),int),np.zeros(len(conf_lo),int)])
    ptxt=test["text"].values[idx]
    print(f"pseudo-labeled: {len(idx)} (TRUE={len(conf_hi)}, FALSE={len(conf_lo)})")
    for mn in PSEUDO_MODELS:
        tag="tf_"+mn.split("/")[-1].replace("-","_")+"_psu"
        print(f"=== pseudo retrain {mn} ===")
        try:
            o,p=train_model_seedavg(mn,extra_texts=ptxt,extra_labels=plab,ckpt_tag=tag)
            OOF[tag]=o; PRED[tag]=p; print(f"  {tag} AUC={roc_auc_score(y,o):.4f}")
        except Exception as e:
            print(f"  [skip] {mn}: {repr(e)[:200]}")
    meta_oof,test_prob,names=stack(OOF,PRED)
    print(f"\\n[stack-2 after pseudo] AUC={roc_auc_score(y,meta_oof):.4f} F1max={_bestf1(meta_oof):.4f}")
else:
    print("pseudo-labeling skipped")''')

md("""## 9. F1最適閾値で提出ファイル生成
OOFのF1曲線の頂点が最適閾値。偶発ピークへの過適合を避け、**フォールド毎最適閾値の平均（頑健版）**を併用。""")
code('''def f1_argmax(yy, pp):
    b=(-1,0.5)
    for t in np.linspace(0.02,0.98,481):
        s=f1_score(yy,(pp>=t).astype(int))
        if s>b[0]: b=(s,t)
    return b
f1s,f1t=f1_argmax(y,meta_oof)
per=[f1_argmax(y[va],meta_oof[va])[1] for _,va in skf.split(meta_oof.reshape(-1,1),y)]
f1t_rob=float(np.mean(per)); f1s_rob=f1_score(y,(meta_oof>=f1t_rob).astype(int))
print(f"global F1={f1s:.4f} @thr={f1t:.3f}")
print(f"robust F1={f1s_rob:.4f} @thr={f1t_rob:.3f} (per-fold mean, std={np.std(per):.3f})")
THR = f1t_rob if abs(f1s_rob-f1s)<0.003 else f1t
sub=pd.DataFrame({"label":np.where(test_prob>=THR,"TRUE","FALSE")})
sub.to_csv("submission.csv",index=False)
print(f"\\n★ submission.csv  thr={THR:.3f}  TRUE={int(sub.label.eq('TRUE').sum())}/{len(sub)} (pos-rate {sub.label.eq('TRUE').mean():.3f})")
alt=f1t if THR==f1t_rob else f1t_rob
pd.DataFrame({"label":np.where(test_prob>=alt,"TRUE","FALSE")}).to_csv("submission_alt.csv",index=False)
pd.DataFrame({"id":np.arange(1,len(test_prob)+1),"prob_TRUE":test_prob.round(6)}).to_csv("test_probabilities.csv",index=False)
print("提出は submission.csv（F1最適）。微妙なら submission_alt.csv も試す。")''')

md("## 10. ダウンロード")
code('''from google.colab import files
for f in ["submission.csv","submission_alt.csv","test_probabilities.csv"]:
    files.download(f)''')

md("""## メモ（A100 FGM版）
- 提出は **`submission.csv`**（F1最適閾値）。`submission_alt.csv` は予備。
- **FGM(敵対的学習)** を全Transformerに適用：1ステップで通常+敵対の2回backward → ラベルノイズに頑健化。
  - bf16(A100)で有効。fp16(T4)では自動でOFF（scalerとの相性回避）。摂動量は `FGM_EPS`(既定0.5)。
- **別キャッシュ `MyDrive/bitgrit_cache_fgm/`** にゼロから保存（FGM版は非FGMと別物）。A100で概算8〜12h、切断→再実行で続行。
- **必ず比較＆ブレンド**: FGM版の `submission.csv`/`test_probabilities.csv` を 0.9656(FINAL)と比べ、
  `blend_runs.py` で **FINAL+FGM をランク平均** → どちらか単体or混合の最良を採用。
- ⚠ FGMが効かない可能性もある（天井付近）。**0.9656は必ず保持**。効果は `[stack-1]` のPR-AUC/F1maxで判断。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"A100"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_fgm.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
