# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_strongppl.ipynb — 強LLM(Qwen2.5-7B)でパープレキシティ再計算し分離力を診断."""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# 強LLMパープレキシティ診断 (Qwen2.5-7B) — 0.99圏を狙う検証

仮説: TRUEは機械生成/破損テキストで、**十分強いLLMの尤度(perplexity)ならほぼ完全分離**できるのでは？
→ Qwen2.5-7B で各文の「驚き度」を測り直し、**それだけ/構造特徴併用でどこまでF1が出るか即診断**。

## 使い方
1. ランタイム→**A100 GPU** 2. 上から実行→Driveマウント→train/test の2 jsonl アップ
3. 「診断」セルの **ppl-only / +structural の CV-AUC・F1** を見る
   - **0.95+** が出れば当たり → そのまま `submission.csv` 生成
   - 0.85前後なら ppl だけでは不足 → 次はLoRA分類器へ
⏱ A100で約30〜60分（7Bの尤度計算）。重ければ `PPL_MODEL` を Qwen2.5-1.5B に。""")

md("## 0. セットアップ")
code('''!pip -q install -U transformers accelerate lightgbm 2>/dev/null
print("ok")''')
code('''import os, json, time, gc, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
if DEVICE=="cuda":
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE=="cuda" else "")
PPL_MODEL="Qwen/Qwen2.5-7B"   # 重ければ "Qwen/Qwen2.5-1.5B" / さらに上なら "Qwen/Qwen2.5-14B"''')

md("## 1. データ + Driveキャッシュ")
code('''from google.colab import drive; drive.mount("/content/drive")
SAVE_DIR="/content/drive/MyDrive/bitgrit_strongppl"; os.makedirs(SAVE_DIR, exist_ok=True)
from google.colab import files
up=files.upload()
for n,c in up.items(): open(n,"wb").write(c)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
train=load_jsonl("train_labeled_comp.jsonl"); test=load_jsonl("test_labeled_comp.jsonl")
y=(train["label"]=="TRUE").astype(int).values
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

md("## 3. 強LLMパープレキシティ（Qwen2.5-7B, bf16）")
code('''from transformers import AutoTokenizer, AutoModelForCausalLM
tag=PPL_MODEL.split("/")[-1]
ptr=f"{SAVE_DIR}/ppl_{tag}_train.npy"; pte=f"{SAVE_DIR}/ppl_{tag}_test.npy"
if os.path.exists(ptr) and os.path.exists(pte):
    Ptr=np.load(ptr); Pte=np.load(pte); print("loaded cached ppl", Ptr.shape)
else:
    tok=AutoTokenizer.from_pretrained(PPL_MODEL)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    lm=AutoModelForCausalLM.from_pretrained(PPL_MODEL,torch_dtype=torch.bfloat16).to(DEVICE).eval()
    @torch.no_grad()
    def ppl_feats(texts,bs=4,max_len=160):
        out=[]
        for i in range(0,len(texts),bs):
            enc=tok(texts[i:i+bs],return_tensors="pt",truncation=True,max_length=max_len,padding=True)
            ids=enc["input_ids"].to(DEVICE); att=enc["attention_mask"].to(DEVICE)
            logits=lm(input_ids=ids,attention_mask=att).logits[:,:-1]      # bf16
            tgt=ids[:,1:]
            logp=torch.log_softmax(logits,dim=-1)
            ll=logp.gather(-1,tgt.unsqueeze(-1)).squeeze(-1).float()
            nll=-ll; mask=att[:,1:].bool()
            for b in range(nll.size(0)):
                v=nll[b][mask[b]].float().cpu().numpy()
                if len(v)==0: v=np.array([0.0])
                m=float(v.mean()); h=v[:max(1,len(v)//2)]; t2=v[max(1,len(v)//2):]
                out.append([m,float(np.exp(min(m,20))),float(v.max()),float(v.min()),float(v.std()),
                            float((v>6).mean()),float((v>10).mean()),float(np.median(v)),
                            float(t2.mean()-h.mean()),float(v[-1])])
            if (i//bs)%100==0: print(f"  {i}/{len(texts)}")
        return np.array(out,dtype=np.float32)
    t0=time.time(); Ptr=ppl_feats(train["text"].tolist()); Pte=ppl_feats(test["text"].tolist())
    np.save(ptr,Ptr); np.save(pte,Pte); print("ppl",Ptr.shape,"in %.0fs"%(time.time()-t0))
    del lm; gc.collect(); torch.cuda.empty_cache()''')

md("## 4. ★診断: pplだけ / 構造だけ / 併用 で CV-AUC・F1")
code('''from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score
import lightgbm as lgb
skf=StratifiedKFold(5,shuffle=True,random_state=42)
def evalX(X,name):
    g=lgb.LGBMClassifier(n_estimators=500,learning_rate=0.03,num_leaves=31,subsample=0.8,
        colsample_bytree=0.7,random_state=42,n_jobs=-1,verbose=-1,
        scale_pos_weight=(y==0).sum()/(y==1).sum())
    oof=cross_val_predict(g,X,y,cv=skf,method="predict_proba")[:,1]
    auc=roc_auc_score(y,oof); f1=max(f1_score(y,(oof>=t).astype(int)) for t in np.linspace(0.1,0.9,81))
    print(f"  {name:22} AUC={auc:.4f}  bestF1={f1:.4f}")
    return oof
print("=== 診断 (この数字が判断材料) ===")
_=evalX(Ptr,"ppl-only(強LLM)")
_=evalX(Xs_tr,"structural-only")
oof=evalX(np.hstack([Xs_tr,Ptr]),"ppl + structural")
# 単一特徴の最大分離力（pplの中で一番効くもの）
print("\\n[ppl各特徴の単体|AUC-0.5|]")
names=["mean_nll","ppl","max","min","std","frac>6","frac>10","median","half_diff","last"]
for j,nm in enumerate(names):
    a=roc_auc_score(y,Ptr[:,j]); print(f"  {nm:10} {max(a,1-a):.4f}")''')

md("## 5. 提出ファイル生成（ppl+structural が良ければ）")
code('''from sklearn.metrics import f1_score
X_tr=np.hstack([Xs_tr,Ptr]); X_te=np.hstack([Xs_te,Pte])
oof=np.zeros(len(y)); pred=np.zeros(len(test))
for tr,va in skf.split(X_tr,y):
    g=lgb.LGBMClassifier(n_estimators=700,learning_rate=0.025,num_leaves=31,subsample=0.8,
        colsample_bytree=0.7,reg_lambda=2.0,random_state=42,n_jobs=-1,verbose=-1,
        scale_pos_weight=(y[tr]==0).sum()/(y[tr]==1).sum())
    g.fit(X_tr[tr],y[tr]); oof[va]=g.predict_proba(X_tr[va])[:,1]; pred+=g.predict_proba(X_te)[:,1]/5
b=(0,0.5)
for t in np.linspace(0.05,0.95,181):
    s=f1_score(y,(oof>=t).astype(int))
    if s>b[0]: b=(s,t)
print(f"final ppl+struct OOF F1={b[0]:.4f} @thr={b[1]:.3f}")
pd.DataFrame({"label":np.where(pred>=b[1],"TRUE","FALSE")}).to_csv("submission_strongppl.csv",index=False)
pd.DataFrame({"id":np.arange(1,len(pred)+1),"prob_TRUE":pred.round(6)}).to_csv("strongppl_probs.csv",index=False)
from google.colab import files
files.download("submission_strongppl.csv"); files.download("strongppl_probs.csv")
print("→ submission_strongppl.csv を提出して確認")''')

md("""## 読み方
- **診断セルで ppl-only か ppl+structural の bestF1 が 0.95+** → これが“当たり”。強LLMのpplが鍵。
  - さらに `Qwen2.5-14B` に上げる / pplを既存アンサンブルに合流させると伸びる。
- **0.85前後で頭打ち** → pplだけでは0.99に届かない。次は**LoRAでLLMを分類器に微調整**へ方針転換。
- どの ppl特徴が単体で強いかも表示（生成フィンガープリントの手がかり）。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"A100"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_strongppl.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
