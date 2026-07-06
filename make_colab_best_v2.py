# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_best_v2.ipynb — 0.9829からの次の一手。
PL_SEEDS=[111,444,555,777,999]（5シード）+ イテレーティブPLラウンド2。
SAVE_DIR='bitgrit_best'を共有 → pl_s111キャッシュ再利用、444/555/777/999のみ新規学習。"""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# best_v2 — 5シード + イテレーティブPLラウンド2 (T4/A100準拠)

0.9829（Qwen3-14B QLoRA 1PL-seed）→ 0.99台 を狙う。

改善点:
- **PL_SEEDS=[111,444,555,777,999]** — 5シードアンサンブル（キャッシュ済みseed111は自動スキップ）
- **ソース予測もブレンド対象に追加** — 1つ多い予測で多様性UP
- **イテレーティブPL ラウンド2** — ラウンド1ブレンドを次の擬似ラベル源にして再度学習（ITER_PL=Trueで有効化）
- **SAVE_DIR='bitgrit_best' を共有** — v1と同じDriveキャッシュ利用

⏱ A100想定: seed111キャッシュ済みなら 444/555/777/999 × 4seed ≈ 24〜40h
  → まず PL_SEEDS=[111,444,555] で確認し、時間あれば777/999を追加""")

md("## ⚙ CONFIG — ここだけ変更可")
code('''MODEL = "Qwen/Qwen3-14B"
N_FOLDS=5 ; EPOCHS=3 ; MAX_LEN=384
BATCH=2 ; ACCUM=4
LR=1e-4 ; LORA_R=16
LORA_TARGETS=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
MODULES_TO_SAVE=["score"]
SOURCE_SEED=111
# ↓ まず[111,444,555]で試す。時間に余裕があれば777,999を追加
PL_SEEDS=[111,444,555,777,999]
PL_HI=0.80 ; PL_LO=0.60 ; PL_CONF=0.9
USE_4BIT=True ; USE_DRIVE=True
# ラウンド2 PL（ラウンド1ブレンドを源にして再学習）
ITER_PL=True
ITER_SEEDS=[111,444,555]   # ラウンド2はシード3本（時間節約）
# ソース予測も最終ブレンドに含める
INCLUDE_SOURCE_IN_BLEND=True
print("best_v2:", MODEL, "PL_SEEDS", PL_SEEDS, "ITER_PL", ITER_PL)''')

md("## 0. セットアップ")
code('''!pip -q install -U transformers peft accelerate bitsandbytes 2>/dev/null
print("ok")''')
code('''import os, json, time, random, gc, numpy as np, pandas as pd, torch
import torch.nn.functional as F, warnings
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
set_seed()
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
USE_BF16=DEVICE=="cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE=torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER=(DEVICE=="cuda") and (not USE_BF16)
if DEVICE=="cuda": torch.backends.cuda.matmul.allow_tf32=True
def vram(): return f"{torch.cuda.memory_allocated()/1e9:.1f}/{torch.cuda.get_device_properties(0).total_memory/1e9:.0f}GB" if DEVICE=="cuda" else "cpu"
print("device:", DEVICE, "| precision:", "bf16" if USE_BF16 else "fp16")''')

md("## 1. データ + Drive")
code('''SAVE_DIR="/content/bitgrit_best"   # v1と同じ → キャッシュ共有
if USE_DRIVE:
    try:
        from google.colab import drive; drive.mount("/content/drive", force_remount=True)
        SAVE_DIR="/content/drive/MyDrive/bitgrit_best"; print("✅ Drive成功→キャッシュ再利用")
    except Exception as e: print("⚠ Drive失敗→ローカル:", repr(e)[:100])
os.makedirs(SAVE_DIR, exist_ok=True); print("保存先:", SAVE_DIR)
from google.colab import files
up=files.upload()
for n,c in up.items(): open(n,"wb").write(c)
def load_jsonl(p,lab):
    T=[]; L=[]
    for l in open(p,encoding="utf-8"):
        if not l.strip(): continue
        r=json.loads(l); T.append(r["text"])
        if lab: L.append(1 if r["label"]=="TRUE" else 0)
    return T,(np.array(L) if lab else None)
texts,y=load_jsonl("train_labeled_comp.jsonl",True)
test_texts,_=load_jsonl("test_labeled_comp.jsonl",False)
from sklearn.model_selection import StratifiedKFold
FOLDS=list(StratifiedKFold(N_FOLDS,shuffle=True,random_state=42).split(texts,y))
def best_f1_rate(yt,p):
    order=np.argsort(-p); best=-1; bk=0; tp=0; npos=yt.sum()
    for k,idx in enumerate(order,1):
        tp+=yt[idx]; f1=2*tp/(k+npos)
        if f1>best: best,bk=f1,k
    return best, bk/len(yt)
def rank_norm_oof(o,idx=None):
    """OOFのfold毎にrank正規化。idx=Noneなら全体が対象（イテレーティブPLのフル予測用）。"""
    if idx is None:
        return rankdata(o)/len(o)
    r=np.zeros_like(o,dtype=float)
    for _,va in FOLDS: r[va]=rankdata(o[va])/len(va)
    return r
from sklearn.metrics import roc_auc_score
print(f"train {len(texts)}件(TRUE率 {y.mean():.3f}) / test {len(test_texts)}件")''')

md("## 2. QLoRAモデル定義（v1と同一）")
code('''from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset, DataLoader
tok=AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token
coll=DataCollatorWithPadding(tok)
class DS(Dataset):
    def __init__(s,texts,labels=None): s.enc=[tok(t,truncation=True,max_length=MAX_LEN) for t in texts]; s.lab=labels
    def __len__(s): return len(s.enc)
    def __getitem__(s,i):
        d=dict(s.enc[i])
        if s.lab is not None: d["labels"]=float(s.lab[i])
        return d
def build_model():
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=AMP_DTYPE)
    m=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2,quantization_config=bnb)
    m.config.pad_token_id=tok.pad_token_id; m.config.use_cache=False
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    m=get_peft_model(m,LoraConfig(task_type="SEQ_CLS",r=LORA_R,lora_alpha=LORA_R*2,
        lora_dropout=0.05,target_modules=LORA_TARGETS,modules_to_save=MODULES_TO_SAVE))
    for p in m.parameters():
        if p.requires_grad: p.data=p.data.float()
    return m
@torch.no_grad()
def predict(model,loader):
    model.eval(); out=[]
    for b in loader:
        b={k:v.to(DEVICE) for k,v in b.items() if k!="labels"}
        with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
            lo=model(**b).logits
        out.append(F.softmax(lo.float(),-1)[:,1].cpu().numpy())
    return np.concatenate(out)
def train_fold(fold,tr,va,seed,tag,pl_texts=None,pl_tgt=None):
    cv=f"{SAVE_DIR}/{tag}_f{fold}"
    if os.path.exists(cv+"_v.npy"): print(f"  [cache] {tag} f{fold}"); return np.load(cv+"_v.npy"),np.load(cv+"_t.npy")
    set_seed(seed+fold); sc=torch.cuda.amp.GradScaler(enabled=USE_SCALER); model=build_model()
    trT=[texts[i] for i in tr]; trY=y[tr].astype(float)
    if pl_texts:
        trT=trT+list(pl_texts); trY=np.concatenate([trY,pl_tgt])
    trL=DataLoader(DS(trT,trY),batch_size=BATCH,shuffle=True,collate_fn=coll,drop_last=True)
    vaL=DataLoader(DS([texts[i] for i in va]),batch_size=BATCH*4,collate_fn=coll)
    teL=DataLoader(DS(test_texts),batch_size=BATCH*4,collate_fn=coll)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.01)
    steps=(len(trL)//ACCUM)*EPOCHS; sch=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    best=-1; bv=bt=None
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad(); t0=time.time()
        for st,b in enumerate(trL):
            p=b.pop("labels").to(DEVICE).float(); b={k:v.to(DEVICE) for k,v in b.items()}
            with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
                logits=model(**b).logits
                target=torch.stack([1-p,p],dim=1)
                loss=F.cross_entropy(logits,target)/ACCUM
            sc.scale(loss).backward()
            if (st+1)%ACCUM==0:
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad],1.0)
                sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
        vp=predict(model,vaL); f1b,_=best_f1_rate(y[va],vp); auc=roc_auc_score(y[va],vp)
        print(f"  {tag} f{fold} ep{ep+1} AUC={auc:.4f} F1={f1b:.4f} ({(time.time()-t0)/60:.1f}min) VRAM {vram()}")
        if f1b>best: best,bv,bt=f1b,vp,predict(model,teL)
    np.save(cv+"_v.npy",bv); np.save(cv+"_t.npy",bt); del model; gc.collect(); torch.cuda.empty_cache()
    return bv,bt
def train_seed(seed,tag,pl_texts=None,pl_tgt=None):
    oof=np.zeros(len(y)); pred=np.zeros(len(test_texts))
    for f,(tr,va) in enumerate(FOLDS):
        v,t=train_fold(f,tr,va,seed,tag,pl_texts,pl_tgt); oof[va]=v; pred+=t/N_FOLDS
    np.save(f"{SAVE_DIR}/oof_{tag}.npy",oof); np.save(f"{SAVE_DIR}/test_{tag}.npy",pred)
    f1b,rate=best_f1_rate(y,rank_norm_oof(oof))
    print(f"[{tag}] OOF F1={f1b:.4f}(陽性率{rate:.3f})")
    return oof,pred''')

md("## 3. ラウンド1: 源モデル → 擬似ラベル → 5シード学習")
code('''# ① 源モデル（PLなし）
src_tag=f"src_s{SOURCE_SEED}"
if os.path.exists(f"{SAVE_DIR}/test_{src_tag}.npy"):
    src_oof=np.load(f"{SAVE_DIR}/oof_{src_tag}.npy")
    src_test=np.load(f"{SAVE_DIR}/test_{src_tag}.npy"); print("源モデル: キャッシュ利用")
else:
    src_oof,src_test=train_seed(SOURCE_SEED,src_tag)
# ② 擬似ラベル生成
rank=rankdata(src_test)/len(src_test)
hi=np.where(rank>=PL_HI)[0]; lo=np.where(rank<=PL_LO)[0]
pl_texts=[test_texts[i] for i in hi]+[test_texts[i] for i in lo]
pl_tgt=np.array([PL_CONF]*len(hi)+[1-PL_CONF]*len(lo))
print(f"擬似ラベル: TRUE側{len(hi)} + FALSE側{len(lo)} = {len(pl_texts)}件(中間{len(test_texts)-len(pl_texts)}除外)")
# ③ 5シード学習（キャッシュ済みは自動スキップ）
pl_tags=[]
for sd in PL_SEEDS:
    tg=f"pl_s{sd}"; pl_tags.append(tg)
    if os.path.exists(f"{SAVE_DIR}/test_{tg}.npy"): print(f"{tg}: キャッシュ利用"); continue
    train_seed(sd,tg,pl_texts,pl_tgt)
print("ラウンド1 完了:", pl_tags)''')

md("## 4. ラウンド1ブレンド（+ オプション: 源モデル含む）")
code('''oofs_r1=[]; tests_r1=[]
tags_r1=([src_tag] if INCLUDE_SOURCE_IN_BLEND else []) + pl_tags
for tg in tags_r1:
    o=np.load(f"{SAVE_DIR}/oof_{tg}.npy")
    t=np.load(f"{SAVE_DIR}/test_{tg}.npy")
    o_rn=rank_norm_oof(o)
    t_rn=rankdata(t)/len(t)
    f1,rate=best_f1_rate(y,o_rn)
    auc=roc_auc_score(y,o_rn)
    print(f"  {tg}: AUC {auc:.4f} F1 {f1:.4f}")
    oofs_r1.append(o_rn); tests_r1.append(t_rn)
oof_blend_r1=np.mean(oofs_r1,0); test_blend_r1=np.mean(tests_r1,0)
f1_r1,rate_r1=best_f1_rate(y,oof_blend_r1)
auc_r1=roc_auc_score(y,oof_blend_r1)
print(f"\\n[R1ブレンド] AUC {auc_r1:.4f} | OOF F1 {f1_r1:.4f} | 陽性率 {rate_r1:.3f}")
np.save(f"{SAVE_DIR}/oof_blend_r1.npy",oof_blend_r1)
np.save(f"{SAVE_DIR}/test_blend_r1.npy",test_blend_r1)''')

md("## 5. ラウンド2: イテレーティブPL (ITER_PL=Trueの場合のみ)")
code('''if not ITER_PL:
    oof_final=oof_blend_r1; test_final=test_blend_r1
    print("ITER_PL=False → ラウンド1ブレンドを最終予測に使用")
else:
    print("=== ラウンド2: R1ブレンドを新たな擬似ラベル源に ===")
    # R1ブレンドのtest予測をランク化 → 新擬似ラベル
    rank2=rankdata(test_blend_r1)/len(test_blend_r1)
    hi2=np.where(rank2>=PL_HI)[0]; lo2=np.where(rank2<=PL_LO)[0]
    pl2_texts=[test_texts[i] for i in hi2]+[test_texts[i] for i in lo2]
    pl2_tgt=np.array([PL_CONF]*len(hi2)+[1-PL_CONF]*len(lo2))
    print(f"R2擬似ラベル: TRUE側{len(hi2)} + FALSE側{len(lo2)} = {len(pl2_texts)}件")
    iter_tags=[]
    for sd in ITER_SEEDS:
        tg=f"iter2_s{sd}"; iter_tags.append(tg)
        if os.path.exists(f"{SAVE_DIR}/test_{tg}.npy"): print(f"{tg}: キャッシュ利用"); continue
        train_seed(sd,tg,pl2_texts,pl2_tgt)
    # R1 + R2をまとめてブレンド
    all_oofs=[]; all_tests=[]
    for tg in tags_r1+iter_tags:
        o=rank_norm_oof(np.load(f"{SAVE_DIR}/oof_{tg}.npy"))
        t=rankdata(np.load(f"{SAVE_DIR}/test_{tg}.npy"))/len(test_texts)
        f1,_=best_f1_rate(y,o); auc=roc_auc_score(y,o)
        print(f"  {tg}: AUC {auc:.4f} F1 {f1:.4f}")
        all_oofs.append(o); all_tests.append(t)
    oof_final=np.mean(all_oofs,0); test_final=np.mean(all_tests,0)
    f1_fin,rate_fin=best_f1_rate(y,oof_final); auc_fin=roc_auc_score(y,oof_final)
    print(f"\\n[R1+R2ブレンド] AUC {auc_fin:.4f} | OOF F1 {f1_fin:.4f} | 陽性率 {rate_fin:.3f}")''')

md("## 6. 最終提出ファイル生成（R1のみ & R1+R2の2バリアント）")
code('''from sklearn.metrics import accuracy_score
def make_submission(test_pred,oof_pred,name):
    f1,rate=best_f1_rate(y,oof_pred)
    k=int(round(rate*len(test_pred))); order=np.argsort(-test_pred)
    pred=np.full(len(test_pred),"FALSE",dtype=object); pred[order[:k]]="TRUE"
    pd.DataFrame({"label":pred}).to_csv(f"{name}.csv",index=False)
    pd.DataFrame({"id":np.arange(1,len(test_pred)+1),"prob_TRUE":test_pred.round(6)}).to_csv(f"{name}_probs.csv",index=False)
    print(f"{name}: OOF F1={f1:.4f} TRUE={k}/{len(pred)}({k/len(pred):.3f})")
    return f"{name}.csv"
# ラウンド1ブレンドのみ
make_submission(test_blend_r1,oof_blend_r1,"submission_r1blend")
# 最終（R1 or R1+R2）
if ITER_PL:
    make_submission(test_final,oof_final,"submission_r2blend")
print("\\n✅ 完了")
from google.colab import files
files.download("submission_r1blend.csv"); files.download("submission_r1blend_probs.csv")
if ITER_PL:
    files.download("submission_r2blend.csv"); files.download("submission_r2blend_probs.csv")''')

md("""## 戦略メモ

| ステップ | 期待スコア | 学習時間(A100) |
|---|---|---|
| R1: 5シードブレンド(src+5PL) | 0.985〜0.988 | 444/555/777/999 × 4seed ≈ 24〜40h |
| R2: +イテレーティブPL 3シード | 0.988〜0.992 | +3seed ≈ 18〜30h |

**時間節約版**: `PL_SEEDS=[111,444,555]`(3シード)+`ITER_PL=False` → まずR1の精度を確認。
- seed111はキャッシュ済み → 444,555のみ新規(12〜20h)
- R1提出後スコアを見てからR2を判断

**ブレンド候補**（提出枠節約）:
- `submission_r1blend.csv` — まずこれを提出
- `submission_r2blend.csv` — ITER_PLが有効なら追加提出""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"A100"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_best_v2.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
