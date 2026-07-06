# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_best.ipynb — 上位の勝ち筋を取り込んだ最高スコア狙い版。
Qwen3-14B QLoRA分類器 + 全7層LoRA(+score) + ソフト擬似ラベル + ランクブレンド + F1。T4(16GB)準拠。"""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# 最高スコア版 — Qwen3-14B QLoRA + ソフト擬似ラベル + ランクブレンド (T4準拠)

上位(LB 0.99系)の構成を実装。あなたのQLoRA路線に**詰めの精度**を足したもの。
- **Qwen3-14B** を 4bit-QLoRA 分類器に（**LoRA全7層＋分類ヘッドも学習**）
- **F1でエポック選択**／**ソフトターゲットCE**（クラス重みは使わず閾値で不均衡対応）
- **擬似ラベリング**：源モデルのtest予測を rank上位20%→TRUE(0.9) / 下位60%→FALSE(0.1) の**ソフト値**で訓練に追加（中間は除外）
- **アンサンブル**：fold内ランク正規化→等重み平均→**陽性率ベース閾値**

## 使い方
1. ランタイム→**A100推奨**（14B重い・T4も可） 2. 上から実行→Drive→2 jsonl
3. 源モデル学習→擬似ラベル→PLシード学習→提出。fold/seed毎キャッシュで中断再開可。
⏱ A100で 源+PL1seed ≈6〜10h。`PL_SEEDS`を増やすほど強いが時間増。""")

md("## ⚙ CONFIG")
code('''MODEL = "Qwen/Qwen3-14B"        # 重い/OOM時 "Qwen/Qwen3-8B" など
N_FOLDS=5 ; EPOCHS=3 ; MAX_LEN=384
BATCH=2 ; ACCUM=4               # 14B-4bitのT4安全(実効8)。OOMなら BATCH=1,ACCUM=8
LR=1e-4 ; LORA_R=16
LORA_TARGETS=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]  # 全7層
MODULES_TO_SAVE=["score"]       # 分類ヘッドも学習（Qwen3は"score"）
# ---- 擬似ラベリング（上位と同値）----
SOURCE_SEED=111                 # 擬似ラベルの素にする源モデル（PLなし）
PL_SEEDS=[111]                  # PL付きで学習するseed。最強は [111,444,555]（時間×3）
PL_HI=0.80 ; PL_LO=0.60 ; PL_CONF=0.9   # rank上位20%→TRUE / 下位60%→FALSE / ソフト値0.9
USE_4BIT=True ; USE_DRIVE=True
print("best:", MODEL, "PL_SEEDS",PL_SEEDS)''')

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

md("## 1. データ + Drive（失敗時ローカル自動切替）")
code('''SAVE_DIR="/content/bitgrit_best"
if USE_DRIVE:
    try:
        from google.colab import drive; drive.mount("/content/drive", force_remount=True)
        SAVE_DIR="/content/drive/MyDrive/bitgrit_best"; print("✅ Drive成功→再開可")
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
def rank_norm_oof(o):
    r=np.zeros_like(o,dtype=float)
    for _,va in FOLDS: r[va]=rankdata(o[va])/len(va)
    return r
print(f"train {len(texts)}件(TRUE率 {y.mean():.3f}) / test {len(test_texts)}件")''')

md("## 2. QLoRAモデル + ソフトCE学習（全7層LoRA・分類ヘッド学習・fold毎キャッシュ）")
code('''from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
tok=AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token
coll=DataCollatorWithPadding(tok)
class DS(Dataset):
    def __init__(s,texts,labels=None): s.enc=[tok(t,truncation=True,max_length=MAX_LEN) for t in texts]; s.lab=labels
    def __len__(s): return len(s.enc)
    def __getitem__(s,i):
        d=dict(s.enc[i])
        if s.lab is not None: d["labels"]=float(s.lab[i])   # ソフトターゲット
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
        if p.requires_grad: p.data=p.data.float()   # 学習対象はfp32で安定化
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
    if pl_texts:                                   # 擬似ラベル(ソフト)を訓練側に追加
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
                target=torch.stack([1-p,p],dim=1)          # ソフトCE: 分布[1-p,p]
                loss=F.cross_entropy(logits,target)/ACCUM
            sc.scale(loss).backward()
            if (st+1)%ACCUM==0:
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad],1.0)
                sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
        vp=predict(model,vaL); f1b,_=best_f1_rate(y[va],vp); auc=roc_auc_score(y[va],vp)
        print(f"  {tag} f{fold} ep{ep+1} AUC={auc:.4f} F1={f1b:.4f} ({(time.time()-t0)/60:.1f}min) VRAM {vram()}")
        if f1b>best: best,bv,bt=f1b,vp,predict(model,teL)   # F1でエポック選択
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

md("## 3. 学習①: 源モデル(PLなし) → 擬似ラベル生成 → 学習②: PLシード")
code('''# ① 擬似ラベルの源（Qwen3-14B, PLなし）
src_tag=f"src_s{SOURCE_SEED}"
if os.path.exists(f"{SAVE_DIR}/test_{src_tag}.npy"):
    src_test=np.load(f"{SAVE_DIR}/test_{src_tag}.npy"); print("源モデル: キャッシュ利用")
else:
    _,src_test=train_seed(SOURCE_SEED,src_tag)
# ② 源のtest予測 → ソフト擬似ラベル（rank上位20%→TRUE(0.9) / 下位60%→FALSE(0.1)）
rank=rankdata(src_test)/len(src_test)
hi=np.where(rank>=PL_HI)[0]; lo=np.where(rank<=PL_LO)[0]
pl_texts=[test_texts[i] for i in hi]+[test_texts[i] for i in lo]
pl_tgt=np.array([PL_CONF]*len(hi)+[1-PL_CONF]*len(lo))
print(f"擬似ラベル: TRUE側{len(hi)} + FALSE側{len(lo)} = {len(pl_texts)}件(中間{len(test_texts)-len(pl_texts)}除外)")
# ③ PL付きでseedを学習
pl_tags=[]
for sd in PL_SEEDS:
    tg=f"pl_s{sd}"; pl_tags.append(tg)
    if os.path.exists(f"{SAVE_DIR}/test_{tg}.npy"): print(f"{tg}: キャッシュ利用"); continue
    train_seed(sd,tg,pl_texts,pl_tgt)''')

md("## 4. アンサンブル(ランク正規化→等重み平均)→陽性率閾値→提出")
code('''from sklearn.metrics import accuracy_score
oofs=[]; tests=[]
for tg in pl_tags:
    o=rank_norm_oof(np.load(f"{SAVE_DIR}/oof_{tg}.npy"))
    t=rankdata(np.load(f"{SAVE_DIR}/test_{tg}.npy"))/len(test_texts)
    f1,rate=best_f1_rate(y,o); print(f"  {tg}: AUC {roc_auc_score(y,o):.4f} F1 {f1:.4f}")
    oofs.append(o); tests.append(t)
oof_blend=np.mean(oofs,0); test_blend=np.mean(tests,0)
f1,rate=best_f1_rate(y,oof_blend)
print(f"\\n[ブレンド] AUC {roc_auc_score(y,oof_blend):.4f} | F1 {f1:.4f} | 陽性率 {rate:.3f}")
# testに同じ陽性率: ランク上位k件をTRUE
k=int(round(rate*len(test_blend))); order=np.argsort(-test_blend)
pred=np.full(len(test_blend),"FALSE",dtype=object); pred[order[:k]]="TRUE"
pd.DataFrame({"label":pred}).to_csv("submission.csv",index=False)
pd.DataFrame({"id":np.arange(1,len(test_blend)+1),"prob_TRUE":test_blend.round(6)}).to_csv("probs.csv",index=False)
print(f"submission.csv: TRUE {k}/{len(pred)} ({k/len(pred):.3f})")
from google.colab import files
files.download("submission.csv"); files.download("probs.csv")''')

md("""## メモ（上位の勝ち筋＝ここが0.99の差）
- **Qwen3-14B**（Qwen2.5より新しく賢い）＋ **LoRA全7層＋分類ヘッド学習**（容量大）
- **ソフト擬似ラベル(0.9/0.1)＋ソフトCE**：誤りの訂正余地を残し頑健
- **rank上位20%→TRUE / 下位60%→FALSE / 中間除外**：不均衡(29%)に合った非対称設計
- **fold内ランク正規化→等重み平均**：fold/seed間のスケール差に頑健
- **クラス重みなし**（閾値で不均衡対応）／**陽性率ベース閾値**
- 最強は `PL_SEEDS=[111,444,555]`（時間×3）。まず`[111]`で確認→増やす。
- T4でOOMなら `BATCH=1,ACCUM=8` か `MAX_LEN=256`。fold/seed毎キャッシュで再開可。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_best.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
