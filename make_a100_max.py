# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_a100_max.ipynb — A100フル活用、制限なし最高スコア版。
Qwen3-14B QLoRA + LoRA全7層 + 源2シード + PL5シード + PL2ラウンド + MAX512."""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# A100フル活用版 — Qwen3-14B + 5シード + 擬似ラベル2ラウンド

T4制限なし。A100(40GB)で最高スコアを目指す構成。
- **MAX_LEN=512 / LORA_R=32 / EPOCHS=4 / BATCH=4**（A100最適）
- **源モデル2シード[111,222]** → ブレンドPL → **PLシード5本[111,222,333,444,555]** → 提出①
- **擬似ラベル2ラウンド目** PL1ブレンドからさらに絞った PL2 → 3シード → 提出②

⏱ 推定時間: A100で **約22〜30時間**（fold/seedキャッシュで中断再開可）""")

md("## ⚙ CONFIG")
code('''MODEL = "Qwen/Qwen3-14B"
N_FOLDS=5; EPOCHS=4; MAX_LEN=512
BATCH=4; ACCUM=2           # 実効バッチ=8、A100でBATCH=4まで安全
LR=8e-5                    # 大バッチに合わせて微調整
LORA_R=32; LORA_ALPHA=64   # 16→32で容量増大
LORA_TARGETS=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
MODULES_TO_SAVE=["score"]
# --- 擬似ラベリング設定 ---
SOURCE_SEEDS=[111,222]              # 源モデル2本: ブレンドでPL品質向上
PL_SEEDS=[111,222,333,444,555]      # PLシード5本: 5アンサンブル → 提出①
PL2_SEEDS=[111,222,333]             # 2ラウンドPLシード3本 → 提出②
PL_HI=0.85; PL_LO=0.55; PL_CONF=0.92    # 上位15%=TRUE(0.92)/下位55%=FALSE
PL2_HI=0.90; PL2_LO=0.50; PL2_CONF=0.95 # 2ラウンドは更に絞り高精度
USE_DRIVE=True
print("A100 MAX:", MODEL)
print(f"  MAX_LEN={MAX_LEN} | LORA_R={LORA_R} | EPOCHS={EPOCHS} | BATCH={BATCH}x{ACCUM}")
print(f"  SOURCE: {SOURCE_SEEDS} | PL1: {PL_SEEDS} | PL2: {PL2_SEEDS}")''')

md("## 0. セットアップ")
code('''!pip -q install -U transformers peft accelerate bitsandbytes 2>/dev/null
print("ok")''')

code('''import os, json, time, random, gc, numpy as np, pandas as pd, torch
import torch.nn.functional as F, warnings
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
set_seed()
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
USE_BF16=DEVICE=="cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE=torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER=(DEVICE=="cuda") and (not USE_BF16)
if DEVICE=="cuda": torch.backends.cuda.matmul.allow_tf32=True
def vram():
    if DEVICE!="cuda": return "cpu"
    a=torch.cuda.memory_allocated()/1e9; t=torch.cuda.get_device_properties(0).total_memory/1e9
    return f"{a:.1f}/{t:.0f}GB"
print("device:", DEVICE, "|", "bf16" if USE_BF16 else "fp16", "| VRAM:", vram())''')

md("## 1. データ読み込み + Drive")
code('''SAVE_DIR="/content/bitgrit_a100max"
if USE_DRIVE:
    try:
        from google.colab import drive; drive.mount("/content/drive",force_remount=True)
        SAVE_DIR="/content/drive/MyDrive/bitgrit_a100max"; print("Drive OK →", SAVE_DIR)
    except Exception as e: print("Drive失敗→ローカル:", repr(e)[:80])
os.makedirs(SAVE_DIR,exist_ok=True); print("保存先:", SAVE_DIR)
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
    return best,bk/len(yt)
def rank_norm_oof(o):
    r=np.zeros_like(o,dtype=float)
    for _,va in FOLDS: r[va]=rankdata(o[va])/len(va)
    return r
print(f"train {len(texts)}件(TRUE率{y.mean():.3f}) / test {len(test_texts)}件")''')

md("## 2. QLoRAモデル + ソフトCE学習（全7層LoRA・LORA_R=32・MAX_LEN=512）")
code('''from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,get_linear_schedule_with_warmup,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
from torch.utils.data import Dataset,DataLoader
tok=AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token
coll=DataCollatorWithPadding(tok)
class DS(Dataset):
    def __init__(s,texts,labels=None):
        s.enc=[tok(t,truncation=True,max_length=MAX_LEN) for t in texts]; s.lab=labels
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
    m=get_peft_model(m,LoraConfig(task_type="SEQ_CLS",r=LORA_R,lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,target_modules=LORA_TARGETS,modules_to_save=MODULES_TO_SAVE))
    for p in m.parameters():
        if p.requires_grad: p.data=p.data.float()
    m.print_trainable_parameters()
    return m
@torch.no_grad()
def predict(model,loader):
    model.eval(); out=[]
    for b in loader:
        b={k:v.to(DEVICE) for k,v in b.items() if k!="labels"}
        with torch.autocast("cuda",dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
            lo=model(**b).logits
        out.append(F.softmax(lo.float(),-1)[:,1].cpu().numpy())
    return np.concatenate(out)
def train_fold(fold,tr,va,seed,tag,pl_texts=None,pl_tgt=None):
    cv=f"{SAVE_DIR}/{tag}_f{fold}"
    if os.path.exists(cv+"_v.npy"):
        print(f"  [cache] {tag} f{fold}"); return np.load(cv+"_v.npy"),np.load(cv+"_t.npy")
    set_seed(seed+fold); sc=torch.cuda.amp.GradScaler(enabled=USE_SCALER)
    model=build_model()
    trT=[texts[i] for i in tr]; trY=y[tr].astype(float)
    if pl_texts:
        trT=trT+list(pl_texts); trY=np.concatenate([trY,pl_tgt])
    trL=DataLoader(DS(trT,trY),batch_size=BATCH,shuffle=True,collate_fn=coll,drop_last=True)
    vaL=DataLoader(DS([texts[i] for i in va]),batch_size=BATCH*4,collate_fn=coll)
    teL=DataLoader(DS(test_texts),batch_size=BATCH*4,collate_fn=coll)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.01)
    steps=(len(trL)//ACCUM)*EPOCHS; sch=get_linear_schedule_with_warmup(opt,int(.06*steps),steps)
    best=-1; bv=bt=None
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad(); t0=time.time(); run=0; ns=0
        for st,b in enumerate(trL):
            p=b.pop("labels").to(DEVICE).float()
            b={k:v.to(DEVICE) for k,v in b.items()}
            with torch.autocast("cuda",dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
                logits=model(**b).logits
                target=torch.stack([1-p,p],dim=1)
                loss=F.cross_entropy(logits,target)/ACCUM
            sc.scale(loss).backward(); run+=loss.item()*ACCUM; ns+=1
            if (st+1)%ACCUM==0:
                sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad],1.0)
                sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
            if (st+1)%50==0:
                print(f"  {tag} f{fold} ep{ep+1} step{st+1}/{len(trL)} loss={run/ns:.4f} VRAM={vram()}")
        vp=predict(model,vaL); f1b,_=best_f1_rate(y[va],vp); auc=roc_auc_score(y[va],vp)
        mark=" *best" if f1b>best else ""
        print(f"  {tag} f{fold} ep{ep+1}: AUC={auc:.4f} F1={f1b:.4f} ({(time.time()-t0)/60:.1f}min){mark}")
        if f1b>best: best,bv,bt=f1b,vp,predict(model,teL)
    np.save(cv+"_v.npy",bv); np.save(cv+"_t.npy",bt)
    del model; gc.collect(); torch.cuda.empty_cache()
    return bv,bt
def train_seed(seed,tag,pl_texts=None,pl_tgt=None):
    oof=np.zeros(len(y)); pred=np.zeros(len(test_texts))
    for f,(tr,va) in enumerate(FOLDS):
        v,t=train_fold(f,tr,va,seed,tag,pl_texts,pl_tgt)
        oof[va]=v; pred+=t/N_FOLDS
    np.save(f"{SAVE_DIR}/oof_{tag}.npy",oof); np.save(f"{SAVE_DIR}/test_{tag}.npy",pred)
    f1b,rate=best_f1_rate(y,rank_norm_oof(oof))
    print(f"[{tag}] OOF F1={f1b:.4f} (陽性率{rate:.3f})")
    return oof,pred
def make_submission(blend_tags,filename,label_suffix=""):
    oofs=[]; tests=[]
    for tg in blend_tags:
        o=rank_norm_oof(np.load(f"{SAVE_DIR}/oof_{tg}.npy"))
        t=rankdata(np.load(f"{SAVE_DIR}/test_{tg}.npy"))/len(test_texts)
        f1,rate=best_f1_rate(y,o); auc=roc_auc_score(y,o)
        print(f"  {tg}: AUC={auc:.4f} F1={f1:.4f}")
        oofs.append(o); tests.append(t)
    oof_b=np.mean(oofs,0); test_b=np.mean(tests,0)
    f1,rate=best_f1_rate(y,oof_b)
    print(f"[ブレンド{label_suffix}] AUC={roc_auc_score(y,oof_b):.4f} | F1={f1:.4f} | 陽性率={rate:.3f}")
    k=int(round(rate*len(test_b))); order=np.argsort(-test_b)
    pred=np.full(len(test_b),"FALSE",dtype=object); pred[order[:k]]="TRUE"
    pd.DataFrame({"label":pred}).to_csv(filename,index=False)
    print(f"→ {filename}: TRUE {k}/{len(pred)}")
    return test_b,rate
print("モデル定義完了")''')

md("## 3. 学習① — 源モデル2シード(PLなし) → テスト予測ブレンドでPL生成")
code('''# ---- 源モデル学習（PLなし）----
for sd in SOURCE_SEEDS:
    tg=f"src_s{sd}"
    if os.path.exists(f"{SAVE_DIR}/test_{tg}.npy"):
        print(f"{tg}: キャッシュ利用")
    else:
        train_seed(sd,tg)
# ---- 源モデルのテスト予測をブレンド → PL生成 ----
src_tests=[np.load(f"{SAVE_DIR}/test_src_s{sd}.npy") for sd in SOURCE_SEEDS]
src_blend=np.mean([rankdata(t)/len(t) for t in src_tests],axis=0)
rank=src_blend
hi=np.where(rank>=PL_HI)[0]; lo=np.where(rank<=PL_LO)[0]
pl_texts=[test_texts[i] for i in hi]+[test_texts[i] for i in lo]
pl_tgt=np.array([PL_CONF]*len(hi)+[1-PL_CONF]*len(lo))
print(f"\\nPL1: TRUE側{len(hi)}({PL_HI:.0%}以上) + FALSE側{len(lo)}({PL_LO:.0%}以下) = {len(pl_texts)}件")
print(f"  中間帯 {len(test_texts)-len(pl_texts)}件除外 | ソフト値 {PL_CONF}/{1-PL_CONF:.2f}")''')

md("## 4. 学習② — PLシード5本[111,222,333,444,555] → 提出①")
code('''pl1_tags=[]
for sd in PL_SEEDS:
    tg=f"pl_s{sd}"; pl1_tags.append(tg)
    if os.path.exists(f"{SAVE_DIR}/test_{tg}.npy"): print(f"{tg}: キャッシュ利用"); continue
    train_seed(sd,tg,pl_texts,pl_tgt)
# ---- 提出①: PL1シード5本アンサンブル ----
print("\\n=== 提出① PL1 5シードアンサンブル ===")
pl1_test_blend,pl1_rate=make_submission(pl1_tags,"submission_pl1.csv","(PL1-5seed)")
from google.colab import files; files.download("submission_pl1.csv")
print("\\n↑ 提出①をダウンロード。PL2学習中に先に提出可。")''')

md("## 5. 学習③ — PL1ブレンドから2ラウンド目PL生成 → PLシード3本 → 提出②")
code('''# ---- PL1ブレンドから更に絞った2ラウンド目PL ----
pl1_tests=[np.load(f"{SAVE_DIR}/test_{tg}.npy") for tg in pl1_tags]
pl1_blend_raw=np.mean([rankdata(t)/len(t) for t in pl1_tests],axis=0)
rank2=pl1_blend_raw
hi2=np.where(rank2>=PL2_HI)[0]; lo2=np.where(rank2<=PL2_LO)[0]
pl2_texts=[test_texts[i] for i in hi2]+[test_texts[i] for i in lo2]
pl2_tgt=np.array([PL2_CONF]*len(hi2)+[1-PL2_CONF]*len(lo2))
print(f"PL2: TRUE側{len(hi2)}({PL2_HI:.0%}以上) + FALSE側{len(lo2)}({PL2_LO:.0%}以下) = {len(pl2_texts)}件")
print(f"  中間帯 {len(test_texts)-len(pl2_texts)}件除外 | ソフト値 {PL2_CONF}/{1-PL2_CONF:.2f}")
# ---- PL2シード学習 ----
pl2_tags=[]
for sd in PL2_SEEDS:
    tg=f"pl2_s{sd}"; pl2_tags.append(tg)
    if os.path.exists(f"{SAVE_DIR}/test_{tg}.npy"): print(f"{tg}: キャッシュ利用"); continue
    train_seed(sd,tg,pl2_texts,pl2_tgt)
# ---- 提出②: PL2シード3本のみ（更に高品質PL） ----
print("\\n=== 提出② PL2 3シードアンサンブル ===")
pl2_test_blend,pl2_rate=make_submission(pl2_tags,"submission_pl2.csv","(PL2-3seed)")
files.download("submission_pl2.csv")''')

md("## 6. 最終提出 — PL1+PL2全8シード大アンサンブル")
code('''# ---- 全シードを混ぜた最終提出 ----
all_tags=pl1_tags+pl2_tags
print(f"=== 最終提出: PL1({len(pl1_tags)}) + PL2({len(pl2_tags)}) = 全{len(all_tags)}シード ===")
_,_=make_submission(all_tags,"submission_final.csv","(全8シード)")
files.download("submission_final.csv")
print("\\n完了！提出①→②→最終 の順にスコアが上がるはず。")''')

md("""## スコア向上のポイント（A100MAX版で何が変わるか）

| 設定 | 現行(best) | A100MAX | 効果 |
|------|-----------|---------|------|
| MAX_LEN | 384 | **512** | 長い文章の後半まで読む |
| LORA_R | 16 | **32** | モデル容量2倍 |
| EPOCHS | 3 | **4** | 収束精度向上 |
| BATCH | 2 | **4** | 勾配推定安定化 |
| 源シード | 1本 | **2本** | PL品質向上 |
| PLシード | 1本 | **5本** | アンサンブル多様性 |
| PLラウンド | 1回 | **2回** | 予測精度の自己改善 |

現行OOF F1 ≈ 0.979、提出 0.98293 → **0.990+** を狙う。""")

nb={"cells":cells,"metadata":{
    "accelerator":"GPU","colab":{"provenance":[],"gpuType":"A100"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},
    "language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_a100_max.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
