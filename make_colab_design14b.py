# -*- coding: utf-8 -*-
"""Generate bitgrit_colab_design14b.ipynb — Notion設計を実装:
QLoRA Qwen2.5-14B(4bit)分類器 ＋ ①F1学習 ②シード平均 ③擬似ラベリング（信頼度上位80%）。T4(16GB)準拠。"""
import json
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# Qwen2.5-14B QLoRA分類器 ＋ 設計の3工夫（T4準拠）

Notion設計を実装：**Qwen2.5-14Bで文章を読み、出力層を2値分類に変更**してファインチューン。
- ① **F1で学習**：少数クラス(TRUE)の損失を重くし、F1最適閾値でラベル化
- ② **シード値アンサンブル**：同じ14Bをseedだけ変えて平均→偶然のブレを平準化
- ③ **擬似ラベリング**：testの信頼度上位80%(≈1680件)に仮ラベル→4900+1680=6580で再学習

**4bit量子化でT4(16GB)に収まる**＝ルール準拠（API/外部データ不使用）。

## 使い方
1. ランタイム→**A100推奨**（14Bは重い）/ T4も可 2. 上から実行→Drive→2 jsonl
3. 末尾で `submission.csv`。fold毎キャッシュで中断再開可。
⏱ 14B重い：A100で seed1+擬似 ≈4〜6h / T4 ≈10h超。`SEEDS`/`USE_PSEUDO`/`EPOCHS`で調整。""")

md("## ⚙ CONFIG")
code('''BASE_MODEL = "Qwen/Qwen2.5-14B"  # 重い/OOM時 BATCH=1 か "Qwen/Qwen2.5-7B"
N_FOLDS    = 5
EPOCHS     = 2
MAX_LEN    = 192
BATCH      = 2 ; ACCUM = 8       # 14B-4bitのT4安全(実効16)
LR         = 1e-4 ; LORA_R = 16
LORA_TARGETS = ["q_proj","k_proj","v_proj","o_proj"]
# ① F1学習：少数クラスを重く（pos_weight）。F1閾値は最後に最適化
POS_WEIGHT_BOOST = 1.0           # >1でTRUEをさらに重視（誤検出許容で再現率↑）
# ② シード平均：同じ14Bをseedだけ変えて平均
SEEDS = [42]                     # 例 [42,1,2]（時間×seed数。まず[42]推奨）
# ③ 擬似ラベリング
USE_PSEUDO = True
PSEUDO_KEEP = 0.80               # testの信頼度上位80%を学習に追加
USE_4BIT = True ; USE_DRIVE = True
print("design14b:", BASE_MODEL, "seeds",SEEDS,"pseudo",USE_PSEUDO)''')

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
USE_BF16=DEVICE=="cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE=torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER=(DEVICE=="cuda") and (not USE_BF16)
if DEVICE=="cuda": torch.backends.cuda.matmul.allow_tf32=True
def vram(): return f"{torch.cuda.memory_allocated()/1e9:.1f}/{torch.cuda.get_device_properties(0).total_memory/1e9:.0f}GB" if DEVICE=="cuda" else "cpu"
print("device:", DEVICE, "| precision:", "bf16" if USE_BF16 else "fp16")''')

md("## 1. データ + Drive（失敗時ローカル自動切替）")
code('''SAVE_DIR="/content/bitgrit_design14b"
if USE_DRIVE:
    try:
        from google.colab import drive; drive.mount("/content/drive", force_remount=True)
        SAVE_DIR="/content/drive/MyDrive/bitgrit_design14b"; print("✅ Drive成功→再開可")
    except Exception as e: print("⚠ Drive失敗→ローカル:", repr(e)[:100])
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

md("## 2. QLoRAモデル + 学習関数（seed平均・擬似ラベル対応・fold毎キャッシュ）")
code('''from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import roc_auc_score
tok=AutoTokenizer.from_pretrained(BASE_MODEL)
if tok.pad_token is None: tok.pad_token=tok.eos_token
coll=DataCollatorWithPadding(tok)
enc_tr=tok(train["text"].tolist(),truncation=True,max_length=MAX_LEN)
enc_te=tok(test["text"].tolist(),truncation=True,max_length=MAX_LEN)
class DS(Dataset):
    def __init__(s,enc,lab=None): s.enc=enc; s.lab=lab
    def __len__(s): return len(s.enc["input_ids"])
    def __getitem__(s,i):
        d={k:torch.tensor(v[i]) for k,v in s.enc.items()}
        if s.lab is not None: d["labels"]=torch.tensor(int(s.lab[i]))
        return d
test_ds=DS(enc_te)
def build_model():
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=AMP_DTYPE,bnb_4bit_use_double_quant=True)
    m=AutoModelForSequenceClassification.from_pretrained(BASE_MODEL,num_labels=2,
        quantization_config=bnb,device_map={"":0})
    m.config.pad_token_id=tok.pad_token_id; m.config.use_cache=False
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    return get_peft_model(m,LoraConfig(task_type="SEQ_CLS",r=LORA_R,lora_alpha=2*LORA_R,
        lora_dropout=0.05,target_modules=LORA_TARGETS))
def infer(model,loader):
    model.eval(); out=[]
    with torch.no_grad():
        for b in loader:
            b={k:v.to(DEVICE) for k,v in b.items() if k!="labels"}
            with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
                lo=model(**b).logits
            out.append(torch.softmax(lo.float(),-1)[:,1].cpu().numpy())
    return np.concatenate(out)
def train_fold(k,tr,va,seed,ex_enc,ex_lab,tag):
    cv=f"{SAVE_DIR}/{tag}_s{seed}_f{k}"
    if os.path.exists(cv+"_v.npy"): print(f"  [cache] {tag} s{seed} f{k}"); return np.load(cv+"_v.npy"),np.load(cv+"_t.npy")
    seed_all(seed+k); sc=torch.cuda.amp.GradScaler(enabled=USE_SCALER); model=build_model()
    tre={kk:[vv[i] for i in tr] for kk,vv in enc_tr.items()}; lab=list(y[tr])
    if ex_enc is not None:                                  # ③擬似ラベルを学習に追加
        for kk in tre: tre[kk]=tre[kk]+list(ex_enc[kk])
        lab=lab+list(ex_lab)
    vae={kk:[vv[i] for i in va] for kk,vv in enc_tr.items()}
    trL=DataLoader(DS(tre,lab),batch_size=BATCH,shuffle=True,collate_fn=coll)
    vaL=DataLoader(DS(vae),batch_size=BATCH*4,collate_fn=coll); teL=DataLoader(test_ds,batch_size=BATCH*4,collate_fn=coll)
    yt=np.array(lab); spw=(yt==0).sum()/max((yt==1).sum(),1)*POS_WEIGHT_BOOST   # ①F1学習: 少数クラスを重く
    lossf=torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0,float(spw)],device=DEVICE))
    opt=AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.01)
    steps=(len(trL)//ACCUM)*EPOCHS; sch=get_linear_schedule_with_warmup(opt,int(.05*steps),steps)
    best=-1; bv=bt=None
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad(); t0=time.time()
        for bi,b in enumerate(trL):
            lb=b.pop("labels").to(DEVICE); b={kk:v.to(DEVICE) for kk,v in b.items()}
            with torch.autocast(("cuda" if DEVICE=="cuda" else "cpu"),dtype=AMP_DTYPE,enabled=(DEVICE=="cuda")):
                loss=lossf(model(**b).logits,lb)/ACCUM
            sc.scale(loss).backward()
            if (bi+1)%ACCUM==0:
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
                sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
        vp=infer(model,vaL); a=roc_auc_score(y[va],vp); print(f"  {tag} s{seed} f{k} ep{ep} AUC={a:.4f} ({time.time()-t0:.0f}s) VRAM {vram()}")
        if a>best: best,bv,bt=a,vp,infer(model,teL)
    np.save(cv+"_v.npy",bv); np.save(cv+"_t.npy",bt); del model; gc.collect(); torch.cuda.empty_cache()
    return bv,bt
def run_stage(tag,ex_enc=None,ex_lab=None):   # ②seed平均：seedごとに学習し平均
    oof=np.zeros(len(y)); pred=np.zeros(len(test))
    for k,(tr,va) in enumerate(FOLDS):
        vs=[]; ts=[]
        for s in SEEDS:
            v,t=train_fold(k,tr,va,s,ex_enc,ex_lab,tag); vs.append(v); ts.append(t)
        oof[va]=np.mean(vs,0); pred+=np.mean(ts,0)/N_FOLDS
    print(f"[{tag}] OOF AUC={roc_auc_score(y,oof):.4f}")
    return oof,pred''')

md("## 3. ①通常学習（seed平均） → ③擬似ラベリング → 再学習")
code('''# Stage1: 通常学習
oof,pred=run_stage("s1")
# ③擬似ラベリング：testの信頼度上位80%を採用（信頼度=|prob-0.5|）
if USE_PSEUDO:
    conf=np.abs(pred-0.5); thr=np.quantile(conf,1-PSEUDO_KEEP)
    keep=np.where(conf>=thr)[0]; plab=(pred[keep]>=0.5).astype(int)
    ptxt=[test["text"].tolist()[i] for i in keep]
    ex=tok(ptxt,truncation=True,max_length=MAX_LEN)
    print(f"擬似ラベル: {len(keep)}件採用 (TRUE={int(plab.sum())}/FALSE={int((1-plab).sum())}) → 学習{len(y)}+{len(keep)}={len(y)+len(keep)}件")
    oof,pred=run_stage("s2",ex,plab)   # 4900+擬似 で再学習''')

md("## 4. ①F1最適閾値 → 提出")
code('''from sklearn.metrics import f1_score, average_precision_score
b=(0,.5)
for t in np.linspace(.05,.95,181):
    s=f1_score(y,(oof>=t).astype(int))
    if s>b[0]: b=(s,t)
print(f"最終 OOF: AUC={roc_auc_score(y,oof):.4f} PR-AUC={average_precision_score(y,oof):.4f} bestF1={b[0]:.4f} @thr={b[1]:.3f}")
pd.DataFrame({"label":np.where(pred>=b[1],"TRUE","FALSE")}).to_csv("submission.csv",index=False)
pd.DataFrame({"id":np.arange(1,len(pred)+1),"prob_TRUE":pred.round(6)}).to_csv("probs.csv",index=False)
from google.colab import files
files.download("submission.csv"); files.download("probs.csv")
print("→ submission.csv 提出")''')

md("""## メモ（設計の3工夫の実装箇所）
- ① **F1で学習**：少数クラス(TRUE)を `pos_weight` で重く＋最後にF1最大の閾値を採用（`POS_WEIGHT_BOOST>1`で再現率重視に）
- ② **シード平均**：`SEEDS=[42,1,2]` で同じ14Bをseedだけ変えて平均（時間×seed数）
- ③ **擬似ラベリング**：testの信頼度上位`PSEUDO_KEEP`(80%)に仮ラベル→6580件で再学習（s2）
- 14Bが重い場合：`SEEDS=[42]` / `USE_PSEUDO=False` / `EPOCHS=1` / `BATCH=1,ACCUM=16` / 7Bに。
- VRAM表示が16GB超/OOMなら BATCH/MAX_LEN を下げる。fold毎キャッシュで中断再開可。""")

nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[],"gpuType":"T4"},
    "kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s.split("\n")]
    if c["source"]: c["source"][-1]=c["source"][-1].rstrip("\n")
import os as _os
_out=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"bitgrit_colab_design14b.ipynb")
json.dump(nb,open(_out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("wrote",_out,"(%d cells)"%len(cells))
