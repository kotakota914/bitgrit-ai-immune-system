"""Validate bitgrit_colab_best.ipynb: syntax + soft-CE QLoRA train loop (CPU tiny)."""
import json, ast, os, shutil, numpy as np, pandas as pd, torch, time, random, gc, warnings
import torch.nn.functional as F
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_best.ipynb")
nb = json.load(open(NB, encoding="utf-8"))
errs=0
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    src="".join(c["source"]); code="\n".join("" if l.lstrip().startswith(("!","%")) else l for l in src.split("\n"))
    try: ast.parse(code)
    except SyntaxError as e: errs+=1; print("SYNTAX cell",i,e)
print("syntax errors:", errs)
a="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
print("Qwen3-14B:", "Qwen/Qwen3-14B" in a, "| 7層LoRA:", "gate_proj" in a and "down_proj" in a,
      "| score head:", 'MODULES_TO_SAVE=["score"]' in a, "| softCE:", "torch.stack([1-p,p]" in a,
      "| rank blend:", "rank_norm_oof" in a, "| pseudo soft:", "PL_CONF" in a)

def cell_with(sig):
    for c in nb["cells"]:
        if c["cell_type"]=="code" and sig in "".join(c["source"]): return "".join(c["source"])
    raise AssertionError(sig)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
df=load_jsonl(DATA)
df=pd.concat([df[df.label=="TRUE"].head(16),df[df.label=="FALSE"].head(16)]).reset_index(drop=True)
texts=df["text"].tolist(); y=(df.label=="TRUE").astype(int).values; test_texts=texts[:8]
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
DEVICE="cpu"; AMP_DTYPE=torch.float32; USE_SCALER=False
N_FOLDS=2; EPOCHS=1; MAX_LEN=64; BATCH=8; ACCUM=2; LR=1e-4; LORA_R=8
MODEL="distilbert-base-uncased"; LORA_TARGETS=["q_lin","v_lin"]; MODULES_TO_SAVE=["classifier"]
FOLDS=list(StratifiedKFold(2,shuffle=True,random_state=42).split(texts,y))
def set_seed(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def vram(): return "cpu"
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
SAVE_DIR="_cache_best"; shutil.rmtree(SAVE_DIR,ignore_errors=True); os.makedirs(SAVE_DIR,exist_ok=True)
# build_model cell: 4bit→fp32差替えで loop を検証
src=cell_with("def build_model")
src=src.replace('''    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=AMP_DTYPE)
    m=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2,quantization_config=bnb)
    m.config.pad_token_id=tok.pad_token_id; m.config.use_cache=False
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)''',
'''    m=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2,torch_dtype=torch.float32).to(DEVICE)
    m.config.use_cache=False''')
src=src.replace("from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training","from peft import LoraConfig, get_peft_model")
src=src.replace("from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, BitsAndBytesConfig","from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup")
G=dict(globals()); exec(src,G)
ts=G["train_seed"]
oof,pred=ts(111,"src_s111")
print("source train OK | oof finite:",bool(np.isfinite(oof).all()))
# pseudo soft + PL
rk=rankdata(pred)/len(pred); hi=np.where(rk>=0.8)[0]; lo=np.where(rk<=0.6)[0]
plt=[test_texts[i] for i in hi]+[test_texts[i] for i in lo]; ptg=np.array([0.9]*len(hi)+[0.1]*len(lo))
if plt:
    o2,p2=ts(444,"pl_s444",plt,ptg)
    print("PL(soft) train OK | finite:",bool(np.isfinite(o2).all()) and bool(np.isfinite(p2).all()))
else: print("PL skip (tiny data)")
shutil.rmtree(SAVE_DIR,ignore_errors=True)
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
