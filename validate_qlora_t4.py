"""Validate bitgrit_colab_qlora_t4.ipynb: syntax + config + QLoRA train loop (CPU, fp32 tiny)."""
import json, ast, os, shutil, numpy as np, pandas as pd, torch, time, random, gc, warnings
warnings.filterwarnings("ignore")
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_qlora_t4.ipynb")
nb = json.load(open(NB, encoding="utf-8"))
errs=0
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    src="".join(c["source"]); code="\n".join("" if l.lstrip().startswith(("!","%")) else l for l in src.split("\n"))
    try: ast.parse(code)
    except SyntaxError as e: errs+=1; print(f"[SYNTAX] cell {i}: {e}")
print("syntax errors:", errs)
allsrc="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
print("Qwen2.5-7B:", "Qwen/Qwen2.5-7B" in allsrc, "| 4bit QLoRA:", "load_in_4bit=True" in allsrc,
      "| kbit prep:", "prepare_model_for_kbit_training" in allsrc, "| SEQ_CLS:", 'task_type="SEQ_CLS"' in allsrc,
      "| fp16 auto:", "is_bf16_supported" in allsrc, "| fold cache:", "ql_f{k}" in allsrc)
def cell_with(sig):
    for c in nb["cells"]:
        if c["cell_type"]=="code" and sig in "".join(c["source"]): return "".join(c["source"])
    raise AssertionError(sig)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
df=load_jsonl(DATA)
df=pd.concat([df[df.label=="TRUE"].head(16),df[df.label=="FALSE"].head(16)]).reset_index(drop=True)
train=df[["label","text"]].copy(); test=df[["text"]].head(8).copy()
y=(train["label"]=="TRUE").astype(int).values
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import roc_auc_score
DEVICE="cpu"; AMP_DTYPE=torch.float32; USE_SCALER=False; USE_4BIT=False
N_FOLDS=2; EPOCHS=1; MAX_LEN=64; BATCH=8; ACCUM=2; LR=1e-4; LORA_R=8
BASE_MODEL="distilbert-base-uncased"; LORA_TARGETS=["q_lin","v_lin"]
skf=StratifiedKFold(2,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
def seed_all(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def vram(): return "cpu"
SAVE_DIR="_cache_ql"; shutil.rmtree(SAVE_DIR,ignore_errors=True); os.makedirs(SAVE_DIR,exist_ok=True)
src=cell_with("def build_model").split("oof=np.zeros(len(y))")[0]
G=dict(globals()); exec(src,G)
bv,bt=G["train_fold"](0,FOLDS[0][0],FOLDS[0][1])
print("QLoRA train OK | val finite:",bool(np.isfinite(bv).all()),"test finite:",bool(np.isfinite(bt).all()))
shutil.rmtree(SAVE_DIR,ignore_errors=True)
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
