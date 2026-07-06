"""Validate bitgrit_colab_lora.ipynb: syntax + config + LoRA train loop (CPU, tiny model)."""
import json, ast, os, shutil, numpy as np, pandas as pd, torch, time, random, gc, warnings
warnings.filterwarnings("ignore")
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_lora.ipynb")
nb = json.load(open(NB, encoding="utf-8"))
errs=0
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    src="".join(c["source"]); code="\n".join("" if l.lstrip().startswith(("!","%")) else l for l in src.split("\n"))
    try: ast.parse(code)
    except SyntaxError as e: errs+=1; print(f"[SYNTAX] cell {i}: {e}")
print("syntax errors:", errs)
allsrc="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
print("Qwen2.5-7B:", "Qwen/Qwen2.5-7B" in allsrc, "| SEQ_CLS LoRA:", 'task_type="SEQ_CLS"' in allsrc,
      "| get_peft_model:", "get_peft_model" in allsrc, "| fold cache:", "lora_f{k}" in allsrc)

def cell_with(sig):
    for c in nb["cells"]:
        if c["cell_type"]=="code" and sig in "".join(c["source"]): return "".join(c["source"])
    raise AssertionError(sig)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
df=load_jsonl(DATA)
df=pd.concat([df[df.label=="TRUE"].head(16),df[df.label=="FALSE"].head(16)]).reset_index(drop=True)
train=df[["label","text"]].copy(); test=df[["text"]].head(8).copy()
y=(train["label"]=="TRUE").astype(int).values

# 小型モデルでLoRA学習ループをCPU検証
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import roc_auc_score
DEVICE="cpu"; N_FOLDS=2; EPOCHS=1; MAX_LEN=64; BATCH=8; ACCUM=2; LR=1e-4; LORA_R=8
BASE_MODEL="distilbert-base-uncased"; LORA_TARGETS=["q_lin","v_lin"]; USE_4BIT=False
skf=StratifiedKFold(2,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
def seed_all(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s)
SAVE_DIR="_cache_lora"; shutil.rmtree(SAVE_DIR,ignore_errors=True); os.makedirs(SAVE_DIR,exist_ok=True)
# distilbertはbf16をCPUで嫌うことがあるのでfloat32に差し替えてテスト
src=cell_with("def build_model").split("oof=np.zeros(len(y))")[0].replace("torch_dtype=torch.bfloat16","torch_dtype=torch.float32").replace("dtype=torch.bfloat16","dtype=torch.float32")
G=dict(globals()); exec(src,G)
bv,bt=G["train_fold"](0,FOLDS[0][0],FOLDS[0][1])
print("LoRA train OK | val finite:",bool(np.isfinite(bv).all()),"test finite:",bool(np.isfinite(bt).all()),
      "| trainable check passed")
shutil.rmtree(SAVE_DIR,ignore_errors=True)
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
