"""Validate bitgrit_colab_design14b.ipynb: syntax + train loop (seed-avg + pseudo) on CPU tiny."""
import json, ast, os, shutil, numpy as np, pandas as pd, torch, time, random, gc, warnings
warnings.filterwarnings("ignore")
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_design14b.ipynb")
nb = json.load(open(NB, encoding="utf-8"))
errs=0
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    src="".join(c["source"]); code="\n".join("" if l.lstrip().startswith(("!","%")) else l for l in src.split("\n"))
    try: ast.parse(code)
    except SyntaxError as e: errs+=1; print("SYNTAX cell",i,e)
print("syntax errors:", errs)
a="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
print("14B:", "Qwen/Qwen2.5-14B" in a, "| seed-avg:", "def run_stage" in a, "| pseudo:", "PSEUDO_KEEP" in a,
      "| F1 weight:", "POS_WEIGHT_BOOST" in a, "| 4bit:", "load_in_4bit=True" in a)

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
DEVICE="cpu"; AMP_DTYPE=torch.float32; USE_SCALER=False
N_FOLDS=2; EPOCHS=1; MAX_LEN=64; BATCH=8; ACCUM=2; LR=1e-4; LORA_R=8
POS_WEIGHT_BOOST=1.0; SEEDS=[42]
BASE_MODEL="distilbert-base-uncased"; LORA_TARGETS=["q_lin","v_lin"]
skf=StratifiedKFold(2,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
def seed_all(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def vram(): return "cpu"
SAVE_DIR="_cache_d14"; shutil.rmtree(SAVE_DIR,ignore_errors=True); os.makedirs(SAVE_DIR,exist_ok=True)
# distilbertはBitsAndBytes不可→build_modelをfp32/非4bitに差替えて、run_stage/train_foldのロジックを検証
src=cell_with("def build_model")
src=src.replace('''    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=AMP_DTYPE,bnb_4bit_use_double_quant=True)
    m=AutoModelForSequenceClassification.from_pretrained(BASE_MODEL,num_labels=2,
        quantization_config=bnb,device_map={"":0})
    m.config.pad_token_id=tok.pad_token_id; m.config.use_cache=False
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)''',
'''    m=AutoModelForSequenceClassification.from_pretrained(BASE_MODEL,num_labels=2,torch_dtype=torch.float32)
    m.config.use_cache=False; m=m.to(DEVICE)''')
src=src.replace("from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training","from peft import LoraConfig, get_peft_model")
src=src.replace("from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, BitsAndBytesConfig","from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup")
G=dict(globals()); exec(src,G)
run_stage=G["run_stage"]; tok=G["tok"]
oof,pred=run_stage("s1")
print("stage1 OK | oof finite:",bool(np.isfinite(oof).all()))
# 擬似ラベルで再学習（extra経路）
conf=np.abs(pred-0.5); keep=np.where(conf>=np.quantile(conf,0.2))[0]
plab=(pred[keep]>=0.5).astype(int); ptxt=[test["text"].tolist()[i] for i in keep]
ex=tok(ptxt,truncation=True,max_length=MAX_LEN)
oof2,pred2=run_stage("s2",ex,plab)
print("stage2(pseudo) OK | oof finite:",bool(np.isfinite(oof2).all()),"pred finite:",bool(np.isfinite(pred2).all()))
shutil.rmtree(SAVE_DIR,ignore_errors=True)
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
