"""Validate bitgrit_colab_fgm.ipynb: syntax + config + FGM adversarial train path (CPU)."""
import json, ast, os, shutil, numpy as np, pandas as pd, torch, time, gc, random, warnings
warnings.filterwarnings("ignore")
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_fgm.ipynb")
nb = json.load(open(NB, encoding="utf-8"))
errs = 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    src = "".join(c["source"])
    code = "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in src.split("\n"))
    try: ast.parse(code)
    except SyntaxError as e: errs += 1; print(f"[SYNTAX] cell {i}: {e}")
print("syntax errors:", errs)
allsrc = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
print("FGM class:", "class FGM" in allsrc, "| USE_FGM:", "USE_FGM   = True" in allsrc,
      "| fgm in loop:", "fgm.attack()" in allsrc, "| cache_fgm:", "bitgrit_cache_fgm" in allsrc,
      "| no a100 cache:", "bitgrit_cache_a100" not in allsrc)

def cell_with(sig):
    for c in nb["cells"]:
        if c["cell_type"]=="code" and sig in "".join(c["source"]): return "".join(c["source"])
    raise AssertionError(sig)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
df = load_jsonl(DATA)
df = pd.concat([df[df.label=="TRUE"].head(20), df[df.label=="FALSE"].head(20)]).reset_index(drop=True)
train = df[["label","text"]].copy(); test = df[["text"]].head(10).copy()
y = (train["label"]=="TRUE").astype(int).values
ns={"np":np,"pd":pd,"train":train.head(8),"test":train.head(8)}; exec(cell_with("def feat_one"),ns)
print("structural:",ns["build_feats"](train.head(8)["text"].tolist()).shape)

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup, DataCollatorWithPadding)
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
DEVICE="cpu"; AMP_DTYPE=torch.float16; USE_SCALER=False; N_FOLDS=2; SEEDS=[42]
USE_FGM=True; FGM_EPS=0.5   # FGMを有効化して敵対パスをテスト
skf=StratifiedKFold(2,shuffle=True,random_state=42); FOLDS=list(skf.split(train,y))
def seed_all(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s)
MODEL_CFG={"default":dict(max_len=64,batch=8,accum=2,epochs=1,lr=2e-5)}
SAVE_DIR="_cache_fgm"; shutil.rmtree(SAVE_DIR,ignore_errors=True); os.makedirs(SAVE_DIR,exist_ok=True)
src=cell_with("class FGM"); G=dict(globals()); exec(src.split("for mn in MODEL_LIST")[0], G)
o,p=G["train_model_seedavg"]("distilbert-base-uncased",ckpt_tag="fgmtest")
print("FGM train OK | oof finite:",bool(np.isfinite(o).all()),"pred finite:",bool(np.isfinite(p).all()))
shutil.rmtree(SAVE_DIR,ignore_errors=True)
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
