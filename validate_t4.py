"""Validate bitgrit_colab_t4.ipynb: syntax + config + structural + encoder train loop (CPU tiny)."""
import json, ast, os, shutil, numpy as np, pandas as pd, torch, time, random, gc, warnings
warnings.filterwarnings("ignore")
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_t4.ipynb")
nb = json.load(open(NB, encoding="utf-8"))
errs=0
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    src="".join(c["source"]); code="\n".join("" if l.lstrip().startswith(("!","%")) else l for l in src.split("\n"))
    try: ast.parse(code)
    except SyntaxError as e: errs+=1; print(f"[SYNTAX] cell {i}: {e}")
print("syntax errors:", errs)
allsrc="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
print("Qwen2.5-14B:", "Qwen/Qwen2.5-14B" in allsrc, "| 4bit:", "load_in_4bit=True" in allsrc,
      "| 7B fallback:", "Qwen/Qwen2.5-7B" in allsrc, "| grad_ckpt:", "gradient_checkpointing_enable" in allsrc,
      "| T4 batch:", "ENC_BATCH  = 8" in allsrc, "| fp16 auto:", "is_bf16_supported" in allsrc)

def cell_with(sig):
    for c in nb["cells"]:
        if c["cell_type"]=="code" and sig in "".join(c["source"]): return "".join(c["source"])
    raise AssertionError(sig)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
df=load_jsonl(DATA)
df=pd.concat([df[df.label=="TRUE"].head(16),df[df.label=="FALSE"].head(16)]).reset_index(drop=True)
train=df[["label","text"]].copy(); test=df[["text"]].head(8).copy()
y=(train["label"]=="TRUE").astype(int).values
ns={"np":np,"pd":pd,"train":train,"test":train.head(8)}; exec(cell_with("def feat_one"),ns)
print("structural:",ns["Xs_tr"].shape,"finite",bool(np.isfinite(ns["Xs_tr"]).all()))

# encoder cell: provide globals, override ENCODERS to a tiny model, run train_enc
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer
g=dict(globals())
g.update(dict(USE_ENCODERS=True, ENCODERS=["distilbert-base-uncased"], N_FOLDS=2, EPOCHS=1,
    ENC_BATCH=8, ENC_ACCUM=2, ENC_MAXLEN=64, LR_LARGE=1e-5, DEVICE="cpu", AMP_DTYPE=torch.float16,
    USE_SCALER=False, SAVE_DIR="_cache_t4", train=train, test=test, y=y,
    OOF={}, PRED={}, np=np, pd=pd, torch=torch, time=time, gc=gc, os=os, AutoTokenizer=AutoTokenizer,
    roc_auc_score=roc_auc_score))
def seed_all(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s)
g["seed_all"]=seed_all
g["vram"]=lambda: "cpu"
shutil.rmtree("_cache_t4",ignore_errors=True); os.makedirs("_cache_t4",exist_ok=True)
skf=StratifiedKFold(2,shuffle=True,random_state=42); g["FOLDS"]=list(skf.split(train,y)); g["skf"]=skf
exec(cell_with("if USE_ENCODERS:"),g)
print("encoder OOF keys:", [k for k in g["OOF"]], "| finite:",
      all(np.isfinite(v).all() for v in g["OOF"].values()))
shutil.rmtree("_cache_t4",ignore_errors=True)
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
