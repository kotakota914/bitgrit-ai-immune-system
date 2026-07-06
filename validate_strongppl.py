"""Validate bitgrit_colab_strongppl.ipynb: syntax + feat_one(38) + diagnostic LGBM CV."""
import json, ast, os, numpy as np, pandas as pd
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_strongppl.ipynb")
nb = json.load(open(NB, encoding="utf-8"))
errs=0
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    src="".join(c["source"]); code="\n".join("" if l.lstrip().startswith(("!","%")) else l for l in src.split("\n"))
    try: ast.parse(code)
    except SyntaxError as e: errs+=1; print(f"[SYNTAX] cell {i}: {e}")
print("syntax errors:", errs)
allsrc="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
print("Qwen2.5-7B:", "Qwen/Qwen2.5-7B" in allsrc, "| ppl cache:", "ppl_{tag}_train" in allsrc.replace('f"','"'))

def cell_with(sig):
    for c in nb["cells"]:
        if c["cell_type"]=="code" and sig in "".join(c["source"]): return "".join(c["source"])
    raise AssertionError(sig)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
train=load_jsonl(DATA)
y=(train["label"]=="TRUE").astype(int).values
# feat_one cell defines feat_one + Xs_tr/Xs_te from train/test
ns={"np":np,"pd":pd,"train":train.head(50),"test":train.head(10)}
exec(cell_with("def feat_one"),ns)
Xs=ns["Xs_tr"]
print("structural shape:", Xs.shape, "(expect 38 cols)","finite:",bool(np.isfinite(Xs).all()))

# diagnostic evalX logic on local arrays (structural + a dummy ppl)
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score
Xs_full=np.array([ns["feat_one"](t) for t in train["text"]],dtype=np.float32)
P=np.load(os.path.join(BASE,"ppl_train.npy"))  # 6 feats (distilgpt2) as stand-in
g={"np":np,"y":y,"lgb":lgb,"StratifiedKFold":StratifiedKFold,"cross_val_predict":cross_val_predict,
   "roc_auc_score":roc_auc_score,"f1_score":f1_score,"Ptr":P,"Xs_tr":Xs_full}
exec(cell_with("def evalX"),g)
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
