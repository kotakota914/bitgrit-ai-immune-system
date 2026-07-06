"""Validate bitgrit_colab_final.ipynb: syntax + config + feature/ppl(fallback)/stacking cells."""
import json, ast, os, numpy as np, pandas as pd, torch, time, gc
BASE = "C:\\Users\\kooot\\Downloads\\第3回配布pcapng\\bitgrit"
DATA = os.path.join(BASE, "data", "train_labeled_comp.jsonl")
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitgrit_colab_final.ipynb")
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
print("ModernBERT:", "answerdotai/ModernBERT-large" in allsrc, "| Qwen ppl:", "Qwen/Qwen2.5-1.5B" in allsrc)
print("gpt2 fallback:", 'PPL_MODEL="gpt2-large"' in allsrc, "| xlarge kept:", "deberta-v2-xlarge" in allsrc)
print("cache reuse a100:", "bitgrit_cache_a100" in allsrc, "| models in list:", allsrc.count('"microsoft/')+allsrc.count('"roberta')+allsrc.count('"google/')+allsrc.count('"answerdotai/'))

def cell_with(sig):
    for c in nb["cells"]:
        if c["cell_type"]=="code" and sig in "".join(c["source"]): return "".join(c["source"])
    raise AssertionError(sig)
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p,encoding="utf-8") if l.strip()])
sample = load_jsonl(DATA).head(8)
ns={"np":np,"pd":pd,"train":sample,"test":sample}; exec(cell_with("def feat_one"),ns)
print("structural:",ns["build_feats"](sample["text"].tolist()).shape)
# ppl cell with try/except + fallback path; force distilgpt2
ns2={"np":np,"pd":pd,"torch":torch,"time":time,"gc":gc,"DEVICE":"cpu","AMP_DTYPE":torch.float16,
     "PPL_MODEL":"distilgpt2","train":sample,"test":sample}; exec(cell_with("def ppl_feats"),ns2)
print("ppl:",ns2["Ptr"].shape,"finite",bool(np.isfinite(ns2["Ptr"]).all()))
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
y=np.load(os.path.join(BASE,"y.npy"))
OOF={m:np.load(os.path.join(BASE,f"oof_{m}.npy")) for m in ["lr_tfidf","lgb_structppl","emb_minilm_gb"]}
PRED={m:np.load(os.path.join(BASE,f"pred_{m}.npy")) for m in ["lr_tfidf","lgb_structppl","emb_minilm_gb"]}
g={"np":np,"y":y,"skf":StratifiedKFold(5,shuffle=True,random_state=42),
   "LogisticRegression":LogisticRegression,"roc_auc_score":roc_auc_score,"OOF":OOF,"PRED":PRED}
exec(cell_with("def stack(OOF,PRED)"),g)
print("stack AUC:",round(roc_auc_score(y,g["meta_oof"]),4))
print("ALL OK" if errs==0 else "SYNTAX ERRORS!")
