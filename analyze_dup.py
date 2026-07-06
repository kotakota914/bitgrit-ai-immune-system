# -*- coding: utf-8 -*-
"""データ寄りの最終チェック: test と train の near-duplicate / 最近傍ラベルの有効性を調べる。"""
import json, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score

BASE = r"C:\Users\kooot\Downloads\第3回配布pcapng\bitgrit\data"
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])
train = load_jsonl(BASE + r"\train_labeled_comp.jsonl")
test  = load_jsonl(BASE + r"\test_labeled_comp.jsonl")
y = (train["label"] == "TRUE").astype(int).values
print(f"train={len(train)} test={len(test)} pos_rate={y.mean():.3f}")

# 文字n-gram TF-IDF（表面的な near-duplicate 検出に強い）
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), min_df=2, sublinear_tf=True)
Xtr = normalize(vec.fit_transform(train["text"]))
Xte = normalize(vec.transform(test["text"]))

# --- test -> train 最近傍 ---
S = (Xte @ Xtr.T)
S = S.toarray().astype(np.float32)
maxsim = S.max(1); nn = S.argmax(1); nn_label = y[nn]
print("\n[test->train 最大類似度の分布]")
for q in [0.5,0.75,0.9,0.95,0.99,1.0]:
    print(f"  quantile {q:.2f}: {np.quantile(maxsim,q):.3f}")
for t in [0.8,0.9,0.95,0.99]:
    print(f"  sim>={t}: {(maxsim>=t).sum()} 件 ({(maxsim>=t).mean()*100:.1f}%)")

# --- train 内 1NN (leave-one-out) で「最近傍ラベル」の信頼度を推定 ---
Str = (Xtr @ Xtr.T).toarray().astype(np.float32)
np.fill_diagonal(Str, -1.0)
nn_tr = Str.argmax(1); pred_loo = y[nn_tr]; simtr = Str.max(1)
print("\n[train 1NN leave-one-out で最近傍ラベルの精度]")
print(f"  全体: F1={f1_score(y,pred_loo):.4f}  Acc={(pred_loo==y).mean():.4f}")
for t in [0.8,0.9,0.95,0.99]:
    m = simtr>=t
    if m.sum()>0:
        print(f"  sim>={t} のみ({m.sum()}件): F1={f1_score(y[m],pred_loo[m]):.4f} Acc={(pred_loo[m]==y[m]).mean():.4f}")

# --- 結論の目安 ---
hi = maxsim>=0.95
print(f"\n[判定] test中 sim>=0.95 の near-dup候補: {hi.sum()}件")
print("→ ここが多く、かつ train-LOOのsim>=0.95精度が高ければ『最近傍ラベル上書き』で上振れの可能性あり。")
