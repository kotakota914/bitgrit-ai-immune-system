# -*- coding: utf-8 -*-
"""複数runの test_probabilities.csv を「ランク平均」でブレンドし、提出ファイルを作る。
使い方（2つ以上のパスを渡す）:
  python blend_runs.py "run_A\\test_probabilities.csv" "run_B\\test_probabilities.csv"
出力: blend_pXX.csv（XX=陽性率%）。リーダーボードで提出して 0.9545 を超えるか確認。
"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import rankdata

paths = sys.argv[1:]
if len(paths) < 2:
    raise SystemExit("2つ以上の test_probabilities.csv のパスを渡してください")

probs = []
for p in paths:
    df = pd.read_csv(p)
    col = "prob_TRUE" if "prob_TRUE" in df.columns else [c for c in df.columns if df[c].dtype != object][-1]
    probs.append(df[col].values)
    print(f"読込 {os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}  n={len(df)} 平均={df[col].mean():.3f}")

n = len(probs[0])
assert all(len(p) == n for p in probs), "行数が一致しません（同じtestか確認）"

# ランク平均（各runの校正差に強い）
R = np.mean([rankdata(pr) / len(pr) for pr in probs], axis=0)

outdir = os.path.dirname(os.path.abspath(paths[0]))
print("\nブレンド提出ファイル:")
for rate in [0.27, 0.28, 0.29, 0.30, 0.31]:
    thr = np.quantile(R, 1 - rate)
    lab = np.where(R >= thr, "TRUE", "FALSE")
    fn = os.path.join(outdir, f"blend_p{int(rate*100)}.csv")
    pd.DataFrame({"label": lab}).to_csv(fn, index=False)
    print(f"  陽性率{rate:.0%} -> {os.path.basename(fn)}  TRUE={int((R>=thr).sum())}/{n}")

# 確率も保存（さらに別runと混ぜたい時用）
pd.DataFrame({"id": np.arange(1, n+1), "prob_TRUE": R.round(6)}).to_csv(
    os.path.join(outdir, "blend_probabilities.csv"), index=False)
print("\nまず blend_p29 を提出 → 良ければ ±1〜2% を試す。0.9545を超えなければ 0.9545 を最終採用。")
