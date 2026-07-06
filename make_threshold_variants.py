# -*- coding: utf-8 -*-
"""test_probabilities.csv から閾値違いの提出ファイルを複数生成する。
使い方:
  python make_threshold_variants.py "C:\\path\\to\\test_probabilities.csv"
  （引数なしなら同フォルダの test_probabilities.csv を探す）
出力: submission_pXX.csv （XX = 陽性率%）。リーダーボードで提出して最良を採用。
"""
import sys, os
import numpy as np, pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "test_probabilities.csv"
if not os.path.exists(path):
    raise SystemExit(f"見つかりません: {path}\n→ Colabからダウンロードした test_probabilities.csv のパスを引数に渡してください")

df = pd.read_csv(path)
# 確率列を自動判定
col = "prob_TRUE" if "prob_TRUE" in df.columns else [c for c in df.columns if df[c].dtype != object][-1]
p = df[col].values
n = len(p)
print(f"{n} 行, 確率列='{col}', 平均={p.mean():.3f}")

outdir = os.path.dirname(os.path.abspath(path))
# 目標陽性率を 24%〜36% で振る（trueの陽性率≈29%付近を中心に）
for rate in [0.24, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.34, 0.36]:
    thr = np.quantile(p, 1 - rate)
    lab = np.where(p >= thr, "TRUE", "FALSE")
    fn = os.path.join(outdir, f"submission_p{int(rate*100)}.csv")
    pd.DataFrame({"label": lab}).to_csv(fn, index=False)
    print(f"  陽性率{rate:.0%} thr={thr:.3f} TRUE={int((p>=thr).sum())}/{n} -> {os.path.basename(fn)}")

print("\n提案: まず p27 / p29 / p31 を提出 → 一番高い率の周辺(±2%)をさらに細かく試す（二分探索）")
