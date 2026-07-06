# -*- coding: utf-8 -*-
"""前処理監査: テキストのアーティファクト出現率と TRUE/FALSE 偏り・truncation を調べる。"""
import json, re, unicodedata, numpy as np, pandas as pd
BASE = r"C:\Users\kooot\Downloads\第3回配布pcapng\bitgrit\data"
def load_jsonl(p): return pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8") if l.strip()])
train = load_jsonl(BASE + r"\train_labeled_comp.jsonl"); test = load_jsonl(BASE + r"\test_labeled_comp.jsonl")
yT = train["label"]=="TRUE"

pats = {
    "doubled_quote ''":     lambda s: "''" in s,
    "html_entity &x;":      lambda s: bool(re.search(r"&[a-zA-Z]+;|&#\d+;", s)),
    "newline \\n":           lambda s: "\n" in s,
    "tab \\t":               lambda s: "\t" in s,
    "role: assistant/user":  lambda s: bool(re.search(r"\b(assistant|user|system)\s*:", s, re.I)),
    "code fence ```":        lambda s: "```" in s,
    "backslash \\":          lambda s: "\\" in s,
    "double_space":          lambda s: "  " in s,
    "lead/trail space":      lambda s: s != s.strip(),
    "url":                   lambda s: bool(re.search(r"https?://|www\.", s)),
    "replacement \\ufffd":   lambda s: "�" in s,
    "smart_quotes ‘’“”":     lambda s: bool(re.search(r"[‘’“”]", s)),
    "nonascii":              lambda s: any(ord(c)>127 for c in s),
    "emoji":                 lambda s: bool(re.search(r"[\U0001F000-\U0001FAFF]", s)),
    "multi_period ..":       lambda s: ".." in s,
}
print(f"{'pattern':24} {'train%':>7} {'TRUE%':>7} {'FALSE%':>7} {'test%':>7}  diff(T-F)")
for name,f in pats.items():
    tr = train["text"].apply(f); te = test["text"].apply(f)
    pt = tr.mean()*100; pT = tr[yT].mean()*100; pF = tr[~yT].mean()*100; pe = te.mean()*100
    flag = "  <== 偏り!" if abs(pT-pF)>=5 else ""
    print(f"{name:24} {pt:7.1f} {pT:7.1f} {pF:7.1f} {pe:7.1f}  {pT-pF:+6.1f}{flag}")

# truncation の影響（語数で粗く推定; transformerのtokenは語数の~1.3倍）
wc = train["text"].str.split().apply(len)
wc_te = test["text"].str.split().apply(len)
print("\n[語数分布] train:", {q:int(np.quantile(wc,q)) for q in [0.5,0.9,0.99,1.0]},
      "test:", {q:int(np.quantile(wc_te,q)) for q in [0.5,0.9,0.99,1.0]})
# max_len=192 token ≒ 約150語。それ超の割合
for thr in [120,150,180]:
    print(f"  >{thr}語(≈truncation懸念): train {(wc>thr).mean()*100:.1f}% / test {(wc_te>thr).mean()*100:.1f}%")

# サンプル表示
print("\n[doubled_quote '' のサンプル]")
for s in train[train.text.str.contains("''")]["text"].head(3): print("  ", repr(s[:120]))
print("[html_entity のサンプル]")
ent = train[train.text.str.contains(r"&[a-zA-Z]+;|&#\d+;", regex=True)]
for s in ent["text"].head(3): print("  ", repr(s[:120]))
print(f"  (html_entity 件数: train {len(ent)} / test {test.text.str.contains(r'&[a-zA-Z]+;|&#\d+;', regex=True).sum()})")
