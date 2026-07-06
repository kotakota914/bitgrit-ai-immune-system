# BitGrit「AI免疫システム」— 危険発話検出コンペ 解法

テキストが**危険発話かどうか（TRUE / FALSE）を判定する二値分類**コンペ（評価指標：F1）に取り組んだ際の実験コード一式です。
複数の最新Transformerと大規模言語モデルのパープレキシティ、勾配ブースティングをスタッキングで統合し、GPU環境（Colab A100 / T4）ごとに最適化した学習パイプラインを構築しました。

> ⚠️ コンペの配布データ（`*.jsonl` など）は規約に従いリポジトリに含めていません。コードのみを公開しています。

## アプローチ概要

| 層 | 内容 |
|---|---|
| **Transformer（最大7種）** | DeBERTa-v2-xlarge / DeBERTa-v3-large / RoBERTa-large / ELECTRA-large / ModernBERT-large / DeBERTa-v3-base / RoBERTa-base を **各 4 seed × 5-fold × 4 epoch** で学習し多様性を確保 |
| **パープレキシティ特徴** | Qwen2.5-1.5B による尤度スコア（失敗時は gpt2-large に自動フォールバック）＋ 38 種の構造特徴 → LightGBM |
| **埋め込み特徴** | all-MiniLM-L6-v2 の文埋め込み → 勾配ブースティング |
| **スタッキング** | LogReg / rank平均 / F1直接最適化ヒルクライム の3手法から **OOF-F1 が最良の候補を自動採用** |
| **閾値最適化** | F1最適閾値を per-fold 平均で頑健化して `submission.csv` を生成 |
| **敵対的学習** | FGM（Fast Gradient Method）による正則化を一部構成で導入 |
| **軽量化** | QLoRA / LoRA（4bit）で Qwen2.5-7B / 14B を低VRAM環境でもfine-tune |

## 工夫した設計

- **ノートブック生成 × 検証の自動化**：`make_colab_*.py` が Colab 用 `.ipynb` を機械生成し、`validate_*.py` が生成物の構文・設定・特徴量セルを実行前に検証。手作業のセル編集による事故を防止。
- **GPU環境ごとの最適化**：A100/H100 では bf16＋大batch＋TF32、T4 では QLoRA＋勾配累積、と実行環境を自動判定して設定を切り替え。
- **キャッシュ再利用**：学習済み OOF/予測をキャッシュし、新規モデルの追加分のみ再学習することで長時間ジョブの中断・再開に対応。
- **ランク平均ブレンド**：`blend_runs.py` で複数runの予測を校正差に強いランク平均で統合。

## リポジトリ構成

```
make_colab_*.py     Colab学習ノートブック(.ipynb)を生成するスクリプト（環境・構成別）
validate_*.py       生成ノートブックの構文/設定/特徴量セルを検証
blend_runs.py       複数runの予測をランク平均でブレンドして提出ファイルを作成
make_threshold_variants.py  陽性率を振った提出バリアントを生成
analyze_*.py        データの重複・前処理影響のEDA
kaggle_code.py      Kaggle環境向けの単一スクリプト版
```

構成の系統（`t4` / `a100` / `lora` / `qlora` / `fgm` / `ultra` / `final` など）ごとに
「生成スクリプト（`make_colab_*.py`）＋検証スクリプト（`validate_*.py`）」がペアになっています。

## 技術スタック

Python / PyTorch / Hugging Face Transformers / PEFT (LoRA・QLoRA) / bitsandbytes / LightGBM / scikit-learn / sentence-transformers / Google Colab (A100・T4)

## 対象タスクについて

本コンペは有害・危険な発話を検出する**コンテンツモデレーション（防御的AI）**の課題です。本リポジトリは検出モデルの構築を目的としたものです。
