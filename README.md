# LipschitzNorm (refactored)

ICML 2021 の論文 [Lipschitz Normalization for Self-Attention Layers with Application to Graph Neural Networks](https://arxiv.org/abs/2103.04886) の公式実装 [gdasoulas/LipschitzNorm](https://github.com/gdasoulas/LipschitzNorm) を、uv・Ruff・型ヒント・pytest・実験管理の観点からリファクタリングしたリポジトリです（人工知能応用特論Ⅰ 期末レポート）。

## セットアップ

```bash
# uv が未インストールの場合: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync            # Python 3.12 と依存パッケージ（torch, torch-geometric など）を uv.lock 通りに導入
```

データセット（Cora / CiteSeer / PubMed）は初回実行時に `./data` へ自動ダウンロードされます（Git 管理外）。

## 実行例

```bash
# missing-feature 設定（GAT）: CPU で実行する場合は --device -1
uv run python scripts/train_deepgat_missing.py --device -1 --dataset Cora \
    --norm lipschitznorm --num_layers 5 --heads 4 --missing_rate 100 --nepoch 1000 --lr 0.005 --seed 0

# 深さを変えた比較（GAT / Graph Transformer）: 比較する正規化と層数を引数で指定できる
uv run python scripts/train_deepgat_depth.py --device -1 --norms None lipschitznorm pairnorm --layers 2 5 10
uv run python scripts/train_deepgt_depth.py  --device -1 --norms None lipschitznorm --layers 2 5 10 --lr 0.001
```

`uv run python scripts/<script>.py --help` で全引数を確認できます。

### 出力（実験管理）

各実行の結果は `outputs/<日時>_<--xp>/` に保存されます。

| ファイル | 内容 |
|---|---|
| `config.json` | 全引数（シード含む）、実行スクリプト、git commit、Python / torch / PyG のバージョン |
| `history/*.json` | 各 run のエポックごとの loss / accuracy（図の元データ） |
| `results.json`, `results.csv` | 構成（正規化 × 層数）ごとの各 run の test accuracy、平均、標準偏差、使用シード |
| `models/*.pt` | 学習済み重み（`--save` 指定時のみ） |

run `i` はシード `--seed + i` で実行され、同じシード・同じ環境（CPU）なら同じ結果が得られます。

## テストと静的解析

```bash
uv run pytest            # 62 テスト、CPU で数秒。データのダウンロードは不要
uv run ruff check        # リンター
uv run ruff format       # フォーマッター
```

## ディレクトリ構成

```
.
├── pyproject.toml / uv.lock / .python-version   # uv による依存関係・Ruff・pytest の設定
├── scripts/                                     # 実験スクリプト（薄い main() のみ）
│   ├── train_deepgat_missing.py
│   ├── train_deepgat_depth.py
│   └── train_deepgt_depth.py
├── src/lipschitznorm/                           # ライブラリ本体（src レイアウト）
│   ├── normalizations/  # LipschitzNorm, QuadraticLipschitzNorm, PairNorm, NeighborNorm
│   ├── models/          # DeepGAT, DeepGT
│   ├── data/            # Planetoid の読み込み、missing-feature 設定
│   ├── training/        # 学習ループ、early stopping、結果の記録
│   ├── utils/           # set_seed, デバイス選択, 勾配の可視化
│   └── cli.py           # 共通の引数定義
└── tests/               # pytest
```

## 元のコードからの変更点

リファクタリングは issue ごとに feature ブランチを作り、Pull Request 経由で `master` にマージしました（GitHub flow）。

| Issue / PR | 内容 |
|---|---|
| #1 / #5 uv・src レイアウト | conda 形式で再現不能だった `requirements.txt` を `pyproject.toml` + `uv.lock` に置き換え。導入が難しい `torch_scatter` / `torch_sparse` への依存を削除し最新の PyG に対応。`src/lipschitznorm/` と `scripts/` に分離し、3 スクリプトで重複していた学習ループ・early stopping を `lipschitznorm.training` に集約。重複していた `PairNorm`、未使用コード、存在しないファイルを参照する起動スクリプトを削除 |
| #2 / #6 Ruff・型ヒント | 講義の設定例に沿って Ruff を導入（修正前 91 件 → 0 件）。ワイルドカード import を廃止し、公開 API に型ヒントと docstring を追加。`Quadratic_LipschitzNorm` を PEP 8 に沿って `QuadraticLipschitzNorm` に改名（旧名は別名として残す）。`plt.show()` をファイル保存に変更 |
| #3 / #7 pytest | 正規化の性質（出力 shape、スコアの上界 1/4、スケール不変性、PairNorm の平均 0・ノルム s²）、モデルの forward、学習ループ、missing-feature 設定のテストを追加 |
| #4 再現性 | `set_seed`（random / NumPy / PyTorch）と `--seed` を追加。設定・環境・エポックごとの指標・結果を JSON / CSV で `outputs/` に保存。直書きされていた層数・正規化手法を `--layers` / `--norms` で指定可能に。README を整備 |

### 作業中に見つけて修正した元コードのバグ

- **LipschitzNorm（heads > 1）**: ノードごとの最大ノルムを `.view(-1, 1)` で平坦化してからノード番号で参照しており、別ヘッドの値が混ざっていた（`heads=1` では修正前と出力が一致）
- **LipschitzNorm の NaN**: 特徴ベクトルが 0 の行があると `sqrt(0)` の勾配が発散し、学習が NaN になっていた
- **LipschitzNorm(recenter=True)**: 平均の引き方の形状が合わずエラーになっていた
- **DeepGT + layernorm（heads > 1）**: `LayerNorm(hdim)` の次元が合わずエラーになっていた
- **early stopping**: `==` 判定のため、5 エポック目までに patience を超えると止まらなかった

### 既知の制限

- `DeepGAT(norm="neighbornorm")` は元コードの時点で `NeighborNorm` と呼び出し方が合っておらず動作しません。
- 深さ実験の `"maxnorm"` は元コードでも未実装で、正規化なしとして扱われます。
- 論文の数値を再現するための長時間の学習は行っていません（動作確認は少ないエポック数で実施）。

## 引用

```bibtex
@inproceedings{dasoulas2021lipschitz,
  title={Lipschitz Normalization for Self-Attention Layers with Application to Graph Neural Networks},
  author={Dasoulas, George and Scaman, Kevin and Virmaux, Aladin},
  booktitle={International Conference on Machine Learning},
  year={2021}
}
```
