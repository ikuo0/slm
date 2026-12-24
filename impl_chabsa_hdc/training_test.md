# hdc0 の学習精度比較

HDC を無効にし、バッチサイズ、活性化関数、LayerNormalization、Dropout の全16通りを比較する。各コマンドはリポジトリ直下から単独で実行できる。SR8000 は学習と保存までを行う。文章生成や EOS 到達率の測定は含まない。

## 比較条件

- 共通設定は語彙4096、直近32トークンの逆距離重み、隠れ層256ユニット×2、Adam（学習率0.001）、最大100エポック。学習 loss の改善幅が0.0001未満の状態が10回続くと終了する。
- A → B はバッチサイズ、B → C は活性化関数、C → D は正規化、D → E は Dropout だけを変える。E は gen1 の隠れ層構成に合わせた条件。語彙と特徴量は全条件で hdc0 のものを使う。
- 保存先は `_data/training_test/hdc0/` の下で条件ごとに分ける。同じ条件を再実行するとそのモデルを上書きする。
- 比較対象は訓練データの accuracy と loss。Dropout 有効時は学習中に一部のユニットを無効にした状態で集計する。未知文書での性能はこの数値だけでは判断できない。

| 条件 | バッチサイズ | 活性化関数 | LayerNormalization | Dropout |
| --- | ---: | --- | --- | ---: |
| A | 4096 | relu | なし | なし |
| B | 256 | relu | なし | なし |
| C | 256 | gelu | なし | なし |
| D | 256 | gelu | あり | なし |
| E | 256 | gelu | あり | 0.1 |
| F | 256 | relu | なし | 0.1 |
| G | 256 | relu | あり | なし |
| H | 256 | relu | あり | 0.1 |
| I | 256 | gelu | なし | 0.1 |
| J | 4096 | relu | なし | 0.1 |
| K | 4096 | relu | あり | なし |
| L | 4096 | relu | あり | 0.1 |
| M | 4096 | gelu | なし | なし |
| N | 4096 | gelu | なし | 0.1 |
| O | 4096 | gelu | あり | なし |
| P | 4096 | gelu | あり | 0.1 |

## 学習コマンド

### A　バッチ 4096・relu・追加処理なし

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/A" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options none \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### B　バッチ 256・relu・追加処理なし

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/B" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options none \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### C　バッチ 256・gelu・追加処理なし

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/C" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options none \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### D　バッチ 256・gelu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/D" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options="LayerNormalization" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### E　バッチ 256・gelu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/E" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options="LayerNormalization,Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### F　バッチ 256・relu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/F" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options="Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### G　バッチ 256・relu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/G" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options="LayerNormalization" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### H　バッチ 256・relu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/H" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options="LayerNormalization,Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### I　バッチ 256・gelu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/I" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options="Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### J　バッチ 4096・relu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/J" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options="Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### K　バッチ 4096・relu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/K" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options="LayerNormalization" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### L　バッチ 4096・relu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/L" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --learn-options="LayerNormalization,Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### M　バッチ 4096・gelu・追加処理なし

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/M" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options none \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### N　バッチ 4096・gelu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/N" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options="Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### O　バッチ 4096・gelu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/O" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options="LayerNormalization" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### P　バッチ 4096・gelu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/training_test/hdc0/P" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --learn-options="LayerNormalization,Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

## 学習結果を一覧表示する

各条件の `SR2000/metadata.json` を読み、記録済みの最終エポックと最高 accuracy を表示する。途中で停止した条件は完了エポック数も確認する。

```bash
python - <<'PYTHON'
import json
from pathlib import Path

base = Path("impl_chabsa_hdc/_data/training_test/hdc0")
print("条件  epoch  最終accuracy  最高accuracy  最終loss")
for path in sorted(base.glob("*/SR2000/metadata.json")):
    history = json.loads(path.read_text())["history"]
    last = history[-1]
    best = max(row["accuracy"] for row in history)
    print(f"{path.parents[1].name:4} {len(history):5} {last['accuracy']:12.2%} {best:12.2%} {last['loss']:10.5f}")
PYTHON
```

## 試験結果

全16条件が100エポックを完了した。100エポック終了時の訓練精度を重視し、最終 accuracy の高い順に並べた。最終 loss が低い順でも上位3条件は K、C、B となった。

| 順位 | 条件 | 最終 accuracy | 最高 accuracy | 最終 loss | SR8000 実行時間（秒） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | K | 99.70% | 99.70% | 0.01297 | 147.3 |
| 2 | C | 98.98% | 98.98% | 0.04134 | 398.0 |
| 3 | B | 98.87% | 98.94% | 0.04154 | 388.7 |
| 4 | G | 98.59% | 98.91% | 0.04943 | 385.5 |
| 5 | D | 98.59% | 98.65% | 0.05119 | 393.5 |
| 6 | L | 90.50% | 90.51% | 0.30708 | 156.0 |
| 7 | H | 89.62% | 89.62% | 0.33293 | 405.1 |
| 8 | O | 89.58% | 99.59% | 0.35954 | 154.8 |
| 9 | A | 87.21% | 87.21% | 0.61077 | 141.5 |
| 10 | E | 84.39% | 84.39% | 0.49749 | 386.1 |
| 11 | F | 83.45% | 83.45% | 0.54847 | 377.7 |
| 12 | I | 81.27% | 81.27% | 0.62129 | 372.6 |
| 13 | P | 79.52% | 79.53% | 0.66233 | 164.0 |
| 14 | M | 75.03% | 75.03% | 1.06205 | 148.6 |
| 15 | J | 62.96% | 62.96% | 1.44532 | 142.5 |
| 16 | N | 56.02% | 56.02% | 1.79321 | 147.9 |

集計元は `tmp/results/hdc0/<条件>/` 配下の `SR2000/metadata.json`（学習履歴）と `SR8000/metadata.json`（処理全体の実行時間）。順位は丸める前の値で決めた。

### 推奨構成 上位3件

1. **K（バッチ4096・relu・LayerNormalization あり・Dropout なし）**

   最終 accuracy は全条件で最高の99.70%、最終 loss は最小の0.01297。最後の10エポックも accuracy は99.68%以上を維持した。実行時間は147.3秒で、C、B の4割未満だった。訓練精度と実行時間の両面から第一候補とする。
2. **C（バッチ256・gelu・LayerNormalization なし・Dropout なし）**

   バッチ256の中で最終 accuracy が最も高く、最終 loss も最も低かった。活性化関数だけが異なる B を最終 accuracy で0.11ポイント上回り、最終エポックで自己最高の98.98%を記録した。
3. **B（バッチ256・relu・LayerNormalization なし・Dropout なし）**

   最終 accuracy は98.87%で、最終 loss も C との差が約0.0002と小さい。同じバッチサイズと relu で LayerNormalization を加えた G より最終 accuracy が0.28ポイント高く、最終 loss も低かった。

最高 accuracy で2位の O は84エポック目に99.59%を記録した後、最終的に89.58%まで低下した。途中の最高値と終了時の差が大きいため、今回の基準では上位3件に入らない。

この順位は各条件1回の訓練結果に基づく。特に C と B は僅差で、再実行しても同じ順位になるかは未確認。Dropout ありの条件は学習中にユニットを無効にした状態で集計している。未知文書での性能を比較するには、全モデルで Dropout を無効にし、共通の検証データで評価する必要がある。
