# hdc0 の学習精度比較

HDC を無効にし、バッチサイズ、活性化関数、LayerNormalization、Dropout の全16通りを比較する。各コマンドはリポジトリ直下から単独で実行できる。SR8000 は学習と保存までを行う。文章生成や EOS 到達率の測定は含まない。

## 比較条件

- 全条件で LSUV 初期化を実行する。共通設定は語彙4096、直近32トークンの逆距離重み、隠れ層256ユニット×2、Adam（学習率0.001）、最大100エポック。学習 loss の改善幅が0.0001未満の状態が10回続くと終了する。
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
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/A" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### B　バッチ 256・relu・追加処理なし

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/B" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### C　バッチ 256・gelu・追加処理なし

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/C" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### D　バッチ 256・gelu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/D" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV,LayerNormalization" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### E　バッチ 256・gelu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/E" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV,LayerNormalization,Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### F　バッチ 256・relu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/F" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### G　バッチ 256・relu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/G" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,LayerNormalization" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### H　バッチ 256・relu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/H" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,LayerNormalization,Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### I　バッチ 256・gelu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/I" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV,Dropout=0.1" \
  --batch-size 256 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### J　バッチ 4096・relu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/J" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### K　バッチ 4096・relu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/K" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,LayerNormalization" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### L　バッチ 4096・relu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/L" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,LayerNormalization,Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### M　バッチ 4096・gelu・追加処理なし

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/M" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### N　バッチ 4096・gelu・Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/N" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV,Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### O　バッチ 4096・gelu・LayerNormalization

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/O" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV,LayerNormalization" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

### P　バッチ 4096・gelu・LayerNormalization,Dropout=0.1

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/training_test/hdc0/P" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse \
  --hidden-param 256,gelu --hidden-param 256,gelu \
  --training-options="LSUV,LayerNormalization,Dropout=0.1" \
  --batch-size 4096 --epochs 100 \
  --min-delta 0.0001 --patience 10
```

## 学習結果を一覧表示する

各条件の `SR2000/metadata.json` を読み、記録済みの最終エポックと最高 accuracy を表示する。途中で停止した条件は完了エポック数も確認する。

```bash
python - <<'PYTHON'
import json
from pathlib import Path

base = Path("impl_livedoor_hdc/_data/training_test/hdc0")
print("条件  epoch  最終accuracy  最高accuracy  最終loss")
for path in sorted(base.glob("*/SR2000/metadata.json")):
    history = json.loads(path.read_text())["history"]
    last = history[-1]
    best = max(row["accuracy"] for row in history)
    print(f"{path.parents[1].name:4} {len(history):5} {last['accuracy']:12.2%} {best:12.2%} {last['loss']:10.5f}")
PYTHON
```
