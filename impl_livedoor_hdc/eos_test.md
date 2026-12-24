# EOS到達率の比較実験

リポジトリ直下で、各条件のコードブロックを個別に実行する。HDCの次元数と保存先だけを変更し、全条件で LSUV と LayerNormalization を使用する。hdc0 は距離重み付きONE-HOTのみを使う。

既存モデルを残すため、出力先は `impl_livedoor_hdc/_data/eos_test/` 配下に分ける。同じコマンドを再実行すると、その条件のモデルが上書きされる。

SR8000 はモデルの保存までを行う。EOS到達率の測定は、各条件と同じ `--output-directory` を指定して SR8100 で別途行う。

## hdc0

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 --training-options="LSUV,LayerNormalization" \
  --input-db "$PWD/_data/impl_preprocessing/texts.sqlite3" \
  --output-directory "$PWD/impl_livedoor_hdc/_data/eos_test/hdc0" \
  --vocab-size 4096 \
  --weight inverse \
  --seed 42 \
  --hdc-dim 0 \
  --hdc-context-length 1000 \
  --hidden-param 256,relu \
  --hidden-param 256,relu \
  --batch-size 4096 \
  --epochs 100 \
  --min-delta 0.0001 \
  --patience 10
```

## hdc1000

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 --training-options="LSUV,LayerNormalization" \
  --input-db "$PWD/_data/impl_preprocessing/texts.sqlite3" \
  --output-directory "$PWD/impl_livedoor_hdc/_data/eos_test/hdc1000" \
  --vocab-size 4096 \
  --weight inverse \
  --seed 42 \
  --hdc-dim 1000 \
  --hdc-context-length 1000 \
  --hidden-param 256,relu \
  --hidden-param 256,relu \
  --batch-size 4096 \
  --epochs 100 \
  --min-delta 0.0001 \
  --patience 10
```

## hdc2000

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 --training-options="LSUV,LayerNormalization" \
  --input-db "$PWD/_data/impl_preprocessing/texts.sqlite3" \
  --output-directory "$PWD/impl_livedoor_hdc/_data/eos_test/hdc2000" \
  --vocab-size 4096 \
  --weight inverse \
  --seed 42 \
  --hdc-dim 2000 \
  --hdc-context-length 1000 \
  --hidden-param 256,relu \
  --hidden-param 256,relu \
  --batch-size 4096 \
  --epochs 100 \
  --min-delta 0.0001 \
  --patience 10
```

## hdc4000

```bash
export PYTHONPATH="$PWD/impl_livedoor_hdc/src"
python -m pipelines.SR8000 --training-options="LSUV,LayerNormalization" \
  --input-db "$PWD/_data/impl_preprocessing/texts.sqlite3" \
  --output-directory "$PWD/impl_livedoor_hdc/_data/eos_test/hdc4000" \
  --vocab-size 4096 \
  --weight inverse \
  --seed 42 \
  --hdc-dim 4000 \
  --hdc-context-length 1000 \
  --hidden-param 256,relu \
  --hidden-param 256,relu \
  --batch-size 4096 \
  --epochs 100 \
  --min-delta 0.0001 \
  --patience 10
```
