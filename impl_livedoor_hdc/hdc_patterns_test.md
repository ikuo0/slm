# HDC 次元数の比較試験

リポジトリ直下から各コマンドを単独で実行できる。`run_all.sh` は SR8000 を呼び出し、学習とモデル保存までを行う。HDC 無効の `hdc_0` を基準に、HDC 次元数だけを変えて比較する。

学習には [構成 K](training_test.md) を基に、全条件で LSUV 初期化を実行する。語彙数4096、逆距離重み、バッチサイズ8192、ReLU 256ユニット×2層、各層に LayerNormalization あり、Dropout なし。最大100エポック、早期終了の設定は `min-delta=0.0001`、`patience=10`。HDC 有効時の保持長は1000トークン、基底の乱数シードは42に固定する。

各出力先の `SR2000/metadata.json` で訓練 accuracy と loss、`SR8000/metadata.json` で実行時間を確認できる。同じ条件を再実行すると、その条件のモデルを上書きする。

## hdc_0

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh --training-options="LSUV,LayerNormalization" \
  --hdc-dim 0 --hdc-context-length 1000 --seed 42 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_patterns_test/hdc_0"
```

## hdc_1000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh --training-options="LSUV,LayerNormalization" \
  --hdc-dim 1000 --hdc-context-length 1000 --seed 42 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_patterns_test/hdc_1000"
```

## hdc_2000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh --training-options="LSUV,LayerNormalization" \
  --hdc-dim 2000 --hdc-context-length 1000 --seed 42 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_patterns_test/hdc_2000"
```

## hdc_4000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh --training-options="LSUV,LayerNormalization" \
  --hdc-dim 4000 --hdc-context-length 1000 --seed 42 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_patterns_test/hdc_4000"
```

## hdc_8000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh --training-options="LSUV,LayerNormalization" \
  --hdc-dim 8000 --hdc-context-length 1000 --seed 42 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_patterns_test/hdc_8000"
```
