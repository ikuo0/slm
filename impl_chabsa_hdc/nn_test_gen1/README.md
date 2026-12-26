# chABSA NN 初期化比較試験

[構成 K](../training_test.md) を基準に、隠れ層の初期化方式と出力層の ELM 初期化が、訓練精度と収束速度に与える影響を調べる。A/B、C/D、E/F、G/H の各組で ELM の効果を比較する。E/G と F/H では直交初期化後に LSUV で分散を調整する効果を比較できる。

## 試験項目一覧

| 試験 | 隠れ層初期化 | ELM | training-options |
|---|---|---|---|
| A | GlorotUniform | なし | `LayerNormalization` |
| B | GlorotUniform | あり | `ELM,LayerNormalization` |
| C | HeNormal | なし | `HeNormal,LayerNormalization` |
| D | HeNormal | あり | `HeNormal,ELM,LayerNormalization` |
| E | Orthogonal | なし | `Orthogonal,LayerNormalization` |
| F | Orthogonal | あり | `Orthogonal,ELM,LayerNormalization` |
| G | LSUV | なし | `LSUV,LayerNormalization` |
| H | LSUV | あり | `LSUV,ELM,LayerNormalization` |

## 共通条件

- HDC 無効、語彙数 4096、直近 32 トークンの逆距離重み。隠れ層は ReLU 256 → 256、各層に LayerNormalization を適用し、Dropout は使わない。
- Adam、バッチサイズ 4096、最大 100 エポック。早期終了は min-delta 0.0001、patience 10。
- A・B は隠れ層の初期化指定を省略して既定の GlorotUniform を使う。ELM ありの条件は隠れ層の初期化後に出力層をリッジ回帰で初期化し、全条件で全層を Adam で学習する。

## 実行コマンド

リポジトリ直下から各コマンドを個別に実行する。SR8000 で前処理済み DB の読み込みからモデル保存まで行う。同じ試験を再実行するとその試験の保存先を上書きする。

### A　GlorotUniform・ELM なし

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/A" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

### B　GlorotUniform・ELM あり

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/B" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="ELM,LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

### C　HeNormal・ELM なし

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/C" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="HeNormal,LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

### D　HeNormal・ELM あり

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/D" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="HeNormal,ELM,LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

### E　Orthogonal・ELM なし

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/E" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal,LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

### F　Orthogonal・ELM あり

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/F" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal,ELM,LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

### G　LSUV・ELM なし

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/G" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

### H　LSUV・ELM あり

```bash
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$PWD/impl_chabsa_hdc/nn_test/_data/H" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="LSUV,ELM,LayerNormalization" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

## 結果の確認

各試験の保存先は `impl_chabsa_hdc/nn_test/_data/<試験記号>/`。

- `SR2000/metadata.json` の `history` で、訓練 accuracy が 95%・99% に初めて到達したエポック、最高・最終 accuracy、最終 loss を比較する。未到達は「未到達」と記録する。
- `SR8000/metadata.json` の `seconds` で前処理を含む総時間、ELM ありでは `SR2000/metadata.json` の `elm.seconds` で ELM 単体の所要時間を確認する。
- 初期化直後の全訓練データに対する accuracy・loss、件数、評価秒数は `SR2000/metadata.json` の `epoch0` に記録する。Adam 更新前の推論値で、早期終了判定と `history` には含めない。再開時には再評価しない。

## 2026-12-25 実測結果

全8条件でトークン列の一致を確認。各条件1回、訓練データ198,923件。accuracy は % 表記。Epoch 0 は固定した初期モデルでの推論、以降は各エポック中の更新を伴う訓練指標。95%・99% の列は初回到達エポック、— は未到達。総秒数は前処理と初期評価を含む SR8000 の所要時間。

| 試験 | 初期 acc | 初期 loss | 95% | 99% | 最高 acc | 終了 epoch | 最終 acc | 最終 loss | 総秒数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.029 | 8.36911 | 22 | 33 | 99.687 | 81 | 96.210 | 0.14492 | 85.7 |
| B | 12.553 | 8.28310 | 23 | 34 | 99.690 | 79 | 90.008 | 0.34858 | 86.5 |
| C | 0.022 | 8.36861 | 22 | 32 | 99.709 | 100 | 99.709 | 0.01250 | 93.4 |
| D | 12.592 | 8.28314 | 22 | 34 | 99.709 | 100 | 99.706 | 0.01277 | 100.1 |
| E | 0.017 | 8.38742 | 21 | 32 | 99.709 | 100 | 99.709 | 0.01234 | 93.8 |
| F | 12.846 | 8.28137 | 22 | 31 | 99.711 | 100 | 99.706 | 0.01222 | 101.0 |
| G | 0.017 | 8.38883 | — | — | 94.779 | 100 | 94.779 | 0.25561 | 94.4 |
| H | 12.846 | 8.28137 | 100 | — | 95.161 | 100 | 95.161 | 0.23995 | 97.2 |

A・B は早期終了。C〜F は終了時も約99.7%を維持した。ELM は全組で初期 accuracy を改善したが、99% 到達が早まったのは E/F の1エポックだけだった。G・H は100エポック以内に99%に届かなかった。未知データへの汎化性能は未評価。

[集計 CSV](_data/summary.csv) と各条件のログ（例 [A.log](_data/A.log)）はローカルの _data に保存した。
