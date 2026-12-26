# chABSA NN 第2世代試験 — 活性化関数と学習の安定性

[第1世代の評価](../nn_test_gen1/evaluation.md) では、Orthogonal を使った条件 E は第84エポックで訓練 accuracy が 87.71% に低下し、第100エポックで 99.71% に回復した。今回は隠れ層の ReLU を Linear に変更すると精度の急落が減るか、LayerNormalization の有無で結果がどう変わるかを調べる。

## 試験一覧

| 試験 | 第1層 | 第2層 | LayerNormalization | 比較の目的 |
|---|---|---|---|---|
| A | ReLU | ReLU | 両層 | 基準。第1世代 E と同じ構成 |
| B | Linear | Linear | 両層 | 両層の ReLU を外す |
| C | Linear | ReLU | 両層 | 第1層だけ Linear にする |
| D | ReLU | Linear | 両層 | 第2層だけ Linear にする |
| E | ReLU | ReLU | なし | A から正規化を外す |
| F | Linear | Linear | なし | B から正規化を外す |
| G | Linear | ReLU | なし | C から正規化を外す |
| H | ReLU | Linear | なし | D から正規化を外す |

A/B と E/F で両層の Linear 化、C/D と G/H で ReLU の位置、A/E・B/F・C/G・D/H で正規化の効果を比較する。B は LayerNormalization による非線形性が残る。F は Softmax の手前まで線形変換とバイアスのみで、幅 256 によるランク制約がある。

## 共通条件

- chABSA、HDC 無効、語彙数 4096、直近 32 トークンの逆距離重み。
- 隠れ層 256 × 2、Orthogonal 初期化、ELM・LSUV・Dropout なし。出力は Softmax。
- Adam、学習率 0.001、バッチサイズ 4096。最大 200 エポック、min-delta 0.0001、patience 30。
- 急落後の回復と再発を観察するため、第1世代の最大 100 エポック・patience 10 から延長した。第1世代との比較には第100エポックの値も使う。

## 実行コマンド

リポジトリ直下の Bash から各ブロックを単独で実行できる。前処理済みの `_data/impl_preprocessing/texts.sqlite3` を使用する。学習データとモデルはこの README と同じ階層の `_data/<試験記号>/`、ログは `_data/<試験記号>.log` に保存する。同じ条件を再実行すると既存の結果とログを上書きする。

### A　ReLU → ReLU（LayerNormalization 両層）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/A" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal,LayerNormalization" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/A.log"
```

### B　Linear → Linear（LayerNormalization 両層）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/B" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,linear --hidden-param 256,linear \
  --training-options="Orthogonal,LayerNormalization" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/B.log"
```

### C　Linear → ReLU（LayerNormalization 両層）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/C" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,linear --hidden-param 256,relu \
  --training-options="Orthogonal,LayerNormalization" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/C.log"
```

### D　ReLU → Linear（LayerNormalization 両層）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/D" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,linear \
  --training-options="Orthogonal,LayerNormalization" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/D.log"
```

### E　ReLU → ReLU（LayerNormalization なし）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/E" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/E.log"
```

### F　Linear → Linear（LayerNormalization なし）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/F" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,linear --hidden-param 256,linear \
  --training-options="Orthogonal" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/F.log"
```

### G　Linear → ReLU（LayerNormalization なし）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/G" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,linear --hidden-param 256,relu \
  --training-options="Orthogonal" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/G.log"
```

### H　ReLU → Linear（LayerNormalization なし）

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/H" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,linear \
  --training-options="Orthogonal" \
  --batch-size 4096 --epochs 200 --min-delta 0.0001 --patience 30 2>&1 | tee "$out/H.log"
```

## 評価項目

各試験の `SR2000/metadata.json` で訓練指標を確認する。早期終了で到達しなかった時点は未到達と記録する。

| 観点 | 記録する値 |
|---|---|
| 初期性能 | `epoch0` の accuracy・loss（Adam 更新前） |
| 収束速度 | `history` で accuracy が 90%、95%、99% に初めて達したエポック |
| 精度 | 最高 accuracy、最小 loss、各到達時点、第100エポックと終了時の accuracy・loss |
| 安定性 | 過去最高値からの最大低下幅、最高値到達後の最低 accuracy、最終20エポックの accuracy の標準偏差 |
| 急落と回復 | 99% 到達後の急落回数、発生時点と回復までのエポック数 |
| 所要時間 | `SR2000/metadata.json` と `SR8000/metadata.json` の `seconds`（学習工程と全工程） |

安定性は第1エポック以降の全履歴で確認する。急落の集計基準案は、過去最高値から 1 ポイント以上下がった時点を開始とし、差が 1 ポイント未満に戻るまでを 1 回と数える。99% 未到達の条件は急落回数の比較対象外とする。

## 生成試験 — 各条件10件、開始は `<s>` × 32

「Linear を使うと訓練 accuracy が下がっても、ReLU より自然な文体になる」という仮説を検証する。A〜H の学習終了時のモデルから各10件、計80件を生成する。

- 各サンプルの開始時に文脈をリセットする。`--prompt ""` で開始記号（BOS、`<s>`）32個だけを入力する。`<s>` の文字列はプロンプトに書かない。
- 全条件で生成 seed を 20261222 に固定し、元の予測確率で抽選する（`--prob-power 1.0`）。EOS で終了し、未到達の場合は 1000 トークンで打ち切る。

### 生成コマンド

全条件の学習後、リポジトリ直下で実行する。個別に生成する場合はループの試験記号を対象のみに絞る。

```bash
(
  set -eo pipefail
  export PYTHONPATH="$PWD/impl_chabsa_hdc/src${PYTHONPATH:+:$PYTHONPATH}"
  out="$PWD/impl_chabsa_hdc/nn_test_gen2/_data"
  for case_id in A B C D E F G H; do
    "${PYTHON:-python}" -m pipelines.SR8100 \
      --output-directory "$out/$case_id" \
      --prompt "" --num-sample 10 --prob-power 1.0 --seed 20261222 \
      2>&1 | tee "$out/$case_id.generate.log"
  done
)
```

生成文は `_data/<試験記号>/SR8100/generated.txt`、生成長と終了理由は同じディレクトリの `metadata.json` に保存される。再実行すると同じ条件の生成結果を上書きする。

### 文体の評価

まず試験記号を伏せて全件を読み、①助詞・語尾の自然さ、②文と文のつながり、③不自然な反復の有無を各件で記録する。EOS 到達、文の途中での打ち切り、生成長も併記する。

A/B と E/F で両層の Linear 化による違いを比較する。C/D と G/H では Linear を入れる位置による違いを見る。条件ごとに自然と判定した件数と代表例・反例を示し、訓練 accuracy との関係を考察する。各10件のため、結果は探索的な評価とする。
