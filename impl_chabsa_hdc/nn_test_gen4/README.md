# chABSA NN 第4世代試験 — Adam と精度低下の周期

**A〜F の全6条件を各1000エポック、計6000エポック実行済み。** [結果と考察](evaluation.md) 学習率・モーメント・計算精度と、精度低下の間隔・深さ・回復時間の関係を調べる。

## 第3世代で分かったこと

[第3世代 E の結果](../nn_test_gen3/evaluation.md) では、ReLU 256 × 2、LayerNormalization なしで、第185エポックに訓練 accuracy が99%に到達した。最初の0.5ポイント以上の低下は第246回。その後も低下と回復を繰り返した。

| 指標 | 第3世代 E |
|---|---:|
| 最終 accuracy | 99.740% |
| 最大低下幅 | 2.516ポイント |
| 0.5ポイント以上の低下 | 16回 |
| 1ポイント以上の低下 | 12回 |
| 開始間隔（0.5ポイント基準） | 45〜52エポック、平均48.13 |
| 回復まで（同上） | 3〜5エポック |

![第3世代 E の第201〜1000エポック。橙は各低下区間の底](../nn_test_gen3/accuracy.svg)

1エポックは49バッチなので、平均間隔は約2,358バッチ。第3世代の保存モデルでは、混合精度の損失スケールを増やす設定が連続成功2,000ステップだった。この値は約40.8エポックに相当する。周期の一致は確認できていないため、Adam と併せてスケールの変化や更新のスキップも記録する。

## 試験パターン

各条件は A から一項目だけ変更する。β₁ は勾配の移動平均、β₂ は勾配の二乗の移動平均に過去の値をどれだけ残すかを決める。値が大きいほど過去の影響が長く残る。

| 実行順 | 試験 | 学習率 | β₁ | β₂ | 確認すること |
|---|---|---:|---:|---:|---|
| 1 | A 基準 | 0.001 | 0.9 | 0.999 | 第3世代の急落を再現し、内部状態を記録する |
| 2 | B 学習率を半減 | **0.0005** | 0.9 | 0.999 | 急落の深さと回復時間が減るか。99%到達がどれだけ遅れるか |
| 3 | C 二次モーメントの追従を速める | 0.001 | 0.9 | **0.99** | 勾配の大きさの変化に早く追従させると周期が変わるか |
| 4 | D 二次モーメントの追従を遅くする | 0.001 | 0.9 | **0.9995** | C と逆方向に発生間隔が動くか |
| 5 | E 一次モーメントの持ち越しをなくす | 0.001 | **0** | 0.999 | 過去の勾配方向の影響を除くと急落が残るか |
| 6 | F FP32 | 0.001 | 0.9 | 0.999 | 混合精度と動的損失スケーリングを外しても周期が残るか |

- C と D で β₂ の変化方向を比較する。E では β₁ の影響を独立に調べる。
- F は A と比較する。F は計算精度も変わるため、単独では損失スケールの影響だけを特定できない。
- 第3世代で記録済みの accuracy と loss は参考値に使う。A を再実行する目的は、急落の前後で Adam と混合精度の内部状態を比較できるようにすること。

## 固定条件

| 項目 | 設定 |
|---|---|
| データ | chABSA、同一のトークン列・特徴量・正解ラベル、198,923行 |
| 入力 | 語彙4096、窓幅32、逆距離重み、HDC 0 |
| NN | ReLU 256 → ReLU 256、Orthogonal、出力 Softmax |
| 無効 | LayerNormalization、Dropout、ELM、LSUV |
| Adam 共通 | epsilon 1e-7、AMSGrad 無効、重み減衰なし、固定学習率 |
| 精度 | A〜E は GPU 混合精度、初期損失スケール1024、増加間隔2000ステップ |
| 学習 | バッチ4096、1000エポック、min-delta 0.0001、patience 1000 |
| 再現条件 | 初期化 seed 42、各エポックのシャッフル順を全条件で統一 |

各条件を同じ初期重みから新規学習する。第3世代の途中モデルには元の β₁・β₂ で蓄積したモーメントが残るため、今回の比較には引き継がない。第3世代は200回で一度中断して再開したが、今回は全条件を通しで実行する計画とする。

## 学習コマンド

[学習処理](../src/libs/model/__init__.py) に追加した引数は `--learning-rate`、`--beta-1`、`--beta-2`、`--precision`、`--log-optimizer-stats`。内部状態は各バッチの更新前後に `SR2000/optimizer_stats.csv` へ記録する。GPU が必要。F も同じ GPU を使い、FP32 では動的損失スケーリングを無効にする。

リポジトリ直下の Bash から各ブロックを順番に実行する。各条件で新規学習し、`--epochs 1000 --patience 1000` で早期終了を防ぐ。ログは `_data/<試験記号>.log`、モデルと履歴は `_data/<試験記号>/` 配下に保存する。同じ条件の新規実行は既存結果を上書きする。

### A　基準

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen4/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/A" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --learning-rate 0.001 --beta-1 0.9 --beta-2 0.999 \
  --precision mixed_float16 --log-optimizer-stats \
  --epochs 1000 --min-delta 0.0001 --patience 1000 2>&1 | tee "$out/A.log"
```

### B　学習率を半減

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen4/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/B" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --learning-rate 0.0005 --beta-1 0.9 --beta-2 0.999 \
  --precision mixed_float16 --log-optimizer-stats \
  --epochs 1000 --min-delta 0.0001 --patience 1000 2>&1 | tee "$out/B.log"
```

### C　β₂ を下げる

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen4/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/C" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --learning-rate 0.001 --beta-1 0.9 --beta-2 0.99 \
  --precision mixed_float16 --log-optimizer-stats \
  --epochs 1000 --min-delta 0.0001 --patience 1000 2>&1 | tee "$out/C.log"
```

### D　β₂ を上げる

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen4/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/D" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --learning-rate 0.001 --beta-1 0.9 --beta-2 0.9995 \
  --precision mixed_float16 --log-optimizer-stats \
  --epochs 1000 --min-delta 0.0001 --patience 1000 2>&1 | tee "$out/D.log"
```

### E　β₁ をゼロにする

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen4/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/E" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --learning-rate 0.001 --beta-1 0 --beta-2 0.999 \
  --precision mixed_float16 --log-optimizer-stats \
  --epochs 1000 --min-delta 0.0001 --patience 1000 2>&1 | tee "$out/E.log"
```

### F　GPU で FP32 を使用

```bash
set -o pipefail
out="$PWD/impl_chabsa_hdc/nn_test_gen4/_data"
mkdir -p "$out" &&
bash impl_chabsa_hdc/src/batch/run_all.sh \
  --output-directory "$out/F" \
  --hdc-dim 0 --vocab-size 4096 --weight inverse --seed 42 \
  --hidden-param 256,relu --hidden-param 256,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --learning-rate 0.001 --beta-1 0.9 --beta-2 0.999 \
  --precision float32 --log-optimizer-stats \
  --epochs 1000 --min-delta 0.0001 --patience 1000 2>&1 | tee "$out/F.log"
```

## 周期性の判定

1. **収束速度**　初めて99%に達したエポックと経過秒数を記録する。未到達なら高精度域の安定性は判定保留とする。
2. **急落と回復**　第3世代と同じく、99%到達後に過去最高から0.5ポイント以上低下した最初の回を開始、差が0.5ポイント未満に戻った最初の回を回復とする。1・2ポイントでも再集計する。
3. **頻度と間隔**　99%到達後の観察期間、100エポックあたりの発生件数、開始間隔の平均・中央値・範囲を併記する。間隔は Adam の実更新回数でも測る。急落が0〜1件なら周期は算出しない。
4. **安定性**　最大低下幅、谷の精度、回復時間、最終100回の平均・最低 accuracy と最終 loss を比較する。未回復の区間は別記する。
5. **内部状態**　急落前後で、勾配ノルム、一次・二次モーメントの大きさ、実際の重み更新量、損失スケール、非有限値による更新スキップを照合する。重みの更新量は層ごとに重みノルムとの比も残す。

**判定上の注意**　同じ1000回でも収束が遅い条件ほど急落を観察できる期間が短くなる。急落回数が少ない条件は、99%到達後の同じ長さの区間でも比較する。周期の移動と低下幅の縮小を分けて評価し、有望な条件は別 seed で再確認する。訓練精度だけでは未知文書の生成品質は判定できない。

### 周期の確認と完了条件

1. 各条件の `SR2000/metadata.json` で `history` が1000件あることを確認する。Epoch 0 は別集計とする。入力トークン列、各エポックのバッチ数、実際に使われた Adam 設定と計算精度も照合する。途中終了した試験は未完了とする。
2. 全1000回の accuracy・loss を描画し、第3世代と同じ第201〜1000回の拡大図も作る。0.5・1・2ポイントの各基準で開始、底、回復、直前の開始からの間隔を一覧化する。開始間隔が約2倍になる箇所では、小さな谷が閾値を下回っていないか確認する。
3. 第201〜1000回について、各回の「過去最高 accuracy − 現在の accuracy」を10〜150回ずらし、重なる区間のピアソン相関を求める。第3世代の最大相関は49回で0.603。最大値だけでなく、約48回とその倍数付近の山、前半と後半での間隔の変化を調べる。分散ゼロなら相関は算出しない。
4. 急落間隔と相関の山が整合するか、同じ間隔が複数回続くかを確認する。単発の急落や相関の最大値だけで周期性を断定しない。更新スキップがあれば実更新回数でも比較する。

結果は `evaluation.md` にまとめ、全条件の集計を `_data/summary.csv`、各条件の全履歴・急落区間・内部状態を `_data/<試験記号>/` に保存する。

## 第1〜4世代を踏まえた推奨設定

chABSA で HDC を無効にし、訓練精度・収束速度・長期安定性を比較する際は、**第4世代 C（Orthogonal、ReLU 256 × 2、LayerNormalization なし、Adam β₂ = 0.99）** を基準とする。標準 Adam の A とほぼ同じ速さで訓練 accuracy が 99% に達し（A は185回、C は188回）、到達後の最大低下幅は 1.833 ポイントから 0.044 ポイントに縮小した。

| 項目 | 推奨値 |
|---|---|
| 入力 | HDC 0、語彙 4096、窓幅 32、逆距離重み |
| 隠れ層 | 256 ユニット × 2、両層 ReLU、Orthogonal 初期化 |
| 追加処理 | LSUV・ELM・LayerNormalization・Dropout はすべて無効（`--training-options="Orthogonal"`） |
| Adam | 学習率 0.001、β₁ = 0.9、β₂ = **0.99**、ε = 1e-7 |
| バッチ・計算精度 | 4096、GPU 混合精度（`mixed_float16`） |

### 選定理由

- [第1世代](../nn_test_gen1/evaluation.md)　Orthogonal 単独で最終訓練 accuracy 99.709% に達した。ELM は初期精度を改善したが総時間を短縮できず、LSUV は100回以内に99%に届かなかった。
- [第2世代](../nn_test_gen2/evaluation.md)　両層 Linear では精度が下がり、文体の改善も確認できなかった。正規化なしの ReLU 2層は収束に時間を要したが、200回時点で99.225%に達した。
- [第3世代](../nn_test_gen3/evaluation.md)　同じ構成を1000回まで延長すると、正規化なしでも平均48.13回間隔で0.5ポイント以上の低下が発生した。長期安定性を判断するには200回では短かった。
- [第4世代](evaluation.md)　β₂ を 0.99 に下げた C は、99%到達後に0.5ポイント以上の低下が一度もなく、最終訓練 accuracy は99.736%、最終 loss は全6条件で最小の0.007569だった。

### 適用範囲

上記の「C　β₂ を下げる」のコマンドで再現できる。`--epochs 1000 --patience 1000` は周期性を観察するための試験設定である。第3世代の1000回時点では生成10件すべてが訓練文の全文または先頭部分と一致した。生成用途の学習終了時点は、検証データの loss と生成文の重複率を見て別途決める。第4世代は各条件1回の比較で、HDC 有効時や livedoor での有効性は未確認。
