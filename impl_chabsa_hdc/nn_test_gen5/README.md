# chABSA NN 第5世代試験 — 検証 loss による学習率制御

[実測結果と評価](evaluation.md)　 標準 Adam に ReduceLROnPlateau を加えると、学習に使っていない文書の次トークン予測が改善するかを調べる。係数の探索を増やさず、[第4世代 C](../nn_test_gen4/evaluation.md) で採用した β₂ = 0.99 の必要性も確認する。

## 試験一覧

| 条件 | Adam | β₂ | 学習率 | 比較の目的 |
|---|---|---:|---|---|
| A | 標準 | 0.999 | 0.001 固定 | 新しい文書分割での基準 |
| B | 標準 | 0.999 | 0.001 から自動調整 | A に対する学習率制御の効果 |
| C | 第4世代推奨 | 0.99 | 0.001 固定 | A に対する β₂ 変更の効果 |
| D | 第4世代推奨 | 0.99 | 0.001 から自動調整 | C に対する学習率制御の効果、B に対する β₂ 変更の効果 |

**主比較は A/B。** まずこの2条件でユーザー提案を評価する。C/D は同じ制御が β₂ を変更した場合にも有効かを確認する補助比較。全条件で同じ EarlyStopping を使用する。第4世代は全件で訓練しているため、過去のスコアは直接の比較対象にしない。

## 学習率制御

B では次の設定を使用する。D は optimizer のみ `tf.keras.optimizers.Adam(beta_2=0.99)` に変更する。A と C ではこのコールバックを使用しない。

```python
optimizer = tf.keras.optimizers.Adam()

callback = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=1e-6,
)
```

検証 loss の改善が5回連続で基準に届かなければ学習率を半減する。下限は 0.000001。各エポックで実際に使った学習率と、検証後に決まった次回の学習率を区別して記録する。

## データ分割と固定条件

- 現在の前処理 DB にある chABSA の非空文書は230件。分割は訓練184件、検証23件、最終テスト23件。窓の抽出前に文書単位で分割する。同じ原文の派生文書があれば同じ組に置き、件数より重複防止を優先する。
- 分割 seed は42。文書 ID の一覧を保存して全条件で共有する。SentencePiece は訓練文書だけで作成し、検証・テストにも同じモデルを使う。語彙上限4096、実語彙数と未知語率を記録する。
- HDC 0、窓幅32、逆距離重み。Orthogonal、ReLU 256 × 2。LayerNormalization、Dropout、LSUV、ELM はすべて無効。初期重みと各エポックのシャッフル順を揃える。
- Adam は β₁ = 0.9、初期学習率 0.001。バッチ4096、GPU 混合精度。最大1000エポック。全条件で検証 loss に対する EarlyStopping を使用する（mode=min、min_delta=0.0001、patience=20）。学習率変更後に改善を待つため、終了判定の待機期間を長く取る。
- 評価用に検証 loss 最小のモデルを保存する。再開用には最新モデルと Adam の状態、学習率、両コールバックの最良値・待機回数を別に保存する。

## 評価と採用判断

1. **主指標は最小 val_loss**。全検証文書の次トークンと EOS を対象に、端数バッチも含めてトークン数で加重平均する。検証 perplexity は exp(val_loss) で併記する。
2. 最良エポック、そこまでの経過時間、終了エポック、学習率変更の回数とタイミングを記録する。初回の学習率変更が最良エポックより後なら、最良値の改善を自動調整の効果とみなさない。
3. 同じ最良モデルを推論モードで訓練・検証の両方に適用し、accuracy と loss の差を確認する。訓練 accuracy の99%到達は採用条件にしない。
4. 生成は最良モデルごとに BOS 32個から10件、seed 20261222、prob-power 1.0、上限1000トークン。EOS 到達、訓練文の全文・先頭一致、文体を補助評価する。
5. 検証が23文書と少ないため、差が小さい場合は優劣を保留する。必要なら最終テストを固定したまま、訓練・検証の分割を変えて主比較を再確認する。最終テストは構成決定後に一度だけ評価し、条件選択に使わない。

## 実行方法

第5世代の専用スクリプト [run.py](run.py) を使う。通常の SR8000 の学習終了判定は使わず、検証用コールバックを全エポックで維持する。リポジトリ直下から、依存パッケージを導入した Python で実行する。

```bash
(
  set -e
  cd impl_chabsa_hdc/nn_test_gen5
  mkdir -p _data
  python run.py prepare
  for c in A B C D; do
    python -u run.py fit "$c" > "_data/$c.log" 2>&1
  done
  for c in A B C D; do
    python run.py generate "$c" > "_data/$c.generate.log" 2>&1
  done
  python run.py select
  python run.py test
)
```

- `prepare` は新規試験で1回だけ実行し、既存の共有データがあれば停止する。文書 ID は `_data/shared/split.json`。同一企業 ID と同一正規化本文の重複がないことを確認して分割する。
- `fit A` などを再実行すると `SR2000/latest.keras` と `metadata.json` から再開する。学習率と Adam の状態は最新モデルに、待機回数・監視中の最良値は JSON に保持する。検証 loss が最小のモデルは `SR2000/model.keras` に別保存する。
- `generate` は各条件の最良モデルから生成する。`select` は検証 loss 最小の条件を `_data/selection.json` に固定する。同値なら A〜D の順で選ぶ。`test` は選択後に初めてテスト用特徴量を作り、その1条件だけを評価する。既存の `_data/test.json` があれば停止する。
- `SR2000/history.csv` の lr は使用した学習率、next_lr は終了判定時の次回予定値。elapsed は学習開始から当該エポックの検証終了までの秒数（初回コンパイルを含む）。
