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

## 2026-12-25 本文生成の比較

2000 と 4000 は省略。今回の実測は上記手順の語彙数 4096 と異なり、既存の hdc_1000 の語彙 24576、トークナイザー、局所特徴、教師ラベルを使用した。保持長は両方とも 1000。8000 の実行スクリプトと結果は `_data/hdc_patterns_test/hdc_8000/` に保存した。圧縮した HDC 特徴をバッチごとに復元して学習した。

両モデルとも 100 エポック終了後、空入力、BOS 32 個、生成 seed 20261222、確率の 2 乗、上限 6452 トークンで各 100 件を生成した。

| 指標 | hdc_1000 | hdc_8000 |
|---|---:|---:|
| 訓練 accuracy | 50.51% | 41.22% |
| 訓練 loss | 2.6223 | 3.2248 |
| EOS 到達 | 100 | 100 |
| 訓練記事と完全一致 | 0 | 0 |
| 生成トークン数の中央値 | 313 | 452.5 |
| 関連記事・関連リンクの見出しあり | 76 | 77 |
| 見出しがあり、その前が短い行のみ | 15 | 7 |
| 冒頭 5 行がすべて短い | 10 | 15 |
| 先頭行を除き 80 字以上の行が 2 行以上 | 28 | 38 |
| 全文中に「と呼ばれる」が 5 回以上 | 0 | 15 |

行の集計は空行を除き、最初の「関連記事」「関連リンク」見出しの直前までを対象とした。見出しがない場合は末尾まで。短い行は 60 字以下とした。行長はタイトルらしさや話題の一貫性を直接測るものではない。集計は hdc_8000 ディレクトリで `python compare.py` を実行すると再現できる。

8000 では長い行が増えた一方、冒頭の短い行の連続は減らなかった。生成例（eos_6452/generated.txt）の SAMPLE6 はアキバのコラムから福袋、災害救助などへ話題が移り、SAMPLE37 は映画紹介の途中から引用符や「と呼ばれる」を繰り返した。今回の各 100 件からは、タイトルに沿って本文を展開する能力が改善したとは判断できない。
