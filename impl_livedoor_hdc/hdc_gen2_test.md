# HDC 第2世代試験 — 次元数と本文生成の比較

[新しい NN の基準](README.md) で HDC 無効の `hdc_0` を含む全5条件を新規学習する。HDC 次元数だけを変え、タイトルに沿った本文が続くか、短い行や同じ表現の反復が減るかを比較する。

## 共通条件

| 項目 | 設定 |
|---|---|
| 語彙 | [前回の実測](hdc_patterns_test.md) に合わせて 24576。条件ごとに新規作成 |
| 入力 | 直近32トークン、逆距離重み。HDC 有効時は保持長1000、基底 seed 42 |
| 隠れ層 | ReLU 1024 → ReLU 1024、Orthogonal 初期化 |
| 追加処理 | LSUV、ELM、LayerNormalization、Dropout はすべて無効 |
| Optimizer | 標準 Adam（学習率 0.001、β₁ = 0.9、β₂ = 0.999）、学習率固定 |
| バッチ・計算精度 | 4096、GPU 利用時は混合精度 |
| 学習終了 | 最大100エポック、min-delta 0.0001、patience 10 |

## 実行方法

リポジトリ直下から各コマンドを単独で実行する。`run_all.sh` は SR8000 で学習・モデル保存まで行う。保存先は `impl_livedoor_hdc/_data/hdc_gen2_test/<条件名>/`。同じ条件の再実行はその条件を上書きする。

**実行環境に注意。** 標準 SR1100 は全件の特徴量をメモリ上に展開する。特に高次元の条件は、[第1世代のメモリに関する注意](hdc_gen1_test.md) を参照し、必要に応じて分割読み込み方式を使う。バッチサイズは学習時の設定で、特徴量作成時のメモリ消費は抑えられない。

現在の livedoor 標準処理では訓練 loss で早期終了を判定する。文書単位の検証 loss による終了判定と最良モデルの別保存は未対応。

### hdc_0

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh \
  --vocab-size 24576 --weight inverse \
  --hdc-dim 0 --hdc-context-length 1000 --seed 42 \
  --hidden-param 1024,relu --hidden-param 1024,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --epochs 100 --min-delta 0.0001 --patience 10 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_gen2_test/hdc_0"
```

### hdc_1000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh \
  --vocab-size 24576 --weight inverse \
  --hdc-dim 1000 --hdc-context-length 1000 --seed 42 \
  --hidden-param 1024,relu --hidden-param 1024,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --epochs 100 --min-delta 0.0001 --patience 10 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_gen2_test/hdc_1000"
```

### hdc_2000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh \
  --vocab-size 24576 --weight inverse \
  --hdc-dim 2000 --hdc-context-length 1000 --seed 42 \
  --hidden-param 1024,relu --hidden-param 1024,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --epochs 100 --min-delta 0.0001 --patience 10 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_gen2_test/hdc_2000"
```

### hdc_4000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh \
  --vocab-size 24576 --weight inverse \
  --hdc-dim 4000 --hdc-context-length 1000 --seed 42 \
  --hidden-param 1024,relu --hidden-param 1024,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --epochs 100 --min-delta 0.0001 --patience 10 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_gen2_test/hdc_4000"
```

### hdc_8000

```bash
bash impl_livedoor_hdc/src/batch/run_all.sh \
  --vocab-size 24576 --weight inverse \
  --hdc-dim 8000 --hdc-context-length 1000 --seed 42 \
  --hidden-param 1024,relu --hidden-param 1024,relu \
  --training-options="Orthogonal" --batch-size 4096 \
  --epochs 100 --min-delta 0.0001 --patience 10 \
  --output-directory "$PWD/impl_livedoor_hdc/_data/hdc_gen2_test/hdc_8000"
```

## 評価項目

各条件の `SR2000/metadata.json` で訓練 accuracy・loss の推移と終了エポックを、`SR8000/metadata.json` で処理時間を確認する。本文生成は学習後に別途評価する。

[前回の生成条件と集計基準](hdc_patterns_test.md) に合わせ、空入力（BOS 32個）、生成 seed 20261222、確率の2乗、上限6452トークンで各100件を比較する。前回の上限は専用生成スクリプトの設定で、標準 SR8100 の上限は1000トークン。EOS 到達率・訓練文一致率・生成長・冒頭の短文連続・関連記事の位置・反復を集計し、本文の話題が続くかを目視する。前回とは NN 構成が変わるため、次元数の効果は第2世代内で比較する。

## 2026-12-26 実測結果

全5条件で100エポックを完了し、各100件、計500件を生成した。訓練は7,367記事・4,519,023行。条件ごとに作成したトークン列が全件一致すること、保存モデルの Adam 設定、隠れ層、初期化、混合精度を確認した。各条件1回で、検証用の記事は分けていない。

| HDC 次元 | 最終訓練 accuracy | 最終 loss | 学習工程全体（時間） | 平均生成トークン | 中央値 | EOS 到達 | 訓練記事完全一致 | 冒頭100トークン一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [0](_data/hdc_gen2_test/hdc_0/eos_6452/generated.txt) | 97.94% | 0.0823 | 2.40 | 738.85 | 515 | 100 | 1 | 20 |
| [1000](_data/hdc_gen2_test/hdc_1000/eos_6452/generated.txt) | 77.80% | 0.9037 | 2.57 | 797.28 | 656.5 | 100 | 0 | 0 |
| [2000](_data/hdc_gen2_test/hdc_2000/eos_6452/generated.txt) | 66.64% | 1.4643 | 2.63 | 749.16 | 624 | 100 | 0 | 0 |
| [4000](_data/hdc_gen2_test/hdc_4000/eos_6452/generated.txt) | 56.18% | 2.0127 | 2.72 | 701.69 | 605.5 | 100 | 0 | 0 |
| [8000](_data/hdc_gen2_test/hdc_8000/eos_6452/generated.txt) | 61.36% | 1.7175 | 2.93 | 710.40 | 577 | 100 | 0 | 0 |

時間は生成を除く SR8000 の経過時間。冒頭一致は、生成した最初の100トークンがいずれかの訓練記事の先頭100トークンと一致した件数。完全一致との重複を含む。部分的な再現や別の位置からの引用は検出しない。

### 本文構造の比較

空行を除き、最初の「関連記事」「関連リンク」見出しの直前まで、見出しがなければ末尾までを対象とした。短い行は60字以下、長い行は80字以上。本文候補字数は先頭行を除いた行長の合計。各列は100件中の件数または中央値。

| HDC 次元 | 関連見出しあり | 見出し前が短い行のみ | 冒頭5行が短い | 先頭以外に長い行が2行以上 | 本文候補字数の中央値 |
|---|---:|---:|---:|---:|---:|
| 0 | 39 | 3 | 7 | 73 | 746 |
| 1000 | 53 | 1 | 6 | 81 | 788 |
| 2000 | 63 | 0 | 4 | 85 | 826 |
| 4000 | 50 | 3 | 4 | 73 | 722.5 |
| 8000 | 36 | 0 | 2 | 89 | 856 |

- 8000 は冒頭の短文連続が最少で、長い行を含む例が最多だった。一方、関連見出しの出現は36件で最少。見出しがないと末尾まで集計されるため、字数だけで本文の改善は判定できない。2000 は関連見出しが63件で最多だった。
- 各条件の SAMPLE1〜3 の冒頭と中盤を抜粋して確認した。0 の SAMPLE1 は冒頭で台湾のグループに関するタイトルに沿っているが、中盤は Android アプリの説明に移る。2000 の SAMPLE1 は女性のおしゃれから携帯端末へ、8000 の SAMPLE1 は iPhone を含むタイトルからコンプレックスの話に移る。タイトルに沿った話題が続くようになったとは確認できなかった。
- 全条件で「と呼ばれる」を5回以上繰り返す生成例は0件。前回の8000では15件だった。隠れ層幅、初期化、正規化、バッチサイズも変わったため、どの変更による差かは分離できない。

### 実行環境と保存先

RTX 4060、RAM 30 GiB。0 は標準 SR8000 を使用。有効4条件では、ローカルの `_data/hdc_gen2_test/packed.py` で SR1100 の保存処理と学習時の読み込みを差し替えた。局所特徴を x.npz、HDC の符号値を2ビットずつ packed.npy に保存し、GPU でバッチ単位に復元した。生成には同ディレクトリの generate.py を使用した。上記の標準コマンドだけでは省メモリ処理と生成は実行されない。

[集計 CSV](_data/hdc_gen2_test/summary.csv) と、各条件の history.csv、SR2000/model.keras、eos_6452/generated.txt、eos_6452/review.csv は Git 管理外に保存した。
