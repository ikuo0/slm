# chABSA 全文書の DWBoW 基準実験

Python 3.11、NumPy、SentencePiece、TensorFlow 2.21（Keras 3）を想定。リポジトリ直下から工程ごとに実行する。

```bash
python impl_dwbow_chabsa/run.py prepare
python impl_dwbow_chabsa/run.py train
python impl_dwbow_chabsa/run.py evaluate
```

## 全数の範囲と分割

既定の入力は `_data/impl_preprocessing/texts.sqlite3`。texts の chabsa_data に属する非空の normalized を id 順で読み、文書ごとに seed 42 で分割する。230 文書なら訓練184、検証23、テスト23。SentencePiece は訓練文書のみで作成し、語彙上限は4096。各文書の本文先頭から EOS までストライド1で全位置を採用する。

第5世代の文書分割と語彙をそのまま使う場合は、上の prepare の代わりに次を使う。

```bash
python impl_dwbow_chabsa/run.py prepare --shared impl_chabsa_hdc/nn_test_gen5/_data/shared
```

## 特徴量

予測対象の直前を d=1 として、文書ごとに履歴をリセットする。各位置で過去の全トークンを再集計し、同一 ID の重みを加算する。正解自身と後続は含めない。

| 配列 | 範囲 | 重み |
|---|---|---|
| recent.npy | d=1～32、足りない部分は BOS | 1/d |
| history.npy | d=33～文書先頭、BOS は除外 | 0.02 + 0.98 / (1 + (d-33)/32)² |
| targets.npy | 本文と文末 EOS | int32 の正解 ID |

過去部分は既存の livedoor 実験と同じく d=33 で 1、d=65 で 0.265、遠方では 0.02 に漸近する。文書先頭を一律に 0.02 に合わせる処理は行わない。

既定の `impl_dwbow_chabsa/_data/features` に tokenizer.model、split.json、metadata.json を保存する。train、val、test ごとに上記3配列と文書の行範囲 [開始, 終了) を記した offsets.json を置く。特徴は各々 [予測位置数, 実語彙数] の密行列。約20万行、4096語、既定の float16 で合計約3.28 GB。精度を優先する場合は prepare に `--dtype float32` を指定する。出力先を変えるときは prepare と train に同じ `--data` を渡す。既存の出力ディレクトリは上書きしない。

## 学習と評価

train は保存配列をメモリマップし、バッチ単位で recent と history をこの順に正規化なしで連結する。既定は第5世代 A に合わせて ReLU 256 × 2、Adam、バッチ4096、最大1000エポック、検証 loss で早期終了（patience 20、min_delta 0.0001）。GPU があれば混合精度を使用する。

既定の `impl_dwbow_chabsa/_data/baseline` に config.json、history.csv、best.keras、validation.json を保存する。evaluate は config.json のデータパスと検証 loss 最小モデルを読み、テスト全位置の loss、perplexity、Top-1 accuracy、Top-5 accuracy を test.json に出力する。条件選択には検証結果を使う。

同じ配列で各部分だけを学習する例と、特徴生成の単体テストは以下の通り。

```bash
python impl_dwbow_chabsa/run.py train --mode recent --run impl_dwbow_chabsa/_data/recent
python impl_dwbow_chabsa/run.py train --mode history --run impl_dwbow_chabsa/_data/history
python -m unittest discover -s impl_dwbow_chabsa
```

## 5-Fold 共通ベンチマーク

今回の試験には `benchmark.py` を使う。上の `run.py` は既存の単一分割用。保存先も別なので、両方の prepare を実行する必要はない。

```bash
python impl_dwbow_chabsa/benchmark.py prepare
python impl_dwbow_chabsa/benchmark.py train
python impl_dwbow_chabsa/benchmark.py evaluate
```

出力先は `impl_dwbow_chabsa/_data/kfold`。変更するときは各工程に同じ `--root` を指定する。prepare は新規の shared を作成する。train は各 Fold に新規の保存先を作成する。train と evaluate は `--fold 1` などで個別に処理できる。個別評価を5回行った場合は最後に `python impl_dwbow_chabsa/benchmark.py summary` を使う。全 Fold 一括評価時は自動集計する。

### データと分割

全非空文書を対象に共通の SentencePiece モデルを一度作る。テスト文書も語彙学習には含まれる。未学習とは NN の訓練・検証に使用しないことを指す。全位置の recent、history、targets を shared/all に一度だけ保存し、文書ごとの offsets.json と shared/folds.json で各 Fold の行を選ぶ。文書単位のシャッフルは seed 42。230 文書では各回が訓練161、検証23、テスト46。各文書がちょうど1回テストになる。学習と EarlyStopping の検証 loss は冒頭も含む全位置を使う。

### 次トークンと位置別評価

各 fold_XX の predictions.csv は文書ID、位置、相対位置、正解ID、予測1位ID、正解確率、正解順位、負の対数尤度を保存する。位置は既に入力した本文トークン数。位置0は BOS 32個だけの状態で、以降も正解の履歴を使う。最終位置では EOS を予測する。順位の同率は ID 昇順。対数計算の確率下限は 1e-30。

- metrics.json の main は各文書の位置10以降（11個目の予測から）。all は位置0以降。
- position_metrics.csv は全位置を対象とする。position は位置ごと、interval は 0～7、8～15、16～31、以後倍幅で1024以上まで。percent は本文長に対する位置の10%刻みで、EOS は最終区間に含む。
- summary.csv は主評価の各 Fold とその単純平均、母標準偏差、全テスト予測をまとめた OOF。oof.json は main と all、position_summary.csv は統合した位置別評価。指標は Top-1/5/10、平均正解確率、MRR、平均 NLL、perplexity（平均 NLL の指数）。OOF は位置数に応じた集計。

### 後半の自由生成

EOS を除く本文の先頭半分（端数切り捨て）を入力し、以降は各ステップの予測1位だけを追加する。EOS または上限（evaluate の `--limit`、既定1024ステップ）で終了する。generation.txt は文書情報、原文、区切り線、前半を含む推定全文の順。改行は ` | ` に変換する。原文は DB の正規化済み本文、推定全文は SentencePiece の復号結果。generation.csv と generation.json に終了状況・生成長を記録し、全 Fold の比較用テキストを generation_all.txt にまとめる。

### 直近32トークンだけの比較試験

既存の `_data/kfold/shared` を共有し、学習時に `--mode recent` を指定する。入力は距離 d の重みを 1/d とした直近32トークンの4,096次元のみ。評価と自由生成は各 Fold の保存設定に従う。比較先は直近32に3層の TOS（896次元、係数0.5）を追加した試験。比較ファイルの差分は TOS ありから直近のみを引いた値。

```bash
mkdir _data/recent32
ln -s ../kfold/shared _data/recent32/shared
python benchmark.py train --root _data/recent32 --mode recent
python benchmark.py evaluate --root _data/recent32
python ../impl_dwbowtos_chabsa/compare.py --base _data/recent32 \
  --root ../impl_dwbowtos_chabsa/_data/recent32_tos05 --output _data/recent32/vs_tos05
```

230文書、先頭10位置を除く196,623位置の OOF 評価（seed 42）。

| 入力 | Top-1 | Top-5 | Top-10 | NLL | PPL | 自由生成でEOS到達 |
|---|---:|---:|---:|---:|---:|---:|
| 直近32＋過去 | 18.82% | 31.99% | 38.22% | 5.5657 | 261.30 | 4/230 |
| 直近32＋TOS×0.5 | 21.80% | 36.93% | 43.87% | 5.1582 | 173.85 | 15/230 |
| 直近32のみ | 22.70% | 38.21% | 45.14% | 5.0776 | 160.39 | 0/230 |

直近32のみが TOS ありに全5 Fold の Top-1 で勝ち、文書別では165勝56敗9分。直近のみの正解は7,330位置、TOSありだけの正解は5,572位置。位置10～31では TOS ありが優勢だが、位置512～1023では直近のみが1.26ポイント、1024以降では1.61ポイント上回る。自由生成では直近のみが全件で上限に達した。

### DWBoW 直近32のみ・隠れ層512×2

入力は直近32の逆距離重み付き BoW 4,096次元。過去文脈の BoW と TOS は使わない。隠れ層の幅は学習時に `--hidden` で指定し、省略時は256。比較先は同じ512×2で TOS（直近256、128＋64次元、0埋め、係数0.5）を追加したモデル。

```bash
r=_data/recent32_h512
mkdir "$r"
ln -s ../kfold/shared "$r/shared"
python benchmark.py train --root "$r" --mode recent --hidden 512
python benchmark.py evaluate --root "$r"
python ../impl_dwbowtos_chabsa/compare.py --base "$r" \
  --root ../impl_dwbowtos_chabsa/_data/recent32_tos256_05_h512 --output "$r/vs_tos"
```

`vs_tos` の delta_pp は TOS ありから DWBoW のみを引いた Top-1 正解率の差（ポイント）。

語彙4,096でEOSを除く本文は230文書、計198,693トークン。平均863.9、中央値716、最大7,121。全文が1,024トークンを超える文書は62件。前半を与えた後の原文の残りは平均432.2、中央値358、最大3,561で、1,024を超える文書は6件。1,024ステップの上限は自由生成だけに適用し、次トークン予測は全文のEOSまで評価する。

5-Fold OOF（seed 42、先頭10位置を除く196,623位置）

| 入力 | 隠れ層 | Top-1 | Top-5 | Top-10 | PPL | EOS到達 |
|---|---|---:|---:|---:|---:|---:|
| 直近32 | 256×2 | 22.697% | 38.211% | 45.143% | 160.39 | 0/230 |
| 直近32＋TOS | 256×2 | 22.689% | 38.321% | 45.250% | 161.96 | 5/230 |
| 直近32 | 512×2 | 22.965% | 38.661% | 45.586% | 156.64 | 0/230 |
| 直近32＋TOS | 512×2 | 22.980% | 38.592% | 45.559% | 157.29 | 13/230 |

直近32のみで512化すると正解が527件増加。512版にTOSを追加した差は29件増（45,154 → 45,183）。文書別のTOSありは104勝103敗23分。原文後半が1,024トークン以内の224文書では、EOS到達は直近32のみで0件、TOSありで11件。EOS到達は生成内容や終了位置の正しさを保証しない。
