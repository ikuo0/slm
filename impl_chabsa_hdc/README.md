# chABSA の次トークン予測

[実験結果の総括](experiment_report.md) に初期試験、HDC 次元比較、第1〜5世代の結果をまとめた。過去の実験出力は削除済み。既存文書にある出力へのリンクは当時の保存場所を示す。旧出力内の補助スクリプトは各 `experiment_scripts/` に移したため、再利用時には入出力パスを確認する。

リポジトリ直下から、SentencePiece、NumPy、SciPy、TensorFlow が入った Python で実行する。

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
impl_chabsa_hdc/src/batch/run_all.sh --epochs 2
```

バッチは任意の作業ディレクトリから呼べる。環境変数 `PYTHON` で実行ファイルを選べる。
既定の出力先は `impl_chabsa_hdc/_data`。別の実験には `--output-directory` を指定する。

| 工程 | 内容 | 主な出力 |
| --- | --- | --- |
| SR0000 | 前処理済み SQLite のファイル情報を記録し、パスを引き継ぐ | context.json、metadata.json |
| SR1000 | SQLite の texts から source_category が chabsa_data の normalized を id 順で取得 | tokenizer.model、tokens.json |
| SR1100 | 各文書の次トークン予測用の特徴と正解 | x.npz（CSR）、y.npy、basis.npz |
| SR2000 | Keras で学習し、保存したモデルで次の候補を推定 | model.keras、predictions.json |
| SR8000 | SR0000 から学習・モデル保存までを実行（推定は省略） | metadata.json |
| SR8100 | 次トークンの候補表示または連続生成 | predictions.json または generated.txt、metadata.json |

各工程の実行記録は metadata.json に保存する。単独実行は次の形式で行う。
前段のファイル名は既定の配置から解決し、別の配置では `--input-context-file` または個別の `--input-x` 等を使う。

```bash
python -m pipelines.SR0000 --input-db _data/impl_preprocessing/texts.sqlite3
python -m pipelines.SR1000 --vocab-size 4096
python -m pipelines.SR1100 --weight inverse
python -m pipelines.SR2000 --epochs 5 --prompt '当社の売上高は'

# 一括実行（上記の個別実行と同じ工程）
python -m pipelines.SR8000 --epochs 5
```

## HDC の指定

SR1100 と SR8000 では文書ごとの特徴量作成の並列数を `--threads` で指定できる（既定8、物理コア数が上限）。

SR1100、SR8000、`run_all.sh`、`libs.features` で指定できる。

| オプション | 既定値 | 意味 |
| --- | ---: | --- |
| `--hdc-dim` | 0 | HDC ベクトルの次元数（0で無効、負数は不可） |
| `--hdc-context-length` | 1000 | HDC に保持する直近のトークン数（1以上の整数） |
| `--seed` | 42 | HDC のランダムベクトルを作る乱数シード |

```bash
python -m pipelines.SR1100 --hdc-dim 4000 --hdc-context-length 1000
```

SR1100 は同じ出力先の特徴量と基底を上書きする。HDC の設定を変えたら新規学習を行う。再開時と推定時は保存済みの設定を使用する。ONE-HOT の窓は32トークン、SR8100 の生成上限はプロンプト込みで1000トークンのまま。

## 隠れ層の指定

新規学習の既定値は **256ユニットの ReLU が2層**。 `--hidden-param ユニット数,活性化関数` を指定すると、指定した層だけを入力側から順に構築する。活性化関数名は大文字・小文字を区別しない。SR2000、SR8000、`run_all.sh`、`libs.model train` で利用できる。

```bash
python -m pipelines.SR2000 \
  --hidden-param 512,relu \
  --hidden-param 256,eLU \
  --hidden-param 128,linear
```

実際の構成は `metadata.json` の `hidden_layers` に記録する。`--resume` 時は保存済みモデルの構成を維持する。

## 隠れ層の初期化と正規化

新規学習の例では `--training-options="LSUV,LayerNormalization"` を明示する。
引数を省略した場合は従来の Keras 標準初期化（GlorotUniform）と LayerNormalization を使う。
`--learn-options` も同じ引数の別名として使える。大文字・小文字と前後の空白を無視し、カンマ区切りで指定した処理だけを有効にする。`none` は追加処理をすべて無効にする。

| 指定 | 処理 |
| --- | --- |
| HeNormal（he_normal も可） | 隠れ層を He 正規分布で初期化 |
| Orthogonal | 隠れ層を直交行列で初期化 |
| LSUV | 直交初期化後に訓練データで隠れ層の出力分散を1に近づける |
| ELM | 隠れ層の初期化後にリッジ回帰で出力層の重みとバイアスを初期化 |
| LayerNormalization | 各隠れ層の活性化後に正規化 |
| Dropout=0.1 | 正規化後に適用。率の省略時は0.1、指定範囲は0以上1未満 |

隠れ層の初期化方式は1つまで。ELM はいずれの方式とも併用できる。LSUV は訓練データから最大256件を抽出し、Dropout を止めて入力側から順に各層の活性化直後・正規化前の分散を測る。分散が0.9〜1.1に入るか10回調整するまで繰り返す。分散がほぼゼロの場合はその層の補正を打ち切る。`SR2000/metadata.json` の `lsuv` に層ごとの分散、更新回数、収束状況を記録する。`--resume` 時は保存した構成と重みを引き継ぎ、再初期化しない。

### ELM による出力層の初期化

`--training-options="LSUV,ELM,LayerNormalization"` では、LSUV の後に [elm.initialize](src/libs/model/elm.py) が訓練データを 1 回走査する。Dropout を止め、LayerNormalization 適用後の特徴を使い、正解トークンの one-hot 表現に対する二乗誤差の総和と重みの L2 正則化項（係数 0.001）を最小化する。バイアスは正則化しない。集計は `--batch-size` 単位で行い、連立方程式は float64 で解く。

得られた係数をそのまま Softmax 直前の線形変換に設定し、全層を Adam で学習する。初期化はエポック数に含めない。`SR2000/metadata.json` の `elm` にサンプル数、正則化係数、所要秒数を記録する。再開時には ELM を再実行しない。

[hdc0 の学習精度比較（全16条件）](training_test.md)

## バッチサイズと早期終了

GPU が使える場合は CSR の非ゼロ位置と値を1バッチ先まで GPU に転送し、GPU 上で FP16 の密行列に展開する。混合精度学習では重みと最終 softmax を FP32 に保ち、動的な損失スケーリングを使う。既存の FP32 モデルを GPU で再開するときは Adam の更新回数とモーメントを引き継ぐ。CPU では従来の密行列展開を使う。学習設定の変更は SR2000/metadata.json の training_runs に開始エポックとともに記録する。

SR2000、SR8000、`run_all.sh`、`libs.model train` で指定できる。

| オプション | 既定値 | 意味 |
| --- | ---: | --- |
| `--epochs` | 100 | 最大エポック数 |
| `--batch-size` | 8192 | 1回の重み更新に使うサンプル数（1以上の整数） |
| `--min-delta` | 0.0001 | 学習 loss の改善幅の閾値（0以上の有限値） |
| `--patience` | 10 | 改善幅が閾値を下回ったときに停止する連続回数（1以上の整数） |

2エポック目から「前回の学習 loss − 今回の学習 loss」を計算する。改善幅が閾値未満なら連続回数を1増やし、閾値以上なら0に戻す。連続回数が `--patience` に達すると学習を終了する。

## 学習の再開

学習の中断後は `python -m pipelines.SR2000 --resume` で最後に完了したエポックから再開する。既存の保存先を指定し、特徴と語彙は作り直さずに使う。最大エポック数、バッチサイズ、閾値、連続回数の設定と判定状態は `SR2000/metadata.json` から復元する。再開時に上書きできる学習設定は `--batch-size` だけ。省略すると保存値を使い、旧形式で保存値がない場合は256を使う。

## 保存モデルで推定だけを実行

```bash
d=impl_chabsa_hdc/_data
python -m libs.model predict --input-sp "$d/SR1000/tokenizer.model" \
  --input-basis "$d/SR1100/basis.npz" --input-model "$d/SR2000/model.keras" \
  --prompt '当社の売上高は' --output-predictions "$d/SR2000/example.json"
```

入力には前処理済みと同じ表記の文脈を渡す。出力は次の1トークンの上位5候補と語彙全体に対する確率。全件を学習に使うため、学習履歴の accuracy は未知文書での正解率を示さない。

## 仕様の解釈

- 文書内の改行を `<n>` とし、文末尾の EOS も予測対象に含める。正解は SentencePiece の1トークンで、複数文字になる場合がある。
- 直近32個は左側を EOS で埋める。語彙数と同じ数の列を用意し、各トークン ID の列に重みを加算する。同一 ID が複数回現れた場合はその重みを合計する。距離 d は直前を1とし、inverse は 1/d、exp は exp(-(d-1)/8)、log は 1/log2(d+1) を使う。
- HDC は各 ID に固定の ±1 のベクトル（既定0次元で無効）を割り当てる。既定では直近1000個の実トークンを距離に応じて巡回シフトして足し、符号を取る。左パディングは含めない。文書ごとに状態を初期化する。
- 入力は語彙数 + HDC 次元数（語彙4096、HDC 4000なら8096次元）、隠れ層は既定で256ユニットの ReLU が2層、出力は語彙数の softmax を使う。CSR から1バッチずつ密行列に変換する。HDC 部分は非ゼロが多く、全件学習には数GBのメモリが必要。

単体 CLI は `python -m libs.tokenize_text --help`、`python -m libs.features --help`、`python -m libs.model train --help` で確認できる。保存先ディレクトリは事前に作成する。
テストは `python -m unittest discover -s impl_chabsa_hdc/tests` で実行する。

# 実行コマンドサンプル

リポジトリ直下で、目的に合うコマンドを選んで実行する。

## 新規学習

既定の隠れ層（256ユニットの ReLU が2層）で最大100エポック学習してモデルを保存する。次の例では、学習 loss の改善幅が0.0001未満の状態が10回続くと早期終了する。同じ出力先のモデルは上書きされる。

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --batch-size 1024 \
  --epochs 100 \
  --min-delta 0.0001 \
  --patience 10
```

VRAM 8GB の環境で試す初期値として、上の例ではバッチサイズを1024に設定している。メモリ不足になる場合は512または256に下げる。学習データが198,923件なら、1エポックのステップ数は256件ずつで778回、1024件ずつで195回になる。最後の267件も学習に使う。

ログの `Epoch 4/100` は最大100エポックのうち4エポック目、`195/195` はそのエポック内で完了したステップ数を示す。

## 新規学習（SR8000 フルオプション版）

HDC を4000次元に広げ、保持長は1000トークン、隠れ層は256ユニットの ReLU 2層に設定する。既存モデルと比較できるよう、出力先を分ける。

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 \
  --input-db "$PWD/_data/impl_preprocessing/texts.sqlite3" \
  --output-directory "$PWD/impl_chabsa_hdc/_data/hdc4000" \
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

この実験を再開する場合や SR8100 で生成する場合も、同じ `--output-directory "$PWD/impl_chabsa_hdc/_data/hdc4000"` を指定する。

## HDC なしで学習する

`--hdc-dim 0` では直近32トークンの重み付き ONE-HOT だけを使う。HDC の履歴更新は行わず、入力次元数は実際の語彙数に一致する。推定にはこの実験の `basis.npz` を使用する。

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 --hdc-dim 0 \
  --output-directory "$PWD/impl_chabsa_hdc/_data/hdc0" \
  --batch-size 4096 --epochs 100 --min-delta 0.0001 --patience 10
```

## 4条件で学習とEOS到達率を比較する

```bash
bash impl_chabsa_hdc/src/batch/compare_hdc.sh
```

SR1000 で語彙とトークン列を一度だけ作成し、各条件で SR1100、SR2000、SR8100 を順に実行する。既定では LSUV と LayerNormalization を使い、バッチサイズ8192、最大100エポック、隠れ層は256ユニットの ReLU 2層。HDC 有効時は保持長1000、基底のシード42。各条件で「当社の売上高は」から100件を生成する（`--prob-power 2.0 --seed 20261222`）。

毎回 `_data/compare_hdc/run-XXXXXX/` を新規作成する。その中の `hdc0`、`hdc1000`、`hdc2000`、`hdc4000` にそれぞれのモデルと生成文を保存し、各条件の完了時に `results.csv` に学習エポック数、最終学習 loss・accuracy、生成件数、EOS 到達件数・割合（%）、平均トークン数を追記する。学習指標は訓練データ上の値で、EOS 到達率は文章の品質そのものを示す指標ではない。

環境変数 `PYTHON`、`INPUT_DB`、`EPOCHS`、`BATCH_SIZE`、`NUM_SAMPLE`、`PROMPT` で共通設定を変えられる。第1引数で出力先の親フォルダを指定できる。

## 学習再開

新規学習と同じ出力先を指定する。省略すると既定の `_data` が選ばれる。最大エポック数または早期終了条件に達した実験は追加学習を行わない。

### フルオプション版（hdc4000）の再開

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 --resume \
  --output-directory "$PWD/impl_chabsa_hdc/_data/hdc4000" \
  --batch-size 4096
```

### 既定の出力先での再開

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8000 --resume --batch-size 4096
```

`--batch-size` を省略すると保存値を引き継ぐ。重みが失われ、バックアップもない場合は、同じ出力先を指定して `SR2000` を `--resume` なしで実行すると、作成済みの特徴量から新規学習できる。

## 次の1トークンの推定（SR8100）

`--top-n N` を付けると推定を1回だけ行い、次のトークン候補を確率の高い順に最大 N 件表示する。候補と確率は `SR8100/predictions.json` に保存する。N は1以上の整数で、確率は語彙全体に対する値。

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8100 --prompt '当社の売上高は' --top-n 10
```

## 連続生成（SR8100）

学習済みのモデルを使い、プロンプトを含めて最大1000トークンまで生成する。各サンプルは同じプロンプトから独立に開始し、EOS が出た時点で終了する。SR8000 とは別に実行する。

```bash
export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8100 --prompt '当社の売上高は' \
  --num-sample 10 --prob-power 2.0

export PYTHONPATH="$PWD/impl_chabsa_hdc/src"
python -m pipelines.SR8100 --prompt '' \
  --num-sample 10 --prob-power 2.0
```

`--num-sample` は生成件数（既定1）。`--prob-power` を省略すると1件では `greedy`、複数件では `1.0` を使う。数値を指定すると、各トークンの確率を指定の指数でべき乗し、合計が1になるように正規化して抽選する。

| `--prob-power` | 選択方法 |
| --- | --- |
| `greedy` | 毎回最高確率のトークンを選び、件数指定にかかわらず1件だけ生成 |
| `0.5` | 平方根で確率差を縮める |
| `1.0` | モデルの確率に従って抽選 |
| `2.0` | 二乗して上位候補を選びやすくする |

EOS が出ずに1000トークンに達したサンプルには、次の例の2件目のように `(no eos)` を付ける。

```text
SAMPLE1: 当社の売上高は…

SAMPLE 2(no eos): 当社の売上高は…

SAMPLE3: 当社の売上高は…
```

プロンプトを含む全文を画面と `impl_chabsa_hdc/_data/SR8100/generated.txt` に出力する。同じフォルダの `metadata.json` の `stats` で入力・生成・合計トークン数と終了理由（`eos` または `max_tokens`）を確認できる。

先頭の BOS 32個と終了記号 EOS は本文のトークン数に含めない。プロンプトだけで1000トークンならそのまま出力し、1000を超える場合はエラーになる。別の実験のモデルを使うには、学習時と同じ `--output-directory` を指定する。
