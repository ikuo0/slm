# SLM 第一世代 (impl_gen1)

32トークンまで考慮できる言語モデルを作成する（X, Y を語彙インデックスのまま素直に作成する世代）。
単語ベクトルは「重み付き ONE-HOT の総和」とすることで順番（距離）を考慮できるようにする。
加算による一部の順番情報の消失は許容する。

## 重み付き ONE-HOT とは
文脈（32単語）の直後にくる33単語目を予測対象の正解単語とし、正解単語からの距離 $d$ の逆数（$1/d$）を各単語の語彙インデックスに加算する。
- 予測単語からの距離 1 であれば $1$
- 距離 2 であれば $1/2$
- 距離 3 であれば $1/3$
- …
- 距離 32 であれば $1/32$

というように、距離が遠いほど小さくなるように重みを設定し、32単語分を足し合わせたベクトル（1サンプル＝語彙サイズ $V$ 次元の疎ベクトル）を1文脈の特徴量とする。
文書の先頭は32個の `<s>` でパディングし、文区切りは `<n>`、文書末尾は1個の `</s>` とする（末尾パディングは行わない）。

## サンプルと設計
- chABSA サンプルを使用して諸々の試験を行い、言語モデルとして機能するかを確認する
- LM について
  - 学習形態（全データでのフルトレーニング）
    - Xデータ：単語ベクトル（32トークンの重み付き ONE-HOT 総和、語彙サイズ $V$ 次元の CSR 疎行列 `.npz`）
    - Yデータ：次の単語（33単語目の正解トークンID、1次元配列 `.npy`）

## 入力と実行方法

`impl_preprocessing` が作成した `_data/impl_preprocessing/texts.sqlite3` を読み取り専用で使う。DB が未作成の場合は、サンプルを用意してリポジトリ直下から `python impl_preprocessing/src/process/setup_text` を実行する。既存の DB に対してこのコマンドを実行すると texts テーブルが再作成される。

- Phase 2 は `texts` から `source_category = 'chabsa_data'` の `normalized` を ID 順に取得し、SentencePiece の語彙を探索する。
- Phase 3 は Phase 2 の `context.json` から SQLite、語彙、モデルのパスを取得する。DB の1行を1文書、本文の改行を文区切りとし、空行は無視する。入力 DB の変更には `--input-db` を使う。
- Phase 4 と Phase 5 は従来の工程番号と入出力形式を維持する。学習と推論に元の JSON や正規化済み JSON は不要。

### 一括実行

```bash
bash /workspaces/slm/impl_gen1/src/batches/run_all.sh
```

既定の保存先は `/tmp/job_gen1_1234`。第1引数でジョブ名を、環境変数 `INPUT_DB` で入力 DB を変更できる。短時間の動作確認には次の例を使う。

```bash
EPOCHS=1 NUM_DOCUMENTS=1 MAX_TOKENS=30 bash impl_gen1/src/batches/run_all.sh gen1_check
```

### 工程別の実行例

リポジトリ直下で実行する。

```bash
# Phase 2: トークン化・語彙サイズ探索
PYTHONPATH=impl_gen1/src/pipelines/training/phase2_tokenize \
python -m phase2_tokenize \
  --input-db=_data/impl_preprocessing/texts.sqlite3 \
  --out-directory=/tmp/job_gen1_1234/phase2_tokenize \
  --out-meta-file=/tmp/job_gen1_1234/phase2_tokenize/metadata.json \
  --out-context-file=/tmp/job_gen1_1234/phase2_tokenize/context.json \
  --vocab-size-start=1500 \
  --vocab-size-end=8000 \
  --vocab-size-exponent=1.03 \
  --model-type=unigram \
  --character-coverage=0.9995 \
  --user-defined-symbols='<s>,</s>,<n>' \
  --output-format=piece

# Phase 3: 特徴化
PYTHONPATH=impl_gen1/src/pipelines/training/phase3_featurize \
python -m phase3_featurize \
  --input-context-file=/tmp/job_gen1_1234/phase2_tokenize/context.json \
  --out-x-file=/tmp/job_gen1_1234/phase3_featurize/x.npz \
  --out-y-file=/tmp/job_gen1_1234/phase3_featurize/y.npy \
  --out-meta-file=/tmp/job_gen1_1234/phase3_featurize/metadata.json \
  --out-context-file=/tmp/job_gen1_1234/phase3_featurize/context.json \
  --context-length=32

# Phase 4: モデル学習
PYTHONPATH=impl_gen1/src/pipelines/training/phase4_training \
python -m phase4_training \
  --input-context-file=/tmp/job_gen1_1234/phase3_featurize/context.json \
  --work-directory=/tmp/job_gen1_1234/phase4_training \
  --out-model-file=/tmp/job_gen1_1234/phase4_training/model.keras \
  --out-meta-file=/tmp/job_gen1_1234/phase4_training/metadata.json \
  --out-context-file=/tmp/job_gen1_1234/phase4_training/context.json \
  --epochs=50 \
  --min-delta=0.001 \
  --patience=3

# Phase 5: 推論・文章生成
PYTHONPATH=impl_gen1/src/pipelines/training/phase5_inference \
python -m phase5_inference \
  --input-context-file=/tmp/job_gen1_1234/phase4_training/context.json \
  --out-texts-file=/tmp/job_gen1_1234/phase5_inference/generated_texts.json \
  --out-readable-file=/tmp/job_gen1_1234/phase5_inference/generated_texts.txt \
  --out-meta-file=/tmp/job_gen1_1234/phase5_inference/metadata.json \
  --out-context-file=/tmp/job_gen1_1234/phase5_inference/context.json \
  --num-documents=10 \
  --max-tokens=1000 \
  --sampling-mode=random \
  --prob-power=2.0
```

### 生成結果の見方

1文書の生成上限は `--max-tokens 1000`（バッチの環境変数は `MAX_TOKENS`）。改行記号 `<n>` は1トークンとして数え、先頭の `<s>` と終了記号 `</s>` は除く。

`phase5_inference/generated_texts.txt` では、EOS で終了した文書に `SAMPLE1:`、生成トークン数の上限で終了した文書に `SAMPLE2(not eos):` のような見出しを付ける。番号は生成順で、詳しい終了理由は `stopped` に表示する。
