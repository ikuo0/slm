# Gen8　事前NN圧縮とGather、文長インジケータの比較

以下の4条件だけを表の順で逐次実行する。各方式でRATIO6の有無を比較する。

| 条件 | 直近 | 過去 | RATIO6 | 予測モデルの入力幅 |
|---|---:|---:|---|---:|
| G8-AE-RATIO6 | 2,048 | 2,048 | あり | 4,102 |
| G8-AE-BASE | 2,048 | 2,048 | なし | 4,096 |
| G8-GATHER-RATIO6 | 24,576 | 24,576 | あり | 49,158 |
| G8-GATHER-BASE | 24,576 | 24,576 | なし | 49,152 |

## 事前NN圧縮の共有

1. 訓練記事だけで直近用・過去用のオートエンコーダを各1回学習する。各モデルは24,576 → 2,048（ReLU）→ 24,576（線形）で、入力自身の再構成MSEをAdamで最小化する。既定は `--ae-epochs 1 --ae-batch 512`。RATIO6と予測対象トークンは圧縮に使わない。
2. Encoderを固定し、訓練・検証それぞれを一度だけ変換する。`autoencoder/` に各Encoderの重みと履歴、`train/` と `valid/` に各最大100分割のキャッシュを保存する。各行はfloat16の4,096列、本文長と正解トークンID（各int32）。約452万件で合計約35 GiB。訓練用は保存前にもシャッフルする。
3. 先頭2条件は同じファイルを読み、RATIO6ありの条件だけ本文長から6列を追加する。文章予測の学習中にEncoderは更新・再実行しない。生成時は新しい文脈に対して同じ保存済みEncoderを適用する。
4. 後半2条件は圧縮済みデータを使わず、語彙ごとの特徴を直接Gatherに渡す。

## 実行

リポジトリ直下で requirements-gpu.txt の環境を有効にし、次を実行する。この開発コンテナでは `source /opt/venvs/.venv/bin/activate` で有効化できる。

```bash
# 特徴量の既存実装との一致とモデル構成を確認
PYTHONPATH=impl_livedoor_hdc/src:impl_livedoor_hdc python -m unittest gen8.test_features

# 動作確認。語彙作成後に訓練・検証を各4記事に絞り、1 epoch、2本×最大4トークンを生成
bash impl_livedoor_hdc/gen8/run.sh --smoke

# 本試験。4条件を順に実行
bash impl_livedoor_hdc/gen8/run.sh
```

入力は `_data/impl_preprocessing/texts.sqlite3`。別のDBは `--db` で指定する。保存先は `_ex_data/impl_livedoor_hdc/gen8`（動作確認は `gen8-four-smoke`）。既存ディレクトリへの上書きや中断再開は行わない。再試行時は `--out _ex_data/impl_livedoor_hdc/gen8-run2` のように新しいパスを指定する。

## 共通条件

- [Gen7](../gen7/README.md) の記事分割を再利用する。seed 42、訓練6,630記事、検証737記事。SentencePieceは訓練記事だけで作成し、両条件で共有する。Gen7の準備関数が保存するIDFや列対応表は入力に使わない。
- [P5-A](../gen4_test.md) と同じく、直前を距離 d=1 として d=1〜32 は語彙IDごとに 1/d を加算する。足りない分はBOSで埋める。
- d≥33 は同一記事の先頭まで参照する。x=d−33 とし、重み 0.02 + 0.98 / (1 + x/32)² を語彙IDごとに合計してから 0.5 × log1p(合計) を適用する。予測対象は本文先頭からEOSまで。Gatherでは特徴量をバッチごとに計算する。
- RATIO6 は直近を含む予測前の本文長 n に対し 0.25 × min(n/T, 1)。T は128、256、512、1,024、2,048、4,096。BOSとEOSを数えず、記事ごとにリセットする。
- Gather方式で、各行の同一列の値を合算し、過去列の変換後に対応する第1層の重みを取り出して加重和を求める。直近と過去は同じ語彙IDでも異なる重みを使う。逆伝播でも同じ処理を転置して使う。中間テンソルの大きさを抑えるため8,192要素ずつ処理する。
- 1,024 ReLU × 2層、出力24,576 logits。初期化はGlorot uniform、Adam 0.001、30 epoch、seed 42。旧圧縮モデルの重みは流用できない。
- GPUでは混合精度と学習ステップのXLAを使用し、GatherではGPUへ1バッチ先読みする。可変長の特徴量生成はXLAの外で実行し、Gather加重和はfloat32で累積する。
- バッチサイズの既定値は4,096。ノートPCに合わせてGPU上限は3,072 MiB。変更例は `GPU_MIB=3072 bash impl_livedoor_hdc/gen8/run.sh --batch 1024 --out _ex_data/impl_livedoor_hdc/gen8-gather-1024`。実データでのVRAM使用量・速度は未確認。

## 判定方法

1. 各条件の `history.csv` で検証Lossが最小の行を選び、その行の検証ACCも比較する。epoch列は0始まり。secondsは保存を除いた訓練・検証時間。最初のepochにはグラフ構築を含む。
2. その行の `best.weights.h5` から空プロンプトで100本ずつ生成する。既存のP6（温度0.7、Top-K 40、Top-P 0.90、直近128個の反復係数1.10）を使い、BOSは生成候補から除く。上限は6,452トークン。
3. `summary.json` でEOS到達数、生成長中央値、1万トークンあたりの関連・おすすめ見出し重複数を比較する。見出し以外の末尾反復は各条件の `samples.json` で確認する。

方式間では入力幅とデータのシャッフル方法も変わる。圧縮に要した時間は文章予測の学習時間と分けて評価する。
