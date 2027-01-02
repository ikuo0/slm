# Gen8　事前NN圧縮とGather、文長インジケータの比較

以下の4条件だけを表の順で逐次実行する。各方式でRATIO6の有無を比較する。

| 条件 | 直近 | 過去 | RATIO6 | 予測モデルの入力幅 |
|---|---:|---:|---|---:|
| G8-AE-RATIO6 | 2,048 | 2,048 | あり | 4,102 |
| G8-AE-BASE | 2,048 | 2,048 | なし | 4,096 |
| G8-GATHER-RATIO6 | 24,576 | 24,576 | あり | 49,158 |
| G8-GATHER-BASE | 24,576 | 24,576 | なし | 49,152 |

## 事前NN圧縮の共有

1. 直近用と過去用は別プロセスで逐次学習する。各AEは24,576 → 2,048（LeakyReLU、負勾配0.1）→ 24,576（線形）。入力は元のDWBoW、復元対象だけを平方根変換し、非ゼロ要素を10倍にしたMSEを最小化する。RATIO6と予測対象IDは入力に含めない。
2. 各記事のBOS接頭辞を除き、本文先頭からEOSまでの予測位置を全記事分まとめてシャッフルし4等分する。1 epochで1区画、4 epochで全位置を1回ずつ使い、次の周期で再分割する。端数による差は最大1位置。検証位置は別の固定25%。20 epochで各訓練位置を5回使用する。予測モデル用のキャッシュ作成・本学習は全位置が対象。
3. 先頭2条件は同じファイルを読み、RATIO6ありの条件だけ本文長から6列を追加する。文章予測の学習中にEncoderは更新・再実行しない。生成時は新しい文脈に対して同じ保存済みEncoderを適用する。
4. 後半2条件は圧縮済みデータを使わず、語彙ごとの特徴を直接Gatherに渡す。

Adamの初期学習率は0.001。検証損失が3 epoch改善しなければ半減し、下限は0.0001。各AEのバッチは512から開始し、メモリ不足時は256、128へ下げて直前の完了epochから続行する。検証のcosineは負の復元値を0に丸めて二乗し、元の尺度に戻した値で計算する。空の過去文脈はcosineの平均から除く。

`autoencoder/` に1始まりの履歴CSVと、各枝の最良Encoderおよび1・5・10・20 epochの重みを保存する。Linux側の作業先は `settings.json` の `work` に記録し、最新のAdam・AE・履歴を `checkpoints/` に置く。`cache/` は事前学習後に最良Encoderで作成する。float16の4,096列と本文長・正解IDを訓練・検証各最大100分割で保存する（約35 GiB）。

## 実行

リポジトリ直下で requirements-gpu.txt の環境を有効にし、次を実行する。この開発コンテナでは `source /opt/venvs/.venv/bin/activate` で有効化できる。

```bash
# 特徴量の既存実装との一致とモデル構成を確認
PYTHONPATH=impl_livedoor_hdc/src:impl_livedoor_hdc python -m unittest gen8.test_features

# 動作確認。語彙作成後に訓練・検証を各4記事に絞り、1 epoch、2本×最大4トークンを生成
bash impl_livedoor_hdc/gen8/run.sh --smoke

# 前回と同じ語彙・記事分割を使い、両AEの20 epoch完了時に停止
OUT=_ex_data/impl_livedoor_hdc/gen8-quarter
bash impl_livedoor_hdc/gen8/run.sh --out "$OUT" --reuse-shared _ex_data/impl_livedoor_hdc/gen8/shared --pretrain-only --ae-epochs 20 --ae-batch 512

# AEが中断した場合のみ
bash impl_livedoor_hdc/gen8/run.sh --out "$OUT" --resume --pretrain-only

# 事前学習の結果を確認後、全件のキャッシュを生成し、4条件を実行
bash impl_livedoor_hdc/gen8/run.sh --out "$OUT" --resume --skip-pretrain
```

入力は `_data/impl_preprocessing/texts.sqlite3`。初回は新規出力先が必要。`--reuse-shared` を省略すると語彙と分割を新規作成する。再開機能はAE事前学習専用で、既存キャッシュは上書きしない。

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
