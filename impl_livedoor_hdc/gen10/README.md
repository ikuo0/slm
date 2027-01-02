# Gen10 最終試験　SVD 4,096次元での特徴量保存とGPU学習

ノートPCで下記2条件を各30 epoch実行する。目的は、特徴量のint8化でディスク使用量と転送量を減らし、GPUでの復元を含む学習速度と検証精度への影響を測ること。非圧縮条件は[Gen8](../gen8/README.md)に任せる。速度比較が完了した後に、各条件の最終モデルから100件ずつ文章を生成する。

| 条件 | 直近 DWBoW32 | 過去 DWBoW∞ | 本文長 | 保存形式 | 推定キャッシュ容量 |
|---|---:|---:|---:|---|---:|
| FP16 | SVD 4,096 | SVD 4,096 | RATIO6 | float16 | 68.93 GiB |
| INT8 | SVD 4,096 | SVD 4,096 | RATIO6 | int8＋倍率 | 35.56 GiB |

## 実行

LinuxまたはWSL2、NVIDIA GPU、リポジトリの requirements-gpu.txt が入ったPython環境で、リポジトリ直下から実行する。入力DBは `_data/impl_preprocessing/texts.sqlite3`。Gen8の結果は不要。速度を比較するときは同じGPUの別試験が終了してから開始する。

```bash
bash impl_livedoor_hdc/gen10/run.sh
```

既定はGPU上限3,072 MiB、予測バッチ4,096。予測モデルがメモリに収まらない場合は開始時から両条件共通で `BATCH=1024` を指定できる。SVDと変換は1,024行単位。別の保存先を使う例は次のとおり。

```bash
GEN10_ROOT="$HOME/slm-gen10" GPU_MIB=3072 BATCH=1024 bash impl_livedoor_hdc/gen10/run.sh
```

保存先は既定で `_ex_data/impl_livedoor_hdc/gen10/`。空き75 GiB程度を見込む。FP16の学習終了後にFP16キャッシュを削除し、INT8を作る。INT8も完了後にキャッシュを削除する。基底、語彙、分割、重み、ログ、結果を残す。各条件の変換は1回だけで、epochごとのSVD計算はない。

## データと圧縮

- Gen7と同じlivedoorの7,367記事をsource_key順に並べてseed 42で分割する。訓練6,630記事、検証737記事。語彙24,576とSVDは訓練のみで決定する。予測対象は本文先頭からEOSまで。
- DWBoW32は直前を距離 d=1 とし、d≤32の各IDに1/dを加算。不足分はBOSで左埋め。DWBoW∞はd≥33から記事先頭まで各IDに 0.02 + 0.98 / (1 + (d−33)/32)² を加算し、集計後に0.5 × log1pを適用する。
- 各枝で独立に非中心化Truncated SVDを計算する。訓練行列 X と正規乱数行列 Ω（24,576 × 4,352）で XᵀXΩ をブロック集計し、QR分解で Q を得る。(XQ)ᵀ(XQ) の上位4,096固有ベクトルを Q で元の空間に戻した射影行列を使う。これはランダム化近似。両条件で同じ2本の基底とfloat16の射影処理を使用する。
- FP16は射影値をそのまま保存。INT8は各行の128列ごとに s = max(abs(x))/127 をfloat32で保存し、round(x/s) を −127〜127 に制限して保存する。全ゼロなら倍率も符号値もゼロ。モデル入力で符号値と倍率を乗算しfloat16に戻す。NNの重みは量子化しない。
- Gen8互換の固定長バイナリを使う。本文長と正解IDはint32各1個。1行はFP16が16,392バイト、INT8が8,456バイト（8,192値＋倍率64個＋メタデータ）。合計4,515,392行なら約48.4%削減できる。
- RATIO6は予測直前までの本文長 n（BOS・EOS除外）から 0.25 × min(n/T, 1) を計算する。T は128、256、512、1,024、2,048、4,096。入力に追加する6列はSVD・量子化の対象外。

## 比較

8,198入力 → 1,024 ReLU → 1,024 ReLU → 24,576 logits。Adam 0.001、混合精度、XLA。両条件の初期重みとデータ順のseedをそろえる。各30 epoch、早期停止なし。

- `summary.json` でキャッシュ削減率、訓練スループットの変化率、最終検証Top-1の差（INT8−FP16、ポイント）を確認する。
- `FP16/` と `INT8/` の各 `result.json` に変換時間、学習全体の秒数、検証Loss最良epochとそのACC、最終検証Loss・ACC、ピークメモリを記録する。`history.csv` のepochは0始まり。各epochの検証後にモデルとAdamの状態を `latest.keras` に保存し、保存完了後に前回分を置き換える。各条件で最新1件だけを保持し、最良epochの指標は履歴に残す。読み込み前に `from gen10 import runner` でRestore層を登録する。
- 学習速度は初回コンパイルを含む1 epoch目を除き、第2〜30 epochの訓練位置数/秒の中央値で比較する。読み込みと復元を含み、検証や重み保存は除く。ピークはTensorFlowが計測したGPU割り当て量。容量削減がそのまま速度向上につながるとは限らない。

## 動作確認と個別実行

```bash
PYTHONPATH=impl_livedoor_hdc/src:impl_livedoor_hdc python -m unittest gen10.test_features
SMOKE=1 bash impl_livedoor_hdc/gen10/run.sh
```

動作確認は保存先に `-smoke` を追加し、語彙作成後に訓練16記事、検証3記事、各1 epochへ縮小する。次元数は本試験と同じ。結果は精度や速度の比較には使わない。

一括実行は新規試験用。中断時は同じ環境変数で `bash impl_livedoor_hdc/gen10/run.sh train FP16` のように未完了の工程から個別実行する。順番は prepare → recent → past → cache FP16 → train FP16 → clean FP16 → cache INT8 → train INT8 → clean INT8 → summary → sample FP16 → sample INT8。中断したtrainはその条件の第1 epochからやり直す。完了済み条件の再学習には別のGEN10_ROOTを指定する。

## 文章生成

両条件とも空プロンプト、Gen8と同じP6、同じ記事別乱数シードを用いる。FP16とINT8で同じ射影基底を使い、INT8では生成時も128列単位の量子化と復元を行う。各条件の `samples.json` と `generated.txt` に100件、`sampling_summary.json` に集計を保存する。動作確認は各2件、最大4トークン。生成だけを再実行するときは学習時と同じ環境で `bash impl_livedoor_hdc/gen10/run.sh sample FP16` または `bash impl_livedoor_hdc/gen10/run.sh sample INT8` を使う。

## 追加試験　INT8＋過去文脈IDF

前2条件の結果を既定の保存先に残した状態で、リポジトリ直下から `bash impl_livedoor_hdc/gen10/run_idf.sh` を実行する。新規保存先は `_ex_data/impl_livedoor_hdc/gen10-idf/`。キャッシュはLinux側の `tmp/gen10_laptop/idf-cache/` に置く。出力先が存在する場合は停止する。

訓練記事から求めたIDFを前回の保存値と照合する。直近基底は流用し、過去側だけ距離減衰にIDFを掛けて語彙ごとに加算し、0.5 × log1pを適用してSVD基底を再計算する。キャッシュ作成・生成も同じ処理を通す。INT8のみ30 epoch学習し、最終モデルでP6を100件生成した後、`gen10_comparison.md` を作成する。

レポートの再集計には `python impl_livedoor_hdc/gen10/compare_idf.py _ex_data/impl_livedoor_hdc/gen10 _ex_data/impl_livedoor_hdc/gen10-idf` を使う。

## 追加試験　INT8＋過去SVD残差

通常のINT8およびIDF試験完了後に `bash impl_livedoor_hdc/gen10/run_residual.sh` を実行する。既存の分割・語彙と直近基底を流用し、過去文脈はIDFなしの通常のDWBoW∞を使う。非中心化SVDの近似空間4,352次元のうち上位256成分を捨て、第257〜4,352成分を使用する。残差の再正規化はしない。出力先は `_ex_data/impl_livedoor_hdc/gen10-residual/`。既存のモデルは上書きしない。

学習30 epoch、P6生成100件の後、4条件の比較を `gen10_comparison.md` に保存する。再集計には `python impl_livedoor_hdc/gen10/compare_residual.py _ex_data/impl_livedoor_hdc/gen10 _ex_data/impl_livedoor_hdc/gen10-residual` を使う。
