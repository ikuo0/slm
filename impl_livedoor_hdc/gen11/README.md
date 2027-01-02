# Gen11　直近32トークンをTransformerで処理する比較試験

比較対象はGen10の通常INT8。既存の分割・語彙・トークン列・過去側SVD基底を読み込み、Transformerの1条件を追加する。Gen10の再学習やIDF・残差の適用は行わない。

| 項目 | Gen10 INT8 | Gen11 |
|---|---|---|
| 直近32トークン | DWBoW32 → SVD 4,096 → INT8 | トークンID → 学習可能な位置埋め込み付きTransformer |
| 過去文脈 | DWBoW∞ → SVD 4,096 → INT8 | 同一 |
| 本文長 | RATIO6 | 同一 |
| 結合後の入力幅 | 8,198 | 4,358 |
| 予測NN | 1,024 ReLU × 2 → 24,576 logits | 同一 |
| パラメータ数 | 34,635,776 | 38,583,296 |
| キャッシュ1行 | 8,456バイト | 4,296バイト |

記事先頭からEOSまで全位置で次トークンを予測する。各位置は独立した32個の窓で、古い順に並べ、不足分は左側にBOSを入れる。先頭は全てBOS。予測対象自身は含めない。語彙埋め込み256＋学習可能な絶対位置埋め込み。Pre-LNの因果自己注意8ヘッド（各32次元）、FFN 1,024 GELU、残差接続を2ブロック重ねる。最終位置の256次元をLayerNormで正規化し、復元した過去特徴とRATIO6を結合する。出力と入力の重みは共有しない。

距離33以上の特徴はGen10の計算関数を共用。語彙ごとに距離減衰を加算し、0.5 × log1pを適用してfloat16で射影する。128列ごとの倍率はfloat32で保持する。生成でも同じ変換を通す。INT8は過去特徴の保存形式であり、NNの重みは量子化しない。

## 実行手順

リポジトリ直下でGPU対応の仮想環境を有効にする。既定の入力先は `_ex_data/impl_livedoor_hdc/gen10`。元の `train.npz`、`valid.npz`、`past.npz`、`shared/`、`settings.json`、`INT8/` の学習・生成ログが必要。Gen10のキャッシュとモデルは不要。

```bash
source .venv/bin/activate
# 合成データの単体テスト
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=impl_livedoor_hdc/src:impl_livedoor_hdc python -m unittest gen11.test_features
# 実データを使う動作確認。訓練16記事、検証3記事、1 epoch、2件×最大4トークン
SMOKE=1 bash impl_livedoor_hdc/gen11/run.sh
# 本試験
bash impl_livedoor_hdc/gen11/run.sh
```

各工程は別プロセス。既定のGPU上限はこのノートPC向けに3,072 MiB。バッチは512で開始し、初回保存前にTensorFlowのResourceExhaustedErrorが出た場合だけ256、128と下げる。`BATCH=256` 等の明示指定時は固定する。上限は `GPU_MIB` で変更できる。Gen10の消費メモリや時間に揃える調整はしない。

- `GEN10_ROOT` と `GEN11_ROOT` で入力先・保存先を変更できる。保存先の既定は `_ex_data/impl_livedoor_hdc/gen11`。動作確認は末尾に `-smoke` を付ける。
- キャッシュはLinux側の `tmp/gen11_cache/<出力先名>/`。親ディレクトリは `GEN11_CACHE` で変更可能。訓練100分割・検証10分割で約18.07 GiB。再実行に備えて保持する。保存順は直近32 ID（uint16）、過去4,096値（int8）、32倍率（float32）、本文長と正解ID（int32）。
- 個別工程は `bash impl_livedoor_hdc/gen11/run.sh cache` のように指定する。順番は `cache` → `train` → `sample` → `summary`。作成済みキャッシュや既存モデルを学習で上書きしない。途中epochからの再開は未対応。再試験には新しい出力先名を使う。

## 記録と比較

Adam 0.001、混合精度、XLA、seed 42で30 epoch。毎epoch検証後に `latest.keras` を更新し、最新1件のみ保持。読み込み前に `import gen11.model` でカスタム層を登録する。最終モデルから空プロンプト、P6、Gen10と同じ記事別seedで100件生成する。

- `run.log`、`settings.json`、`cache.json`、`history.csv`（epoch列は0始まり）、`result.json` に設定と学習結果を記録。
- `samples.json`、`generated.txt`、`sampling_summary.json` に文章とEOS到達・反復・長さ・生成速度を記録。生成速度はウォームアップ後の生成ループ全体で計測する。
- `summary.json` にGen10とのパラメータ数、キャッシュ容量、GPUピーク、学習速度、検証精度、生成集計を収録。訓練速度は2～30 epochの中央値。同一経過時間では訓練＋検証の累計秒数（保存を除く）を用い、5分ごとと共通最終時点で完了済みの最新epochを比較する。未完了はnull。キャッシュ準備時間は別集計。
- GPUピークはTensorFlowの割り当て量、RSSはLinuxのプロセス最大常駐メモリ。Gen10の既存結果にRSSと生成速度がないため、その2項目はGen11のみ計測する。バッチ差による更新回数やパラメータ数の差も比較に影響する。
