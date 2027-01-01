# Gen8　ノートPC側AIへの修正指示

[runner.py](runner.py) の事前学習を改修してください。対象は livedoor の直近用（recent）と過去用（past）の2つのオートエンコーダー（AE）です。**各AEを最低20、最大50 epoch学習します。最終的な上限はノートPCで実測した時間を見てユーザーが決めます。** まず20 epochで止め、結果を確認してから延長または本学習に進めるようにしてください。

## 1. 事前学習の設定

直近と過去は別々に学習し、同時にGPUに載せないでください。以下の2設定を選択可能にしてください。標準は全提案を反映した improved です。original は現行の1 epochとの比較で、学習を長くした効果を調べるために残します。両方の自動実行は不要です。

| 項目 | improved | original |
|---|---|---|
| 入力 | 既存のDWBoWをそのまま使用 | 同左 |
| Encoder | Dense(2048, linear) | Dense(2048, relu) |
| Decoder | Dense(4096, relu) → Dense(語彙数, linear) | Dense(語彙数, linear) |
| 復元対象 | sqrt(X) | X |
| 損失 | 非ゼロ要素を10倍にしたWeighted MSE | MSE |

- improved の平方根変換は正解側だけに適用します。特徴量の作成、キャッシュ作成、生成時の入力は変更しません。次トークンIDとRATIO6はAEに入力しません。
- 損失は各行で `mean(where(target > 0, w, 1) * (prediction - target) ** 2, axis=-1)` とします。混合精度でも損失計算と最終出力はfloat32にします。wは既定10、1・100も指定可能にします。EncoderのLeakyReLUも比較用に選べるようにします。追加条件は自動実行しません。
- 設定を保存し、`load_encoders()` でも必ず同じ活性化関数を使ってください。重みの形状だけではLinearとReLUを区別できません。旧形式の重みはReLUとして扱います。
- ノートPCの既存のGPU上限を尊重します。メモリ不足ならまずAEバッチを512から256、128へ下げます。モデル構成を変える場合は別条件として明示してください。

## 2. 学習時間と収束の管理

- `--ae-epochs` を各AEの累計上限とし、既定20、本試験は20〜50の整数を許可します。`--smoke` は従来どおり1 epochです。予測モデルの30 epochは変更しません。
- 既存の記事分割を維持し、訓練記事だけで重みを更新します。検証記事から同じ手順で復元用データを作り、毎epoch検証します。直近と過去の最良epochは個別に選びます。
- Adam、初期学習率0.001、AEバッチ512。ReduceLROnPlateau は val_loss 最小化、patience 3、factor 0.5、min_lr 0.0001。EarlyStopping は val_loss 最小化、patience 10、最良重み復元を有効にします。最低20 epochを保証し、最良値は初回から追跡してください。20未満の異常終了やNaNは成功扱いにしません。
- recent.csv と past.csv に1始まりのepoch、loss、val_loss、学習率、訓練・検証・保存を含む経過秒数を記録します。初回のコンパイル時間を区別し、各AEの安定後の平均秒数から、両方を累計20・30・40・50 epochまで回す場合の残り時間を表示してください。未測定の枝は見積もりと明記します。
- 各枝で1、5、10、20、30、40、50 epoch到達時にEncoderの重みを別名保存します。加えて検証損失最小のEncoderを既存の recent.weights.h5 と past.weights.h5 に保存します。最後のepochで最良重みを上書きしないでください。
- 再開用に各枝の最新AE全体（Decoder、Adamの状態、現在の学習率を含む）、完了epoch、最良値・最良epoch、学習率調整と停止判定の待機回数を保存します。容量節約のため最新分だけを更新します。再開時は最新状態から続け、履歴を重複させません。

## 3. 実行を段階に分ける

以下は**改修後に使えるようにするCLIの例**です。リポジトリ直下で実行します。run.sh は引数を runner.py に転送します。

```bash
OUT=_ex_data/impl_livedoor_hdc/gen8-ae-improved

# 初回。両AEを20 epochずつ学習し、キャッシュ作成前に停止
bash impl_livedoor_hdc/gen8/run.sh --out "$OUT" --ae-mode improved --ae-epochs 20 --pretrain-only

# 時間を見て延長する場合のみ。例では累計40 epochまで
bash impl_livedoor_hdc/gen8/run.sh --out "$OUT" --resume --ae-epochs 40 --pretrain-only

# 採用する学習時間が決まったら、最良Encoderでキャッシュ作成と本学習へ
bash impl_livedoor_hdc/gen8/run.sh --out "$OUT" --resume --skip-pretrain
```

現状は出力先が存在すると停止するため、明示的な再開時だけ既存ディレクトリを開いてください。保存済みの記事分割・語彙・設定を再利用し、指定のない引数は保存値を引き継ぎます。設定不一致や重み不足を検出して停止し、以前の実験結果を保護してください。採用するEncoderが変わった場合に古いキャッシュを使わないでください。

## 4. 維持する仕様と確認項目

- 固定した最良Encoderで訓練・検証を各1回だけ変換します。float16の4,096列と本文長・正解IDを保存し、AEの2条件で共有します。本学習の各epochでEncoderを再実行しません。生成時は同じEncoderを使用します。
- G8-AE-RATIO6、G8-AE-BASE、G8-GATHER-RATIO6、G8-GATHER-BASEの4条件と既存の生成評価を維持します。途中保存した全Encoderで本学習を繰り返す必要はありません。
- [test_features.py](test_features.py) を更新し、損失の数値、平方根変換の適用先、保存前後のEncoder出力一致、途中再開、最良重みの採用、キャッシュと生成時の特徴一致を確認します。小規模テストとGPUのsmokeを実行し、[README.md](README.md) に実際のコマンドと保存物を記載してください。
- 報告には各枝の実行時間、完了epoch、最良epoch、初回と最良の検証損失を含めます。本学習後は同じRATIO6条件で次トークンの検証ACC・Lossを比較します。復元対象や損失が異なる設定間では、復元Lossの数値を直接比較できません。

1 epochで学習不足だった可能性は未検証です。improved では構造・損失・学習回数を同時に変更するため、精度が回復しても原因を学習回数だけに帰属させないでください。
