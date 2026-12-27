# livedoor 第4世代試験 — 直近32トークンと記事の過去文脈を分ける

**目的は、タイトルに沿った本文が続き、記事の終盤まで話題を維持できる組み合わせを探すこと。** 予備試験で選んだ隠れ層1024 × 2を固定し、直近と過去にどの特徴を割り当てるかを標準語彙と半分の語彙で比較する。

予備試験2件と本試験18件の実行コマンドは第4節、共通関数と生成手順は第5節に記載する。

## 1. これまでの経緯

初期の生成では、互いに関連の薄いタイトル風の短い行が5行以上続き、「■関連記事」「関連リンク」と記事タイトルが現れて終わる例があった。記事の形式を再現できても、本文の展開に課題が残った。

- [Gen1](hdc_gen1_test.md) では隠れ層を256 × 2から1024 × 2に広げた条件で訓練 ACC が41.22%から90.51%に上がった。バッチサイズも変わったため、今回は同じバッチで512と1024を比較する。HDC の保持長を記事全体に延ばしただけでは41.30%だった。
- [Gen2](hdc_gen2_test.md) では HDC なし・1000・2000・4000・8000次元の順に訓練 ACC が97.94%、77.80%、66.64%、56.18%、61.36%。次元数と精度は単調な関係を示さなかった。各条件の試行から乱数によるばらつきまでは判断できない。
- [Gen3に向けた整理](hdc_gen3_summary.md) では、2000次元で100件中85件に長い行があり、学習時間は2.63時間。8000次元では89件、2.93時間だった。HDC なしでは訓練記事と冒頭100トークンが一致した例が20件あった。訓練 ACC、本文の長さ、暗記、話題の一貫性を分けて評価する。

Gen4 では直近から文体や局所的なつながりを、過去から記事の話題や固有名詞を学べるかを調べる。HDC とランダム射影はともに **2000次元** に固定する。

## 2. 特徴の定義

予測対象の直前を距離 d = 1 とする。記事ごとに状態を初期化し、開始時は `<s>` を32個並べる。1トークンずつ進め、学習と生成で同じ特徴を使う。

| 区間 | 全方式共通の対象 | 重み総和・ランダム射影の重み |
|---|---|---|
| 直近 | d = 1～32 | 1 / d |
| 過去 | d = 33 から記事先頭まで、上限なし | x = d − 33 として 0.02 + 0.98 / (1 + x / 32)² |

距離32は直近だけ、33は過去だけに入れる。過去には開始用のパディングを流さない。実トークンが32個以下なら過去はゼロ、33個なら記事の先頭1個だけが過去に入る。両区間のベクトルは直近、過去の順に連結する。

過去の重みは区間先頭で1に戻す。距離33で1、128で約0.0822、512で約0.0239、1024で約0.0210となり、以降も微減して1/50に近づく。遠くで50回登場した単語にも重み約1が残る。助詞や句読点の累積にも注意する。

以下の3方式を比較する。共通にするのは対象範囲で、HDC は従来の位置表現を使う。

| 略号 | 方式 | 区間ごとの計算 | 出力次元 |
|---|---|---|---:|
| W | 距離重み付き ONE-HOT 総和 | 同じ語彙 ID の重みを加算。出現回数の情報を残す | 語彙数 V |
| H | HDC | 語彙ごとの ±1 基底を区間先頭からの距離だけ循環シフトし、総和の符号を取る。距離減衰なし | 2000 |
| R | ランダム射影 | W に固定のランダム行列を掛ける。各要素は等確率で ±1/√2000。循環シフトと符号化は行わない | 2000 |

H と R は seed 42 で基底を固定し、生成時も学習時のものを使う。H は区間内の相対位置を反映する。R は W を圧縮したときにどれだけ情報が残るかを見る。各区間の L2 ノルムを記録し、H の符号値や長い記事での累積が片方の入力を過度に強めていないか確認する。

### 直近と過去の二段階処理

各区間で特徴量を作り、先工程 → 先工程の倍率 → 後工程 → 後工程の倍率の順に処理してから連結する。

| 処理順 | 直近 | 過去 | 既定値 |
|---|---|---|---|
| 1 | `--recent-normalize` | `--past-normalize` | `none` |
| 2 | `--recent-normalize-factor` | `--past-normalize-factor` | 1.0 |
| 3 | `--recent-transform` | `--past-transform` | `none` |
| 4 | `--recent-transform-factor` | `--past-transform-factor` | 1.0 |

どちらの工程でも `none`（無加工）、`max`（最大絶対値で割る）、`l2`（L2ノルムで割る）、`log1p`（要素ごとに ln(1 + x) を計算）を指定できる。`log1p` はその区間の特徴が `sum` の場合だけ使用できる。ゼロベクトルはゼロを保つ。倍率は0以上の有限値で、処理が `none` でも掛ける。

例えば `--past-normalize-factor 0.5 --past-transform log1p` は ln(1 + 0.5x)、`--past-transform log1p --past-transform-factor 0.5` は 0.5 × ln(1 + x) になる。

旧 `--past-factor` は `--past-transform-factor`、旧 `--past-max-normalize` は `--past-normalize max` に置き換える。旧形式で対数変換後に正規化した条件を再学習する場合は、先工程に `log1p`、後工程に正規化を指定する。旧モデルの生成時は保存済みの順序と倍率を復元する。

### 本試験18件の設定

| 方式 | 直近 | 過去 |
|---|---|---|
| W | 重み付き総和をそのまま使用 | `--past-transform log1p --past-transform-factor 0.5` |
| H | 符号化後に `--recent-normalize l2` | `--past-normalize l2 --past-normalize-factor 0.5` |
| R | 射影後に `--recent-normalize l2` | `--past-normalize l2 --past-normalize-factor 0.5` |

## 3. 共通条件と判定方法

- livedoor 全記事を使用。語彙は A が24576、B が12288。条件ごとに作成し、同一語彙数では語彙と ID の一致を確認する。
- ReLU 2層、Orthogonal、標準 Adam（学習率0.001固定、β₁ 0.9、β₂ 0.999）。LSUV、ELM、LayerNormalization、Dropout は無効。
- バッチ4096、GPU 混合精度。予備試験は最大30エポック、訓練 loss による早期終了（min-delta 0.0001、patience 10）で実施済み。
- **本試験18件は隠れ層1024 × 2、30エポック固定。** 現行 CLI では patience に正の整数が必要なため、上限を超える31を指定して早期終了を防ぐ。
- 10・20・30エポック時点の訓練 ACC と loss を比較する。10エポック時点で学習の速さを確認し、30エポック時点で訓練 ACC 70% 未満の条件は追加学習の候補から外す。70～90% を一つの目安とし、生成品質は30エポック終了時の生成例で別途評価する。
- 各条件で空入力から100件生成。開始は `<s>` × 32、生成 seed 20261222、確率の2乗、最大6452トークン。学習後に同じ ID で生成する。
- 同じ語彙内で W:W（P5）を基準とし、直近を固定して過去を、過去を固定して直近を比較する。両区間を圧縮した P6～P9 はすべて入力4000次元で、同じ入力次元で H と R の組み合わせを比較できる。各条件の学習時間・ピークメモリ・保存容量も併記する。

生成結果は [Gen2 と同じ集計定義](hdc_gen3_summary.md) で EOS 到達、冒頭短文、長い行、関連見出し、本文候補の文字数中央値、訓練記事との冒頭100トークン一致・全文一致を確認する。各条件の同じ生成番号を目視し、タイトルと本文の対応、途中の話題転換、固有名詞の維持、反復も記録する。

語彙を変えると1トークンの長さと直近32トークンが覆う文字数も変わる。語彙間では訓練 ACC や loss の大小だけで順位を決めない。未知記事への汎化を判定する場合は、予備試験から共通の文書分割を導入し、訓練記事だけで語彙を作り、検証 loss と文字当たりのビット数（BPC）を追加する。現行の全記事学習では汎化は未評価となる。

## 4. テストパターン一覧

予備試験2件と本試験18件の計20件。直近3方式 × 過去3方式 × 語彙数2種類を独立に学習する。既存の P1～P5 の ID は維持し、P6～P9 を追加した。

| ID | 隠れ層 | 直近32 | 過去33以降 | 語彙数 | 入力次元 | 学習コマンド | 生成コマンド |
|---|---|---|---|---:|---:|---|---|
| N512 | 512 × 2 | W | なし | 24576 | 24576 | `gen4_train N512  512 24576 --weight inverse --hdc-dim 0` | `gen4_generate N512` |
| N1024 | 1024 × 2 | W | なし | 24576 | 24576 | `gen4_train N1024 1024 24576 --weight inverse --hdc-dim 0` | `gen4_generate N1024` |

### 本試験の共通パラメータ（P5-A ～ P9-B）

[追加試験の決定稿](gen4_experiment.md) に基づく。中断した旧 P5-A と P5-B の10エポック比較は別試験として扱い、全18件を新規学習する。

| 項目 | 設定 |
|---|---|
| 隠れ層 | 1,024 ReLU → 1,024 ReLU、Orthogonal、標準 Adam（学習率 0.001） |
| 学習 | seed 42、30エポック固定、patience 31、min-delta 0.0001、10・20・30エポックで比較 |
| GPU | 混合精度、上限 3,072 MiB、バッチ初期値 4,096。メモリ不足時は半減 |
| 特徴量 | 直近32、過去は33以降の全実トークン。HDC・ランダム射影は各2,000次元 |
| 重み | W・R は直近 inverse、過去 inverse-square（scale 32、floor 0.02）。H は距離減衰なし |
| 生成 | 空入力、100件、seed 20261222、確率の2乗、最大6,452トークン |

### 条件別パラメータとコマンド

W は重み付き総和、H は HDC、R はランダム射影。表の「×0.5」は直前の処理を終えた後に掛ける。直近と過去を別々に処理してから連結する。第5節の共通関数を定義後、各行の学習と生成を順に実行できる。

| ID | 語彙数 | 直近32 | 過去33以降 | 入力次元 | 学習コマンド | 生成コマンド |
|---|---:|---|---|---:|---|---|
| P5-A | 24576 | W（無加工） | W → log1p → ×0.5 | 49152 | `gen4_context P5-A 24576 sum sum` | `gen4_generate P5-A` |
| P5-B | 12288 | W（無加工） | W → log1p → ×0.5 | 24576 | `gen4_context P5-B 12288 sum sum` | `gen4_generate P5-B` |
| P1-A | 24576 | W（無加工） | H → L2 → ×0.5 | 26576 | `gen4_context P1-A 24576 sum hdc` | `gen4_generate P1-A` |
| P1-B | 12288 | W（無加工） | H → L2 → ×0.5 | 14288 | `gen4_context P1-B 12288 sum hdc` | `gen4_generate P1-B` |
| P2-A | 24576 | H → L2 | W → log1p → ×0.5 | 26576 | `gen4_context P2-A 24576 hdc sum` | `gen4_generate P2-A` |
| P2-B | 12288 | H → L2 | W → log1p → ×0.5 | 14288 | `gen4_context P2-B 12288 hdc sum` | `gen4_generate P2-B` |
| P3-A | 24576 | W（無加工） | R → L2 → ×0.5 | 26576 | `gen4_context P3-A 24576 sum rp` | `gen4_generate P3-A` |
| P3-B | 12288 | W（無加工） | R → L2 → ×0.5 | 14288 | `gen4_context P3-B 12288 sum rp` | `gen4_generate P3-B` |
| P4-A | 24576 | R → L2 | W → log1p → ×0.5 | 26576 | `gen4_context P4-A 24576 rp sum` | `gen4_generate P4-A` |
| P4-B | 12288 | R → L2 | W → log1p → ×0.5 | 14288 | `gen4_context P4-B 12288 rp sum` | `gen4_generate P4-B` |
| P6-A | 24576 | H → L2 | H → L2 → ×0.5 | 4000 | `gen4_context P6-A 24576 hdc hdc` | `gen4_generate P6-A` |
| P6-B | 12288 | H → L2 | H → L2 → ×0.5 | 4000 | `gen4_context P6-B 12288 hdc hdc` | `gen4_generate P6-B` |
| P7-A | 24576 | H → L2 | R → L2 → ×0.5 | 4000 | `gen4_context P7-A 24576 hdc rp` | `gen4_generate P7-A` |
| P7-B | 12288 | H → L2 | R → L2 → ×0.5 | 4000 | `gen4_context P7-B 12288 hdc rp` | `gen4_generate P7-B` |
| P8-A | 24576 | R → L2 | H → L2 → ×0.5 | 4000 | `gen4_context P8-A 24576 rp hdc` | `gen4_generate P8-A` |
| P8-B | 12288 | R → L2 | H → L2 → ×0.5 | 4000 | `gen4_context P8-B 12288 rp hdc` | `gen4_generate P8-B` |
| P9-A | 24576 | R → L2 | R → L2 → ×0.5 | 4000 | `gen4_context P9-A 24576 rp rp` | `gen4_generate P9-A` |
| P9-B | 12288 | R → L2 | R → L2 → ×0.5 | 4000 | `gen4_context P9-B 12288 rp rp` | `gen4_generate P9-B` |

## 5. 条件別コマンド一覧

リポジトリ直下で `source .venv/bin/activate` を実行し、Bash で下の共通関数を定義する。第4節の表から必要な行を選ぶか、本試験の一覧を上から実行する。本試験の保存先は `./_ex_data/impl_livedoor_hdc/gen4_test/30epoch/<ID>/`。旧 P5-A の31エポック目のモデルと混在させない。同じ ID の再実行は既存ファイルを上書きする。

本試験の学習と生成では `--gpu-memory-mib 3072` で先頭 GPU の TensorFlow メモリ上限を指定する。各 ID の出力ディレクトリにある `gpu_memory_mib` ファイルからも上限を読み込める。コマンドライン指定を優先し、両方省略した場合は TensorFlow の既定値を使う。

### 共通関数

```bash
gen4_directory() {
  local root="$PWD/_ex_data/impl_livedoor_hdc/gen4_test"
  if [[ "$1" == P* ]]; then root="$root/30epoch"; fi
  echo "$root/$1"
}

gen4_train() {
  local id="$1" width="$2" vocab="$3"
  local epochs=30 patience=31
  local gpu=()
  if [[ "$id" == P* ]]; then gpu=(--gpu-memory-mib 3072); fi
  if [[ "$id" == N512 || "$id" == N1024 ]]; then patience=10; fi
  shift 3
  bash impl_livedoor_hdc/src/batch/run_all.sh \
    "${gpu[@]}" --vocab-size "$vocab" --seed 42 \
    --hidden-param "$width,relu" --hidden-param "$width,relu" \
    --training-options="Orthogonal" --batch-size 4096 \
    --epochs "$epochs" --min-delta 0.0001 --patience "$patience" \
    --output-directory "$(gen4_directory "$id")" "$@"
}

gen4_context() {
  local recent_norm=l2 past_norm=l2 past_transform=none
  local norm_factor=0.5 transform_factor=1.0
  if [[ "$3" == sum ]]; then recent_norm=none; fi
  if [[ "$4" == sum ]]; then
    past_norm=none
    norm_factor=1.0
    past_transform=log1p
    transform_factor=0.5
  fi
  gen4_train "$1" 1024 "$2" \
    --recent-feature "$3" --recent-length 32 --weight inverse \
    --recent-normalize "$recent_norm" --recent-normalize-factor 1.0 \
    --recent-transform none --recent-transform-factor 1.0 \
    --past-normalize "$past_norm" --past-normalize-factor "$norm_factor" \
    --past-transform "$past_transform" --past-transform-factor "$transform_factor" \
    --past-feature "$4" --past-length all \
    --past-weight inverse-square --past-scale 32 --past-floor 0.02 \
    --hdc-dim 2000 --projection-dim 2000 --feature-shards 100 "${@:5}"
}

gen4_generate() {
  local gpu=()
  if [[ "$1" == P* ]]; then gpu=(--gpu-memory-mib 3072); fi
  PYTHONPATH="$PWD/impl_livedoor_hdc/src" "${PYTHON:-python}" -m pipelines.SR8100 \
    --output-directory "$(gen4_directory "$1")" \
    "${gpu[@]}" --prompt "" --num-sample 100 --seed 20261222 --prob-power 2 --max-tokens 6452
}
```

`--recent-feature` と `--past-feature` はセットで指定する。両方省略すると従来の特徴抽出を使う。直近の長さは `--recent-length`、それより古い実トークンの保持数は `--past-length`（全件なら `all`、または正の整数）で決める。H の次元は `--hdc-dim`、R は `--projection-dim` で設定する。生成時は `basis.npz` から設定と基底を復元する。

### 特徴量の100分割

Gen4 は `--feature-shards 100` が既定。特徴量作成時に seed を使い、各サンプルをランダムに振り分ける。分割間の件数差は最大1件で、サンプル数が分割数を下回る場合は空ファイルを作らない。ラベル `y.npy` は元の順序のまま保持する。

- `SR1100/x.npz` は分割境界・元の行番号・区間形式を記録する。移動時は同じディレクトリの `x.part-000.bin` ～ `x.part-099.bin` も一緒に移す。W は CSR、H/R は密配列で保存する。
- 毎エポック、分割順と分割内の行順をシャッフルする。分割先は固定なので、全行を一括シャッフルした場合とは学習順が異なる。現在の分割をRAM上で処理しながら次の1分割を先読みする。
- 端数は次の分割に繰り越す。全件を1回ずつ学習し、Adamの状態は分割をまたいで継続する。P1-A の4,519,023件をバッチ4,096で学習する場合は1エポック1,104更新。チェックポイントはエポック終了時に保存する。
- `--feature-shards 1` は従来の `x.*.values`、`x.*.indices` 形式を使う。旧形式の再開も可能。既存ファイルを分割するには SR1100 から作り直す。分割の目的はランダムなディスク読み込みの削減で、総容量の削減ではない。

特徴量の総バイト数、分割数、平均L2ノルムは `SR1100/metadata.json` の `stats.feature_bytes`、`stats.feature_shards`、`stats.mean_l2` に保存する。完了済みの P5-A/B は従来形式。次回の逐次実行では旧形式で6エポックまで完了した P1-A を退避し、P1-A から100分割で新規学習する。

### 予備試験（現行 CLI）

```bash
gen4_train N512  512 24576 --weight inverse --hdc-dim 0
gen4_train N1024 1024 24576 --weight inverse --hdc-dim 0
```

### 本試験（学習18件）

以下の個別コマンドはバッチ4,096で開始する。メモリ不足による自動半減はローカルの逐次実行スクリプト `_ex_data/impl_livedoor_hdc/gen4_test/serial.py` の機能。個別実行で縮小する場合は、本試験の学習コマンドの末尾に `--batch-size 2048` などを追加する。

```bash
# ID    語彙数  直近  過去（sum = W、hdc = H、rp = R）
gen4_context P5-A 24576 sum sum
gen4_context P5-B 12288 sum sum
gen4_context P1-A 24576 sum hdc
gen4_context P1-B 12288 sum hdc
gen4_context P2-A 24576 hdc sum
gen4_context P2-B 12288 hdc sum
gen4_context P3-A 24576 sum rp
gen4_context P3-B 12288 sum rp
gen4_context P4-A 24576 rp sum
gen4_context P4-B 12288 rp sum
gen4_context P6-A 24576 hdc hdc
gen4_context P6-B 12288 hdc hdc
gen4_context P7-A 24576 hdc rp
gen4_context P7-B 12288 hdc rp
gen4_context P8-A 24576 rp hdc
gen4_context P8-B 12288 rp hdc
gen4_context P9-A 24576 rp rp
gen4_context P9-B 12288 rp rp
```

### 本試験（学習済み18件の生成）

```bash
for id in P{5,1,2,3,4,6,7,8,9}-{A,B}; do
  gen4_generate "$id" || break
done
```

### P5-B 追加比較（各10エポック）

P5-A は31エポック完了後に中断。18件の一括実行を停止し、P5-B の5条件を比較した。結果と採用理由は [Gen4 追加試験記録と本試験の決定稿](gen4_experiment.md) にまとめた。語彙12288、同一のトークン列、初期化 seed 42、学習上限10エポック、GPU 上限3072 MiB。各条件を新規学習し、バッチサイズは4096からメモリ不足時に半減する。保存先は `./_ex_data/impl_livedoor_hdc/gen4_test/P5-B_10epoch/`。

| 保存先 | 追加オプション | 過去文脈の計算 |
|---|---|---|
| current | なし | 元のベクトル |
| max_norm_0.5 | `--past-normalize max --past-transform-factor 0.5` | 最大絶対値で割り、0.5倍 |
| factor_0.5 | `--past-transform-factor 0.5` | 過去だけ0.5倍 |
| joint_l2 | `--joint-l2` | 直近と過去を連結した全体のL2ノルムで両方を割る。係数なし |
| log1p_0.5 | `--past-transform log1p --past-transform-factor 0.5` | 過去の総和に 0.5 × ln(1 + x) を適用（採用） |

`--joint-l2` は区間別の処理・倍率と併用せず、連結後の全体のL2ノルムで割る。連結後のL2正規化を除く4条件では直近の特徴量を変更しない。

## 6. 予備試験結果（2026-12-26）

**本試験の採用幅は1024 × 2。** 両条件で同じ4,519,023件を30エポック学習した。N1024 は14エポックで訓練 ACC 74.60%に達し、N512 の最終値を上回った。30エポックの所要時間は約1.74倍だが、生成中の反復も減った。

| 条件 | 訓練 ACC | loss | 前処理込み・生成除外 | EOS | 冒頭短文 | 長い行 | 本文候補中央値 | 反復 | 冒頭100トークン一致 | 全文一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N512 | 72.46% | 1.3175 | 26分12秒 | 99 | 14 | 57 | 479.5字 | 50 | 0 | 0 |
| N1024 | 94.40% | 0.2356 | 45分35秒 | 99 | 8 | 54 | 545.5字 | 7 | 1 | 0 |

生成指標の件数は各100件中。反復は同じ連続12トークンが5回以上現れた例。長い行を含む件数は N512 が3件多く、N1024 にも話題の転換が残る。最初の3件を目視すると、N1024 の3件目は朝鮮半島の報道に対する韓国の反応から始まり、途中で動画変換の話に移った。過去文脈を加えたときにこの種の転換が減るかを確認する。未知記事への汎化は未評価。

[比較 CSV](_data/gen4_test/summary.csv) ／ [N512 生成例](_data/gen4_test/N512/eos_6452/generated.txt) ／ [N1024 生成例](_data/gen4_test/N1024/eos_6452/generated.txt)（ローカル保存）

## 7. Gen4 全18件の終了後に行う入力方式の見直し

Gen4 本試験では学習時の入力方式を Scatter ＋ Dense に統一する。全18件の終了後、次の手順で第1隠れ層の計算方式を見直す。

1. 特徴作成時に、直近と過去を分け、方式・語彙数ごとに次元数、サンプル数、各行の非ゼロ要素数の度数分布を蓄積する。特徴量本体を削除しても集計できるよう、統計をメタデータに残す。
2. 疎性を `1 − 非ゼロ要素の総数 / (サンプル数 × 次元数)` で求める。行ごとの非ゼロ要素数の平均・P95・最大値も確認する。
3. 疎性が高い特徴では、該当する重みを Gather で取得して加重和を求める方式を、現行の Scatter ＋ Dense と比較する。第1層の出力が許容誤差内で一致することを確認し、学習速度とピーク GPU メモリの実測に基づいて直近・過去それぞれの入力方式と切り替え閾値を決める。

SSD 上の保存形式は学習時の入力方式と独立に選ぶ。
