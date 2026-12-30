# TBE・PCE 類似検索試験

リポジトリ直下から実行する。Python 3.11、NumPy 2.4.6、SentencePiece 0.2.3 で動作確認した。原文の位置合わせに SentencePiece の `return_type="proto"` を使う。

```bash
source /opt/venvs/.venv/bin/activate
python impl_tsf/src/verifications/pce/run.py
python -m unittest discover -s impl_tsf/src/verifications/pce
```

入力は `_data/impl_preprocessing/texts.sqlite3` の texts.text。出力は `_data/impl_tsf/verifications/report.md` と、同じ場所の chabsa・livedoor ディレクトリ。既存のトークナイザーと文書を再利用するときは `--reuse`、片方だけなら `--corpus chabsa` または `--corpus livedoor` を指定する。別の設定で結果を残す場合は `--output` で別ディレクトリを選ぶ。

## 条件

- コーパス別に SentencePiece Unigram を学習する。語彙上限は chABSA 8,192、livedoor 24,576。全文書を使う同一コーパス内の検索試験であり、未知文書への汎化は評価しない。
- TBE3 は語彙を収容できる最小の立方格子を各軸 −1～1 に等間隔で配置し、seed 42 で重複なく割り当てる。全方式が同じ表を使う。頻度に応じた配置は今回の比較に含めない。
- 各文書の外側をゼロで埋め、前4個または前後2個から PWS・SD・AOP を計算する。出現ごとの結果を ID 別に平均し、先頭に直値を連結する。方式間で尺度を合わせる追加の正規化は行わない。
- corpus.py の PHRASES は注目範囲を縦線で区切った原文。文書キー順で最初の出現を選び、両端を含むトークンまで広げる。各サンプルと同じ長さの全窓を文書内で検索する。窓全体のコサイン類似度を小数10桁で丸め、同点は自己、文書キー、開始位置の順に優先する。
- ランダム中央値は重複除外後の候補から最大1,000件を非復元抽出して計算する。無関係であることを人手で確認した負例ではない。

## 保存形式と目視評価

|ファイル|内容|
|---|---|
|documents.json、offsets.npy、ids.npy|文書キー順の原文と全トークンID。文書 i の範囲は offsets[i] 以上 offsets[i+1] 未満|
|方式名.table.npy、方式名.npy|IDごとの特徴表と ids.npy と同じ順の全位置の特徴。float32|
|samples.json|サンプル原文・注目箇所・文書キー・位置・ID列|
|top10.md、top10.csv|自己を含む順位と文脈。1位の自己と別位置の同一列を区別する|
|summary.csv|自己順位・同点数・ランダム中央値・次元・窓長|
|review9.csv|自己・同一ID列・自己と重なる窓を除いて補充した上位9件|
|blind.csv|同じサンプルの同じ位置をまとめて方式名と順位を伏せた採点表|

blind.csv の score に、注目した言い回しと意味の両方が近ければ2、片方なら1、どちらも遠ければ0を記入する。未採点は空欄のままにする。既定の出力先で次を実行すると evaluation.md に集計される。

```bash
python impl_tsf/src/verifications/pce/evaluate.py
```

TBE3 と比較方式の両方で9件の採点が揃ったサンプルだけを使う。再検索時は採点済みCSVを退避し、位置・検索文・候補文・注目箇所が一致する行に点数を引き継ぐ。

## TBE 初期値の比較

初回の両コーパスの出力を残した状態で実行する。追加依存は SciPy（1.17.1 で確認）。出力先は `_data/impl_tsf/verifications/tbe_sd/`。目視採点後の再集計も2行目で行える。

```bash
python impl_tsf/src/verifications/pce/tbe.py
python impl_tsf/src/verifications/pce/tbe_report.py
```

前後2個の SD に固定し、各初期値から文脈平均を再計算する。初期値3成分、和3成分、差3成分を連結する。各乱数は seed 42。

- T01 は前回の格子。T02～T04 は各成分を符号付きで 0.5、2、3 乗する。
- T05 はフィボナッチ球面をランダムに語彙へ割り当てる。
- T06、T07 は語彙をシャッフルし、立方体の最長辺を再帰的に分割する。各語の箱の体積は (出現数+1) の +0.5、−0.5 乗に比例させ、中心に初期値を置く。最近傍距離そのものを保証する方法ではない。
- T08、T09 は T05 の方向を固定し、上記の体積の立方根に比例する半径を使う。最大半径は1。
- T10 は T05 から開始し、各語の共起文書数上位32語（同数はID順）のペアの和集合で近似する。log(1+共起文書数)/(距離の二乗+0.001) の和が減る間、接平面方向へ最大20回更新して単位球面へ戻す。repulsion.csv に経過を保存する。
- norms.csv の各頻度帯は全語彙を出現頻度順に並べた区分。ノルムは語彙単位の単純平均で、最近傍は初期値3次元のユークリッド距離。similarity.csv は各検索文の重複除外後の上位9件の文字列類似度平均を含む。

## 5トークンの欠損・置換試験

alpha_sd の A05 作成後、このディレクトリで `python perturb.py` を実行する。
出力先は `_data/impl_tsf/verifications/pce_perturb/`。
results.csv は全条件、examples.csv は自然文の比較。各コーパスの queries は原文位置とID列、
variants の xNN は CSV の case 番号に対応する。relative は操作位置を対象からの相対値で示す。
valid は類似度の計算可能件数。ゼロベクトルは類似度集計から除き、検索では失敗とする。
unique_top1 は単独首位の割合。changed は実際に列が変化した割合で、同一語の交換も試験に含む。

[試験方法と結果](../../../reports/token_features/05_perturb.md)
