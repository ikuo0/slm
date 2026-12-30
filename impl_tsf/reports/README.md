# TSF 実験レポート

直近トークンを順に連結する TSF（Token Sequence Features）に使う、1トークン分の特徴を比較した。現在の候補は **T08 型の配置（α＝1）と PCE(2,2)-SD の組み合わせ**。1トークン9次元、32個なら288次元になる。

|段階|固定した条件|比較した条件|判断|
|---|---|---|---|
|[01　周辺文脈の計算](token_features/01_pce.md)|均等格子の TBE3|直値のみと、位置2通り × 計算3通り|両コーパスで首位の (2,2)-SD を次の試験に採用|
|[02　初期値の配置](token_features/02_tbe.md)|PCE(2,2)-SD|T01〜T10|T08 が文字列類似度 0.3105 で首位|
|[03　T08 の α 試験](token_features/03_alpha.md)|球面上の方向と PCE(2,2)-SD|出現頻度が半径に及ぼす影響|α＝1 で全体平均 0.3765。標準候補に選定|

[標準仕様　TBE と PCE の作成手順・計算式・採用根拠](token_features/99_overall.md)

## 共通の試験条件

|コーパス|文書数|トークン総数|語彙数|検索文|
|---|---:|---:|---:|---|
|chABSA|230|166,001|8,192|前方5件、両辺5件|
|livedoor|7,367|4,221,395|24,576|前方5件、両辺5件|

コーパス別に SentencePiece Unigram を学習し、全文書を特徴化した。前方は冒頭の言い回し、両辺は中央の語を挟む左右の言い回しに注目して選んだ。これは検索文の分類で、PCE が参照する前後の位置とは独立している。全方式で同じ20件を使う。

1. **検索**　検索文の長さを L とし、同じコーパス内で文書境界を越えない長さ L の全窓を調べる。今回の L は2〜7。トークン特徴を出現順に連結したベクトル x, y のコサイン類似度 $x^\top y / (\|x\|_2 \|y\|_2)$ で順位を付ける。
2. **自己一致**　元文書を再トークン化した検索文と保存済み候補を比較し、同じ文書・位置の候補を含む TOP10 を出力する。小数10桁で同点なら自己を優先する。第1段階の140件、第2段階の200件、第3段階の140件すべてで自己が1位、類似度1.0だった。
3. **方式の比較**　自己、同一ID列、自己と範囲が重なる窓を除き、次点から補充して上位9件を取る。検索文と候補原文に `difflib.SequenceMatcher(None, query, match).ratio()` を適用する。値は $2M/(|q|+|c|)$ で、M は一致ブロックの総文字数。9件の平均を検索文の得点とし、20件を等しく平均する。表は丸める前の値から集計した。
4. **解釈**　順位を決めるのはベクトルのコサイン類似度で、表の得点は検索後の文字列の似方を測る。定型句の一致でも高得点になる。人手による意味の評価と、未学習文書での次トークン予測は未実施。

## 再現方法

[実装と環境](../src/verifications/pce/README.md) に従い、リポジトリ直下から順に実行する。集計元は `_data/impl_tsf/verifications/` 以下の各コーパスの `review9.csv`。第2段階はその下の `tbe_sd/` に保存する。生成物は Git 管理外で、比較表はこのレポート内に収録した。

```bash
python impl_tsf/src/verifications/pce/run.py
python impl_tsf/src/verifications/pce/tbe.py
python impl_tsf/src/verifications/pce/tbe_report.py
python impl_tsf/src/verifications/pce/alpha.py
```

## 特徴加工の選択メモ

### 直近のトークン列

共通の基底は TBE3（A05、α＝1）。各トークンの9次元特徴を古い順に連結する。Nトークンで9N次元。

- **標準の [PCE(2,2)-SD](token_features/99_overall.md)** は、前後2語ずつから求めた S・D を同じIDの全出現で平均し、TBE3と連結した固定表を引く。各語を均等に扱う場合は、連結前に各9次元をL2正規化する（[PCE9-unit-seq](token_features/05_perturb.md)）。
- **予測試験の候補 [SD+T](token_features/05_perturb.md)** は、出現ごとに前後2語ずつから S・D を求め、平均化せずに TBE3 と連結する。予測時に未確定の位置には [`<future>`](../spec.md) を使う。

### [過去文脈の保存](document_features/99_overall.md)

全語彙を対象に、出現ごとに該当列へIDFを加算し、最後にベクトル全体をL2正規化する。次元数は livedoor の場合。

|優先順位|方式|加算先|次元数|
|---|---|---|---:|
|第一候補|[raw TF-IDF](document_features/01_retrieval.md)|`token_id`|24,576|
|次元数を抑える場合|[index1/12 TF-IDF](document_features/08_tfidf_mod.md)|`token_id % 2052`|2,052|
