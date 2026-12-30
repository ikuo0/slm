# DF 記事検索試験

[試験仕様](spec.md) に沿って、保存済み A05 と livedoor の全文書から Raw・Clean の84条件を生成する。入力は `_data/impl_tsf/verifications/alpha_sd/livedoor/`。A05 の生成手順は [TSF 実験レポート](../../../reports/README.md) を参照。

リポジトリ直下で実行する。Python 3.11、NumPy、SciPy、SentencePiece を使用する。

```bash
source /opt/venvs/.venv/bin/activate
cd impl_tsf/src/verifications/df
python -m unittest -v
python run.py --workers 4
python verify.py
```

- `prepare.py` は本文の整形、分割位置の固定、IDF と球面 K-means、Soft 重み表の生成を行う。通常は run.py が呼び出す。入力と設定が変わらず、準備済みのファイルを再使用する際は `python run.py --reuse` を使う。
- `engine.py` は区間内の ID 別出現回数を CSR に集計する。DWBoW は各位置を逆距離で重み付けする。クラスタ別総和は、語彙ごとの重み付き PCE 表と出現回数の行列積で求める。Hard でも同じ経路を使うため、集計時間は1クラスタだけを更新する逐次実装での速度を表さない。
- `run.py` は条件ごとに独立して計算し、候補全件を検索する。V01 の同一区間だけ配列を共用する。検索処理は配列をその場で正規化する。並列数はメモリ使用量に応じて調整できる。
- `report.py` は集計表から Markdown を再生成する。`verify.py` は仕様書の条件 ID と照合し、全記事の順位、TOP10、逆順位、集計値を確認する。

出力は `_data/impl_tsf/verifications/df/`。再実行時は同じパスの結果を更新する。まず `report.md` を開き、各方式のリンクから同じ10記事の検索結果を比較できる。記事ごとの全順位は各条件の `ranks.csv`、除去行数と除外理由は `documents.csv` に保存する。

## 追試 DF14〜DF29

[追試仕様](spec_02.md)と[全192条件](conditions_02.csv)に従い、初回の splits、IDF、A05 表を照合して使用する。先に初回の出力を用意する。上記と同じディレクトリで実行する。

```bash
python -m unittest -v
python run_02.py --workers 8
python report_02.py
```

初回と別の `_data/impl_tsf/verifications/df_02/` に保存する。準備済みの64・128クラスタを再利用する場合は `python run_02.py --reuse` を使う。report_02.py は全条件の出力を照合し、report.md と differences.csv を作る。後者は比較対象の一要因だけを変えた384組で、各差は変更後から変更前を引いた値。

各位置の PCE に所属重みを掛け、IDF ありならさらに IDF を掛ける。たとえば PCE 先頭3要素が [1, 2, 3]、所属重み0.1の場合、IDF なしの加算量は [0.1, 0.2, 0.3]。実装は語彙表を先に重み付けし、出現回数との積和で同じ値を得る。

## 出現ごとの SD+T による追加試験

DF14〜DF29 の実行済みデータ（df_02）と A05.table.npy を使う。このディレクトリから以下を実行する。

```bash
python run_local.py
DF_REFIT=1 python run_local.py
python diagnose_local.py
python verify_local.py
DF_REFIT=1 python verify_local.py
python -m unittest
```

前回の中心を使った結果は `_data/impl_tsf/verifications/df_local/`、中心も作り直した結果は `df_local_refit/` に出力する。
summary.csv の fixed_ 列は前回値、diff_ 列は今回値から前回値を引いた差。各条件に ranks.csv と top10.md がある。
shared.csv は Clean V04 の前後半で共通するトークンIDの分析。詳しくは[追加試験レポート](../../../reports/document_features/06_local_sd.md)を参照。

## DF30 固定語彙2,048次元のTF-IDF

初回DFの分割・IDF・summary.csvを用意して、このディレクトリで `python run_tfidf2048.py` を実行する。
出力先は `_data/impl_tsf/verifications/df_tfidf2048/`。vocabulary.csv は列番号と語彙の対応表、ids.npy は列順の元ID。
Raw_full.npz と Clean_full.npz は初回DFの splits/keys.json 順の正規化済み全文特徴（SciPy CSR）。
[結果と選定方法](../../../reports/document_features/07_tfidf2048.md)

## DF31 全語彙のTF-IDFを2,052列に加算

初回DFとDF30の実行後に `python run_tfidf_mod.py` を実行する。
出力先は `_data/impl_tsf/verifications/df_tfidf_mod/`。columns.npy は元IDから列番号への対応、mapping.csv はIDFを含む対応表。
全文特徴・検索結果の形式はDF30と同じ。[試験結果](../../../reports/document_features/08_tfidf_mod.md)
