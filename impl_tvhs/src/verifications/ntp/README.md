# TVHS 次トークン予測の実行

[試験仕様](spec.md)に従い、リポジトリ直下でNTP01と同じPython環境（NumPy、TensorFlow 2.21）を使う。

```bash
cd impl_tvhs/src/verifications/ntp
python -m unittest
python ntp.py
python compare.py
```

学習は既定でTVHS01、TVHS02の順に5 Foldずつ実行する。個別実行の例は `python ntp.py --method TVHS02 --fold 1`。再実行すると評価済みのFoldはスキップし、学習済みで評価が未完了なら保存モデルを読み込む。実装や学習条件を変更する際は既存の出力を退避する。

[TSFのNTP01](../../../../impl_tsf/src/verifications/ntp/README.md) のデータ復元、TBE、SD+T、順位計算を再利用する。元の文書順を得るための `_data/impl_preprocessing/texts.sqlite3` と、正解IDを得るための `impl_dwbow_chabsa/_data/recent32/fold_XX/predictions.csv` が必要。予測値は入力に使用しない。

両条件の完了後に `compare.py` で全予測の文書ID、位置、正解IDを照合して集計する。保存済みのDWBoW32とNTP01は各方式のoof.jsonと予測CSVがあれば比較表に含める。[出力一覧](../../../reports/README.md)
