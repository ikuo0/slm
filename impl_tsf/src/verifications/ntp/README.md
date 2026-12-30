# NTP01 の実行

[試験仕様](spec.md)の1条件を学習し、DWBoW32 単独の保存済み結果と位置ごとに比較する。このディレクトリで TensorFlow 2.21 と NumPy を利用できる環境から実行する。

```bash
python -m unittest
python ntp.py
python compare.py
```

## 入力

- `_data/impl_preprocessing/texts.sqlite3` の chABSA 文書IDを元の順で取得し、基準試験の分割関数を適用する。
- `impl_dwbow_chabsa/_data/recent32/fold_XX/predictions.csv` の文書ID、位置、正解IDから、本文先頭からEOSまでの基準試験のトークン列を復元する。予測IDや確率は入力に含めない。全Foldでテスト文書順と位置の連続性を確認する。
- 分割・順位計算・集計には `impl_dwbow_chabsa/benchmark.py` を使う。各FoldのTBEは訓練161文書のみから作成する。SentencePieceのID 0、1、2はそれぞれ `<unk>`、`<s>`、`</s>`。入力専用の `<future>` はID 4096とする。

## 保存先

`_data/impl_tsf/verifications/ntp/NTP01/` に分割、文書範囲、正解列、実行環境を保存する。各Foldの保存物はTBE表、学習履歴、検証損失最小モデル、予測CSV、評価指標。再開時は完了済みのFoldを飛ばし、学習済みで評価が未完了の場合は保存モデルから評価する。条件や入力を変更して再学習する場合は既存の結果を別の場所へ退避する。

`compare.py` は両方式の文書ID・位置・正解IDを全件照合し、統合指標を `oof.json`、Fold別成績を `summary.csv`、方式間の差を `comparison.csv`、位置別・文書別結果を `positions.csv`・`documents.csv` に保存する。accuracy の差は割合で保存し、ポイント表示には100を掛ける。

[実行結果とDWBoW32との比較](../../../reports/ntp/01_recent32.md)
