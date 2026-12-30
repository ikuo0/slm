# TVHS 実験レポート

[初回結果　直近32トークンの共有ハッシュとSD+T](ntp/01_recent32.md)

[直近32トークンの予測試験](../src/verifications/ntp/spec.md)では、共有ハッシュだけのTVHS01を基準に、SD+Tを併用するTVHS02のTop-1が何ポイント変わるかを測る。[実行手順](../src/verifications/ntp/README.md)

出力先はリポジトリ直下の `_data/impl_tvhs/verifications/ntp/`。精度は0〜1の割合で保存する。

|ファイル|内容|
|---|---|
|comparison.csv|方式別の全Fold統合成績|
|各方式の summary.csv、oof.json|Fold別・統合成績、冒頭10位置を含む場合と除いた場合の成績|
|各方式の positions.csv|位置別・区間別の成績|
|各Foldの history.csv、validation.json、best.keras|学習履歴、採用epoch、検証loss最小モデル|
|各Foldの predictions.csv、metrics.json|全位置の予測、正解順位、集計結果|
