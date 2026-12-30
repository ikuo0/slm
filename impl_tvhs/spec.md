# TVHS　トークンベクトルと共有ハッシュによる直近特徴

直近32トークンを共有の2,048列に集計する。語彙IDを持つ列に距離の逆数を足し、語順を保持するSD+T系列を追加したときの効果を調べる。

- [次トークン予測の試験仕様](src/verifications/ntp/spec.md)
- [実行手順](src/verifications/ntp/README.md)
- [評価結果の読み方](reports/README.md)
