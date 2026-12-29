# chABSA のトークン間角度を描く

impl_bowtad_chabsa から実行する。保存済みの shared が必要。学習や再トークン化は行わない。

```bash
python -m pip install numpy sentencepiece pillow japanize-matplotlib
python -m src.visualize --count 10 --gap 1 --seed 42
```

日本語フォントのファイルを --font で指定すれば japanize-matplotlib は不要。--shared で入力先、--out で出力先を変更できる。既定は _data/kfold/shared と _data/visualize。距離 +1〜+5 は --gap で選択する。

図は原文の連続7トークンを右端から逆順に読む。左の O は原点、番号は逆順の位置。中央の方向 i は位置 i−1 から i−1+gap への移動を正規化したもの。右の Δθ は方向 i から i+1 への回転で、反時計回りが正。図と samples.json の座標は (cos, sin) 順。学習時の配列は (sin, cos) 順で、この後に全距離をまとめて L2 正規化する。

見やすさを優先し、同じ区間に同一 ID がないものから点の離れた例を選ぶ。正解率や分布の推定用の無作為標本ではない。samples.json の start は targets.npy 内の先頭行で、画像の本文位置は文書内の0始まり。別の距離を描く際は --out で別の出力先を選べる。
