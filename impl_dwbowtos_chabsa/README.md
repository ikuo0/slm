# DWBoW + TOS の chABSA 5-Fold 比較

[基準試験](../impl_dwbow_chabsa/README.md)の DWBoW 8,192次元を保持し、[TOS](../ai_notes/トークン順序記号化特徴/トークン順序記号化特徴.md) 896次元を追加する。両方式の語彙・正解・文書分割は共通。DWBoW 側の保存済み5-Fold結果を再利用する。

## 入力の定義

- 直近32トークンの逆距離重み付き BoW と、それ以前の全履歴の減衰付き BoW は各4,096次元。既存配列を変更せずコピーする。
- 4,096語に 1, 2, 4, 8, 16, 32, 64, 128 のうち1記号を512語ずつ割り振る。NumPy の default_rng(42) で割り当てを固定し、全 Fold で shared/symbol_basis.npy を共有する。
- 各文書の正解位置より前の最大1,024トークンを古い順に並べる。右端が直近。TOS は不足分を左側に0埋めし、DWBoW の BOS とは区別する。文頭の TOS は全要素0。
- 記号を float32 に変換して128で割り、重ならない隣接ペアに (左 + 2 × 右) / 3 を適用する。これを3段繰り返し、512、256、128次元をこの順に連結。計算後に float16 で保存する。各段の追加正規化は行わない。
- 入力は合計9,088次元。各段は線形変換なので、上位2層は第1層から求められる。全層で右を2倍にしても、8個の実効重みは 1,2,2,4,2,4,4,8 に比例し、直近まで単調には増加しない。

## 実験条件

文書単位で各回訓練161・検証23・テスト46文書。全230文書共通の SentencePiece を使用する。seed 42、ReLU 256 × 2、Orthogonal、Adam、GPU混合精度、バッチ4,096。最大1,000エポック、検証損失で早期終了（patience 20、min_delta 0.0001）。入力幅が異なるため初期重みは同一ではない。

- 全198,923位置を正解の履歴で予測し、各文書の冒頭10位置を除いた196,623位置を主評価とする。OOF は各文書がテストになった回の予測を結合した値。
- 生成は本文の前半から予測1位を逐次入力し、EOS または1,024ステップで終了する。
- compare.py は正解と予測位置の整合を確認して、同一位置での正誤と生成文章を比較する。

## 再現

Python 3.11、NumPy、SentencePiece、TensorFlow 2.21。impl_dwbow_chabsa の shared と学習・評価コードが必要。比較には同プロジェクトの各 Fold の評価結果を使用する。

```bash
cd impl_dwbowtos_chabsa
python -m unittest
python run_benchmark.py prepare
python run_benchmark.py train
python run_benchmark.py evaluate
python compare.py
```

既定出力は _data/kfold。prepare と train は新規出力用。train と evaluate は --fold 1 などで個別実行でき、個別評価後は python run_benchmark.py summary で全件を集計する。

## 5-Fold 実測結果

| 主評価 | DWBoW | DWBoW + TOS |
|---|---:|---:|
| Top-1 | 18.82% | 18.17% |
| Top-5 | 31.99% | 31.56% |
| Top-10 | 38.22% | 37.89% |
| 平均正解確率 | 11.12% | 10.47% |
| MRR | 0.2554 | 0.2498 |
| NLL | 5.5657 | 5.5683 |
| Perplexity | 261.30 | 261.98 |
| 生成時 EOS | 4/230 | 32/230 |

同じ正解位置で両方正解30,842件、DWBoWのみ6,153件、TOS追加のみ4,893件、両方不正解154,735件。正解率の差は丸め前で −0.641 ポイント。TOS 追加で正解率が上がった文書は70件、NLL が下がった文書は93件。1,024位置以降の34,508件でも15.84%から14.93%に低下した。

TOS 追加の最良エポックは順に13、11、10、14、11。EOS 件数は順に19、1、11、1、0と偏った。終了32件の生成長は236〜1,012トークン、中央値687.5。終了例にも数値や定型句の反復がある。今回の1シードでは、次トークン予測の改善や生成品質の向上は確認できない。

結果は _data/kfold の summary.csv、position_comparison.csv、document_comparison.csv、paired.json、generation_comparison.txt に保存。

## 追加試験　直近32のみの DWBoW ＋ TOS 3層 × 0.5

DWBoW の過去部分を除き、直近32の4,096次元と TOS の896次元を連結する。TOS は従来どおり直近1,024トークンを参照し、プーリングを3回終えてから各層の出力を一律に0.5倍する。入力は計4,992次元。記号表、予測対象、Fold、NN の隠れ層と学習条件は同じ。TOS 倍率と過去部分の有無を同時に変更するため、個別の寄与は分離できない。

```bash
cd impl_dwbowtos_chabsa
r=_data/recent32_tos05
python run_benchmark.py prepare --root "$r" --recent-only --tos-scale 0.5
python run_benchmark.py train --root "$r"
python run_benchmark.py evaluate --root "$r"
python compare.py --root "$r"
```

--recent-only と --tos-scale は prepare で指定する。以降は保存した metadata.json の parts と widths で入力構成を復元する。compare.py の比較元は直近と過去を使う DWBoW 基準試験。

### 追加試験結果（全 Fold の未学習予測を統合）

| 指標 | DWBoW 直近＋過去 | 同左＋TOS等倍 | 直近32＋TOS 0.5倍 |
|---|---:|---:|---:|
| 正解数 | 36,995 | 35,735 | 42,869 |
| Top-1 | 18.82% | 18.17% | 21.80% |
| Top-5 | 31.99% | 31.56% | 36.93% |
| Top-10 | 38.22% | 37.89% | 43.87% |
| 正解確率平均 | 11.12% | 10.47% | 13.15% |
| MRR | 0.2554 | 0.2498 | 0.2937 |
| NLL | 5.5657 | 5.5683 | 5.1582 |
| Perplexity | 261.30 | 261.98 | 173.85 |
| EOS 到達 | 4/230 | 32/230 | 15/230 |

主評価196,623位置で基準だけ正解6,169件、今回だけ正解12,043件、差し引き5,874件の増加。全5 Fold で正解率が上がり、文書別では230件中224件で正解率が向上、228件で NLL が低下した。文書位置1,024以降の34,508件でも15.84%から18.38%に上がった。

最良エポックは順に18、23、20、23、17。生成 EOS 到達件数は0、2、0、1、12と偏りがあり、括弧の反復例も残った。TOS の追加効果を個別に測るための「直近32だけ」の対照試験は未実施。

[集計](./_data/recent32_tos05/summary.csv) ／ [位置別比較](./_data/recent32_tos05/position_comparison.csv) ／ [文書別比較](./_data/recent32_tos05/document_comparison.csv) ／ [生成比較](./_data/recent32_tos05/generation_comparison.txt)

### 直近32＋TOS 256トークン・2層

DWBoW は直近32のみ。TOS は直前のトークンを含む最大256トークンを古い順に並べ、不足時は左を0で埋める。重み1対2でプーリングした128次元と64次元を連結し、全体に0.5を掛ける。入力は4,096＋192＝4,288次元。旧設定は `--tos-window 1024`（既定）で再現できる。

```bash
r=_data/recent32_tos256_05
python run_benchmark.py prepare --root "$r" --recent-only --tos-window 256 --tos-scale 0.5
python run_benchmark.py train --root "$r"
python run_benchmark.py evaluate --root "$r"
python compare.py --root "$r" --base ../impl_dwbow_chabsa/_data/recent32
```

比較ファイルの DWBoW は直近32のみ。位置別・文書別の delta_pp は TOS 追加による Top-1 正解率の変化（ポイント）。

5-Fold OOF（seed 42、230文書、先頭10位置を除く196,623位置）

| 入力 | Top-1 | Top-5 | Top-10 | PPL | 自由生成でEOS到達 |
|---|---:|---:|---:|---:|---:|
| 直近32のみ | 22.697% | 38.211% | 45.143% | 160.39 | 0/230 |
| 直近32＋TOS 256・2層 | 22.689% | 38.321% | 45.250% | 161.96 | 5/230 |
| 直近32＋TOS 1024・3層 | 21.803% | 36.933% | 43.871% | 173.85 | 15/230 |

2層追加で直近32のみより正解数が位置10～255で150件増え、位置256以降で166件減った。全体では16件減で、文書別は112勝105敗13分。位置と左ゼロ埋めの有無が連動するため、差の原因は未特定。

### TOS のパディングを −1.0 にした試験

直近32＋TOS 256・2層の条件を維持し、欠けたトークンの値だけを変更。記号の正規化後、プーリング前に −1.0 を使用する。全要素がパディングの場合、係数0.5を掛けた後の入力値は −0.5。省略時は従来通り0。

```bash
r=_data/recent32_tos256_05_padneg1
python run_benchmark.py prepare --root "$r" --recent-only --tos-window 256 --tos-scale 0.5 --tos-padding -1
python run_benchmark.py train --root "$r"
python run_benchmark.py evaluate --root "$r"
python compare.py --root "$r" --base ../impl_dwbow_chabsa/_data/recent32
python compare.py --root "$r" --base _data/recent32_tos256_05 --output "$r/vs_pad0"
```

直下の比較は直近32のみが基準。vs_pad0 の比較は base が0埋め、run が −1 埋めで、delta_pp は run − base。

5-Fold OOF（seed 42、196,623位置）の結果

| 条件 | Top-1 | Top-5 | Top-10 | PPL | 自由生成でEOS到達 |
|---|---:|---:|---:|---:|---:|
| 直近32のみ | 22.697% | 38.211% | 45.143% | 160.39 | 0/230 |
| TOS 0埋め | 22.689% | 38.321% | 45.250% | 161.96 | 5/230 |
| TOS −1埋め | 22.230% | 37.576% | 44.523% | 167.09 | 6/230 |

−1埋めは0埋めに比べ全5 Fold で Top-1 が低下。位置10～255で566件、256以降で335件、合計901件正解が減った。256以降の入力特徴は全140,138位置で一致し、この範囲の各集計区間では NLL はわずかに改善した。現条件では0埋めを維持する。

### 0埋めで隠れ層を512ユニットに拡張

直近32＋TOS 256・2層（128＋64次元、係数0.5、0埋め）の保存済み入力と文書分割を共有し、隠れ層の幅だけを変更する。入力4,288 → ReLU 512 → ReLU 512 → 出力4,096。学習時の `--hidden` を省略すると従来通り256になる。

```bash
r=_data/recent32_tos256_05_h512
mkdir "$r"
ln -s ../recent32_tos256_05/shared "$r/shared"
python run_benchmark.py train --root "$r" --hidden 512
python run_benchmark.py evaluate --root "$r"
python compare.py --root "$r" --base _data/recent32_tos256_05
```

比較ファイルの base は256ユニット×2、run は512ユニット×2。delta_pp は512版から256版を引いた Top-1 の差（ポイント）。

5-Fold OOF（seed 42、230文書、先頭10位置を除く196,623位置）

| 入力 | 隠れ層 | Top-1 | Top-5 | Top-10 | PPL | 自由生成でEOS到達 |
|---|---|---:|---:|---:|---:|---:|
| 直近32のみ | 256×2 | 22.697% | 38.211% | 45.143% | 160.39 | 0/230 |
| 直近32＋TOS | 256×2 | 22.689% | 38.321% | 45.250% | 161.96 | 5/230 |
| 直近32＋TOS | 512×2 | 22.980% | 38.592% | 45.559% | 157.29 | 13/230 |

TOS 入力を固定した比較では、512版が全5 Fold、位置別の全8区間で Top-1 を改善。正解は44,611件から45,183件に増加。文書別で139勝77敗14分。最小検証損失のエポックは平均21.8から15.8に短縮。直近32のみの512版は未測定で、512版におけるTOS単独の寄与は未確定。
