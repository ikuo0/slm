# HDC 第1世代試験 — hdc_8000 からの単独変更

[次元数比較試験](hdc_patterns_test.md) の hdc_8000 を BASE とする。各試験は毎回 BASE から一要素だけ変更する。A の変更を B に引き継がない。タイトルに沿った本文が続き、その後に関連記事が現れるかを確認し、効果が明瞭な要素だけ次の詳細比較に進める。

| 順序 | 試験 | BASE からの変更 | 確認したいこと |
|---|---|---|---|
| 1 | A NN 拡大 | 256 → 256 を 1024 → 1024 にする | 隠れ層の容量を増やすと本文が続くか |
| 2 | B HDC 正規化 | sign(s) / √8000 | 局所特徴に対する HDC の強さを下げると改善するか |
| 3 | C 保持長無限 | 記事先頭まで保持 | 長い記事の後半でも話題が続くか |
| 4 | E 保持長短縮 | 128 トークン | 直近の文脈に絞ると反復が減るか |
| 5 | D 累積強度保持 | s / ‖s‖₂ | 符号化で失われる成分間の強度差が役立つか |
| 6 | F 語彙数削減 | 12288 語 | 語彙を半減すると本文のつながりが改善するか |

s は HDC の累積ベクトル。B と D は HDC 部分だけを変換し、ゼロベクトルはそのまま使う。

## BASE の実測条件

- 語彙 24576、局所窓 32、逆距離重み、HDC 8000 次元、保持長 1000、sign(s)、基底 seed 42。語彙数には既存モデルの実測値を採用した。
- ReLU 256 → 256、LSUV、各層 LayerNormalization、Dropout なし。バッチ 8192、最大 100 エポック、min-delta 0.0001、patience 10。
- 100 エポックで訓練 accuracy 41.22%、loss 3.2248。生成 100 件中 EOS 到達 100 件、生成長中央値 452.5 トークン。冒頭 5 行が短いもの 15 件、先頭行以外に 80 字以上の行が 2 行以上あるもの 38 件。

## コマンドの使い方

リポジトリ直下の Bash で共通準備を一度読み込み、同じシェルで目的の試験を一つ選ぶ。各コマンドは学習・保存まで。出力先は `impl_livedoor_hdc/_data/hdc_gen1_test/<試験名>/`。既存の試験ディレクトリがある場合は停止する。

**メモリに注意。** 以下は標準 SR8000 で条件を指定するコマンド。標準 SR1100 は全行を CSR 形式でメモリに展開する。BASE の約 452 万行 × 8000 次元では値と列番号だけで最大約 289 GB、結合時にはさらにメモリが必要になる。前回の 30 GiB 環境で全量実行するには、BASE の [分割読み込み方式](./_data/hdc_patterns_test/hdc_8000/train.py) に各変更を適用する必要がある。D は符号だけを保存する既存の 2 bit 圧縮では再現できない。

### 共通準備

B と D は現行 CLI に変換指定がないため、出力先に src をコピーし、そのコピーの学習用と生成用の変換を同時に変更する。元の src は変更しない。Python は TensorFlow、SentencePiece、SciPy が使える環境を指定する。

```bash
export PYTHON="${PYTHON:-python}"
gen1_train() (
  set -eu
  case_name=$1
  shift
  root="$PWD/impl_livedoor_hdc"
  out="$root/_data/hdc_gen1_test/$case_name"
  mkdir -p "$(dirname "$out")"
  mkdir "$out"
  cp -R "$root/src" "$out/src"
  case "$case_name" in
    B_normalized|D_strength)
      "$PYTHON" - "$out/src/libs/features/__init__.py" "$case_name" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
expression = (
    "np.sign(state).astype(np.float32) / np.float32(np.sqrt(state.size))"
    if sys.argv[2] == "B_normalized"
    else "state.astype(np.float32) / np.float32(np.linalg.norm(state) or 1.0)"
)
for old, new in [
    ("np.sign(self.state)", "_gen1_hdc(self.state)"),
    ("np.sign(ctx.state, out=row)", "row[:] = _gen1_hdc(ctx.state)"),
]:
    if source.count(old) != 1:
        raise SystemExit(f"変換箇所を確認してください {old}")
    source = source.replace(old, new)
path.write_text(source + f"\n\ndef _gen1_hdc(state):\n    return {expression}\n")
PY
      ;;
  esac
  bash "$out/src/batch/run_all.sh" \
    --input-db "$PWD/_data/impl_preprocessing/texts.sqlite3" \
    --output-directory "$out" --weight inverse --seed 42 --hdc-dim 8000 \
    --training-options="LSUV,LayerNormalization" --batch-size 8192 \
    --epochs 100 --min-delta 0.0001 --patience 10 "$@"
)
```

## 1. A — NN 拡大

```bash
gen1_train A_nn --vocab-size 24576 --hdc-context-length 1000 \
  --hidden-param 1024,relu --hidden-param 1024,relu
```

## 2. B — HDC 正規化

```bash
gen1_train B_normalized --vocab-size 24576 --hdc-context-length 1000 \
  --hidden-param 256,relu --hidden-param 256,relu
```

## 3. C — 保持長無限

CLI は正の整数を受け取る。記事の長さを十分に超える上限を設定し、記事ごとに履歴をリセットする。生成時も同じ保持長を使う。

```bash
gen1_train C_full --vocab-size 24576 --hdc-context-length 2147483647 \
  --hidden-param 256,relu --hidden-param 256,relu
```

## 4. E — 保持長短縮

```bash
gen1_train E_short --vocab-size 24576 --hdc-context-length 128 \
  --hidden-param 256,relu --hidden-param 256,relu
```

## 5. D — 累積強度保持

```bash
gen1_train D_strength --vocab-size 24576 --hdc-context-length 1000 \
  --hidden-param 256,relu --hidden-param 256,relu
```

## 6. F — 語彙数削減

```bash
gen1_train F_vocab --vocab-size 12288 --hdc-context-length 1000 \
  --hidden-param 256,relu --hidden-param 256,relu
```

## 評価と記録

BASE と同じ空入力、BOS 32 個、seed 20261222、確率の 2 乗、上限 6452 トークン、100 件で比較する。前回の [生成スクリプト](./_data/hdc_patterns_test/hdc_8000/eos_6452/run.py) を移植する場合、試験先の src を PYTHONPATH に指定し、F の語彙数と早期終了時のエポック数の固定値を実測値に合わせる。F は分割単位が変わるので文字数でも比較する。

[前回の集計基準](hdc_patterns_test.md) を使い、本文候補の長さに加え、タイトルとの関連、段落間の話題の継続、反復、関連記事の位置を目視する。C は特に 1000 トークンを超えた部分を確認する。

| 試験 | epoch | 訓練 accuracy | loss | EOS / 100 | 冒頭短文 5 行 / 100 | 長い行 2 行以上 / 100 | 本文の所見 |
|---|---:|---:|---:|---:|---:|---:|---|
| BASE | 100 | 41.22% | 3.2248 | 100 | 15 | 38 | 話題の飛躍や反復あり |
| A | 100 | 90.51% | 0.3080 | 100 | 0 | 87 | 就職先ランキングから通信機器に話題が移る例あり |
| B | 100 | 56.61% | 2.2942 | 100 | 7 | 53 | ぬいぐるみの見出しから学校や映画に飛ぶ例あり |
| C | 100 | 41.30% | 3.2197 | 100 | 9 | 41 | 1000 トークン超の 4 件は後半がリンク集や端末情報 |
| E | 100 | 42.33% | 3.1646 | 86 | 10 | 25 | 上限到達 14 件中 10 件で末尾 20 トークンがすべて改行 |
| D | 100 | 56.82% | 2.2850 | 100 | 2 | 54 | 映画の話題が続いても作品名が入れ替わる例あり |
| F | 100 | 35.23% | 3.5899 | 99 | 11 | 24 | 書籍からランキングに飛び、関連記事に移る例あり |

### 2026-12-25 実行記録

RTX 3050 Ti Laptop GPU（4 GiB）で A → B → C → E → D → F の順に実行。BASE の分割読み込み方式を使用し、D は累積値を int16 で保存して L2 正規化後に学習用の float16 に変換した。[実行ログ](./_data/hdc_gen1_test/run.log) と各試験のモデル、生成文、集計結果は `_data/hdc_gen1_test/` に保存した。

A はバッチ 8192、4096 で GPU メモリ不足が発生し、TensorFlow の利用上限を 3200 MB に設定して 2048 で完走した。B 以降は同じ上限で 8192 を使用した。A は BASE より 1 エポックの更新回数が多いため、隠れ層の拡大だけによる効果は切り分けられない。

生成全文の文字数中央値（改行を含む）は BASE 863 字、A 1152 字、B 815 字、C 700.5 字、E 553.5 字、D 809.5 字、F 551 字。F は語彙分割の違いを考慮しても生成文が短かった。B と D は長い行が増えた一方、目視した例では段落間の話題の飛躍が残った。
