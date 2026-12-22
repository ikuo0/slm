# setup_text

リポジトリのルートで実行します。Python 3.11 の標準ライブラリだけで動作します。

```bash
python impl_preprocessing/src/process/setup_text
```

入力は `samples`、出力は `_data/impl_preprocessing/texts.sqlite3` です。
`--samples` と `--db` でそれぞれ変更できます。
実行ごとに出力先の `texts` テーブルを再作成します。いずれかのカテゴリが
空の場合や、読み込みや登録でエラーが発生した場合は変更をロールバックします。

## 取り込み単位

1 ファイルを 1 行として、次の順に各カテゴリ内でパス順に登録します。

| source_category | source_key の例 | text の内容 |
| --- | --- | --- |
| aozora | `aozora-000301-1872_ruby` | ルビや注記を含む全文。UTF-8、CP932、Shift_JISX0213 の順でデコード |
| chabsa_data | `chABSA-E00184-e00184_ann` | JSON の sentences 内の sentence を改行で連結 |
| livedoor | `livedoor-it-life-hack-6380347` | URL と日時を除いた見出しと本文。各ジャンルの LICENSE.txt とトップ階層の管理ファイルは除外 |

`source_path` は絶対パス、`created_at` は UTC です。
`normalized` には `src/libs/text_normalizer` で全角化、記号の統一、数字の縮約などを行った結果を保存します。

## テスト

```bash
python -m unittest discover -s impl_preprocessing/tests
```

## レコードの表示

```bash
python impl_preprocessing/src/process/setup_text/sample.py
python impl_preprocessing/src/process/setup_text/sample.py --type=chabsa --count=3
```

`--type` は `aozora`、`livedoor`、`chabsa` から選択します。省略時は全カテゴリを対象に合計で最大 `--count` 件（既定値 10）をランダムに抽出します。`--db` で入力先を変更できます。

列順は `id`、`source_category`、`source_key`、`source_path`、`text`、`normalized`、`created_at` です。ヘッダーなしのタブ区切りで、各値の改行、タブ、バックスラッシュは `\r`、`\n`、`\t`、`\\` にエスケープします。
