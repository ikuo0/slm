# SentencePiece 語彙サイズ探索

SentencePiece をインストールした Python で、リポジトリ直下から実行する。
SQLite は読み取り専用で開き、`texts` から指定カテゴリの `normalized` を ID 順に取得する。
入力の空行は除き、文書の先頭と末尾に `<s>` と `</s>`、行間に `<n>` を付ける。

```bash
base=impl_livedoor_hdc/_data/vocab_search
python -m impl_preprocessing.src.process.search_vocab \
  --input-sqlite-file _data/impl_preprocessing/texts.sqlite3 \
  --source-category livedoor \
  --output-json-file "$base/results.json" \
  --output-log-file "$base/search.log" \
  --models-dir "$base/models" \
  --vocab-size-start 1500 \
  --vocab-size-end 8000 \
  --vocab-size-exponent 1.03 \
  --character-coverage 0.9995
```

4つの入出力パスは必須。他の引数は上記の値が既定値。
`--vocab-size-*` は語彙の種類数を指定する。本文を分割した後の延べトークン数は JSON の `num_tokens` に記録する。

## 探索と採点

- 初期値を指定の指数で繰り返し累乗し、各回の値を四捨五入（ちょうど中間は偶数側）して候補とする。前回と同じ整数になる場合は1増やす。元の Phase 2 と同様、終了値を初めて超えた候補も評価する。
- 必須文字数に満たない候補はスキップする。学習できる最大語彙数を超えた場合はそこで終了する。成功候補がなければ終了コード1を返す。
- Unigram モデルの全学習行を符号化する。特殊記号を除いた本文の文字数を本文トークン数で割った値を L とする。
- 適切指数は `exp(-(L - 2.2)² / (2 × 0.8²))`、全語彙のうち2回以上出現した割合、正規化エントロピー、`max(0, 1 - 5 × 未知語率)` の積。小数点以下6桁の指数が同点なら小さい語彙を選ぶ。
- この指数はコーパスの分割に関する目安で、後段のニューラルネットワークの精度やメモリ使用量は考慮しない。

## 出力

- JSON は試行ごとに更新する。`selected_vocab_size` が選定語彙数、`selected_trial` が採用候補の詳細、`trials` が成功候補、`skipped_trials` が除外理由。完了時は `status` が `completed` になる。
- ログには処理時刻、候補、スコア、除外理由を追記する。
- 各成功候補は `--models-dir` 配下の `vocab数値/sp.model` と `sp.vocab` に保存する。同じ出力パスで再実行すると JSON と同じ候補のモデルを上書きする。

この探索は impl_gen1 と同じく、組み込み BOS/EOS を無効にし、3つの特殊記号をユーザー定義記号とする。impl_livedoor_hdc は組み込み BOS/EOS と文字カバレッジ1.0を使うため、探索モデルをそのまま差し替えず、選定語彙数を SR1000 の `--vocab-size` に渡して再学習する。
