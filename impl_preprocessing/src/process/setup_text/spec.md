# TEXTフォルダ
samples/aozora
samples/chabsa_data
samples/livedoor

# SQLite格納フォーマット
- id 通し番号(int)
  - 単純インクリメント、ユニークであること
- source_category(text)
  - aozora
  - chabsa_data
  - livedoor
- source_key(text)
  - {aozora|chABSA|livedoor}-{元ファイル内部でキーになりそうな文字列1}-{元ファイル内部でキーになりそうな文字列2}
    - `5_ruby_21311` とか `E00008` とか, `dokujo-tsushin` とか
    - 1 はフォルダ名など, 2 はファイル名などが該当すると思われる
- source_path(text)
  - 元のテキストファイルのパス
- text(text)
  - 実際のテキスト内容
- normalized(text)
  - 正規化されたテキスト内容
- created_at(datetime)
  - レコード作成日時

# 実装指示
- aozora の文字コードに注意
  - 文字コードは Shift_JIS が多いので UTF-8 に変換すること


# サンプル確認コマンド
```bash
python impl_preprocessing/src/process/setup_text/sample.py
python impl_preprocessing/src/process/setup_text/sample.py --type=chabsa --count=5
python impl_preprocessing/src/process/setup_text/sample.py --type=aozora --count=5
python impl_preprocessing/src/process/setup_text/sample.py --type=livedoor --count=5
python impl_preprocessing/src/process/setup_text/sample.py --count=10
```
