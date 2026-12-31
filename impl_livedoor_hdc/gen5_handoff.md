# Gen5　別PCへの引き継ぎ

**次の作業は3条件の本試験。** [試験仕様](gen5_test.md)のG5-1000、G5-2000、G5-4000を順に30 epochずつ学習し、それぞれ100件生成する。こちらでは3幅の特徴テストと、実記事3件でG5-2000の1 epoch学習・40トークン生成まで確認した。本試験の成績は未取得。

## 1. 移行と起動

LinuxまたはWSL2のUbuntu、NVIDIA GPU、Python 3.11、Bashを想定。ZIPは既存リポジトリと別の新規ディレクトリに展開する。**同梱DBはlivedoorのみを抽出した試験用。既存の全コーパスDBに上書きしないこと。** ZIPの代わりにリポジトリを移す場合は `impl_livedoor_hdc/` と、Git管理外の `_data/impl_preprocessing/texts.sqlite3` が必要。Gen4の学習モデルは不要。

以下は `impl_livedoor_hdc` と `_data` が見える階層で実行する。WSLでは出力先のLinuxファイルシステムの空きを確認する。過去特徴の値と列番号だけで3条件合計約18 GiBを見込む。モデル、直近特徴、仮ファイル、環境を含め、空き40 GiB以上を目安とする。

```bash
df -h .
nvidia-smi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r impl_livedoor_hdc/experiment_scripts/gen5_test/requirements.txt
python -c 'import tensorflow as tf; print(tf.__version__); assert tf.config.list_physical_devices("GPU"), "GPU unavailable"'
PYTHONPATH=impl_livedoor_hdc/src python -m unittest discover -s impl_livedoor_hdc/tests -p test_gen5.py
```

## 2. 3条件を順次実行

```bash
bash impl_livedoor_hdc/experiment_scripts/gen5_test/run.sh all
```

共通語彙作成 → 条件ごとに特徴作成 → 学習 → 生成 → 全条件集計の順で進む。シェルを閉じる場合は事前にtmux等を使用する。既定の出力先は `_ex_data/impl_livedoor_hdc/gen5_test/`。変更する場合は開始前に `export GEN5_ROOT="$HOME/livedoor-gen5"` などとし、以後も同じ値を使う。GPUメモリ上限はデスクトップ用に既定7,168 MiB。ノートPCでは `export GPU_MIB=3072` などを設定する。

最初に確認する数値は記事7,367件、語彙24,576、各条件の入力幅25,576／26,576／28,576。こちらの環境ではBOSを除きEOSを含む学習位置が4,519,023件。共通の `shared/SR1000/tokens.json` と `tokenizer.model` を使う。

### 個別実行・再開

```bash
runner=impl_livedoor_hdc/experiment_scripts/gen5_test/run.sh
bash "$runner" prepare 2000
bash "$runner" train 2000
bash "$runner" generate 2000
```

- 1条件を通す場合は `bash "$runner" all 2000`。幅には1000、2000、4000を指定できる。
- 中断後は同一PC・同じパスで再び `bash "$runner" all`。特徴作成済みなら再利用し、学習はSR2000の記録があれば保存済みepochから再開する。完了済みの生成はスキップする。特徴作成の途中で止まった場合はその工程の先頭からやり直す。
- 各工程が絶対パスを記録するため、別PCでは出力済みディレクトリを流用せず新規に開始する。DBや設定を変更した場合も別の出力先を使う。
- 3件を個別実行した後の集計は `python impl_livedoor_hdc/experiment_scripts/gen5_test/summary.py`。全件一括では自動実行される。

## 3. 完了確認と持ち帰るファイル

出力先の `summary.csv` が3行（ヘッダーを除く）になり、学習位置数が同じことを確認する。accuracyは0〜1の割合で、Gen4のパーセント表示との比較時は100倍する。

各 `G5-*/` から `SR1100/metadata.json`、`SR2000/metadata.json`、`SR8100/metadata.json`、`SR8100/generated.txt` を、条件名が分かる階層のまま集計CSVと一緒に持ち帰る。不具合時は該当工程の `SR*.log` も残す。再生成には `shared/SR1000/tokenizer.model`、各条件の `SR1100/basis.npz` と `SR2000/model.keras` が必要。
