# Gen7 別PC用パッケージ

Linux または WSL2 Ubuntu、Python 3.11、NVIDIA GPU（8 GiB想定）、Bash、flock が必要。新規のLinux側ディレクトリに展開する。保存先は空き100 GiB以上を推奨（実測前の目安）。同梱DBは livedoor 7,367記事限定。元の全コーパスDBへ上書きしない。記事データは試験用に扱い、外部公開しない。

## 環境の準備

展開した livedoor_gen7 ディレクトリで実行する。パッケージ取得にはネット接続が必要。

```bash
nvidia-smi
df -h .
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
PYTHONPATH=impl_livedoor_hdc/src python -m unittest discover -s impl_livedoor_hdc/tests -p test_gen7.py
```

## 本試験を開始する場合

```bash
source .venv/bin/activate
bash impl_livedoor_hdc/gen7/run.sh
```

長時間実行するため tmux などを推奨。学習上限は7,168 MiB、推定は1,536 MiB。学習上限の変更例は `GPU_MIB=6144 bash impl_livedoor_hdc/gen7/run.sh`。CPUのみの本試験には対応しない。

共通データ作成 → REF・A～E を順に各30 epoch学習・毎epoch検証 → 各条件の検証Loss最良モデルで P6 と P8 各100件生成 → 集計。仕様は [Gen7試験仕様書](impl_livedoor_hdc/gen7/README.md) を参照。

- 出力は `_ex_data/impl_livedoor_hdc/gen7/`。変更時は初回から同じ絶対パスを `GEN7_ROOT` に指定する。
- 進捗は出力先の `run.log`。最終集計は `training_summary.csv` と `sampling_summary.csv`。各条件の SR2000/metadata.json の best_file が最良モデル、model.keras が最終モデル。
- 中断時は同じ場所で同じコマンドを再実行する。完成済み特徴・保存済みepoch・完了済みの生成条件は再利用する。特徴作成中断時は最初から作成し直すため、building/ 内の未完成データによる空き容量に注意する。設定やデータ変更時は新しい出力先を使う。
