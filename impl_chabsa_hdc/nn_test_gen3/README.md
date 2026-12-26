# chABSA NN 第3世代試験 — 正規化なしの長期安定性

[第2世代 E](../nn_test_gen2/evaluation.md) を合計1000エポックまで延長する。第185回に訓練 accuracy が初めて99%に達した後、精度の急落と回復が繰り返されるかを調べる。比較用の第2世代 A は第46、80、121、168回で急落した。

| 条件 | 隠れ層 | 初期化 | LayerNormalization | HDC | バッチ | エポック |
|---|---|---|---|---:|---:|---:|
| E | ReLU 256 → ReLU 256 | Orthogonal | なし | 0 | 4096 | 1000 |

語彙4096、窓幅32、逆距離重み、Adam（学習率0.001）、混合精度。Dropout・ELM・LSUV なし。第2世代から200回分の履歴と Adam の状態を引き継ぎ、第201〜1000回を追加学習する。全期間を観察するため patience は1000、min-delta は0.0001とする。

## 実行方法

リポジトリ直下の Bash で実行する。第2世代の E が同じリポジトリに保存済みであること。新規作成時のみ次の準備を行う。再開時は保存された epochs と patience が使われるため、コピー側の設定を変更する。

```bash
mkdir -p impl_chabsa_hdc/nn_test_gen3/_data
(
cd impl_chabsa_hdc/nn_test_gen3/_data || exit 1
python - <<'PY'
from pathlib import Path
import json,shutil
src=Path('../../nn_test_gen2/_data/E').resolve()
dst=Path('E').resolve()
dst.mkdir()
for stage in ['SR0000','SR1000','SR1100','SR2000']:
 shutil.copytree(src/stage,dst/stage)
for p in dst.glob('SR*/*.json'):
 if p.name in ('context.json','metadata.json'):
  p.write_text(p.read_text().replace(str(src),str(dst)))
p=dst/'SR2000/metadata.json'
s=json.loads(p.read_text())
assert len(s['history'])==200 and all(Path(f).is_relative_to(dst) for f in s['training_paths'])
s.update(epochs=1000,patience=1000)
p.write_text(json.dumps(s,indent=2))
shutil.copyfile(src.with_suffix('.log'),'E.log')
PY
)
```

学習は次のコマンドで開始する。中断時も同じコマンドで再開できる。

```bash
out="$PWD/impl_chabsa_hdc/nn_test_gen3/_data"
PYTHONUNBUFFERED=1 bash impl_chabsa_hdc/src/batch/run_all.sh \
  --resume --output-directory "$out/E" >> "$out/E.log" 2>&1
```

第2世代と同条件で10件生成する。空入力で各サンプルの先頭は BOS 32個。上限1000トークン。

```bash
out="$PWD/impl_chabsa_hdc/nn_test_gen3/_data"
PYTHONPATH="$PWD/impl_chabsa_hdc/src" "${PYTHON:-python}" -m pipelines.SR8100 \
  --output-directory "$out/E" --prompt "" --num-sample 10 \
  --prob-power 1.0 --seed 20261222 > "$out/E.generate.log" 2>&1
```

## 周期性の評価

- 第2世代と同じく、99%到達後に過去最高から1ポイント以上下がった最初の回を急落開始、差が1ポイント未満に戻った最初の回を回復とする。連続した低下は1件と数える。
- 各区間の底、回復所要エポック数、開始から次の開始までの間隔を集計する。発生が繰り返されても間隔が大きくばらつく場合は周期的とは判断しない。0.5ポイントと2ポイントでも集計し、閾値依存を確認する。
- 各回の訓練 accuracy と loss を使う。評価対象は単一の学習履歴で、未知文書への汎化性能は測定しない。

[結果と考察](evaluation.md) ／ [集計](./_data/summary.csv) ／ [急落区間](./_data/events.csv) ／ [生成文](./_data/E/SR8100/generated.txt)
