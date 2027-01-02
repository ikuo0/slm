"""Build the Gen10 comparison only after all three runs are complete."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import sentencepiece as sp


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def overlap(samples, codec, idf):
    # Contrast two parts of each article with the same parts from other articles.
    pairs = []
    for item in samples:
        ids = codec.encode(item['text'].replace('\n', '<n>'), out_type=int)
        if len(ids) < 192:
            continue
        def words(seq):
            return {t for t in seq if idf[t] >= 3 and t not in (codec.unk_id(), codec.piece_to_id('<n>'))}
        mid = len(ids) // 2
        pairs.append((words(ids[:64]), words(ids[mid:mid+64])))
    def score(a, b):
        return len(a & b) / max(1, len(a | b))
    same = [score(a, b) for a, b in pairs]
    other = [score(a, b) for i, (a, _) in enumerate(pairs)
             for j, (_, b) in enumerate(pairs) if i != j]
    return len(pairs), np.mean(same)*100, np.mean(other)*100


def collect(root, mode, codec, idf):
    folder = root / mode
    result = read(folder / 'result.json')
    sample = read(folder / 'sampling_summary.json')
    rows = read(folder / 'samples.json')
    with (folder / 'history.csv').open() as f:
        h = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if not (len(h) == result['epochs'] == sample['epoch'] == 30
            and [r['epoch'] for r in h] == list(range(30))
            and len(rows) == sample['articles'] == 100
            and sample['sampling'] == 'P6' and sample['seed'] == 20261222
            and sum(s['tokens'] for s in rows) == sample['tokens']
            and sum(s['eos'] for s in rows) == sample['eos']):
        raise ValueError(f'Incomplete or incompatible output: {folder}')
    with np.load(root / 'past.npz') as basis:
        energy = float(basis['energy'])
    best = int(np.argmin([r['val_loss'] for r in h]))
    n, same, other = overlap(rows, codec, idf)
    return dict(history=h, result=result, sample=sample, rows=rows, energy=energy,
                best=best, n=n, same=same, other=other)


def report(root, out):
    for file in ('shared/split.json', 'shared/tokenizer.model', 'shared/idf.npy'):
        if (root / file).read_bytes() != (out / file).read_bytes():
            raise ValueError(f'Different inputs: {file}')
    codec = sp.SentencePieceProcessor(model_file=str(root / 'shared/tokenizer.model'))
    idf = np.load(root / 'shared/idf.npy')
    names = ['FP16', 'INT8', 'INT8＋IDF']
    trials = [collect(folder, mode, codec, idf)
              for folder, mode in [(root, 'FP16'), (root, 'INT8'), (out, 'INT8')]]
    _, base, new = trials
    a, b = base['history'], new['history']
    best_loss = b[new['best']]['val_loss'] - a[base['best']]['val_loss']
    best_acc = 100*(b[new['best']]['val_accuracy'] - a[base['best']]['val_accuracy'])
    acc = 100*(b[-1]['val_accuracy'] - a[-1]['val_accuracy'])
    speed = 100*(new['result']['median_tokens_s']/base['result']['median_tokens_s']-1)
    delta = (new['same']-new['other']) - (base['same']-base['other'])
    lines = ['# Gen10　過去文脈にIDFを掛けた場合の比較', '',
             '## 結論', '',
             f'通常のINT8に対して、検証Lossの最小値の差は **{best_loss:+.4f}**、その時点の検証ACCの差は **{best_acc:+.3f}ポイント**。'
             f'30 epoch目の検証ACCの差は **{acc:+.3f}ポイント**、学習速度の変化は **{speed:+.2f}%**。',
             '判定は検証Lossを優先する。' + (
             '最良時のLossとACCはともに改善した。別seedで再現性を確認する価値がある。' if best_loss<0 and best_acc>0 else
             '最良時のLossとACCの両方で改善は見られず、通常のINT8を基準として維持する。' if best_loss>=0 and best_acc<=0 else
             '最良時のLossとACCで評価が分かれた。今回の結果だけで採用を決めるのは難しい。'),
             '', '## 学習と検証', '',
             '| 条件 | 最小Lossのepoch | 検証Loss | 同時点の検証ACC | 30 epoch訓練ACC | 30 epoch検証ACC | 30 epoch検証Loss |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, t in zip(names, trials):
        h = t['history']
        r, f = h[t['best']], h[-1]
        lines.append(f"| {name} | {t['best']+1} | {r['val_loss']:.4f} | {r['val_accuracy']:.3%} | {f['accuracy']:.3%} | {f['val_accuracy']:.3%} | {f['val_loss']:.4f} |")
    peaks = [max(t['history'], key=lambda r:r['val_accuracy']) for t in trials]
    lines += ['', '検証ACCの最高値は、' + '、'.join(
        f"{name}が{r['val_accuracy']:.3%}（{int(r['epoch'])+1} epoch目）"
        for name, r in zip(names, peaks)) + '。']
    lines += ['', '各条件で検証Lossが最小のepochを履歴から選んだ。文章生成に使用したのは全条件とも30 epoch目のモデル。', '',
              '| epoch | FP16 訓練 / 検証ACC | INT8 訓練 / 検証ACC | INT8＋IDF 訓練 / 検証ACC |',
              '|---:|---:|---:|---:|']
    for i in [1, 3, 5, 10, 20, 30]:
        r = [t['history'][i-1] for t in trials]
        lines.append(f'| {i} | '+' | '.join(f"{x['accuracy']:.2%} / {x['val_accuracy']:.2%}" for x in r)+' |')
    lines += ['', '## 計算コスト', '',
              '| 条件 | 過去SVDの保持エネルギー | キャッシュ | 変換秒 | 訓練秒/epoch | 位置/秒 | 学習全体（分） | GPUピーク |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, t in zip(names, trials):
        r = t['result']
        lines.append(f"| {name} | {t['energy']:.2%} | {r['cache']['bytes']/2**30:.2f} GiB | {r['cache']['seconds']:.1f} | {r['median_train_seconds']:.1f} | {r['median_tokens_s']:,.0f} | {r['fit_seconds']/60:.1f} | {r['peak_mib']:.0f} MiB |")
    lines += ['', '訓練秒と位置/秒は第2〜30 epochの中央値。学習全体には検証・保存も含む。IDFで入力分布が変わるため、保持エネルギーの大小だけでは予測性能を評価できない。', '',
              '## 文章生成（各100件）', '',
              '| 条件 | EOS到達 | 上限到達 | 長さ中央値 | 90パーセンタイル | 見出し重複記事 | 重複行/1万トークン |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name,t in zip(names,trials):
        s=t['sample']
        lines.append(f"| {name} | {s['eos']} | {100-s['eos']} | {s['median']:.1f} | {s['p90']:.1f} | {s['repeat_articles']} | {s['per_10k']:.3f} |")
    lines += ['', '## 記事内の話題語の再出現', '',
              '| 条件 | 対象記事 | 同記事内 | 別記事間 | 差（ポイント） |','|---|---:|---:|---:|---:|']
    for name,t in zip(names,trials):
        lines.append(f"| {name} | {t['n']} | {t['same']:.3f}% | {t['other']:.3f}% | {t['same']-t['other']:+.3f} |")
    lines += ['', f'通常のINT8と比較して、記事内外の重なりの差は **{delta:+.3f}ポイント** 変化した。',
              '生成文を共通のSentencePieceで再分割し、192トークン以上の記事で冒頭64個と中間点から64個の語彙ID集合を比較した。'
              'IDFが3以上のものに限定し、未知語と改行を除外。共通集合の大きさを和集合の大きさで割った値の平均を示す。別記事間は異なる記事の全組み合わせ。'
              'これは探索的な指標で、語の反復でも上がる。意味の一貫性の改善はこの値だけでは判断できない。', '',
              '## 同じ乱数シードでの生成例', '']
    for i in [0,49,99]:
        lines += [f'### SAMPLE{i+1}', '']
        for name,t in zip(names,trials):
            text=t['rows'][i]['text'].strip().replace(chr(10),' ')
            lines += [f'**{name}**　{text[:160]}'+('…' if len(text)>160 else ''),'']
    notes = out / "observations.md"
    if notes.exists():
        lines += ["## 所見", "", notes.read_text(encoding="utf-8").strip(), ""]
    lines += ['## 試験条件と解釈', '',
              '前回のFP16・INT8と同じ6,630訓練記事、737検証記事、語彙24,576、直近SVD基底を使用。両枝各4,096次元とRATIO6を連結。バッチ4,096、Adam 0.001、混合精度、XLA。生成は空プロンプト、P6、seed 20261222。',
              '追加条件だけ、距離33以上の各トークンの減衰重みに訓練記事由来のIDF（1＋ln(6631/(1＋文書頻度))）を掛け、語彙ごとに集計してから0.5 × log1pを適用。過去SVD基底は再学習し、生成時にも同じ重みを使った。',
              'IDFの効果はINT8同士で比較する。IDFによる相対的な重要度と入力の大きさの変化は切り分けていない。各条件1試行であり、小差や速度差には実行時の変動も含まれる。']
    path = out/'gen10_comparison.md'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(path)


if __name__ == '__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
