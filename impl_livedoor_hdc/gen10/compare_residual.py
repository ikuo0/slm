"""Compare the Gen10 residual trial with its INT8 baseline and two references."""
import sys
from pathlib import Path

import numpy as np
import sentencepiece as sp

from compare_idf import collect, read


def fixed_gap(samples, codec, idf):
    # Hold the distance and sample indices constant when comparing the four runs.
    windows = []
    for trial in samples:
        pairs = {}
        for i, row in enumerate(trial):
            tokens = codec.encode(row['text'].replace('\n', '<n>'), out_type=int)
            if len(tokens) < 256:
                continue
            def words(part):
                return {t for t in part if idf[t] >= 3 and t not in (codec.unk_id(), codec.piece_to_id('<n>'))}
            pairs[i] = (words(tokens[:64]), words(tokens[192:256]))
        windows.append(pairs)
    common = sorted(set.intersection(*(set(p) for p in windows)))
    scores = []
    for pairs in windows:
        def similarity(i, j):
            a, b = pairs[i][0], pairs[j][1]
            return 100 * len(a & b) / max(1, len(a | b))
        same = [similarity(i, i) for i in common]
        other = [similarity(i, j) for i in common for j in common if i != j]
        scores.append((np.mean(same), np.mean(other), sum(x > 0 for x in same)))
    return len(common), scores


def report(root, out):
    idf_root = root.with_name('gen10-idf')
    for name in ('shared/split.json', 'shared/tokenizer.model', 'shared/idf.npy'):
        if len({(p / name).read_bytes() for p in (root, idf_root, out)}) != 1:
            raise ValueError(name)
    codec = sp.SentencePieceProcessor(model_file=str(root/'shared/tokenizer.model'))
    idf = np.load(root/'shared/idf.npy')
    settings = read(out/'settings.json')
    assert settings == dict(smoke=False, batch=4096, epochs=30, past_skip=256)
    with np.load(out/'past.npz') as svd:
        assert int(svd['skip']) == 256
        excluded = float(svd['excluded_energy'])
        retained = float(svd['energy'])
    names = ['FP16', 'INT8', 'INT8＋IDF', 'INT8＋SVD残差']
    runs = [collect(r, mode, codec, idf) for r, mode in
            [(root,'FP16'), (root,'INT8'), (idf_root,'INT8'), (out,'INT8')]]
    base, new = runs[1], runs[3]
    a, b = base['history'], new['history']
    def peak(t):
        return max(t['history'], key=lambda r: r['val_accuracy'])
    loss = b[new['best']]['val_loss'] - a[base['best']]['val_loss']
    accuracy = 100*(peak(new)['val_accuracy'] - peak(base)['val_accuracy'])
    speed = 100*(new['result']['median_tokens_s']/base['result']['median_tokens_s'] - 1)
    count, fixed = fixed_gap([t['rows'] for t in runs], codec, idf)
    text = ['# Gen10　過去文脈の上位256成分を除くと何が変わるか', '',
            '## 通常のINT8との比較', '',
            f'過去SVDの第257〜4,352成分を使った場合、最高検証ACCは **{accuracy:+.3f}ポイント**、最小検証Lossは **{loss:+.4f}**、学習スループットは **{speed:+.2f}%** 変化した。',
            f"30 epoch目の検証ACCの差は **{100*(b[-1]['val_accuracy']-a[-1]['val_accuracy']):+.3f}ポイント**。", '']
    notes = out/'observations.md'
    if notes.exists():
        text.extend([notes.read_text(encoding='utf-8').strip(), ''])
    text += ['## 予測精度', '',
             '| 条件 | 最小Lossのepoch | 最小検証Loss | 同epochの検証ACC | 最高検証ACC（epoch） | 最終訓練ACC | 最終検証ACC | 最終検証Loss |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,t in zip(names,runs):
        h=t['history']
        r,p,f=h[t['best']],peak(t),h[-1]
        text.append(f"| {n} | {t['best']+1} | {r['val_loss']:.4f} | {r['val_accuracy']:.3%} | {p['val_accuracy']:.3%}（{int(p['epoch'])+1}） | {f['accuracy']:.3%} | {f['val_accuracy']:.3%} | {f['val_loss']:.4f} |")
    text += ['', '### 学習の推移（訓練ACC / 検証ACC）', '',
             '| epoch | '+' | '.join(names)+' |','|---:|---:|---:|---:|---:|']
    for i in (1,3,4,5,6,10,20,30):
        text.append(f'| {i} | '+' | '.join(f"{r['accuracy']:.2%} / {r['val_accuracy']:.2%}" for r in [t['history'][i-1] for t in runs])+' |')
    text += ['', '## SVDと計算コスト', '',
             f'過去側の入力の二乗和に対し、除外した上位256成分が **{excluded:.2%}**、採用した次の4,096成分が **{retained:.2%}**。残る **{1-excluded-retained:.2%}** は近似部分空間の外にある。残差全体のうち採用できた割合は {retained/(1-excluded):.2%}。',
             '入力自体が変わるIDF条件は同じ二乗和を分母に持たない。この比率だけで記事固有の情報量は判断できない。', '',
             '| 条件 | 過去SVD保持率 | キャッシュ GiB | 変換秒 | 訓練秒/epoch | 位置/秒 | 学習全体（分） | GPUピーク MiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,t in zip(names,runs):
        r=t['result']
        text.append(f"| {n} | {t['energy']:.2%} | {r['cache']['bytes']/2**30:.2f} | {r['cache']['seconds']:.1f} | {r['median_train_seconds']:.1f} | {r['median_tokens_s']:,.0f} | {r['fit_seconds']/60:.1f} | {r['peak_mib']:.0f} |")
    text += ['', '訓練速度は第2〜30 epochの中央値。学習全体には検証・保存も含む。', '',
             '## 文章生成（各100件、30 epoch目）', '',
             '| 条件 | EOS到達 | 上限到達 | 長さ中央値 | 90パーセンタイル | 見出し重複記事 | 重複行/1万トークン |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for n,t in zip(names,runs):
        s=t['sample']
        text.append(f"| {n} | {s['eos']} | {100-s['eos']} | {s['median']:.1f} | {s['p90']:.1f} | {s['repeat_articles']} | {s['per_10k']:.3f} |")
    text += ['', '## 話題語の再出現', '',
             '前回と同様に共通のSentencePieceで再分割し、IDFが3以上の語彙ID（未知語・改行を除く）を対象に、冒頭64個と中間点から64個の集合の重なりを測った。共通集合の大きさを和集合の大きさで割り、同一記事の平均と別記事の全組合せの平均との差を示す。対象は192トークン以上。',
             f'今回は長さの影響を抑えるため、4条件とも256トークン以上の共通サンプル番号{count}件で、冒頭と193〜256個目を比較した値も示す。共通番号は同じ乱数シードであり、同じ話題とは限らない。', '',
             '| 条件 | 中間点方式の件数 | 中間点方式の差（pt） | 固定位置・同記事 | 固定位置・別記事 | 固定位置の差（pt） | 共通語あり（件） |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for n,t,(same,other,hits) in zip(names,runs,fixed):
        text.append(f"| {n} | {t['n']} | {t['same']-t['other']:+.3f} | {same:.3f}% | {other:.3f}% | {same-other:+.3f} | {hits} |")
    text += ['', '語彙の再出現は単純な反復でも増える。意味の一貫性を直接測る指標ではない。', '',
             '## 生成例（冒頭160文字）', '']
    for i in (0,49,99):
        text += [f'### SAMPLE{i+1}','']
        for n,t in zip(names,runs):
            example=t['rows'][i]['text'].strip().replace('\n',' ')
            text += [f'**{n}**　{example[:160]}'+('…' if len(example)>160 else ''),'']
    text += ['## 再現条件と限界', '',
             '訓練6,630記事、検証737記事、語彙24,576、直近のSVD基底を共有。直近・過去それぞれ4,096次元とRATIO6を結合し、バッチ4,096、Adam 0.001、混合精度、XLA、30 epoch。生成は空プロンプト、P6、seed 20261222、上限6,452トークン。各条件1試行。',
             '基準は通常のINT8。追加条件は過去の距離減衰と0.5 × log1pを維持し、IDF乗算も残差の再正規化も行わない。ランダム化非中心化SVDで得た4,352次元の近似空間内で、上位256方向を除いた次の4,096方向に射影した。これは上位256方向の復元分を引いた残差を同じ方向へ射影する操作に等しい。厳密な全特異値分解やロバストPCAの疎成分推定とは異なる。',
             '上位方向の除去に伴う入力スケールの変化と、近似精度の低い末尾方向を使う効果は分離できない。']
    path=out/'gen10_comparison.md'
    path.write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(path)


if __name__ == '__main__':
    report(Path(sys.argv[1]), Path(sys.argv[2]))
