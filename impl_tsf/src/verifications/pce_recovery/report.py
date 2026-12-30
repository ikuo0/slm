"""Validate saved predictions and export the two separate evaluation protocols."""
import csv
from pathlib import Path
import json
import numpy as np
from data import BASE, OUT, CORPORA, bands, representations
from sequence import TASKS, WINDOW

LABELS={"R01":"TBE 直値","R02":"SD のみ","R03":"PCE","R04":"全体を正規化",
        "R05":"3成分ずつ正規化","S01":"末尾","S02":"末尾から2個目",
        "S08":"末尾から8個目","LAST":"末尾だけを入力","NEXT":"次トークン"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def pct(x):
    return f"{float(x):.2%}"


def check(folder,code,split,y,rows):
    with np.load(folder/f"{code}-{split}.npz") as data:
        np.testing.assert_equal(data["target"],y)
        top=data["top5"]
        matches=top==y[:,None]
        assert matches.shape==(len(y),5)
        assert np.all(np.isfinite(data["loss"]))
        ref=next(r for r in rows if r["split"]==split and r["band"]=="all"
                 and int(r["epoch"])==(100 if split=="vocab" else 10))
        np.testing.assert_allclose([matches[:,0].mean(),matches.any(1).mean(),data["loss"].mean()],
                                   [float(ref[k]) for k in ("acc","top5","loss")])
        return matches[:,0]


def summarize():
    refs={r["corpus"]:r for r in read(OUT/"reference.csv")}
    lines=["# PCE の ID 復元実験","",
           "単語単体は全語彙の学習後に同じ表で評価。TSF32 は別文書で評価し、末尾から指定した位置の ID を予測する。NEXT だけは入力の次の位置にある ID を予測する。","",
           "学習器は各試験で独立に初期化した全結合2層（512、512、ReLU）と全語彙出力。Adam、学習率0.003、バッチ1,024、seed 42。",""]
    all_rows=[]
    extra=[]
    for name in CORPORA:
        src=BASE/"alpha_sd"/name
        folder=OUT/name
        ref=refs[name]
        vocab=np.load(src/"A05.table.npy")
        ids=np.load(src/"ids.npy")
        groups=bands(np.load(src/"frequency.npy"))
        lines.extend([f"## {name}","",f"### 単語単体　{len(vocab):,} ID","",
            "|方式|固有行数|10 epoch|30 epoch|100 epoch|100 Top5|出現済み Top1|",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for code,x in representations(vocab).items():
            rows=read(folder/f"{code}.csv")
            all_rows.extend(dict(corpus=name,**r) for r in rows)
            hit=check(folder,code,"vocab",np.arange(len(x)),rows)
            for row in rows:
                if row["epoch"]=="100":
                    np.testing.assert_allclose(hit[groups[row["band"]]].mean(),float(row["acc"]))
            metrics={r["epoch"]:r for r in rows if r["band"]=="all"}
            lines.append(f"|{code} {LABELS[code]}|{len(np.unique(x,axis=0)):,}|"
                +"|".join(pct(metrics[e]["acc"]) for e in ("10","30","100"))
                +f"|{pct(metrics['100']['top5'])}|{pct(hit[groups['observed']].mean())}|")
        lines.extend(["","### 全語彙の頻度順位別 Top1（100エポック）","",
            "|方式|上位1%|1〜10%|10〜50%|下位50%|未出現のみ|","|---|---:|---:|---:|---:|---:|"])
        for code in list(LABELS)[:5]:
            rates={r["band"]:pct(r["acc"]) for r in all_rows
                   if r["corpus"]==name and r["epoch"]=="100" and r["code"]==code}
            lines.append(f"|{code}|"+"|".join(rates[b] for b in ("0-1%","1-10%","10-50%","50-100%","unused"))+"|")

        split=np.load(folder/"split.npz")
        a,b=split["train_pos"],split["test_pos"]
        seen={ids[i-WINDOW:i].tobytes() for i in a}
        novel=np.array([ids[i-WINDOW:i].tobytes() not in seen for i in b])
        assert int((~novel).sum())==int(ref["shared_windows"])
        lines.extend(["","### 文書を分けた復元と予測（10エポック）","",
            f"学習{ref['train_docs']}文書から{len(a):,}窓、評価{ref['test_docs']}文書から{len(b):,}窓。"
            f"学習と完全一致した評価窓は{ref['shared_windows']}件。新規窓はこれらを除いたもの。"
            "既出は学習時の正解ラベルに少なくとも一度現れた ID を指す。","",
            "|方式|学習 Top1|評価 Top1|評価 Top5|新規窓 Top1|既出率|既出 Top1|評価 loss|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
        hits={}
        for code,delta in TASKS.items():
            rows=read(folder/f"{code}.csv")
            all_rows.extend(dict(corpus=name,**r) for r in rows)
            y,t=ids[a+delta],ids[b+delta]
            train=check(folder,code,"train",y,rows)
            hit=check(folder,code,"test",t,rows)
            hits[code]=hit
            mask=np.isin(t,y)
            test=next(r for r in rows if r["epoch"]=="10" and r["split"]=="test" and r["band"]=="all")
            lines.append(f"|{code} {LABELS[code]}|{pct(train.mean())}|{pct(hit.mean())}|{pct(test['top5'])}|"
                         f"{pct(hit[novel].mean())}|{pct(mask.mean())}|{pct(hit[mask].mean())}|{float(test['loss']):.4f}|")
            freq=np.bincount(y,minlength=len(vocab))
            per_class=np.bincount(t,weights=hit,minlength=len(vocab))
            n=np.bincount(t,minlength=len(vocab))
            present=n>0
            extra.append(dict(corpus=name,code=code,new_window_acc=hit[novel].mean(),
                    known_token_acc=hit[t!=0].mean(),macro_acc=(per_class[present]/n[present]).mean(),
                    seen_rate=mask.mean(),seen_acc=hit[mask].mean(),test_types=present.sum(),
                    unseen_types=np.count_nonzero(present&(freq==0))))
        lines.extend(["","### 末尾 ID の学習出現回数別 Top1","",
                      "|学習正解の回数|評価件数|S01 入力32個|LAST 入力1個|",
                      "|---|---:|---:|---:|"])
        f=np.bincount(ids[a-1],minlength=len(vocab))[ids[b-1]]
        for lo,hi,label in [(0,1,"0"),(1,5,"1〜4"),(5,20,"5〜19"),
                            (20,100,"20〜99"),(100,np.inf,"100以上")]:
            subset=(f>=lo)&(f<hi)
            if subset.any():
                lines.append(f"|{label}|{subset.sum():,}|{pct(hits['S01'][subset].mean())}|"
                             f"{pct(hits['LAST'][subset].mean())}|")
        lines.extend(["",f"指定位置の PCE と固定表を直接照合した場合は3位置とも100%。"
            f"NEXT の比較用バイグラムは {pct(ref['bigram'])}。"
            f"評価正解のうち語彙外 ID は NEXT で {pct(ref['unk_rate'])}。",""])
    save(OUT/"summary.csv",all_rows)
    save(OUT/"diagnostics.csv",extra)
    lines.extend(["## 評価範囲","",
                  "単語単体の100エポックと文書分割の10エポックは学習分布と回数が異なる。"
                  "他の31位置による違いは学習例を揃えた S01 と LAST で比較する。"
                  "文書分割では学習文書のみで頻度と PCE を再計算したが、トークナイザーは元の全文書で学習したものを使用した。"
                  "同一 ID に統合された未知文字の復元は評価していない。結果は1 seed・固定学習予算での測定。",""])
    (OUT/"report.md").write_text("\n".join(lines))


if __name__=="__main__":
    summarize()
