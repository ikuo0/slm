"""Report all 192 trials and matched contrasts across design choices."""
import json
from statistics import median
from itertools import product
from prepare import OUT, write_csv
from prepare_02 import DEST
from report import read
from run_02 import PLAN
from verify import verify

FACTORS={"assignment":("Hard","Soft"),"k":("64","128"),"idf":("0","1"),"log_length":("0","1")}


def comparisons(rows):
    comparisons=[]
    for key,(low,high) in FACTORS.items():
        others=["mode","split"]+[f for f in FACTORS if f!=key]
        def match(r):
            return tuple(r[f] for f in others)
        base={match(r):r for r in rows if r[key]==low}
        for r in rows:
            if r[key]!=high:
                continue
            b=base[match(r)]
            diff={f"delta_{col}":float(r[col])-float(b[col]) for col in ("mrr","top1","top5","top10")}
            comparisons.append(dict(factor=key,mode=r["mode"],split=r["split"],
                                    before=b["method"],after=r["method"],**diff))
    assert len(comparisons)==384
    return comparisons


def report():
    rows=read(DEST/"summary.csv")
    prior=read(OUT/"summary.csv")
    config=json.loads((DEST/"config.json").read_text())
    delta=comparisons(rows)
    write_csv(DEST/"differences.csv",delta)
    lines=["# DF 追試　64・128クラスタと IDF、文章長","",
           f"livedoor {config['n']:,} 記事。16方式 × 6分割 × 2前処理。"
           f"無効な正解ペアは延べ {sum(int(r['invalid']) for r in rows)} 件。"
           "V01 で自己より上位の得点はなく、同点で自己が2位以下となった検索は延べ "
           f"{sum(int(r['tie_lost']) for r in rows if r['split']=='V01')} 件。","",
           "[全条件の集計](summary.csv) ／ [要因ごとの得点差](differences.csv) ／ [実行設定](config.json) ／ [記事と前処理](documents.csv)","",
           "## V04 Clean の条件別比較","",
           "他の3要因を揃えた8組の MRR 差。符号は変更後から変更前を引いたもの。","",
           "|変更|改善した組|差の最小|中央値|最大|","|---|---:|---:|---:|---:|"]
    for factor,label in zip(FACTORS,("Hard → Soft","64 → 128","IDF なし → あり","長さなし → log1p(N)")):
        ds=[r["delta_mrr"] for r in delta if r["factor"]==factor and r["mode"]=="Clean" and r["split"]=="V04"]
        lines.append(f"|{label}|{sum(x>0 for x in ds)}/8|{min(ds):+.5f}|{median(ds):+.5f}|{max(ds):+.5f}|")
    lines.extend(["","### 初回の基準値","","|方式|MRR|Top1|Top10|順位中央値|配列 MiB|","|---|---:|---:|---:|---:|---:|"])
    for r in prior:
        if r["mode"]=="Clean" and r["split"]=="V04":
            lines.append(f"|{r['method']}|{float(r['mrr']):.5f}|{float(r['top1']):.2%}|{float(r['top10']):.2%}|{float(r['median_rank']):,.0f}|{int(r['total_bytes'])/2**20:.2f}|")
    for v,title in zip(("V04","V02","V03","V05","V06","V01"),
                       ("前半 → 後半","前半 → 全文","ランダム半分 → 全文",
                        "前方25% → 残り75%","前方75% → 残り25%","全文 → 全文")):
        lines.extend(["",f"## {v}　{title}","","Clean MRR の降順。Top1〜10、中央値、配列容量は Clean の値。リンク先は上位10件の抜粋。","",
                      "|方式|所属|K|IDF|長さ|Clean MRR|Raw MRR|差|Top1|Top5|Top10|順位中央値|MiB|Raw|",
                      "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        raw={r["method"]:float(r["mrr"]) for r in rows if r["mode"]=="Raw" and r["split"]==v}
        clean=[r for r in rows if r["mode"]=="Clean" and r["split"]==v]
        for r in sorted(clean,key=lambda r:-float(r["mrr"])):
            m=r["method"]
            a,b=float(r["mrr"]),raw[m]
            link=f"{v}/{m}/top10.md"
            lines.append(f"|[{m}](Clean/{link})|{r['assignment']}|{r['k']}|"
                         + "|".join("あり" if r[k]=="1" else "なし" for k in ("idf","log_length"))
                         + f"|{a:.5f}|{b:.5f}|{a-b:+.5f}|"
                         +"|".join(f"{float(r[k]):.2%}" for k in ("top1","top5","top10"))
                         +f"|{float(r['median_rank']):,.0f}|{int(r['total_bytes'])/2**20:.2f}|[Raw](Raw/{link})|")
    lines.extend(["","## 計算と解釈","",
                  "特徴配列の容量は検索キーと候補の合計。V01 は同じ配列を共用する。初回の語彙ベース3方式は CSR、クラスタ方式は float64 の密配列。"
                  "特徴作成秒数は長さの有無で共用する内容の集計時間を各条件に含む。計測は並列実行中の経過秒で、単純合算はできない。",""])
    for m in config["models"]:
        lines.append(f"- K={m['k']} の学習 {m['seconds']:.2f} 秒、所属語数 {min(m['sizes'])}〜{max(m['sizes'])}、"
                     f"重み表は Hard {m['hard_bytes']/1024:.0f} KiB、Soft {m['soft_bytes']/2**20:.0f} MiB。"
                     f"第2所属重み中央値 {m['second_weight']['median']:.3f}、重み合計中央値 {m['weight_sum']['median']:.3f}。")
    lines.extend(["","Soft の所属重みの最大値は1。重みの合計は固定しない。IDF は所属先の判定後に各出現へ1回掛ける。"
                  "文章長ありでは集約後に全クラスタをまとめて単位長にし、log1p(N) を1列加えてコサイン類似度を計算する。"
                  "V04 では同じ記事の前後半の長さがほぼ一致する。文章長による改善は内容だけの識別性能を示さない。",""])
    (DEST/"report.md").write_text("\n".join(lines))


if __name__=="__main__":
    verify(DEST,PLAN)
    report()
