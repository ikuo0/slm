"""Combine the original R09 baseline with the larger slot layouts."""
from widths import OUT,DF,ROOT,WIDTHS,MODES,SPLITS,NORMS,read,write_csv


def report():
    prior=read(ROOT/"mix/summary.csv")
    new=read(OUT/"summary.csv")
    assert len(new)==48 and all(int(r["invalid"])==0 for r in new)
    rows=[dict(r,width="128") for r in prior]+new
    lookup={(r["mode"],r["split"],int(r["width"]),r["norm"]):r for r in rows}
    assert len(lookup)==72
    lines=["# R09　選定語数とスロット数の拡大","",
           "livedoor 7,367記事、前回と同じ Raw・Clean、6分割、2正規化条件。"
           "TF-IDF 上位の異なる語を最大 W 語残し、W 枠へ固定ハッシュで配置する。衝突時は最高得点の語だけを残す。"
           "Unit は1語ずつ単位長に正規化、PCE は元の値。全枠を連結してコサイン検索する。","",
           "seed 42 の同じ乱数で配置し、128枠の各枠を2分割すると256枠、4分割すると512枠になる。"
           "128の配置を全区間で再計算し、前回の保存結果と完全一致した。選定上限と枠数を同時に変更しているため、効果を個別には推定できない。","",
           "## V04 Clean　前半から後半を検索","","|方式|次元|MRR|Top1|Top5|Top10|中央値|配列 MiB|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    selected=[(r["method"],r) for r in read(DF/"summary.csv") if r["condition"] in ("Clean-V04-DF01","Clean-V04-DF02")]
    for norm in NORMS:
        for w in (128,*WIDTHS):
            selected.append((f"R09 {w} {norm}",lookup["Clean","V04",w,norm]))
    for label,r in selected:
        label={"DF01":"BoW","DF02":"TF-IDF"}.get(label,label)
        lines.append(f"|{label}|{int(r['dim']):,}|{float(r['mrr']):.5f}|"
                     +"|".join(f"{float(r[k]):.2%}" for k in ("top1","top5","top10"))
                     +f"|{float(r['median_rank']):,.0f}|{float(r['total_bytes'])/2**20:.2f}|")
    lines+=["","512枠の Unit が R09 で首位。次元数は TF-IDF の18.75%。配列容量は検索キーと候補を合計した値で、"
            "今回の R09 は float64 密配列、語彙特徴は CSR なので、次元数とメモリ使用量の大小は逆になる。","",
            "## V04 Clean のスロット利用","","記事ごとの平均。上限超過率は区間内の異なる ID 数が W を超える記事の割合。","",
            "|区間|枠数|選定語数|衝突で除外|保持語数|上限超過率|","|---|---:|---:|---:|---:|---:|"]
    for r in read(OUT/"occupancy.csv"):
        if r["mode"]=="Clean" and r["part"] in ("half","tail"):
            lines.append(f"|{'前半' if r['part']=='half' else '後半'}|{r['width']}|"
                         +"|".join(f"{float(r[k]):.2f}" for k in ("selected","lost","kept"))
                         +f"|{float(r['fraction_over_limit']):.2%}|")
    lines+=["","512枠では語数上限に達しない記事が大半で、保持数を減らす主因はハッシュ衝突となる。"
            "この比較は同一コーパス内の記事識別であり、次トークン予測は評価していない。"]
    diff=[]
    for mode in MODES:
        lines+=["",f"## {mode} の MRR","","V01 は全文同士、V02 は前半から全文、V03 はランダム半分から全文、V04〜06 は前方50%・25%・75%から残りの区間を検索する。","",
                "|分割|正規化|128|256|512|256 − 128|512 − 256|","|---|---|---:|---:|---:|---:|---:|"]
        for v in SPLITS:
            for norm in NORMS:
                a,b,c=[float(lookup[mode,v,w,norm]["mrr"]) for w in (128,*WIDTHS)]
                lines.append(f"|{v}|{norm}|{a:.5f}|{b:.5f}|{c:.5f}|{b-a:+.5f}|{c-b:+.5f}|")
                diff.append(dict(mode=mode,split=v,norm=norm,w128=a,w256=b,w512=c,
                                 delta256=b-a,delta512=c-b))
    write_csv(OUT/"comparisons.csv",diff)
    links=["","## 上位候補","","[全48条件](summary.csv) ／ [MRR の差](comparisons.csv) ／ [保持数](occupancy.csv)",""]
    for r in new:
        links.append(f"- [{r['condition']}]({r['width']}/{r['mode']}/{r['split']}/R09_{r['norm']}/top10.md)")
    (OUT/"report.md").write_text("\n".join(lines+links)+"\n")
    return lines


if __name__=="__main__":
    report()
