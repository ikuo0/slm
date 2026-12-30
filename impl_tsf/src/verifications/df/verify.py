"""Audit exported ranks, tie ordering, output counts and aggregate scores."""
import csv
import json
import re
from pathlib import Path

import numpy as np

from engine import metrics
from prepare import OUT
from report import read


def verify(output=OUT, plan=None):
    keys = json.loads((output/"splits/keys.json").read_text())
    assert keys==sorted(set(keys))
    expected = set(re.findall(r"(?:Raw|Clean)-V\d\d-DF\d\d",Path(__file__).with_name("spec.md").read_text()))
    if plan is not None:
        expected = {r["condition"] for r in read(plan)}
        assert len(expected)==192
    else:
        assert len(expected)==84
    summary = read(output/"summary.csv")
    assert len(summary)==len(expected)
    assert expected=={r["condition"] for r in summary}
    for row in summary:
        folder = output.joinpath(*row["condition"].split("-"))
        assert (folder/"top10.md").read_text().count("\n## ")==10
        rows = []
        with (folder/"ranks.csv").open(encoding="utf-8-sig",newline="") as f:
            for i,r in enumerate(csv.DictReader(f)):
                assert keys[i]==r["article"]
                rank = int(r["rank"])
                valid = r["score"]!=""
                ids = [r[f"id{k}"] for k in range(1,11)]
                assert len(set(ids))==10
                scores = [float(r[f"score{k}"] or "-inf") for k in range(1,11)]
                pairs = list(zip(scores,ids))
                assert pairs==sorted(pairs,key=lambda p:(-p[0],p[1]))
                if valid:
                    assert 1<=rank<=len(keys)
                    assert (keys[i] in ids)==(rank<=10)
                    if rank<=10:
                        assert pairs[rank-1]==(float(r["score"]),keys[i])
                assert float(r["rr"])==(1/rank if valid else 0)
                rows.append(dict(rank=rank,rr=float(r["rr"]),ties=int(r["ties"]),
                                 higher=int(r["higher"]) if valid else None))
        assert len(rows)==len(keys)
        for name,value in metrics(rows).items():
            assert np.isclose(value,float(row[name]),atol=1e-12,rtol=0)
    print(f"Verified {len(summary)} conditions, {len(summary)*len(keys)} rankings")


if __name__=="__main__":
    verify()
