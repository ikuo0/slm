"""V04 Clean control: keep the selected vocabulary, ignore slot order and PCE."""
from common import DF,ROOT,SLOTS,SRC,METHODS,read,np,write_csv
from engine import counts,search,metrics
import json


def diagnostic():
    keys=json.loads((DF/"splits/keys.json").read_text())
    n=len(np.load(SRC/"A05.table.npy"))
    parts=[np.load(SLOTS/f"Clean-{p}.npy",mmap_mode="r") for p in ("half","tail")]
    rows=[]
    for method in ("R02","R08"):
        mats=[]
        for part in parts:
            a=part[METHODS.index(method)]
            mat=counts([row[row>=0] for row in a],n)
            assert (mat.data==1).all()
            mats.append(mat)
        row=dict(method=method,**metrics(list(search(*mats,keys))))
        rows.append(row)
        print(row,flush=True)
    write_csv(ROOT/"binary_control.csv",rows)


if __name__=="__main__":
    diagnostic()
