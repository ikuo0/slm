import csv,json
from pathlib import Path
a=json.load(open('blind.json'))
good={7,10,14,20,34,40,41,44,51,54,58,70,77,79}
partial={3,5,24,27,29,31,33,36,47,55,59,73}
rep={4,68}
matches=list(csv.reader(open('matches.csv')))
rows=[]
for i,(c,j,s,n,r) in enumerate(a,1):
 _,exact,prefix=matches[i-1]
 rows.append(dict(case=c,sample=j,blind_id=i,tokens=n,stop=r,grammar='概ね自然' if i in good else '一部難' if i in partial else '乱れあり',flow='概ね自然' if i in good else '部分的' if i in partial else '難あり',repeat='目立つ' if i in rep else '抜粋では目立たず',natural=int(i in good),exact=int(exact=='True'),prefix_only=int(exact!=prefix)))
with open('review.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(sorted(rows,key=lambda r:(r['case'],r['sample'])))
for c in 'ABCDEFGH':
 group=[r for r in rows if r['case']==c]
 print(c,[(r['sample'],r['blind_id']) for r in group if r['natural']],sum(r['exact'] for r in group),sum(r['prefix_only'] for r in group),[r['blind_id'] for r in group])
