import csv,json
from pathlib import Path
rows=[]
for c in 'ABCDEFGH':
 p=Path(c)
 if not (p/'SR8000/metadata.json').exists(): continue
 s=json.loads((p/'SR2000/metadata.json').read_text())
 h=s['history']
 z=s['epoch0']
 assert z['samples']==s['samples']==198923 and s['batch_size']==4096
 assert s['learn_options']['elm']==(c in 'BDFH')
 assert len(h)==100 or s['stale']>=10
 acc=[e['accuracy'] for e in h]
 row=dict(case=c,initial_acc=z['accuracy'],initial_loss=z['loss'],initial_seconds=z['seconds'],elm_seconds=s.get('elm',{}).get('seconds',0),epoch1_acc=acc[0],epoch95=next((i for i,v in enumerate(acc,1) if v>=.95),None),epoch99=next((i for i,v in enumerate(acc,1) if v>=.99),None),best_epoch=acc.index(max(acc))+1,best_acc=max(acc),epochs=len(h),final_acc=acc[-1],final_loss=h[-1]['loss'],total_seconds=json.loads((p/'SR8000/metadata.json').read_text())['seconds'])
 rows.append(row)
 print(c,*[round(v,5) if isinstance(v,float) else v for v in list(row.values())[1:]])
with open('summary.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
