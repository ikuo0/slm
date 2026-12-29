import json,csv,statistics,re
from pathlib import Path
from collections import Counter
import sentencepiece as sp
import numpy as np

def read(p):return json.loads(p.read_text())
def save(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
base=Path('N512/SR1000/tokens.json')
train=[v[32:-1] for v in read(base)['documents'].values()]
prefix={}
for v in train:prefix.setdefault(tuple(v[:16]),[]).append(v)
summ=[]
for width in [512,1024]:
 dim=0
 p=Path(f'N{width}');out=p/'eos_6452'
 if not (out/'eos_results.csv').exists():continue
 assert (p/'SR1000/tokens.json').read_bytes()==base.read_bytes()
 s=read(p/'SR2000/metadata.json');h=s['history']
 assert s['samples']==4519023 and s['hidden_layers']==[dict(units=width,activation='relu')]*2 and s['batch_size']==4096
 assert s['learn_options']==dict(layer_normalization=False,dropout=0.0,initializer='orthogonal',elm=False)
 assert s['training_runs'][0]['mixed_precision'] and (len(h)==30 or s['stale']>=10)
 assert read(p/'SR1100/metadata.json')['stats']['hdc_dim']==dim
 m=read(out/'metadata.json')
 seq=read(out/'token_ids.json')
 codec=sp.SentencePieceProcessor(model_file=str(p/'SR1000/tokenizer.model'))
 assert len(seq)==len(m['samples'])==100 and m['epoch']==len(h) and m['hdc_dim']==dim
 assert m['seed']==20261222 and m['prob_power']==2 and m['bos_padding']==32 and m['max_tokens']==6452
 rows=[]
 for i,(ids,r) in enumerate(zip(seq,m['samples']),1):
  text=codec.decode([codec.piece_to_id('<n>'),*ids])[3:].replace('<n>','\n')
  lines=[l.strip() for l in text.splitlines() if l.strip()]
  k=next((j for j,line in enumerate(lines) if re.match(r'^[■●◆・【(\s]*関連(?:記事|リンク)',line)),len(lines))
  a=list(map(len,lines[:k])); marker=k<len(lines)
  matches=prefix.get(tuple(ids[:16]),[]) if len(ids)>=16 else train
  lead=max((next((j for j,(x,y) in enumerate(zip(ids,v)) if x!=y),min(len(ids),len(v))) for v in matches),default=0)
  repeated=Counter(tuple(ids[j:j+12]) for j in range(len(ids)-11))
  rows.append(dict(sample=i,tokens=len(ids),eos=int(r['stop_reason']=='eos'),exact=int(r['training_match']),prefix_only=int(0<len(ids)==lead and not r['training_match']),prefix100=int(lead>=100),marker=int(marker),short=int(marker and bool(a) and max(a)<=60),five=int(len(a)>=5 and max(a[:5])<=60),long=int(sum(v>=80 for v in a[1:])>=2),phrase=int(text.count('と呼ばれる')>=5),repeat12=int(max(repeated.values(),default=0)>=5),body=sum(a[1:]),title=lines[0][:80] if lines else ''))
 save(out/'review.csv',rows)
 save(p/'history.csv',[dict(epoch=j,**r) for j,r in enumerate(h,1)])
 result=dict(width=width,dim=dim,epochs=len(h),acc=h[-1]['accuracy'],loss=h[-1]['loss'],best=max(v['accuracy'] for v in h),time_s=read(p/'SR8000/metadata.json')['seconds'],mean=m['mean_tokens'],median=m['median_tokens'],body_median=statistics.median(v['body'] for v in rows))
 result.update({k:sum(r[k] for r in rows) for k in list(rows[0])[2:-2]})
 print(result)
 summ.append(result)
save(Path('summary.csv'),summ)
