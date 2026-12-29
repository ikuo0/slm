from pathlib import Path
import csv,json,statistics,random,re
rows=[];blind=[]
def read(c,n):return json.loads(Path(f'{c}/SR{n}/metadata.json').read_text())
for c in 'ABCDEFGH':
 if not Path(f'{c}/SR8000/metadata.json').exists():continue
 s=read(c,2000);h=s['history'];z=s['epoch0']
 a=[v['accuracy'] for v in h];l=[v['loss'] for v in h]
 assert len(h)==200 or s['stale']>=30
 assert s['samples']==198923 and s['batch_size']==4096
 def first(p):return next((i for i,v in enumerate(a,1) if v>=p),None)
 peak=a.index(max(a))
 drop=[max(a[:i+1])-v for i,v in enumerate(a)]
 events=[];active=False
 if first(.99):
  for i in range(first(.99)-1,len(a)):
   if drop[i]>=.01 and not active:events.append([i+1,None]);active=True
   elif active and drop[i]<.01:events[-1][-1]=i+1;active=False
 row=dict(case=c,epoch0_acc=z['accuracy'],epoch0_loss=z['loss'],ep90=first(.9),ep95=first(.95),ep99=first(.99),best_acc=max(a),best_epoch=peak+1,min_loss=min(l),min_loss_epoch=l.index(min(l))+1,acc100=a[99] if len(a)>=100 else None,loss100=l[99] if len(l)>=100 else None,epochs=len(a),final_acc=a[-1],final_loss=l[-1],max_drop=max(drop),drop_epoch=drop.index(max(drop))+1,min_after_peak=min(a[peak+1:],default=None),std20=statistics.pstdev(a[-20:]),drops=len(events) if first(.99) else None,drop_start_recovery=events,train_s=s['seconds'],total_s=read(c,8000)['seconds'])
 if Path(f'{c}/SR8100/metadata.json').exists():
  g=read(c,8100)['stats'];samples=g['samples']
  assert (g['prompt_tokens'],g['num_sample'],g['seed'],g['prob_power'])==(0,10,20261222,1.0)
  texts=re.split(r'^SAMPLE ?\d+(?:\(no eos\))?: ',Path(f'{c}/SR8100/generated.txt').read_text(),flags=re.M)[1:]
  assert len(texts)==len(samples)==10
  blind.extend((c,i,t.strip(),m['generated_tokens'],m['stop_reason']) for i,(t,m) in enumerate(zip(texts,samples),1))
  row.update(eos=sum(m['stop_reason']=='eos' for m in samples),avg_tokens=statistics.mean(m['generated_tokens'] for m in samples))
 rows.append(row)
 print(c,len(h),round(a[-1]*100,3),first(.99),events)
if rows:
 with open('summary.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if len(blind)==80:
 random.Random(42).shuffle(blind)
 Path('blind.json').write_text(json.dumps(blind,ensure_ascii=False))
