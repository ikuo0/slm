import csv,json,statistics
from pathlib import Path
def data(p):return json.loads(Path(p).read_text())
def save(name,rows):
 with open(name,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
s=data('E/SR2000/metadata.json')
h=s['history']
assert h[:200]==data('../../nn_test_gen2/_data/E/SR2000/metadata.json')['history']
a=[v['accuracy']*100 for v in h];l=[v['loss'] for v in h]
first=next(i for i,v in enumerate(a) if v>=99)
drop=[max(a[:i+1])-v for i,v in enumerate(a)]
def events(t):
 ev=[];i=first
 while i<len(a):
  if drop[i]<t:i+=1;continue
  start=i
  while i<len(a) and drop[i]>=t:i+=1
  k=min(range(start,i),key=a.__getitem__)
  ev.append(dict(start=start+1,trough=k+1,accuracy_pct=a[k],drop_pp=drop[k],loss=l[k],recovery=i+1 if i<len(a) else None,duration=i-start if i<len(a) else None,interval=start+1-ev[-1]['start'] if ev else None))
 return ev
for t in (.5,1,2):
 e=events(t);g=[r['interval'] for r in e[1:]]
 print(len(h),t,len(e),g,statistics.mean(g) if g else None)
e=events(1)
save('history.csv',[dict(epoch=i+1,accuracy_pct=v,loss=l[i],drop_pp=drop[i]) for i,v in enumerate(a)])
if e:save('events.csv',e)
else:Path('events.csv').write_text('start,trough,accuracy_pct,drop_pp,loss,recovery,duration,interval\n')
r=dict(case='E',epochs=len(h),ep99=first+1,final_acc=a[-1]/100,final_loss=l[-1],best_acc=max(a)/100,best_epoch=a.index(max(a))+1,min_loss=min(l),min_loss_epoch=l.index(min(l))+1,max_drop_pp=max(drop),drop_epoch=drop.index(max(drop))+1,std20_pp=statistics.pstdev(a[-20:]),events=len(e),resume_s=s.get('seconds'))
if Path('E/SR8100/metadata.json').exists():
 m=data('E/SR8100/metadata.json')['stats']
 assert (m['num_sample'],m['prompt_tokens'],m['seed'],m['prob_power'])==(10,0,20261222,1.0)
 r.update(eos=sum(v['stop_reason']=='eos' for v in m['samples']),avg_tokens=statistics.mean(v['generated_tokens'] for v in m['samples']))
save('summary.csv',[r])
print(r)
e=events(.5)
if e:save('events_05.csv',e)
if len(h)==1000:
 print([v['start'] for v in e])
 svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 300"><rect width="960" height="300" fill="white"/><g font-family="sans-serif" font-size="14" fill="#233b51"><text x="62" y="24" font-weight="bold">E    /    Training accuracy (%)    ·    Epochs 201–1000</text>']
 def X(i):return 65+(i-200)*1.07
 def Y(v):return 40+(100-v)*70
 for v in range(97,101):
  svg.append(f'<path d="M65 {Y(v)}h856" stroke="#d1dbe5"/><text x="23" y="{Y(v)+5}">{v}</text>')
 for i in range(200,1001,100):svg.append(f'<text x="{X(i)}" y="277" text-anchor="middle">{i}</text>')
 pts=' '.join(f'{X(i):.1f},{Y(a[i-1]):.2f}' for i in range(201,1001))
 svg.append(f'<polyline points="{pts}" stroke="#176580" stroke-width="1.7" fill="none"/>')
 for v in e:
  i=v['trough']
  svg.append(f'<circle cx="{X(i)}" cy="{Y(a[i-1])}" r="3" fill="#dc5726"/>')
 Path('../accuracy.svg').write_text('\n'.join(svg+['</g></svg>']))
