import csv,json,math,statistics as st
from pathlib import Path
import numpy as np
def save(path,rows):
 with open(path,'w') as f:
  if not rows:return
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(p):return json.loads(p.read_text())
def events(d,a,first,t,updates):
 i=first;ev=[]
 while i<len(a):
  if d[i]<t:i+=1;continue
  start=i
  while i<len(a) and d[i]>=t:i+=1
  k=start+int(np.argmax(d[start:i]))
  ev.append(dict(threshold=t,start=start+1,trough=k+1,acc=a[k],drop=d[k],recovery=i+1 if i<len(a) else None,duration=i-start if i<len(a) else None,interval=start+1-ev[-1]['start'] if ev else None,update_interval=updates[start]-updates[ev[-1]['start']-1] if ev else None))
 return ev
def corr(x,k):
 return np.corrcoef(x[:-k],x[k:])[0,1] if np.ptp(x[:-k]) and np.ptp(x[k:]) else float('nan')
summ=[];detail=[];all_ev=[];tracks={}
for j,c in enumerate('ABCDEF'):
 p=Path(c)
 if not (p/'SR8000/metadata.json').exists():continue
 s=read(p/'SR2000/metadata.json')
 h=s['history'];a=np.array([m['accuracy']*100 for m in h]);l=[m['loss'] for m in h]
 assert len(a)==1000 and s['steps_per_epoch']==49 and s['samples']==198923
 assert s['precision']==('float32' if c=='F' else 'mixed_float16')
 assert s['training_runs'][-1]['mixed_precision']==(c!='F')
 assert np.allclose([s['adam'][k] for k in ('learning_rate','beta_1','beta_2')],[.0005 if c=='B' else .001,0 if c=='E' else .9,{'C':.99,'D':.9995}.get(c,.999)])
 assert (p/'SR1000/tokens.json').read_bytes()==Path('A/SR1000/tokens.json').read_bytes()
 assert (p/'SR2000/model.keras').stat().st_size>0
 with open(p/'SR2000/optimizer_stats.csv') as fh:
  keys=next(csv.reader(fh));v=np.loadtxt(fh,delimiter=',')
 assert v.shape==(49000,len(keys)) and np.array_equal(v[:,0],np.repeat(np.arange(1,1001),49))
 b={k:col.reshape(1000,49) for k,col in zip(keys,v.T)}
 assert np.array_equal(b['updates'].ravel(),np.cumsum(1-b['skipped'].ravel()))
 updates=b['updates'][:,-1];skip=b['skipped'].sum(axis=1);scale=b['scale_after'][:,-1]
 first=next((i for i,x in enumerate(a) if x>=99),1000)
 d=np.maximum.accumulate(a)-a
 tracks[c]=(a,d,l)
 metrics={k:np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=1) for k,x in b.items() if k.startswith('dense')}
 save(p/'history.csv',[dict(epoch=i+1,accuracy=a[i],loss=l[i],drop=d[i],updates=updates[i],skip=skip[i],scale=scale[i],**{k:x[i] for k,x in metrics.items()}) for i in range(1000)])
 auto=[dict(lag=k,full=corr(d[200:],k),early=corr(d[200:600],k),late=corr(d[600:],k)) for k in range(10,151)]
 save(p/'correlation.csv',auto)
 best=max(auto,key=lambda r:r['full'])
 row=dict(case=c,ep99=first+1 if first<1000 else None,final=a[-1],loss=l[-1],maxdrop=max(d),maxdrop99=max(d[first:],default=None),avg100=np.mean(a[-100:]),min100=min(a[-100:]),lag=best['lag'],corr=best['full'],lag48=auto[38]['full'],skips=int(sum(skip)),updates=int(updates[-1]),seconds=s['seconds'])
 for t in [.5,1,2]:
  ev=events(d,a,first,t,updates)
  g=[x['interval'] for x in ev[1:]]
  dur=[x['duration'] for x in ev if x['duration']]
  detail.append(dict(case=c,threshold=t,count=len(ev),rate=len(ev)*100/(1000-first) if first<1000 else None,mean=st.mean(g) if g else None,median=st.median(g) if g else None,min=min(g,default=None),max=max(g,default=None),mean_updates=np.mean([x['update_interval'] for x in ev[1:]]) if g else None,mean_duration=st.mean(dur) if dur else None,unrecovered=len(ev)-len(dur)))
  row['count'+str(t)]=len(ev) if first<1000 else None
  for x in ev:
   k=x['trough']-1
   all_ev.append(dict(case=c,**x,skip_near=sum(skip[max(0,k-2):k+3]),scale_before=scale[k-1],scale_after=scale[k]))
  if t==.5:print(c,'ep99',first+1,'events',len(ev),'gaps',g[:25],'lag',best['lag'],round(best['full'],3),'skips',sum(skip))
 summ.append(row)
save('summary.csv',summ);save('intervals.csv',detail);save('events.csv',all_ev)
