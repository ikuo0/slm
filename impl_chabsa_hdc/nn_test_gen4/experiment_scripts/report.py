from summarize import *
import math
assert len(summ)==6
fig=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 1200"><rect width="1100" height="1200" fill="white"/><g font-family="sans-serif" font-size="14" fill="#1c3449">']
def text(x,y,t):fig.append(f'<text x="{x}" y="{y}">{t}</text>')
def line(pts,col,w=1):
 fig.append('<polyline stroke="'+col+'" fill="none" stroke-width="'+str(w)+'" points="'+' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)+'"/>')
for chart in range(2):
 top=chart*595
 text(14,top+25,['Training accuracy (%)','Cross-entropy loss (log scale)'][chart])
 for i,(c,(a,d,l)) in enumerate(tracks.items()):
  y=top+45+i*88
  text(16,y+38,c)
  for x in range(0,1001,200):
   line([(97+x*.97,y),(97+x*.97,y+70)],'#d5dee4')
   if i==5:text(85+x*.97,y+91,x)
  def Y(v):return y+70*(1-v/100) if not chart else y+70*(1+math.log10(v/10)/4)
  for v in ([0,50,100] if not chart else [.001,.1,10]):
   line([(97,Y(v)),(1067,Y(v))],'#d5dee4');text(40,Y(v)+4,v)
  line([(97+k*.97,Y(v)) for k,v in enumerate(l if chart else a,1)],'#136375',1.4)
text(520,1188,'Epoch')
fig.append('</g></svg>')
Path('../history.svg').write_text('\n'.join(fig))
fig=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 755"><rect width="1100" height="755" fill="white"/><g font-family="sans-serif" font-size="14" fill="#1c3449">']
text(15,24,'Accuracy drawdown (percentage points, log1p scale)    /    201–1000 epochs')
for i,(c,(a,d,l)) in enumerate(tracks.items()):
 y=45+i*112
 text(12,y+40,c)
 for k in range(200,1001,100):
  x=85+1.21*(k-200)
  line([(x,y),(x,y+90)],'#d5dee4')
  if i==5:text(x-10,y+112,k)
 def Y(v):return y+90-90*math.log1p(10*v)/math.log1p(210)
 for v in (0,.5,2,20):
  line([(85,Y(v)),(1053,Y(v))],'#d5dee4');text(42,Y(v)+4,v)
 line([(85+1.21*(k-200),Y(v)) for k,v in enumerate(d[200:],201)],'#166887',1.4)
 for r in all_ev:
  if r['case']==c and r['threshold']==.5 and r['trough']>200:
   fig.append(f'<circle cx="{85+1.21*(r["trough"]-200)}" cy="{Y(r["drop"])}" r="2.7" fill="#c75225"/>')
fig.append('</g></svg>')
Path('../drawdown.svg').write_text('\n'.join(fig))
window=min(1001-s['ep99'] for s in summ)
stats=[]
for s in summ:
 c=s['case'];p=Path(c);start=s['ep99']
 with open(p/'history.csv') as f:rs=list(csv.DictReader(f))
 with open(p/'correlation.csv') as f:auto=list(csv.DictReader(f))
 ev=[r for r in all_ev if r['case']==c and r['threshold']==.5]
 result=dict(case=c,window=window,same_window_count=sum(r['start']<start+window for r in ev),within2=sum(bool(r['skip_near']) for r in ev))
 for key in ['early','late']:
  z=max(auto,key=lambda r:float(r[key]))
  result[key]=z['lag'];result[key+'_corr']=z[key]
 for name in ['grad','m','v','relative']:
  for layer in ('dense','dense_1','dense_2'):
   k=layer+'_'+name
   for off in [-5,-2,0,5]:
    vals=[float(rs[e['trough']+off-1][k]) for e in ev if 1<=e['trough']+off<=1000]
    result[k+str(off)]=st.median(vals) if vals else None
 stats.append(result)
 print(c,*list(result.values())[1:8],*[round(result['dense_2_relative'+str(o)]*1e5,1) if ev else None for o in [-5,-2,0,5]])
save('comparison.csv',stats)
