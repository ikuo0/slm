import numpy as np,json,time
from libs.features import Context
from pathlib import Path
t=time.time()
d=json.loads(Path('SR1000/tokens.json').read_text())
v=np.random.default_rng(42).integers(0,2,(24576,8000),dtype=np.int8)*2-1
np.savez('SR1100/basis.npz',vectors=v,bos=d['bos'],eos=d['eos'],weight='inverse',hdc_dim=8000,hdc_context_length=1000)
y=np.load('SR1100/y.npy')
h=np.lib.format.open_memmap('SR1100/hdc.npy','w+',dtype=np.int8,shape=(len(y),8000))
offset=0
for i,ids in enumerate(d['documents'].values()):
 ctx=Context(v,ids[:32],'inverse',1000)
 assert np.array_equal(y[offset:offset+len(ids)-32],ids[32:])
 for j,token in enumerate(ids[32:]):
  h[offset]=np.sign(ctx.state)
  if j in (0,32,1000,1001):assert np.array_equal(ctx.row()[24576:],h[offset])
  ctx.add(token)
  offset+=1
 if i%1000==0:print(i,offset)
assert offset==len(y)
h.flush()
Path('SR1100/metadata.json').write_text(json.dumps(dict(stats=dict(samples=offset,dimensions=32576,hdc_dim=8000,hdc_context_length=1000,weight='inverse',seed=42),seconds=time.time()-t),indent=2))
print('complete',offset)
