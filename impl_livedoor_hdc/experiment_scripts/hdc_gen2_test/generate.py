import sys
from pathlib import Path
import json, math, statistics, time, csv
import numpy as np
from tensorflow import keras
import sentencepiece as sp
from libs import model as m
dim=int(sys.argv[1]);out=Path(f'hdc_{dim}/eos_6452');out.mkdir(exist_ok=True)
p=out.parent
limit=math.ceil(6144*1.05)
seed=20261222
rng=np.random.default_rng(seed)
codec=sp.SentencePieceProcessor(model_file=str(p/'SR1000/tokenizer.model'))
ids=m.encode_context(codec,'')
assert ids==[codec.bos_id()]*32
net=keras.models.load_model(p/'SR2000/model.keras',compile=False)
epochs=len(json.loads((p/'SR2000/metadata.json').read_text())['history'])
with np.load(p/'SR1100/basis.npz') as b:
 vectors=b['vectors']
 assert vectors.shape==(24576,dim) and int(b['bos'])==ids[0] and int(b['eos'])==codec.eos_id()
 contexts=[m.Context(vectors,ids,str(b['weight']),int(b['hdc_context_length'])) for _ in range(100)]
seq=[[] for _ in contexts]
active=list(range(100))
start=time.monotonic()
for step in range(limit):
 if not active: break
 probs=net(np.stack([contexts[i].row() for i in active]),training=False).numpy()
 remaining=[]
 for i,pr in zip(active,probs):
  token=int(rng.choice(len(pr),p=m._sample_weights(pr,2.0)))
  if token==codec.eos_id(): continue
  seq[i].append(token)
  contexts[i].add(token)
  remaining.append(i)
 active=remaining
 if step%250==0:print(step,len(active),round(time.monotonic()-start,1),flush=True)
docs=json.loads((p/'SR1000/tokens.json').read_text())['documents']
train={tuple(v[32:-1]) for v in docs.values()}
texts=[]; samples=[]; bodies=[]
for i,tokens in enumerate(seq):
 eos=i not in active
 label=f'SAMPLE{i+1}' if eos else f'SAMPLE {i+1}(no eos)'
 body=codec.decode([codec.piece_to_id('<n>'),*tokens])[3:].replace('<n>','\n')
 bodies.append(body)
 texts.append(f'{label}: {body}')
 samples.append(dict(sample=i+1,generated_tokens=len(tokens),stop_reason='eos' if eos else 'max_tokens',training_match=eos and tuple(tokens) in train))
lengths=list(map(len,seq))
stats=dict(model=str(p/'SR2000/model.keras'),epoch=epochs,hdc_dim=dim,vocab_size=len(codec),prompt='',bos_padding=32,seed=seed,prob_power=2.,generation='batched',max_tokens=limit,num_sample=len(seq),eos=100-len(active),no_eos=len(active),eos_percent=100-len(active),mean_tokens=statistics.mean(lengths),median_tokens=statistics.median(lengths),min_tokens=min(lengths),max_generated_tokens=max(lengths),unique_texts=len(set(bodies)),training_match=sum(s['training_match'] for s in samples))
print(stats)
(out/'metadata.json').write_text(json.dumps(dict(**stats,samples=samples),ensure_ascii=False,indent=2))
(out/'generated.txt').write_text('\n\n'.join(texts))
(out/'token_ids.json').write_text(json.dumps(seq))
with (out/'eos_results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=stats.keys());w.writeheader();w.writerow(stats)
