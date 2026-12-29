from pathlib import Path
import json,time,statistics,re
from libs import model as m
import numpy as np
import sentencepiece as sp
from tensorflow import keras
out=Path(__file__).resolve().parent
base=Path('/workspaces/slm/impl_chabsa_hdc/_data/hdc_patterns_test/hdc_4000')
start=time.time()
prompt="当社の売上高は"
seed=20261222
rng=np.random.default_rng(seed)
codec=sp.SentencePieceProcessor(model_file=str(base/'SR1000/tokenizer.model'))
ids=m.encode_context(codec,prompt)
n=len(ids)-m.WINDOW
model=keras.models.load_model(base/'SR2000/model.keras',compile=False)
epochs=len(json.loads((base/'SR2000/metadata.json').read_text())['history'])
basis=np.load(base/'SR1100/basis.npz')
assert int(basis['bos'])==codec.bos_id()
vectors=basis['vectors']
contexts=[m.Context(vectors,ids[:m.WINDOW],str(basis['weight']),int(basis['hdc_context_length'])) for _ in range(100)]
for ctx in contexts:
 for token in ids[m.WINDOW:]:ctx.add(token)
seq=[[] for _ in contexts]
active=list(range(100))
for step in range(m.MAX_TOKENS-n):
 if not active: break
 probs=model(np.stack([contexts[i].row() for i in active]),training=False).numpy()
 remaining=[]
 for i,p in zip(active,probs):
  token=int(rng.choice(len(p),p=m._sample_weights(p,2.0)))
  if token==codec.eos_id():continue
  seq[i].append(token)
  contexts[i].add(token)
  remaining.append(i)
 active=remaining
 if step%200==0:print(step,len(active),flush=True)
texts=[]
samples=[]
for i,tokens in enumerate(seq):
 label=f'SAMPLE {i+1}(no eos)' if i in active else f'SAMPLE{i+1}'
 suffix=codec.decode([codec.piece_to_id('<n>'),*tokens])[3:].replace('<n>','\n')
 texts.append(f'{label}: {prompt}{suffix}')
 samples.append(dict(sample=i+1,generated_tokens=len(tokens),total_tokens=n+len(tokens),stop_reason='max_tokens' if i in active else 'eos'))
(out/'generated.txt').write_text('\n\n'.join(texts))
stats=dict(hdc_dim=vectors.shape[1],hdc_context_length=int(basis['hdc_context_length']),prompt=prompt,prompt_tokens=n,seed=seed,epochs=epochs,prob_power=2.0,num_sample=100,max_tokens=m.MAX_TOKENS,eos=100-len(active),no_eos=len(active),mean_total_tokens=statistics.mean(s['total_tokens'] for s in samples),seconds=time.time()-start)
print(stats)
(out/'metadata.json').write_text(json.dumps(dict(**stats,samples=samples),ensure_ascii=False,indent=2))
(out/'token_ids.json').write_text(json.dumps(seq))
