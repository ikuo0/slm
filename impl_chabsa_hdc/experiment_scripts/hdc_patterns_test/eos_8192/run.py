import json,csv,time,re
from pathlib import Path
from libs import model
import sentencepiece as sp
root=Path(__file__).resolve().parent
model.MAX_TOKENS=8192
with (root/'eos_results.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('hdc_dim,samples,eos,no_eos,eos_percent,mean_tokens,max_generated_tokens,over_1000_eos,training_exact_eos,previous_eos_percent,max_tokens,seed,prob_power,prompt_tokens'.split(','))
 for d in (0,1000,2000,4000,8000):
  name=f'hdc_{d}'
  p=root.parent/name
  out=root/name/'SR8100'
  out.mkdir(parents=True,exist_ok=True)
  paths=[p/'SR2000/model.keras',p/'SR1000/tokenizer.model',p/'SR1100/basis.npz']
  print(name,time.ctime())
  start=time.time()
  stats=model.generate(*paths,out/'generated.txt','',num_sample=100,prob_power=2.,seed=20261222)
  stats['max_tokens']=model.MAX_TOKENS
  (out/'metadata.json').write_text(json.dumps(dict(inputs=list(map(str,paths)),stats=stats,seconds=time.time()-start),indent=2))
  a=stats['samples']
  prev=json.loads((p/'SR8100/metadata.json').read_text())['stats']['samples']
  text=(out/'generated.txt').read_text()
  samples=re.split(r'^SAMPLE ?\d+(?:\(no eos\))?: ',text,flags=re.M)[1:]
  assert len(a)==len(samples)==100 and stats['prompt_tokens']==0
  codec=sp.SentencePieceProcessor(model_file=str(paths[1]))
  docs=json.loads((p/'SR1000/tokens.json').read_text())['documents']
  train={codec.decode([codec.piece_to_id('<n>'),*v[32:-1]])[3:].replace('<n>','\n') for v in docs.values()}
  n=sum(x['stop_reason']=='eos' for x in a)
  assert n==len(re.findall(r'^SAMPLE\d+: ',text,re.M))
  assert all(x['total_tokens']==8192 for x in a if x['stop_reason']!='eos')
  row=[d,len(a),n,100-n,n,sum(x['total_tokens'] for x in a)/100,max(x['total_tokens'] for x in a),sum(x['stop_reason']=='eos' and x['total_tokens']>=1000 for x in a),sum(x['stop_reason']=='eos' and s.removesuffix('\n\n') in train for x,s in zip(a,samples)),sum(x['stop_reason']=='eos' for x in prev),8192,20261222,2.,0]
  w.writerow(row);f.flush();print(row)
