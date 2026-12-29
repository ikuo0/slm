import csv,json,re
from pathlib import Path
import sentencepiece as sp
c=sp.SentencePieceProcessor(model_file='E/SR1000/tokenizer.model')
docs={k:c.decode(v[32:-1]).replace('<n>','\n').strip() for k,v in json.load(open('E/SR1000/tokens.json'))['documents'].items()}
texts=re.split(r'^SAMPLE ?\d+(?:\(no eos\))?: ',Path('E/SR8100/generated.txt').read_text(),flags=re.M)[1:]
samples=json.load(open('E/SR8100/metadata.json'))['stats']['samples']
assert len(texts)==len(samples)==10
with open('review.csv','w') as f:
 w=csv.writer(f);w.writerow(['sample','tokens','stop','exact','prefix_only','training_key'])
 for i,(s,m) in enumerate(zip(texts,samples),1):
  s=s.strip()
  exact=[k for k,v in docs.items() if v==s]
  prefix=[k for k,v in docs.items() if v.startswith(s)]
  w.writerow([i,m['generated_tokens'],m['stop_reason'],int(bool(exact)),int(bool(prefix and not exact)),' '.join(exact or prefix)])
