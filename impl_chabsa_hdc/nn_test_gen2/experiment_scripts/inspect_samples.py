import json,collections,re
import sentencepiece as sp
c=sp.SentencePieceProcessor(model_file='A/SR1000/tokenizer.model')
docs=json.load(open('A/SR1000/tokens.json'))['documents']
train=[c.decode(v[32:-1]).replace('<n>','\n') for v in docs.values()]
known=set(w[i:i+4] for w in train for i in range(len(w)-3))
for i,(_,_,s,n,r) in enumerate(json.load(open('blind.json')),1):
 miss=[int(s[j:j+4] not in known) for j in range(len(s)-3)]
 j=max(range(len(miss)),key=lambda k:sum(miss[k:k+35]))
 lines=s.splitlines()
 repeat=max((s.count(s[k:k+24]) for k in range(len(s)-23)),default=0)
 print(i,round(sum(miss)/len(miss)*100),repeat,s[max(j-4,0):j+42].replace('\n','/'), ('/'.join(lines[:2])[-45:] if len(lines)>1 else ''))
import csv
with open('matches.csv','w') as out:
 w=csv.writer(out)
 for i,(_,_,s,n,r) in enumerate(json.load(open('blind.json')),1):
  exact=any(s==v.strip() for v in train)
  prefix=any(v.strip().startswith(s) for v in train)
  if exact or prefix:print(i,exact,prefix)
  w.writerow([i,exact,prefix])
