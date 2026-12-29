from pathlib import Path
import re, statistics
for name in ('hdc_1000','hdc_8000'):
 f=Path('..')/name/'eos_6452/generated.txt'
 if not f.exists():continue
 docs=re.split(r'^SAMPLE ?\d+(?:\(no eos\))?: ',f.read_text(),flags=re.M)[1:]
 assert len(docs)==100
 lengths=[];long=[];short=[];markers=[]
 five=[]; repeats=[]
 for i,doc in enumerate(docs,1):
  lines=[s.strip() for s in doc.splitlines() if s.strip()]
  k=next((j for j,s in enumerate(lines) if re.match(r'^[■●◆・【(\s]*関連(?:記事|リンク)',s)),len(lines))
  if k<len(lines):markers.append(i)
  a=list(map(len,lines[:k]))
  if len(a)>=5 and max(a[:5])<=60:five.append(i)
  if doc.count("と呼ばれる")>=5:repeats.append(i)
  lengths.append(sum(a[1:]))
  if sum(x>=80 for x in a[1:])>=2:long.append(i)
  if k<len(lines) and a and max(a)<=60:short.append(i)
 print(name,'median',statistics.median(lengths),'markers',len(markers),'short',len(short),short,'long',len(long),long)
 print('five',len(five),five,'repeats',len(repeats),repeats)
