import os,sys,re,shlex,time,subprocess,json
from pathlib import Path
os.environ['PYTHONPATH']=str(Path('../../src').resolve())
os.environ['PYTHONUNBUFFERED']='1'
blocks=re.findall(r'```bash\n(.*?)\n```',Path('../../hdc_gen2_test.md').read_text(),re.S)
assert len(blocks)==5
for dim,cli in zip([0,1000,2000,4000,8000],blocks):
 folder=Path(f'hdc_{dim}')
 if dim==0:
  while Path('/proc/577885').exists() and not (folder/'SR8000/metadata.json').exists():time.sleep(20)
 if dim and not (folder/'SR8000/metadata.json').exists():
  args=shlex.split(cli.replace(chr(92)+'\n','').replace('$PWD',str(Path('../../..').resolve())))[2:]
  assert args[-1]==str(folder.resolve()) and int(args[args.index('--hdc-dim')+1])==dim
  if (folder/'SR2000/metadata.json').exists():args.append('--resume')
  with open(str(folder)+'.log','a') as log:
   subprocess.run([sys.executable,'packed.py',*args],stdout=log,stderr=subprocess.STDOUT,check=True)
 s=json.loads((folder/'SR2000/metadata.json').read_text())
 assert len(s['history'])==100 or s['stale']>=10
 assert s['batch_size']==4096 and s['learn_options']['initializer']=='orthogonal'
 assert [v['units'] for v in s['hidden_layers']]==[1024,1024]
 print(dim,len(s['history']),s['history'][-1],flush=True)
 out=folder/'eos_6452';out.mkdir(exist_ok=True)
 if not (out/'eos_results.csv').exists():
  with (out/'run.log').open('w') as log:
   subprocess.run([sys.executable,'generate.py',str(dim)],stdout=log,stderr=subprocess.STDOUT,check=True)
 print(dim,'generated',flush=True)
