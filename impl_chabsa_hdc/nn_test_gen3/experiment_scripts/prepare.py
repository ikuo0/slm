from pathlib import Path
import json,shutil
src=Path('../../nn_test_gen2/_data/E').resolve()
dst=Path('E').resolve()
dst.mkdir()
for stage in ['SR0000','SR1000','SR1100','SR2000']:
 shutil.copytree(src/stage,dst/stage)
for p in dst.glob('SR*/*.json'):
 if p.name in ('context.json','metadata.json'):
  p.write_text(p.read_text().replace(str(src),str(dst)))
p=dst/'SR2000/metadata.json'
s=json.loads(p.read_text())
assert len(s['history'])==200 and all(Path(f).is_relative_to(dst) for f in s['training_paths'])
s.update(epochs=1000,patience=1000)
p.write_text(json.dumps(s,indent=2))
shutil.copyfile(src.with_suffix('.log'),'E.log')
