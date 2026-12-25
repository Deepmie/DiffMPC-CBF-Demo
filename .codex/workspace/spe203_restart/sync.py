from pathlib import Path
import re,hashlib
root=Path('../../..')
manifest=[]
for source,target in [('src/diffmpc_cbf','diffmpc_cbf_cp'),('examples/metadrive-parallel/experiments/ct-br-spe','drive')]:
 for f in sorted((root/source).rglob('*.py')):
  rel=f.relative_to(root/source)
  if '_versions' in rel.parts:continue
  p=Path(target)/rel
  p.parent.mkdir(exist_ok=True,parents=True)
  s=f.read_text().replace('from diffmpc_cbf','from diffmpc_cbf_cp')
  for name in ['net','env','system','trainer']:s=s.replace(f'from {name} import',f'from .{name} import')
  s=re.sub(r'(?m)^sys.path.append.*\n','',s)
  if p.name=='worker.py':
   ref=Path('../spe203_oracle/drive/env/worker.py').read_text()
   s='import os\n'+s.replace('def env_worker(',ref[ref.index('def _snapshot'):ref.index('def env_worker(')]+'def env_worker(')
   s=s.replace('                obs, reward, terminated, truncated, info = env.step(action)\n',ref[ref.index('                trace ='):ref.index("                buffers['_obses']",ref.index('                trace ='))])
  p.write_text(s)
  manifest.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f))
Path('inputs.sha256').write_text('\n'.join(manifest)+'\n')
Path('drive/unscaled.py').write_text(Path('drive/system.py').read_text().replace('circ = math.sqrt(2)','circ = 1.0'))
