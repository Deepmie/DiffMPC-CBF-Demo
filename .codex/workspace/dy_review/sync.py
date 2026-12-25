from pathlib import Path
import re,hashlib
root=Path('../../..')
manifest=[]
for source,target in [('src/diffmpc_cbf','diffmpc_cbf_cp'),('examples/metadrive-parallel/experiments/dy-ctbr-mle','dy')]:
 for f in sorted((root/source).rglob('*.py')):
  rel=f.relative_to(root/source)
  if '_versions' in rel.parts:continue
  p=Path(target)/rel
  p.parent.mkdir(exist_ok=True,parents=True)
  s=f.read_text().replace('from diffmpc_cbf','from diffmpc_cbf_cp')
  for name in ['net','env','system','trainer','predy']:s=s.replace(f'from {name} import',f'from .{name} import')
  s=re.sub(r'(?m)^sys.path.append.*\n','',s)
  if "predy" in rel.parts:s=s.replace("from .env","from ..env").replace("from .system","from ..system")
  p.write_text(s)
  manifest.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f))
Path('inputs.sha256').write_text('\n'.join(manifest)+'\n')
