from pathlib import Path
from difflib import unified_diff
import hashlib
rel=Path('examples/metadrive-parallel/experiments/ct-br-mle')
patch=[]
for name in ['main.py','trainer.py']:
    path=rel/name
    old=(Path('../../..')/path).read_text()
    new=(Path('mle')/name).read_text().replace('from diffmpc_cbf_cp','from diffmpc_cbf')
    for mod in ['env','system','trainer']:new=new.replace('from .'+mod+' import','from '+mod+' import')
    if name=='main.py':new=new.replace('import sys\n','import sys\n'+"sys.path.append('examples/metadrive-parallel')\nsys.path.append('examples/metadrive-parallel/experiments/ct-br-mle')\n")
    Path('before').mkdir(exist_ok=True)
    (Path('before')/name).write_text(old)
    patch.extend(unified_diff(old.splitlines(True),new.splitlines(True),'a/'+str(path),'b/'+str(path)))
Path('train.patch').write_text(''.join(patch))
