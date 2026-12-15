from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
import re
root=Path('../..').resolve()
pairs={'diffmpc_cbf_cp':'src/diffmpc_cbf', 'metadrive_parallel':'examples/metadrive-parallel'}
with TemporaryDirectory(dir='runs') as work:
    out=Path(work)
    for name in ('old','new'):
        for folder,target in pairs.items():
            for path in Path(folder).rglob('*.py'):
                rel=Path(target)/path.relative_to(folder)
                if str(rel).endswith('_versions/system.py'): continue
                if name=='old':
                    if not (root/rel).exists(): continue
                    data=(root/rel).read_text()
                else:
                    data=path.read_text().replace('from diffmpc_cbf_cp','from diffmpc_cbf')
                    if folder=='metadrive_parallel' and path.parent==Path(folder): data=re.sub(r'^from \.(env|trainer|system|transitor|net)\b',r'from \1',data,flags=re.M)
                (out/name/rel).parent.mkdir(parents=True,exist_ok=True)
                (out/name/rel).write_text(data)
    r=run(['git','diff','--no-index','--','old','new'],capture_output=True,cwd=work,text=True)
    assert r.returncode==1, r.stderr
    Path('training.patch').write_text(re.sub(r'([ab])/(old|new)/',r'\1/',r.stdout))
