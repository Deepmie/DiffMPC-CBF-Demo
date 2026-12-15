from pathlib import Path
import re,subprocess,tempfile
targets={'diffmpc_cbf_cp/diffmpc_cbf_parallel.py':'src/diffmpc_cbf/diffmpc_cbf_parallel.py'}
for name in ('main','trainer','system'):
 targets[f'metadrive_parallel/{name}.py']=f'examples/metadrive-parallel/{name}.py'
for variant,name in [('recommended','recommended'),('heading','heading-only'),('analytic','analytic-only')]:
 with tempfile.TemporaryDirectory(dir='.') as d:
  for local,remote in targets.items():
   src=Path('../../..',remote).read_text()
   def revert(s):
    return re.sub(r'^from \.(env|trainer|net|system)\b',r'from \1',s.replace('from diffmpc_cbf_cp','from diffmpc_cbf'),flags=re.M) if local.startswith('metadrive_parallel') else s
   assert revert(Path('current',local).read_text())==src
   for directory,data in [('old',src),('new',revert(Path(variant,local).read_text()))]:
    path=Path(d,directory,remote)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(data)
  r=subprocess.run(['git','diff','--no-index','--','old','new'],text=True,capture_output=True,cwd=d)
  assert r.returncode==1
  path=Path(name+'.patch').resolve()
  path.write_text(re.sub(r'([ab])/(old|new)/',r'\1/',r.stdout))
  subprocess.run(['git','apply','--check','--whitespace=error',str(path)],cwd='../../..',check=True)
