import ast,inspect
from pathlib import Path
import numpy as np
from shapely.geometry import box
from metadrive_parallel.env.transitor import EnvTransitor
root=Path('../../..')
t=EnvTransitor(None,15,.1,10,3)
visits=[]
original=t._inside
def inside(p,q):
 visits.append(tuple(q)); return original(p,q)
t._inside=inside
print('clearance signature',inspect.signature(t._clearance))
print('clearance on 3.5m lane',t._clearance(np.array([0.,0.]),0.,box(-10,-1.75,10,1.75),1.75))
print('first tested lateral distance',visits[0][1])
s=ast.parse((root/'examples/metadrive-parallel/experiments/ct-br/trainer.py').read_text())
train=next(x for x in ast.walk(s) if isinstance(x,ast.FunctionDef) and x.name=='train')
assigned={n.id for n in ast.walk(train) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
for n in ast.walk(train):
 if isinstance(n,ast.Delete):
  missing=[a.id for a in n.targets if isinstance(a,ast.Name) and a.id not in assigned]
  print('cleanup names with no assignment',missing)
  local={a.id:None for a in n.targets if isinstance(a,ast.Name) and a.id in assigned}
  try:exec(compile(ast.Module(body=[n],type_ignores=[]),'cleanup','exec'),{},local)
  except NameError as e:print('cleanup execution',type(e).__name__,str(e))
for folder in ('diffmpc_cbf_cp','metadrive_parallel'):
 for f in Path(folder).rglob('*.py'):compile(f.read_text(),str(f),'exec')
print('Python syntax compilation passed')
