import json
from pathlib import Path
import torch
from audit_sqp import make

torch.set_num_threads(1)
rows=[]
for distance in [30.,1e3,1e5]:
    m,x,p=make(T=5); p=m._preprocess_params(p); p['barrier']['pvc'][0][:,:,2,0]=distance
    with torch.no_grad():
        m._reconstruct(x,p); m._qp_regs=m._ones(m._bsz)*m._qp_reg_init
        try:
            d,y,l=m._solve_qp_subproblem(m._zeta,x,p)
            stat=(torch.einsum('bij,bj->bi',m._Qv,d)+m._qp_regs[:,None]*d+m._pv+torch.einsum('bij,bi->bj',m._Av,y)+torch.einsum('bij,bi->bj',m._Gv,l)).abs().max().item()
            row={'distance':distance,'ok':True,'qp_stat':stat}
        except Exception as e: row={'distance':distance,'ok':False,'error':str(e)}
        rows.append(row); print(json.dumps(row),flush=True)
(Path(__file__).parent/'audit_qp_stress.json').write_text(json.dumps(rows,indent=2))
