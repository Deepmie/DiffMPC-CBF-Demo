import json
from pathlib import Path
import torch
from audit_sqp import make

torch.set_num_threads(1)
m,x,p=make(); p=m._preprocess_params(p)
with torch.no_grad():
    m._reconstruct(x,p); m._update_zero_order_term(m._zeta,x,p); m._update_one_order_term(m._zeta,p); m._get2Dview()
    d=torch.randn_like(m._zeta); d[:,-1,m._ntau:]=0
    dv=d.reshape(m._bsz,-1)[:,:m._vardim]; e=1e-5
    m._update_zero_order_term(m._zeta+e*d,x,p,'temp'); bp=m._btmpv.clone(); qp=m._qtmpv.clone()
    m._update_zero_order_term(m._zeta-e*d,x,p,'temp'); bm=m._btmpv.clone(); qm=m._qtmpv.clone()
    eq=((bp-bm)/(2*e)+torch.einsum('bij,bj->bi',m._Av,dv)).abs().max().item()
    ine=((qp-qm)/(2*e)+torch.einsum('bij,bj->bi',m._Gv,dv)).abs().max().item()
    tau=m._zeta[:,:,:m._ntau]; dt=d[:,:,:m._ntau]; ct=m._tcon(p['cost'],'full')
    grad=m._cost.get_cost(tau,ct,order=1).squeeze(2)
    analytic=(grad*dt).sum((1,2))
    vals={}
    for frozen in [True,False]:
        m._cost.get_cost(tau,ct)
        cp={**ct,'frozen':frozen}
        fd=(m._cost.get_cost(tau+e*dt,cp).sum((1,2))-m._cost.get_cost(tau-e*dt,cp).sum((1,2)))/(2*e)
        vals[str(frozen)]=(fd-analytic).abs().tolist()
    out={'eq_jacobian_max_error':eq,'ineq_jacobian_max_error':ine,'cost_directional_error_frozen':vals['True'],'cost_directional_error_recomputed':vals['False']}
    print(json.dumps(out,indent=2)); (Path(__file__).parent/'audit_derivatives.json').write_text(json.dumps(out,indent=2))
