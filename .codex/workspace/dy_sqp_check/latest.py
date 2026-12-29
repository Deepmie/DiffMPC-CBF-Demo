"""Check state size and verify embedded residual Jacobians in the solver's derivative wrapper."""
import torch
from audit import model, args, predict, tau, MetaDriveDynamic
from exp.system import MetaDriveBarrier, MetaDriveCost
from diffmpc_cbf_cp import DmcfAdad, SystemParams

class Embedded(MetaDriveDynamic):
    def _define_dynamic_equation(self,tau,params):
        return super()._define_dynamic_equation(tau,{'hid':self._get_hidden(tau,params)})

if __name__=='__main__':
    torch.set_num_threads(2)
    device,dtype=args[-2:]
    dyn=Embedded(*args)
    dyn.load_state_dict(model.state_dict())
    dyn.requires_grad_(False).eval()
    mpc=DmcfAdad(7,2,5,15,2,1,MetaDriveCost(7,2,5,15,10.,device,dtype),dyn,
        MetaDriveBarrier(7,2,5,15,2,4.515,1.852,.001,.1,.15,device,dtype),
        tau.new_tensor([-5.,-.698]),tau.new_tensor([2.8,.698]),dynamic_hidden='nouse',
        two_order_mode='none',device=device,dtype=dtype)
    try:
        mpc(tau[0,:6],SystemParams())
    except RuntimeError as err:
        print('6D input:',err)
    z=tau[300:330].view(2,15,9).clone()
    z[...,3]=8.
    z[...,7:]=.1
    params=({'hid':0.},{'hid':None})
    torch.testing.assert_close(dyn(z,params),predict(z.reshape(-1,9),'res').reshape(2,15,7))
    jac=dyn(z,params,order=1)
    for j in [7,8]:
        du=torch.zeros_like(z)
        du[...,j]=1e-6
        fd=(dyn(z+du,params)-dyn(z-du,params))/(2e-6)
        print('column',j,'max abs error vs finite difference', (jac[...,j]-fd).abs().max().item())
        torch.testing.assert_close(jac[...,j],fd,rtol=1e-5,atol=1e-7)
    x0=tau.new_tensor([[0.,0.,0.,8.,0.,0.,0.]])
    for direction in [1.,-1.]:
        one=tau.new_ones((1,16,1))
        pref=torch.cat([torch.arange(16,dtype=dtype).view(1,16,1)*.8,one*.5*direction],-1)
        cost={'pref':(pref,0),'psiref':(one*0,0),'vref':(one*8,0)}
        br={'pref':(pref,0),'psiref':(one*0,0),'nleft':(one*4,0),'nright':(one*4,0),
            'pvc':(tau.new_ones(1,16,3,2)*30,0),'psivc':(tau.new_zeros(1,16,3,1),0),
            'maskvc':(tau.new_zeros(1,3),0),'lenvc':(tau.new_ones(1,3)*4,0),'widvc':(tau.new_ones(1,3)*2,0)}
        for which,mode in [(model,'use'),(dyn,'nouse')]:
            torch.manual_seed(42)
            solver=DmcfAdad(7,2,5,15,2,1,MetaDriveCost(7,2,5,15,10.,device,dtype),which,
                MetaDriveBarrier(7,2,5,15,2,4.515,1.852,.001,.1,.15,device,dtype),
                tau.new_tensor([-5.,-.698]),tau.new_tensor([2.8,.698]),dynamic_hidden=mode,
                slack_weight=[1e3,1e3],two_order_mode='heading',device=device,dtype=dtype)
            solver.load_state_dict(torch.load('../../../log/ct-br-mle/ckpt/latest.pt',map_location='cpu',weights_only=True)['state_dict'])
            result,status=solver(x0,SystemParams({'cost':cost,'barrier':br}))
            print('target',.5*direction,type(which).__name__,mode,'status',status.item(),'steer(rad)',result[0,8].item(),'final y',result[0,15*solver._nv+1].item())
            if result.requires_grad:
                result[0,8].backward()
                print('cost grad',sum(p.grad.abs().sum().item() for p in solver._cost.parameters() if p.grad is not None))
