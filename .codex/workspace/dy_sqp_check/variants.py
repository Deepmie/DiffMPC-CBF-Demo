from probe import *
from types import MethodType
def consistent(self,x0,params):
    # rollout with the same fixed residual that perception would insert
    tau=torch.cat([x0,self._zeta[:1,1,7:9].clamp(self._umin,self._umax)],-1)
    params.insert('dynamic','hid',self._dynamic._get_hidden(tau,{}),0)
    Monitor._reconstruct(self,x0,params)
@torch.no_grad()
def test(k,mode,wt,latest=False):
    x,p,cache=torch.load(f'orig_203_{k}.pt',weights_only=True)
    sol=solver(mode,latest)
    sol._slack_weight=[wt,wt]
    sol._zeta_cache.copy_(cache)
    sol.calls=0
    sol.trace=[]
    if mode=='consistent': sol._reconstruct=MethodType(consistent,sol)
    if mode=='bike':
        from exp.system import MetaDriveDynamicBicycleModel
        sol._dynamic=MetaDriveDynamicBicycleModel(*args)
        sol._dynamic_hidden='nouse'
    y,s=sol(x,SystemParams(p))
    print(k,mode,wt,latest,SQPStatus(s.item()).name,sol.calls,'a,steer',*[round(i,5) for i in y[0,7:9].tolist()],'init eq',round(sol.trace[0][-2],6),'final eq,ineq,stat,cp,step',*[f'{i:.3g}' for i in sol.stats],flush=True)
    if mode=='orig' and wt==1000 and not latest:
        print('reference psi',p['cost']['psiref'][0].flatten().tolist())
        print('reg qp_eq qp_ineq qp_stat qp_comp dv initial_eq max_state')
        for item in sol.trace[:10]: print(*[f'{v:.3g}' for v in item])
if __name__=='__main__':
    for item in sys.argv[2:]:
        m,w,*latest=item.split(',')
        test(int(sys.argv[1]),m,int(w),bool(latest))
