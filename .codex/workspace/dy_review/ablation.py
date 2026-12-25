"""Apply the old single full-batch optimizer to the new training split only."""
from dy.predy.offline import *
torch.manual_seed(42)
data=episodes('sample','cpu')
m=make_dynamic('cpu')
# Match original initialization, using the pretraining config order.
from dy.system import MetaDriveCost
torch.manual_seed(42)
cost=MetaDriveCost(7,2,5,15,10.,torch.device('cpu'),torch.float64)
m=make_dynamic('cpu')
tau=torch.cat([torch.cat((x[:-1],u),-1) for x,u in data['train']])
truth=torch.cat([x[1:] for x,u in data['train']])
opt=torch.optim.Adam(m.parameters(),lr=5e-4)
for i in range(200):
    opt.zero_grad()
    err=truth-m._define_dynamic_equation(tau,{})
    da=err[:,2:3]
    e=torch.cat((err[:,:2],torch.atan2(da.sin(),da.cos()),err[:,3:6]),dim=1)
    loss=(e/e.new_tensor([1.,1.,.2,1.,.5,.5])).square().mean()
    loss.backward()
    opt.step()
print('original recipe on new data',evaluate(m,data['test']))
