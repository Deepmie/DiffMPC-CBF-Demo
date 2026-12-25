from drive.net import ContextNetwork, GammaNetwork
from pathlib import Path
import torch,csv
net=ContextNetwork(6).double()
ga=GammaNetwork(11,2).double()
def load(m,ck,p):
    m.load_state_dict({k[len(p):]:v for k,v in ck.items() if k.startswith(p)})
with open('weights.csv','w') as f, torch.no_grad():
    w=csv.writer(f)
    w.writerow(['epoch','es','en','yaw','speed','accel','steer'])
    for e in range(1,200,2):
        ck=torch.load(f'../../../log/ct-br-spe/ckpt/epoch_{e}.pt',weights_only=True,map_location='cpu')['state_dict']
        load(net,ck,'_cost._ctx_net.')
        c=net(torch.tensor([0.,0.,0.,0.,1.,0.],dtype=torch.float64)).tolist()
        w.writerow([e,*c])
        if e in [1,19,39,59,79,95,99,119,139,159,179,199]:print(e,[round(i,4) for i in c])
