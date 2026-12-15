import torch
from metadrive_parallel.net import ResidualNetwork
model=ResidualNetwork(4).double()
x=torch.tensor([[5.,7.,0.,0.],[12.,7.,0.,6.],[30.,7.,0.,10.]],dtype=torch.float64)
for step in (9,19,29):
 s=torch.load(f'step{step}.pt',map_location='cpu',weights_only=True)
 k='_dynamic.res_net.'
 model.load_state_dict({name[len(k):]:v for name,v in s.items() if name.startswith(k)})
 print(step,model(x).detach().numpy())
