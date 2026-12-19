import torch,sys
def read(name):return torch.load(name+'.pt',weights_only=True,map_location='cpu')
def build(case):
 names,gs=read(case+'/gradients')
 gs['safety']=[a+b for a,b in zip(gs['vehicle'],gs['road'])]
 for name in ('tracking','vehicle','road','safety','momentum','no_m','nohistory','full'):
  case0=read('safe_arrive')
  state=case0['state_dict']
  params=[torch.nn.Parameter(state[n].cuda()) for n in names]
  opt=torch.optim.Adam(params,lr=5e-4)
  if name!='nohistory':opt.load_state_dict(case0['optimizer'])
  if name=='no_m':
   for group in opt.state.values():group['exp_avg'].zero_()
  for i,p in enumerate(params):
   p.grad=gs.get(name,gs['total'])[i].cuda() if name!='momentum' else torch.zeros_like(p)
  opt.step()
  for n,v in zip(names,params):state[n]=v.detach().cpu()
  if name=='full':
   actual=read(case+'/full')['state_dict']
   error=max((actual[k]-v).abs().max().item() for k,v in state.items())
   print('check full',case,error)
   assert error<1e-12
  else:torch.save(dict(state_dict=state),case+'/'+name+'.pt')
for name in sys.argv[1:]:build(name)
