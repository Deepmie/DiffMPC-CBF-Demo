import torch,copy
def compute(m,opt,loss,parts,case):
 case=torch.load('safe_arrive.pt',weights_only=True,map_location='cpu')
 params=opt.param_groups[0]['params']
 names=[next(n for n,v in m.named_parameters() if v is p) for p in params]
 print('PARTS',[t.item() for t in parts])
 gs={}
 for key,t in zip(['tracking','vehicle','road'],parts):
  gs[key]=[g.detach().clone() if g is not None else torch.zeros_like(p) for g,p in zip(torch.autograd.grad(t,params,retain_graph=True,allow_unused=True),params)]
 opt.zero_grad()
 loss.backward()
 gs['total']=[p.grad.detach().clone() for p in params]
 opt.step()
 torch.save(dict(state_dict=m.state_dict(),optimizer=opt.state_dict()),'full.pt')
 other=torch.load('ckpt_bst.pt',weights_only=True)['state_dict']
 print('FULL DIFF',max((other[n]-v).abs().max().item() for n,v in m.state_dict().items()))
 gs['delta']=[p.detach().clone()-case['state_dict'][n].to(p.device) for n,p in zip(names,params)]
 torch.save((names,gs),'gradients.pt')
 gs['safety']=[a+b for a,b in zip(gs['vehicle'],gs['road'])]
 for key in ['tracking','safety','momentum','nohistory','vehicle','road','no_m']:
  m.load_state_dict(case['state_dict'])
  if key=='nohistory':
   opt=torch.optim.Adam(params,lr=5e-4)
  else:opt.load_state_dict(copy.deepcopy(case['optimizer']))
  if key=='no_m':
   for v in opt.state.values():v['exp_avg'].zero_()
  for i,p in enumerate(params):
   p.grad=torch.zeros_like(p) if key=='momentum' else gs['total' if key in ('nohistory','no_m') else key][i].clone()
  opt.step()
  torch.save(dict(state_dict=m.state_dict()),key+'.pt')
 print('DONE')
