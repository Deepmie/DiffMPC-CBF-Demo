from mle.main import main
from pathlib import Path
import torch
if __name__=='__main__':
    initial='../../../log/ct-br-spe/ckpt/epoch_199.pt'
    main(horizon=4,epochs=1,init_from=initial,output_root='smoke')
    ck=sorted(Path('smoke').glob('*/ckpt'))[-1]
    read=lambda path:torch.load(path,map_location='cpu',weights_only=True)['state_dict']
    a,b,c=read(initial),read(ck/'rollout_0.pt'),read(ck/'latest.pt')
    assert all(torch.equal(a[k],b[k]) for k in a)
    assert all(torch.isfinite(p).all() for p in c.values())
    print('Max update',max((b[k]-c[k]).abs().max().item() for k in b))
    assert all(torch.equal(b[k],c[k]) for k in b if k.startswith('_dynamic.'))
