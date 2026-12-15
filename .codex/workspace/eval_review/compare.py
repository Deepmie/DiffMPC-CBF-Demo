from pathlib import Path
import numpy as np
for p in ['stage0','stage9','stage19','stage29','swap/stagedynamic','swap/stagepolicy']:
 if not Path(p+'.npz').exists():continue
 a=np.load(p+'.npz')
 q=a['data'][:72]
 print(p,'72-step predicted train/eval',q[:,:4,:2].sum(-1).mean(),q[:,4:,:2].sum(-1).mean(), 'alive',a['valid'].sum(0))
 print('first 30 steps per eval', a['data'][:30,4:,0].mean(0).round(4),'after 30 steps per eval',a['data'][30:,4:,0].mean(0).round(4))
 print('actual lateral rmse',np.sqrt(np.mean(a['data'][:,4:,7]**2,axis=0)).round(4),'mean speed first 20',a['data'][:20,4:,9].mean(), 'first 20 accel', a['data'][:20,4:,10].mean())
