from pathlib import Path
import sys,torch
import replay
if __name__=='__main__':
 start=int(sys.argv[1])
 alpha=float(sys.argv[2])
 folder=Path('../../../log/ct-br-spe/ckpt')
 a=torch.load(folder/('safe_arrive_0.pt' if start==10 else 'safe_arrive_1.pt'),map_location='cpu',weights_only=True)
 b=torch.load(folder/f'epoch_{start+1}.pt',map_location='cpu',weights_only=True)
 tag=f'{start}_a{alpha}'
 ck=dict(epoch=tag,metrics=dict(start=start,alpha=alpha),eval_loss=None,state_dict={k:torch.lerp(v,b['state_dict'][k],alpha) for k,v in a['state_dict'].items()})
 torch.save(ck,tag+'.pt')
 replay.replay('spe',[str(Path(tag).resolve())])
