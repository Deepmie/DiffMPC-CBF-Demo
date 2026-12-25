from probe import *
import csv
@torch.no_grad()
def main():
    ids=np.flatnonzero((d['seed']>=203)&(d['st']=='CONVERGED'))
    model=build(1,'cpu')
    t,pm=batch(ids,'cpu')
    x=t['z'][...,:4]
    torch.testing.assert_close(model._barrier(x,model.tcon(pm['barrier'],'full')),t['b'],atol=1e-6,rtol=1e-6)
    print('N',len(ids))
    # Evaluate the same feature distributions, using recorded plans to probe the networks.
    veh=(t['b'][:,:15,:3]<.5)&(t['maskvc'].unsqueeze(1)>0)
    rd=t['b'][:,:15,3:]<.2
    print('counts near veh and road',veh.sum().item(),rd.sum().item())
    output=[]
    for tag in ['initial','9','19','29','39','49','59','best','69','latest']:
        w=weights(tag)
        assert all(torch.equal(v,w[k]) for k,v in init.items() if k.startswith('_dynamic'))
        model.load_state_dict(w)
        hid=model._cost._get_hidden(x,model.tcon(pm['cost'],'full')[0])
        g=model._barrier._get_gamma(x[:,:15],model.tcon(pm['barrier'])[0])
        vg,rg=g[:,:,:3],g[:,:,3:]
        row=dict(tag=tag)
        for key,h in [('v_near',vg[veh]),('r_near',rg[rd]),('v_act',vg[t['maskvc'].unsqueeze(1).expand(-1,15,-1)>0]),('r_act',rg.flatten(0,2))]:
            for i in range(2):row[key+str(i+1)]=float(h[:,i].mean())
        for i,key in enumerate(['s','n','psi','v','a','delta']):row[key]=float(hid[...,i].mean())
        output.append(row)
    with open('network.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=output[0]);w.writeheader();w.writerows(output)
    print(*output[0])
    for row in output:print(row['tag'],*(round(v,5) for k,v in row.items() if k!='tag'))
if __name__=='__main__':main()
