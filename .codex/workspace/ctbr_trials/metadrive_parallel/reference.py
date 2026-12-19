"""Experimental speed target from the nominal route and three predicted tracks."""
import torch

def reference(pref,yaw,left,right,pos,length,mask,dt,vmax,curve=True,traffic=True):
    B,N,_=pref.shape
    t=torch.arange(N,device=pref.device,dtype=pref.dtype)*dt
    speed=pref.new_full((B,),vmax)
    angles=yaw.squeeze(-1)
    if curve:
        delta=angles.diff(dim=1)
        kappa=torch.atan2(delta.sin(),delta.cos()).abs()/(dt*vmax)
        # Preview the speed allowed at each knot, accounting for approach distance.
        curve_limit=(3.0/kappa.clamp_min(1e-4)+2*2.5*(vmax*t[:-1]-4.).clamp_min(0)).sqrt()
        speed=torch.minimum(speed,curve_limit.amin(1))
    if traffic:
        # Project every future obstacle centre onto the closest route tangent.
        displacement=pos.unsqueeze(3)-pref[:,None,None,:,:]
        closest=displacement.square().sum(-1).argmin(-1)
        row=torch.arange(B,device=pref.device)[:,None,None]
        rel=pos-pref[row,closest]
        theta=angles[row,closest]
        dx,dy=rel.unbind(-1)
        station=t[closest]*vmax+theta.cos()*dx+theta.sin()*dy
        lateral=-theta.sin()*dx+theta.cos()*dy
        conflict=(station>1.) & (lateral.abs()<2.55) & (mask[:,None,:]>0)
        free=station-2.255-length[:,None,:]*.5-1.4
        cap=free.clamp_min(0)/(t[None,:,None]+.85)
        speed=torch.minimum(speed,torch.where(conflict,cap,vmax).amin((1,2)))
    # Re-sample geometry at the same speed used by the velocity objective.
    knot=(speed[:,None]*t[None,:]/(dt*vmax)).clamp(0,N-1)
    idx=knot.long().clamp_max(N-2)
    r=torch.arange(B,device=pref.device)[:,None]
    def interp(v,angle=False):
        a=v[r,idx];d=v[r,idx+1]-a
        if angle: d=torch.atan2(d.sin(),d.cos())
        return a+(knot-idx).unsqueeze(-1)*d
    return interp(pref),interp(yaw,True),interp(left),interp(right),speed[:,None,None]
