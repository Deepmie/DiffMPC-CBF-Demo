"""Reference discrete, time-varying linear-alpha recursion; not integrated into MPC."""
import torch
import torch.nn.functional as F

def weights(gamma):
    """gamma: [B,T,nb,m]; unused upper-order tail entries are ignored.
    Returns local coefficients [B,T+1-m,nb,m+1].
    """
    B,T,nb,m=gamma.shape
    if not 1 <= m <= T:
        raise ValueError('require 1 <= m <= T')
    w=gamma.new_ones(B,T+1,nb,1)
    for i in range(m):
        n=w.shape[1]-1
        w=F.pad(w[:,1:],(1,0))-(1-gamma[:,:n,:,i:i+1])*F.pad(w[:,:-1],(0,1))
    return w

def matrix(gamma):
    w=weights(gamma); B,N,nb,k=w.shape
    cols=torch.arange(N,device=w.device)[:,None]+torch.arange(k,device=w.device)[None,:]
    return w.new_zeros(B,N,nb,gamma.shape[1]+1).scatter(-1,cols[None,:,None,:].expand_as(w),w)

def recursion(b,gamma):
    psi=b
    for i in range(gamma.shape[-1]):
        psi=psi[:,1:]-(1-gamma[:,:psi.shape[1]-1,:,i])*psi[:,:-1]
    return psi

if __name__=='__main__':
    torch.manual_seed(18)
    for m in [1,2,3]:
        B,T,nb,nx=2,6,3,4
        gamma=(.1+.8*torch.rand(B,T,nb,m,dtype=torch.float64)).requires_grad_()
        x=torch.randn(B,T+1,nx,dtype=torch.float64)
        C=torch.randn(nb,nx,dtype=x.dtype)
        b=(x*x)@C.T
        W=matrix(gamma)
        result=torch.einsum('btjk,bkj->btj',W,b)
        torch.testing.assert_close(result,recursion(b,gamma))
        # Analytic state Jacobian and finite differences, with gamma fixed.
        J=torch.einsum('btjk,bkjn->btjkn',W,2*x[:,:,None,:]*C[None,None,:,:])
        d=torch.randn_like(x); eps=1e-6
        fp=recursion(((x+eps*d)**2)@C.T,gamma)
        fm=recursion(((x-eps*d)**2)@C.T,gamma)
        torch.testing.assert_close((fp-fm)/(2*eps),torch.einsum('btjkn,bkn->btj',J,d),atol=1e-7,rtol=1e-7)
        grad=torch.autograd.grad(result.square().sum(),gamma)[0]
        direction=torch.randn_like(gamma)
        fp=recursion(b,gamma+eps*direction).square().sum()
        fm=recursion(b,gamma-eps*direction).square().sum()
        torch.testing.assert_close((fp-fm)/(2*eps),(grad*direction).sum(),atol=1e-5,rtol=1e-6)
        print(f'm={m}: recurrence, W, state Jacobian, gamma gradient PASS')
    b=torch.tensor([[[1.],[-.1],[-.3]]],dtype=torch.float64)
    g=torch.full((1,2,1,2),.5,dtype=b.dtype)
    print('unsafe sequence satisfying highest-order constraint:',recursion(b,g).item())
