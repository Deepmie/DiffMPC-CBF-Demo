from torch.func import jacrev, hessian, vmap
import torch


def main():
    Nx = 15
    Nf = 20
    nx = 4
    nf = 2

    def _func(x):
        return torch.rand(Nf, nf)
    
    x = torch.rand(Nx, nx)

    jc = jacrev(_func)(x)

    print(jc.shape)

    print(jc.diagonal(dim1=0, dim2=2).shape)
    
    print(x.diagonal().shape)
    

if __name__ == '__main__':
    main()