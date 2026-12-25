import torch

def split_backward(cost, barrier, tracking, safety):
    """Use the same MPC solve. Route only the selected loss to each parameter set."""
    cost_params = tuple(p for p in cost.parameters() if p.requires_grad)
    barrier_params = tuple(p for p in barrier.parameters() if p.requires_grad)
    if set(cost_params).intersection(barrier_params):
        raise ValueError('Cost and barrier must not share trainable parameters')
    grad_cost = torch.autograd.grad(tracking, cost_params, retain_graph=True)
    grad_barrier = torch.autograd.grad(safety, barrier_params)
    for param, grad in zip(cost_params + barrier_params, grad_cost + grad_barrier):
        param.grad = grad
