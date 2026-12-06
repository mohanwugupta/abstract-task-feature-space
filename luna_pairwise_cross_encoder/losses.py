import torch
import torch.nn.functional as F

def count_numerators(z,gamma,cells):
    """cells[edge,orientation,(q,k,n)]; returns summed judgment NLL per edge."""
    q,k,n=cells.float().unbind(-1)
    if (n<0).any() or (k<0).any() or (k>n).any() or not torch.isfinite(cells).all():raise ValueError('Invalid observed counts')
    logits=z.float()[:,None]+gamma.float()*q
    return (n*F.softplus(logits)-k*logits).sum(-1)

def judgment_loss(z,gamma,cells):
    n=cells[...,2].float().sum()
    if n<=0:raise ValueError('No valid observed judgments')
    return count_numerators(z,gamma,cells).sum()/n
