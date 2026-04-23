import torch
import torch.nn as nn
from attrdict import AttrDict
from torch.distributions import MultivariateNormal, Normal
from data.gp import FixedRBFKernel, FixedMatern52Kernel

# def is_psd(mat):
#     mat = mat[0]
#     return bool((mat == mat.T).all() and (torch.linalg.eigvals(mat).real>=0).all())

class GTGP(nn.Module):
    def __init__(self, kernel):
        if kernel == "fixedrbf":
            self.kernel = FixedRBFKernel()
        elif kernel == "fixedmatern":
            self.kernel = FixedMatern52Kernel()
        super().__init__()

    def get_posterior(self, xc, yc, xt):
        K = self.kernel(torch.concat((xc, xt), dim=1))
        K += 0.05**2 * torch.eye(K.shape[-1]).to(K.device)
        Kcc = K[:, :xc.shape[-2], :xc.shape[-2]]
        Ktc = K[:, xc.shape[-2]:, :xc.shape[-2]]
        Ktt = K[:, xc.shape[-2]:, xc.shape[-2]:]

        K_post = Ktt - Ktc @ torch.cholesky_inverse(Kcc) @ Ktc.transpose(-1, -2)
        mean_post = Ktc @ torch.cholesky_inverse(Kcc) @ yc
        return MultivariateNormal(mean_post.squeeze(), K_post)
        
    def predict(self, xc, yc, xt, num_samples=None):
        py = self.get_posterior(xc, yc, xt)
        samples = py.rsample([num_samples]).unsqueeze(-1)
        return Normal(samples, 0.0001)
    
    def forward(self, batch, num_samples=None, reduce_ll=True):
        outs = AttrDict()
        py = self.get_posterior(batch.xc, batch.yc, batch.xt)
        ll = py.log_prob(batch.yt.squeeze())
        outs.loss = 0.
        outs.tar_ll = ll.mean()/batch.xt.shape[-2]
        return outs
