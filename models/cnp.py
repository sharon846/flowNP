import torch
import torch.nn as nn
from attrdictionary import AttrDict

from models.modules import PoolingEncoder, Decoder

class CNP(nn.Module):
    def __init__(self,
            dim_x=1,
            dim_y=1,
            dim_hid=128,
            enc_pre_depth=4,
            enc_post_depth=2,
            dec_depth=3,
            sigma_bound=0.):

        super().__init__()

        self.enc1 = PoolingEncoder(
                dim_x=dim_x,
                dim_y=dim_y,
                dim_hid=dim_hid,
                pre_depth=enc_pre_depth,
                post_depth=enc_post_depth)

        self.enc2 = PoolingEncoder(
                dim_x=dim_x,
                dim_y=dim_y,
                dim_hid=dim_hid,
                pre_depth=enc_pre_depth,
                post_depth=enc_post_depth)

        self.dec = Decoder(
                dim_x=dim_x,
                dim_y=dim_y,
                dim_enc=2*dim_hid,
                dim_hid=dim_hid,
                depth=dec_depth,
                sigma_bound=sigma_bound)

    def predict(self, xc, yc, xt, num_samples=None, weights=None):

        r1 = self.enc1(xc, yc, mask=weights)
        r2 = self.enc2(xc, yc, mask=weights)

        encoded = torch.cat([r1, r2], -1)
        encoded = encoded.unsqueeze(1).expand(-1, xt.shape[-2], -1)

        return self.dec(encoded, xt)

    def sample(self, xc, yc, xt, num_samples, avg_by=50):
        py = self.predict(xc, yc, xt)

        # Shape: [avg_by, num_samples, ...]
        samples = py.sample(torch.Size([avg_by, num_samples]))

        # Average over the avg_by dimension
        return samples.mean(dim=0)

    def forward(self, batch, num_samples=None, reduce_ll=True, weights=None):
        outs = AttrDict()
        py = self.predict(batch.xc, batch.yc, batch.x, weights=weights)
        ll = py.log_prob(batch.y).sum(-1)

        if self.training:
            outs.loss = -ll.mean()
        else:
            num_ctx = batch.xc.shape[-2]
            if reduce_ll:
                outs.ctx_ll = ll[...,:num_ctx].mean()
                outs.tar_ll = ll[...,num_ctx:].mean()
                outs.ctx_nll = -outs.ctx_ll
                outs.tar_nll = -outs.tar_ll
            else:
                outs.ctx_ll = ll[...,:num_ctx]
                outs.tar_ll = ll[...,num_ctx:]
                outs.ctx_nll = -outs.ctx_ll
                outs.tar_nll = -outs.tar_ll

        return outs
