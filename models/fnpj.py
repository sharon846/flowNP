import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, MultivariateNormal
from attrdict import AttrDict

from utils.misc import stack
from models.modules import build_mlp
from flow_matching.solver import ODESolver



def comp_posenc(dim_posenc, pos):

    shp = pos.shape
    omega = torch.arange(dim_posenc//2, dtype=torch.float).to(pos.device)
    #omega /= dim_posenc / 2.
    #omega = torch.pi*omega #1. / 10000 ** omega
    omega = torch.pi * 2**(omega-2)
    out = pos[:, :, :, None] * omega[None, None, None, :]
    #out = torch.einsum('bkm,d->bkmd', pos, omega)  # (M, D/2), outer product
    
    emb_sin = torch.sin(out)  # (M, D/2)
    emb_cos = torch.cos(out)  # (M, D/2)
    emb = torch.concatenate([emb_sin, emb_cos], axis=-1)  # (M, D)
    return emb.reshape(shp[0], shp[1], shp[-1]*dim_posenc)

class FNPJ(nn.Module):
    def __init__(
        self,
        dim_x,
        dim_y,
        dim_posenc,
        d_model,
        emb_depth,
        dim_feedforward,
        nhead,
        dropout,
        num_layers,
        timesteps=100,
    ):
        super(FNPJ, self).__init__()      
        
        self.timesteps = timesteps
        self.fake_output_scale = 0.001
        self.dim_posenc = dim_posenc

        self.predictor = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, dim_y)
        )

        self.embedder = build_mlp((dim_x+1)*dim_posenc + dim_y, d_model, d_model, emb_depth)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        def encode(xt, yt):
            inp = torch.cat((xt, yt), dim=-1)
            mask = torch.zeros(inp.shape[1], inp.shape[1], device='cuda')
            embeddings = self.embedder(inp)
            encoded = self.encoder(embeddings, mask=mask)
            out = self.predictor(encoded)
            return out
        
        class Predict_Velocity(nn.Module):
            def forward(self, x: torch.Tensor, t: torch.Tensor, pos=None):
                yt = x.reshape(pos.shape[0], pos.shape[1], x.shape[-1])
                if t.dim() == 0:
                    t = t.repeat((yt.shape[0], yt.shape[1], 1)).to(x.device)
                xt = torch.cat((pos, t), dim=-1)
                pred = encode(xt=comp_posenc(dim_posenc, xt), yt=yt)
                return pred.reshape(x.shape)
            
        self.predict_velocity = Predict_Velocity()
        self.solver = ODESolver(velocity_model=self.predict_velocity)

 
    def forward(self, batch, num_samples=None, reduce_ll=True):
        outs = AttrDict()
        if self.training:
            y0 = torch.randn_like(batch.y).to(batch.y.device)
            #t = torch.rand(size=(y0.shape[0], y0.shape[1], 1)).to(y0.device)
            t = torch.rand(size=(y0.shape[0], 1, 1)).to(y0.device).repeat((1, y0.shape[1],1))
            yt = t*batch.y + (1-t)*y0
            
            pred = self.predict_velocity(yt, t, pos=batch.x)
            outs.loss = nn.MSELoss()(pred, batch.y-y0)
        else:
            y1 = batch.y
            gaussian_log_density = MultivariateNormal(
                torch.zeros(y1.shape[2], device=y1.device), 
                torch.eye(y1.shape[2], device=y1.device)).log_prob
            log_p_y1 = self.solver.compute_likelihood(
                x_1=y1.reshape((-1, y1.shape[-1])), method='midpoint', step_size=1/self.timesteps, 
                exact_divergence=False, log_p0=gaussian_log_density, pos=batch.x)[1].reshape(
                    (y1.shape[0], y1.shape[1]))
            # context 
            y1 = batch.yc
            gaussian_log_density = MultivariateNormal(
                torch.zeros(y1.shape[2], device=y1.device), 
                torch.eye(y1.shape[2], device=y1.device)).log_prob
            log_p_y1_ctx = self.solver.compute_likelihood(
                x_1=y1.reshape((-1, y1.shape[-1])), method='midpoint', step_size=1/self.timesteps, 
                exact_divergence=False, log_p0=gaussian_log_density, pos=batch.xc)[1].reshape(
                    (y1.shape[0], y1.shape[1]))

            
            if reduce_ll:
                outs.all_ll = log_p_y1.mean()
                outs.ctx_ll = log_p_y1_ctx.mean()   
                outs.tar_ll = (batch.x.shape[1]*log_p_y1.mean() - batch.xc.shape[1]*log_p_y1_ctx.mean())/batch.xt.shape[1]
            else:
                outs.tar_ll = log_p_y1
        
        return outs

    def predict(self, xc, yc, xt, num_samples=50):
        batch_size = xc.shape[0]
        num_target = xt.shape[1] 
        
        batch = AttrDict()
        batch.xc = xc.repeat((num_samples, 1, 1))
        batch.yc = yc.repeat((num_samples, 1, 1))
        batch.xt = xt.repeat((num_samples, 1, 1))
        
        y0 = torch.randn((num_samples*batch_size, num_target, yc.shape[2])).to(xt.device)
        samples = self.solver.sample(
            x_init=y0, method='midpoint', step_size=1/self.timesteps, pos=batch.xt)
        samples = samples.reshape(num_samples, batch_size, num_target, yc.shape[2])
        return Normal(samples, self.fake_output_scale)

        
        