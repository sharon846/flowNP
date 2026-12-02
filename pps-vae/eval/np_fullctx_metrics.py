"""Full-CTX representations for CNP / TNPD on CelebA-32, re-run exactly as celeba.py compress mode
(same eval images, init, optimiser, schedule, loss), adding wall-clock timing and MSE/PSNR/SSIM.

Equivalent to:
  python celeba.py --mode=compress --comp_init_method=full-ctx --lr=5e-2 --num_epochs=1000 \
      --obs_noise=0.01 --comp_num_ctx=1024 --comp_num_tar=1024 --eval_batch_size=16 --num_repr=R
but without the periodic evaluation / plotting, so the timed section is only the fitting.
Uses celeba.py's own functions (gen_evalset, replace_with_representatives, _decode_yc, ...).
Model: output/results/celeba/<model>/base/ckpt.tar (what compress copies into each expid).

    python pps-vae/eval/np_fullctx_metrics.py --model tnpd --R 25
    python pps-vae/eval/np_fullctx_metrics.py --model fnp  --R 25

FlowNP (--model fnp): the fitting loss is celeba.py's `model(batch, compress=True).loss` (the
flow-matching loss), computed directly: FNP.forward(compress=True) additionally integrates the
likelihood ODE on every call, which the backward pass never uses. The reconstruction is the mean
of 50 ODE samples (as CNP's 50-sample predict). nll is left empty: FNP has no validated likelihood.
"""
import argparse
import os
import sys
import time

import math

from recon_metrics import NP_ROOT, Meter, fmt_nll, write_row

os.chdir(NP_ROOT)                       # celeba.py uses relative paths ('data', 'output')
sys.path.insert(0, NP_ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from attrdict import AttrDict  # noqa: E402

sys.path.insert(0, os.path.join(NP_ROOT, "scripts", "train"))  # celeba.py lives in scripts/train/
import celeba as C  # noqa: E402   (np_research/celeba.py; main() is guarded)
from utils.misc import load_module  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', choices=['cnp', 'tnpd', 'fnp'], required=True)
p.add_argument('--R', type=int, required=True)
p.add_argument('--init', default='full-ctx')
p.add_argument('--lr', type=float, default=5e-2)
p.add_argument('--num_epochs', type=int, default=1000)
p.add_argument('--eval_batch_size', type=int, default=16)
p.add_argument('--n_batches', type=int, default=20, help='celeba.py compress uses batches[:20]')
p.add_argument('--eval_seed', type=int, default=0)
p.add_argument('--ckpt', default='')
cli = p.parse_args()

args = AttrDict(mode='compress', device='cuda', expid=f'new_recon_{cli.init}_{cli.R}',
                eval_seed=cli.eval_seed, eval_batch_size=cli.eval_batch_size,
                comp_num_ctx=1024, comp_num_tar=1024, num_repr=cli.R, comp_init_method=cli.init,
                t_noise=None, max_num_points=200)
model_cls = getattr(load_module(f'models/{cli.model}.py'), cli.model.upper())
with open(f'configs/celeba/{cli.model}.yaml') as f:
    model = model_cls(**yaml.safe_load(f)).cuda()
ckpt = cli.ckpt or os.path.join('output', 'results', 'celeba', cli.model, 'base', 'ckpt.tar')
model.load_state_dict(torch.load(ckpt).model)
model.eval()
print(f'===> {cli.model} from {ckpt}; R={cli.R} init={cli.init}', flush=True)



def fit_loss(batch):
    if cli.model == 'fnp':        # == FNP.forward(batch, compress=True).loss, without the likelihood ODE
        y0 = torch.randn_like(batch.yt)
        t = torch.rand(batch.yt.shape[0], batch.yt.shape[1], 1, device=batch.yt.device)
        pred = model.predict_velocity(t * batch.yt + (1 - t) * y0, t, batch)
        return F.mse_loss(pred, batch.yt - y0)
    return model(batch).tar_nll


batches = C.gen_evalset(args)[:cli.n_batches]          # gen_evalset already returns batches[:20]
n_images = sum(b['orig'].x.shape[0] for b in batches)
torch.manual_seed(cli.eval_seed)
torch.cuda.manual_seed(cli.eval_seed)

# ---------------- fitting (timed), identical to celeba.compress ----------------
pts = C.collect_learnable_pts(batches)
torch.cuda.synchronize()
t0 = time.perf_counter()
if pts:
    opt = torch.optim.Adam(pts, lr=cli.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cli.num_epochs * len(batches))
    for epoch in range(1, cli.num_epochs + 1):
        for b in batches:
            opt.zero_grad()
            batch = b['batch_tr']
            for k, v in batch.items():
                batch[k] = v.to(args.device)
            C._decode_yc(batch)
            fit_loss(batch).backward()
            opt.step()
            sched.step()
        if epoch == 1 or epoch % 100 == 0:
            print(f'  step {epoch}/{cli.num_epochs}  {time.perf_counter() - t0:.0f}s', flush=True)
torch.cuda.synchronize()
fit_s = time.perf_counter() - t0
ms = 1000 * fit_s / n_images

# ---------------- reconstruction of all 1024 pixels from the representatives ----------------
meter = Meter()
with torch.no_grad():
    for b in batches:
        te, tr = b['batch_te'], b['batch_tr']
        for k, v in te.items():
            te[k] = v.to(args.device)
        C._decode_yc(te)
        xt = tr.xt.to(args.device)                        # all 1024 pixel coords (shuffled order)
        pred = model.predict(te.xc, te.yc, xt) if cli.model == 'tnpd' else \
            C.predict_chunked(model, cli.model, te.xc, te.yc, xt, num_samples=50)
        yt = tr.yt.to(args.device)
        mean = pred.mean if hasattr(pred, 'mean') else pred.loc
        if cli.model == 'fnp':                                # samples only; no likelihood
            mean, ll = mean.mean(0), None
        else:
            lp = pred.log_prob(yt if mean.dim() == 3 else yt.unsqueeze(0)).sum(-1)   # [(S,) B, N]
            if mean.dim() == 4:                               # latent samples: log mean exp
                lp = torch.logsumexp(lp, 0) - math.log(lp.shape[0])
                mean = mean.mean(0)
            ll = lp.mean(-1)                                  # nats per pixel, as celeba.py tar_ll
        H = W = 32
        r = ((xt[..., 0] + 1) * (H - 1) / 2).round().long()
        c = ((xt[..., 1] + 1) * (W - 1) / 2).round().long()
        idx = (r * W + c).unsqueeze(-1).expand(-1, -1, 3)

        def to_img(v):
            img = torch.zeros(v.shape[0], H * W, 3, device=v.device).scatter_(1, idx, v)
            return img.view(-1, H, W, 3).permute(0, 3, 1, 2) + 0.5     # [-0.5,0.5] -> [0,1]
        meter.add(to_img(mean), to_img(yt), ll)

res = meter.result()
write_row({'method': f'{cli.init} (frozen NP)', 'model': cli.model.upper(), 'R': cli.R, 'n_images': meter.n,
           'mse': f'{res["mse"]:.5f}', 'psnr': f'{res["psnr"]:.3f}', 'ssim': f'{res["ssim"]:.4f}',
           'nll': fmt_nll(res),
           'mse_raw': f'{res["mse_raw"]:.5f}', 'repr_ms_per_image': f'{ms:.3f}',
           'timing_note': f'{cli.num_epochs} Adam steps over {len(batches)} batches of {cli.eval_batch_size}; '
                          f'total {fit_s:.1f}s',
           'extra': f'lr={cli.lr}'})
