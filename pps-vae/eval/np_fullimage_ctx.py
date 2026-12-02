"""Reference row: a frozen NP conditioned on ALL 1,024 original pixels (no representatives, no
optimisation), on the same 320 CelebA-32 test images as np_fullctx_metrics.py
(celeba.py gen_evalset, compress mode, first 20 batches of 16).

Context = the original image (xc, yc = every pixel, as stored in each batch's 'orig' task);
targets = all 1,024 pixels. Prediction and scoring are identical to np_fullctx_metrics.py:
celeba.predict_chunked with 50 samples, the sample mean as reconstruction, recon_metrics.Meter.
Appends one row ('full-image context') to results_celeba32/summary.csv.

    python pps-vae/eval/np_fullimage_ctx.py --model fnp [--chunk 1]
"""
import argparse
import math
import os
import sys

from recon_metrics import NP_ROOT, Meter, fmt_nll, write_row

os.chdir(NP_ROOT)
sys.path.insert(0, NP_ROOT)
import torch  # noqa: E402
import yaml  # noqa: E402
from attrdict import AttrDict  # noqa: E402

sys.path.insert(0, os.path.join(NP_ROOT, "scripts", "train"))  # celeba.py lives in scripts/train/
import celeba as C  # noqa: E402
from utils.misc import load_module  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', choices=['cnp', 'tnpd', 'fnp'], required=True)
p.add_argument('--num_samples', type=int, default=50)
p.add_argument('--chunk', type=int, default=1, help='FNP samples per forward pass (memory)')
p.add_argument('--eval_batch_size', type=int, default=16)
p.add_argument('--n_batches', type=int, default=20)
p.add_argument('--eval_seed', type=int, default=0)
cli = p.parse_args()

args = AttrDict(mode='compress', device='cuda', expid='new_recon_full-ctx_9', eval_seed=cli.eval_seed,
                eval_batch_size=cli.eval_batch_size, comp_num_ctx=1024, comp_num_tar=1024, num_repr=9,
                comp_init_method='full-ctx', t_noise=None, max_num_points=200)
model_cls = getattr(load_module(f'models/{cli.model}.py'), cli.model.upper())
with open(f'configs/celeba/{cli.model}.yaml') as f:
    model = model_cls(**yaml.safe_load(f)).cuda()
ckpt = os.path.join('output', 'results', 'celeba', cli.model, 'base', 'ckpt.tar')
model.load_state_dict(torch.load(ckpt).model)
model.eval()

batches = C.gen_evalset(args)[:cli.n_batches]      # same images / order as the compressed runs
torch.manual_seed(cli.eval_seed)
torch.cuda.manual_seed(cli.eval_seed)
meter = Meter()
H = W = 32
with torch.no_grad():
    for bi, b in enumerate(batches):
        o = b['orig']
        xc, yc = o.xc.to('cuda'), o.yc.to('cuda')          # all 1,024 original pixels
        xt, yt = o.xt.to('cuda'), o.yt.to('cuda')          # all 1,024 pixels as targets
        assert xc.shape[1] == 1024 and xt.shape[1] == 1024, (xc.shape, xt.shape)
        if cli.model == 'fnp':
            pred = C.predict_chunked(model, 'fnp', xc, yc, xt, num_samples=cli.num_samples, chunk=cli.chunk)
            mean, ll = pred.loc.mean(0), None
        else:
            pred = model.predict(xc, yc, xt)
            mean = pred.loc
            lp = pred.log_prob(yt if mean.dim() == 3 else yt.unsqueeze(0)).sum(-1)
            if mean.dim() == 4:
                lp = torch.logsumexp(lp, 0) - math.log(lp.shape[0])
                mean = mean.mean(0)
            ll = lp.mean(-1)
        r = ((xt[..., 0] + 1) * (H - 1) / 2).round().long()
        c = ((xt[..., 1] + 1) * (W - 1) / 2).round().long()
        idx = (r * W + c).unsqueeze(-1).expand(-1, -1, 3)

        def to_img(v):
            img = torch.zeros(v.shape[0], H * W, 3, device=v.device).scatter_(1, idx, v)
            return img.view(-1, H, W, 3).permute(0, 3, 1, 2) + 0.5
        meter.add(to_img(mean), to_img(yt), ll)
        print(f'  batch {bi + 1}/{len(batches)}', flush=True)

res = meter.result()
write_row({'method': 'full-image context (frozen NP)', 'model': cli.model.upper(), 'R': 1024, 'n_images': meter.n,
           'mse': f'{res["mse"]:.5f}', 'psnr': f'{res["psnr"]:.3f}', 'ssim': f'{res["ssim"]:.4f}',
           'nll': fmt_nll(res), 'mse_raw': f'{res["mse_raw"]:.5f}', 'repr_ms_per_image': '',
           'timing_note': 'no representatives, no optimisation',
           'extra': f'num_samples={cli.num_samples}'})
