"""PPS-VAE baseline for CelebA-32 half-image completion (companion of np_research/half_completion.py).

PPS-VAE was trained on whole images, so it is adapted to the half-image task in the least
intrusive way that keeps the hidden half out of the representation:
  * the encoder input is the image with the hidden half set to 0 (it never sees hidden pixels);
  * at every autoregressive sampling step the location logits of hidden pixels are set to -inf,
    so all M selections fall in the observed half (Gumbel-softmax, hard=True, as upstream);
  * colours are looked up at the selected pixels (yM = y * xM), duplicates collapse, and the
    ConvCNP decoder predicts all 1,024 pixels from (xM, yM) alone.
Scoring is identical to half_completion.py: hidden-half mse / psnr / ssim on the clipped mean,
nll = -mean over hidden pixels of the decoder's log p (RGB summed), fit_mse on the observed half.
Same images (first --n_images rows of eval.pt) and same output folder/summary as the NP runs.
The decoder's sigma floor (0.1) differs from the NPs', so nll is not used to rank against them.

    python pps-vae/eval/pps_half.py --M 49 --observed top
"""
import argparse
import csv
import os

import common  # noqa: F401  (upstream on sys.path; chdir to code/src)
import torch
import torch.nn.functional as F
from models import PPS_VAE

from full_common import load_images
from recon_metrics import NP_ROOT, OUT_DIR, ssim_per_image

OUT = os.path.join(NP_ROOT, 'output', 'half_completion')
SUMMARY_COLS = ['dataset', 'model', 'method', 'R', 'observed', 'seed', 'epochs', 'n_images',
                'mse', 'psnr', 'ssim', 'nll', 'fit_mse', 'fit_s_per_image']

p = argparse.ArgumentParser()
p.add_argument('--M', type=int, required=True)
p.add_argument('--observed', choices=['top', 'bottom'], required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--n_images', type=int, default=1000, help='0 = whole test set')
p.add_argument('--ckpt', default='', help='default: results_celeba32/ppsvae_M{M}/last.pth')
p.add_argument('--bs', type=int, default=256)
a = p.parse_args()

dev = 'cuda'
ckpt = a.ckpt or os.path.join(OUT_DIR, f'ppsvae_M{a.M}', 'last.pth')
st = torch.load(ckpt, map_location=dev)
model = PPS_VAE(M=a.M, K=st['K'], img_ch=3, img_dim=32, pps_enc_ch=32, a_enc_ch=16, a_embed_dim=32,
                yM_dec_ch=64, yT_dec_ch=128, device=dev).to(dev)
model.load_state_dict(st['model_state_dict'])
model.eval()
K = st['K']
print(f'===> {ckpt}: epoch {st["epoch"]}, M={a.M}, K={K}, observed={a.observed}', flush=True)

X = load_images('eval')
N = a.n_images or len(X)
H = W = 32
obs_rows = slice(0, H // 2) if a.observed == 'top' else slice(H // 2, H)
hid_rows = slice(H // 2, H) if a.observed == 'top' else slice(0, H // 2)
obs_mask = torch.zeros(1, 1, H, W, device=dev)
obs_mask[:, :, obs_rows] = 1.
hid_flat = (1 - obs_mask).view(-1).bool()                                # [1024] row-major


@torch.no_grad()
def select_observed_half(y_obs, B):
    """Upstream QxM_y.forward with the hidden half masked out of every sampling step."""
    step = model.qxM_y.sampling_step_t
    xM = [torch.zeros(B, 1, H, W, device=dev)]
    for _ in range(a.M // K):
        prev = torch.sum(torch.hstack(xM), dim=1, keepdim=True)
        logits = step.localistaion(torch.cat([y_obs, prev], dim=1))        # [B,K,H,W]
        logits = logits.masked_fill(obs_mask == 0, float('-inf'))
        xK = F.gumbel_softmax(logits.reshape(B * K, -1), tau=step.temperature, hard=True)
        xM.append(xK.reshape(B, K, H, W))
    return (torch.hstack(xM[1:]).sum(1, keepdim=True) > 0).float()        # [B,1,H,W] distinct


def metrics(pred, true, rows):
    pp, t = pred.clamp(0, 1)[:, :, rows], true[:, :, rows]
    mse = ((pp - t) ** 2).flatten(1).mean(1)
    return mse, 10 * torch.log10(1. / mse.clamp_min(1e-10)), ssim_per_image(pp, t)


torch.manual_seed(a.seed)
torch.cuda.manual_seed(a.seed)
acc = {k: [] for k in ('idx', 'mse', 'psnr', 'ssim', 'nll', 'fit_mse', 'distinct', 'pred')}
with torch.no_grad():
    for bi in range((N + a.bs - 1) // a.bs):
        idx = torch.arange(bi * a.bs, min(N, (bi + 1) * a.bs))
        y = X[idx].to(dev).float() / 255.
        B = y.shape[0]
        xM = select_observed_half(y * obs_mask, B)
        assert (xM * (1 - obs_mask)).sum() == 0, 'a hidden pixel was selected'
        yM = y * xM
        dec = model.pyT_xMyMxT
        dist, mu, _ = dec.decoder(*dec.encoder(yM, xM))                   # [B,1024,3] row-major
        rec = mu.view(B, H, W, 3).permute(0, 3, 1, 2)
        lp = dist.log_prob(y.permute(0, 2, 3, 1).reshape(B, -1, 3))       # [B,1024], RGB summed
        mse, psnr, ssim = metrics(rec, y, hid_rows)
        acc['idx'].append(idx)
        acc['mse'].append(mse.cpu()); acc['psnr'].append(psnr.cpu()); acc['ssim'].append(ssim.cpu())
        acc['nll'].append((-lp[:, hid_flat].mean(1)).cpu())
        acc['fit_mse'].append(metrics(rec, y, obs_rows)[0].cpu())
        acc['distinct'].append(xM.flatten(1).sum(1).cpu())
        acc['pred'].append((rec.clamp(0, 1) * 255).round().to(torch.uint8).cpu())

res = {k: torch.cat(v) for k, v in acc.items()}
tag = f'ppsvae-M{a.M}-obs{a.observed}-s{a.seed}'
res['meta'] = {**vars(a), 'tag': tag, 'epoch': st['epoch'], 'K': K, 'ckpt': ckpt}
os.makedirs(os.path.join(OUT, 'celeba'), exist_ok=True)
torch.save(res, os.path.join(OUT, 'celeba', f'{tag}.pt'))

row = {'dataset': 'celeba', 'model': 'ppsvae', 'method': 'ppsvae', 'R': a.M, 'observed': a.observed,
       'seed': a.seed, 'epochs': 0, 'n_images': N, 'mse': f'{res["mse"].mean():.5f}',
       'psnr': f'{res["psnr"].mean():.3f}', 'ssim': f'{res["ssim"].mean():.4f}',
       'nll': f'{res["nll"].mean():.4f}', 'fit_mse': f'{res["fit_mse"].mean():.5f}',
       'fit_s_per_image': ''}
summary = os.path.join(OUT, 'summary.csv')
new = not os.path.exists(summary)
with open(summary, 'a', newline='') as f:
    w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
    if new:
        w.writeheader()
    w.writerow(row)
print(f'RESULT {tag} mean distinct {res["distinct"].mean():.2f}/{a.M} ' +
      ' '.join(f'{k}={v}' for k, v in row.items()), flush=True)
