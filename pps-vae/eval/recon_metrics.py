"""MSE / PSNR / SSIM shared by the PPS-VAE and NP (Full-CTX) CelebA-32 comparison.

SSIM is the same Gaussian-window implementation as np_research/celeba_classify.py (_ssim),
copied so both methods are scored by identical code. All images are (B, C, H, W) in [0, 1].
"""
import csv
import os

import torch
import torch.nn.functional as F

NP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CELEBA32 = os.path.join(NP_ROOT, 'data', 'celeba')          # train.pt / eval.pt (32x32, uint8-valued)
# PPS_OUT overrides the output folder (used by the smoke test so it never touches real results)
OUT_DIR = os.environ.get('PPS_OUT') or os.path.join(NP_ROOT, 'pps-vae', 'results_celeba32')
SUMMARY = os.path.join(OUT_DIR, 'summary.csv')


def _gaussian_window(window_size=11, sigma=1.5, channels=3, device='cpu'):
    coords = torch.arange(window_size, device=device).float() - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(1)
    win2d = (g @ g.t()).unsqueeze(0).unsqueeze(0)
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_per_image(img1, img2, window_size=11):
    C = img1.shape[1]
    window = _gaussian_window(window_size, 1.5, C, img1.device)
    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=C)
    mu2 = F.conv2d(img2, window, padding=pad, groups=C)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=C) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=C) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.flatten(1).mean(1)


class Meter:
    """Accumulates per-image metrics. mse_raw = unclamped (comparable to the paper's recon_mse
    tables); mse / psnr / ssim are computed on predictions clamped to [0, 1].
    nll (optional) = -log p(y | representation) under the model's Gaussian predictive, in nats
    per pixel (summed over the 3 channels, averaged over all 1024 pixels), as in celeba.py tar_ll."""

    def __init__(self):
        self.s = {'mse_raw': 0., 'mse': 0., 'psnr': 0., 'ssim': 0., 'nll': None}
        self.n = 0

    @torch.no_grad()
    def add(self, pred, true, ll=None):
        """ll: optional [B] log-likelihood per image, nats per pixel (image space [0,1] or
        [-0.5,0.5]; a shift does not change a Gaussian density)."""
        raw = ((pred - true) ** 2).flatten(1).mean(1)
        p = pred.clamp(0, 1)
        mse = ((p - true) ** 2).flatten(1).mean(1)
        self.s['mse_raw'] += raw.sum().item()
        self.s['mse'] += mse.sum().item()
        self.s['psnr'] += (10 * torch.log10(1. / mse.clamp_min(1e-10))).sum().item()
        self.s['ssim'] += ssim_per_image(p, true).sum().item()
        if ll is not None:
            self.s['nll'] = (self.s['nll'] or 0.) - ll.sum().item()
        self.n += pred.shape[0]

    def result(self):
        return {k: (None if v is None else v / self.n) for k, v in self.s.items()}


def fmt_nll(r):
    return '' if r['nll'] is None else f'{r["nll"]:.4f}'


def write_row(row):
    os.makedirs(OUT_DIR, exist_ok=True)
    cols = ['method', 'model', 'R', 'n_images', 'mse', 'psnr', 'ssim', 'nll', 'mse_raw',
            'repr_ms_per_image', 'timing_note', 'extra']
    new = not os.path.exists(SUMMARY)
    with open(SUMMARY, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in cols})
    print('RESULT ' + ' '.join(f'{k}={row.get(k, "")}' for k in cols), flush=True)
