"""Shared helpers for the FULL-test-set CelebA-32 experiments (results_full/).

Every evaluation script saves one file per configuration ("tag") holding PER-IMAGE metrics,
uint8 reconstructions and (where relevant) the representation itself, so that
summaries, bootstrap CIs, paired comparisons and ArcFace retrieval are computed afterwards
without re-running anything.

Image index i always refers to row i of data/celeba/{train,eval}.pt (no filenames are stored in
those tensors; build_celeba_index.py recovers them and the attribute labels).
"""
import os
import sys

import torch

from recon_metrics import NP_ROOT, ssim_per_image

DATA = os.path.join(NP_ROOT, 'data', 'celeba')
FULL_OUT = os.environ.get('PPS_FULL_OUT') or os.path.join(NP_ROOT, 'pps-vae', 'results_full')
RECON_DIR = os.path.join(FULL_OUT, 'recon')          # one .pt per configuration
REPR_DIR = os.path.join(FULL_OUT, 'repr')            # PPS-VAE / random representations
CACHE_DIR = os.path.join(NP_ROOT, 'output', 'compressed_celeba')   # celeba_classify.py caches
INDEX_DIR = os.environ.get('PPS_INDEX_DIR') or DATA   # index_{train,eval}.pt (filenames + attributes)
H = W = 32


def load_images(split):
    """uint8 [N,3,32,32], RGB, row order of data/celeba/{train,eval}.pt."""
    assert split in ('train', 'eval')
    path = os.path.join(DATA, f'{split}.pt')
    try:
        x, _ = torch.load(path, mmap=True)
    except Exception:
        x, _ = torch.load(path)
    return x.to(torch.uint8)


def load_identities(split):
    path = os.path.join(DATA, f'{split}.pt')
    try:
        _, t = torch.load(path, mmap=True)
    except Exception:
        _, t = torch.load(path)
    return t.clone()


def grid_xt(device='cpu'):
    """Row-major full grid, [H*W, 2] in [-1,1]; same convention as data/image.py img_to_task."""
    r, c = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    return torch.stack([2 * r.flatten().float() / (H - 1) - 1, 2 * c.flatten().float() / (W - 1) - 1], -1)


def tokens_to_img(v):
    """[B, H*W, 3] row-major (any value range) -> [B,3,H,W]."""
    return v.view(v.shape[0], H, W, 3).permute(0, 3, 1, 2)


@torch.no_grad()
def per_image_metrics(pred, true, ll=None):
    """pred, true: [B,3,H,W] in [0,1] image space (pred may exceed [0,1]).
    Same definitions as recon_metrics.Meter (the 320-image table): mse/psnr/ssim on the
    clipped prediction, mse_raw unclipped, nll = -mean over pixels of log p (RGB summed)."""
    raw = ((pred - true) ** 2).flatten(1).mean(1)
    p = pred.clamp(0, 1)
    mse = ((p - true) ** 2).flatten(1).mean(1)
    out = {'mse_raw': raw, 'mse': mse, 'psnr': 10 * torch.log10(1. / mse.clamp_min(1e-10)),
           'ssim': ssim_per_image(p, true)}
    out['nll'] = -ll if ll is not None else torch.full_like(mse, float('nan'))
    return {k: v.float().cpu() for k, v in out.items()}


def to_uint8(img01):
    return (img01.clamp(0, 1) * 255).round().to(torch.uint8).cpu()


class ResultWriter:
    """Accumulates per-image results for one tag; resumable through parts/ files."""
    KEYS = ('mse_raw', 'mse', 'psnr', 'ssim', 'nll')

    def __init__(self, tag, meta):
        self.tag, self.meta = tag, meta
        self.part_dir = os.path.join(FULL_OUT, 'parts', tag)
        os.makedirs(self.part_dir, exist_ok=True)
        os.makedirs(RECON_DIR, exist_ok=True)

    def part_path(self, i):
        return os.path.join(self.part_dir, f'{i:06d}.pt')

    def has(self, i):
        return os.path.exists(self.part_path(i))

    def save_part(self, i, idx, metrics, recon, extra=None):
        d = {'idx': idx.cpu(), 'recon': recon, **metrics}
        if extra:
            d.update(extra)
        torch.save(d, self.part_path(i) + '.tmp')
        os.replace(self.part_path(i) + '.tmp', self.part_path(i))

    def merge(self, n_expected):
        files = sorted(f for f in os.listdir(self.part_dir) if f.endswith('.pt'))
        parts = [torch.load(os.path.join(self.part_dir, f)) for f in files]
        out = {'meta': self.meta}
        for k in parts[0]:
            out[k] = torch.cat([p[k] for p in parts])
        order = out['idx'].argsort()
        for k in list(out):
            if k != 'meta':
                out[k] = out[k][order]
        n = len(out['idx'])
        assert n == n_expected and torch.equal(out['idx'], out['idx'].unique()), \
            f'{self.tag}: {n} images merged, expected {n_expected} unique'
        path = os.path.join(RECON_DIR, f'{self.tag}.pt')
        torch.save(out, path)
        means = {k: out[k].nanmean().item() if k == 'nll' else out[k].mean().item() for k in self.KEYS}
        print(f'DONE {self.tag}: n={n} ' + ' '.join(f'{k}={v:.5f}' for k, v in means.items())
              + f' -> {path}', flush=True)
        return path


def load_np(model_name, device='cuda'):
    """Frozen CNP / TNPD from output/results/celeba/<model>/base/ckpt.tar (as celeba.py)."""
    import yaml
    sys.path.insert(0, NP_ROOT)
    from utils.misc import load_module
    cls = getattr(load_module(os.path.join(NP_ROOT, f'models/{model_name}.py')), model_name.upper())
    with open(os.path.join(NP_ROOT, f'configs/celeba/{model_name}.yaml')) as f:
        model = cls(**yaml.safe_load(f)).to(device)
    ckpt = torch.load(os.path.join(NP_ROOT, 'output', 'results', 'celeba', model_name, 'base', 'ckpt.tar'),
                      map_location=device)
    model.load_state_dict(ckpt.model if hasattr(ckpt, 'model') else ckpt['model'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def np_reconstruct(model, xc, yc, x01, fnp_samples=0):
    """Predict all 1024 pixels (row-major grid) from (xc, yc) with a frozen NP.
    Returns (pred image in [0,1] space, unclipped; per-image log-lik in nats/pixel, RGB summed).
    fnp_samples > 0: FlowNP -- mean of that many ODE samples, log-lik None (no estimator)."""
    B = x01.shape[0]
    xt = grid_xt(x01.device).unsqueeze(0).expand(B, -1, -1).contiguous()
    yt = x01.view(B, 3, H * W).transpose(1, 2) - 0.5
    if fnp_samples:
        mean = sum(model.predict(xc, yc, xt, num_samples=1).loc[0] for _ in range(fnp_samples)) / fnp_samples
        return tokens_to_img(mean) + 0.5, None
    pred = model.predict(xc, yc, xt)
    mean = pred.mean if hasattr(pred, 'mean') else pred.loc
    if mean.dim() == 4:            # latent-variable models: mixture over samples
        import math
        lp = pred.log_prob(yt.unsqueeze(0)).sum(-1)
        lp = torch.logsumexp(lp, 0) - math.log(lp.shape[0])
        mean = mean.mean(0)
    else:
        lp = pred.log_prob(yt).sum(-1)
    return tokens_to_img(mean) + 0.5, lp.mean(-1)


def ast_check_py38(path):
    """Used by the sanity script: parse with the Python 3.8 grammar (container is 3.8)."""
    import ast
    with open(path) as f:
        ast.parse(f.read(), filename=path, feature_version=(3, 8))
