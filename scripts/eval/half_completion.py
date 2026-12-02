"""
Quantitative half-image completion (paper TODO, Sec. "Half-image completion").

Protocol (identical images, masks and random draws for every method):
  * The OBSERVED half (--observed top|bottom) of each test image is the only data used to build
    the representation. Fitting = the paper's procedure: frozen NP, Adam lr 5e-2, cosine
    annealing, --epochs updates (default 1000), x = tanh(u), y = sigmoid(v) - 0.5, and the
    loss is the NP's NLL of the observed-half pixels given the R representatives (FlowNP: its
    flow-matching loss, the same quantity emnist.py / celeba.py compress backpropagate).
  * The frozen NP then predicts the HIDDEN half. Metrics are computed on hidden pixels only:
      mse / psnr / ssim on the clipped [0,1] predictive mean (same definitions and SSIM code as
      pps-vae/eval/recon_metrics.py, SSIM on the hidden H/2 x W crop), and
      nll = -mean over hidden pixels of log p (channels summed), CNP / TNPD only.
    The observed-half (fitting-region) mse is reported separately as fit_mse.
  * FlowNP has no closed-form likelihood here; its nll is left empty. Its predictive mean is the
    average of --fnp_samples ODE samples.

Methods (--method):
  full-ctx : R pairs initialised at random observed pixels; locations + values learned.
  full-uni : locations uniform over the WHOLE image domain [-1,1]^2 (as in sample.py, which made
             the paper's figures), values uniform in each image's observed range; both learned.
  random   : R random observed pixels, fixed (no fitting).
  observed : the whole observed half as context (the frozen NP's own completion; no R).

Images: CelebA -> first --n_images rows of data/celeba/eval.pt (the first 320 are the PPS-VAE
table images). MNIST -> --n_images test digits (EMNIST digits split, as classify.py) drawn by a
fixed permutation (seed 0), because that split is sorted by class.
The R random observed pixels (CTX init and `random`) depend only on (--seed, batch index), so
they are the same pixels for every model and for ctx/random.

Output: output/half_completion/<dataset>/<tag>.pt  (per-image metrics, predicted images uint8,
representatives) and one row appended to output/half_completion/summary.csv.
Resumable: finished batches are kept in output/half_completion/<dataset>/parts/<tag>/.

    python half_completion.py --dataset mnist  --model tnpd --method full-ctx --R 49 --observed top
    python half_completion.py --dataset celeba --model fnp  --method full-uni --R 25 --observed bottom
    python half_completion.py --dataset celeba --model cnp  --method observed --observed top
"""
import argparse
import csv
import math
import os
import os.path as osp
import sys
import time

import torch
import torch.nn.functional as F
import yaml
from attrdict import AttrDict

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # repo root
os.chdir(ROOT)                                     # utils/paths.py uses relative 'data', 'output'
sys.path.insert(0, ROOT)
sys.path.append(osp.join(ROOT, 'pps-vae', 'eval'))
from utils.misc import load_module  # noqa: E402
from recon_metrics import ssim_per_image  # noqa: E402  (identical SSIM to the PPS-VAE table)

OUT = osp.join(ROOT, 'output', 'half_completion')
FNP_FAMILY = {'fnp', 'fnpd', 'fnpj', 'rfnp', 'ndp'}
NS = {'mnist': 'emnist', 'celeba': 'celeba'}
SUMMARY_COLS = ['dataset', 'model', 'method', 'R', 'observed', 'seed', 'epochs', 'n_images',
                'mse', 'psnr', 'ssim', 'nll', 'fit_mse', 'fit_s_per_image']


# ---------------------------------------------------------------- data / masks
def load_test_images(dataset, n_images):
    """(N, C, H, W) float in [0,1] on CPU, plus the dataset row indices used."""
    if dataset == 'celeba':
        x, _ = torch.load(osp.join(ROOT, 'data', 'celeba', 'eval.pt'))
        idx = torch.arange(len(x))[:n_images or None]
        return x[idx].to(torch.uint8).float() / 255., idx
    from data.emnist import EMNIST
    ds = EMNIST(train=False, class_range=[0, 10])
    perm = torch.randperm(len(ds.data), generator=torch.Generator().manual_seed(0))
    idx = perm[:n_images or None].sort().values
    return ds.data[idx].float(), idx


def full_grid(H, W, device):
    """(H*W, 2) row-major grid in [-1,1], the img_to_task convention."""
    r, c = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    return torch.stack([2 * r.flatten().float() / (H - 1) - 1, 2 * c.flatten().float() / (W - 1) - 1], -1)


def half_rows(half, H):
    return slice(0, H // 2) if half == 'top' else slice(H // 2, H)


def other(half):
    return 'bottom' if half == 'top' else 'top'


def pixel_index(half, H, W, device):
    """Flat row-major pixel indices of a half."""
    rows = torch.arange(H, device=device)[half_rows(half, H)]
    return (rows[:, None] * W + torch.arange(W, device=device)[None]).flatten()


# ---------------------------------------------------------------- model
def load_np(dataset, model_name, device):
    ns = NS[dataset]
    cls = getattr(load_module(osp.join(ROOT, f'models/{model_name}.py')), model_name.upper())
    with open(osp.join(ROOT, f'configs/{ns}/{model_name}.yaml')) as f:
        model = cls(**yaml.safe_load(f)).to(device)
    ckpt = torch.load(osp.join(ROOT, 'output', 'results', ns, model_name, 'base', 'ckpt.tar'),
                      map_location=device)
    model.load_state_dict(ckpt.model if hasattr(ckpt, 'model') else ckpt['model'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_batch(xc, yc, xt, yt):
    b = AttrDict()
    b.xc, b.yc, b.xt, b.yt = xc, yc, xt, yt
    b.x = torch.cat([xc, xt], 1)
    b.y = torch.cat([yc, yt], 1)
    return b


def fit_loss(model, model_name, b):
    if model_name in FNP_FAMILY:
        # FNP.forward(compress=True) computes exactly this loss, but ALSO integrates the
        # likelihood ODE every call (unused by the backward pass). Computing only the
        # flow-matching term gives the same gradient at a fraction of the cost.
        y0 = torch.randn_like(b.yt)
        t = torch.rand(b.yt.shape[0], b.yt.shape[1], 1, device=b.yt.device)
        pred = model.predict_velocity(t * b.yt + (1 - t) * y0, t, b)
        return F.mse_loss(pred, b.yt - y0)
    return model(b).tar_nll


@torch.no_grad()
def predict(model, model_name, xc, yc, xt, yt, fnp_samples):
    """Predictive mean [B,N,C] and per-pixel log-lik [B,N] (None for FlowNP)."""
    if model_name in FNP_FAMILY:
        out = []
        for i in range(0, xc.shape[0], 16):   # image chunks: batch (and RNG) unchanged, less memory
            sl = slice(i, i + 16)
            mean = 0.
            for _ in range(fnp_samples):      # one sample at a time keeps memory flat
                mean = mean + model.predict(xc[sl], yc[sl], xt[sl], num_samples=1).loc[0]
            out.append(mean / fnp_samples)
            torch.cuda.empty_cache()
        return torch.cat(out), None
    pred = model.predict(xc, yc, xt)
    mean = pred.mean if hasattr(pred, 'mean') else pred.loc
    if mean.dim() == 4:                       # latent-variable models: mixture over samples
        lp = pred.log_prob(yt.unsqueeze(0)).sum(-1)
        return mean.mean(0), torch.logsumexp(lp, 0) - math.log(lp.shape[0])
    return mean, pred.log_prob(yt).sum(-1)


# ---------------------------------------------------------------- representatives
def init_representatives(xo, yo, R, method, gen):
    """xo [B,No,2], yo [B,No,C] observed half. Returns (xc, yc, learnable raw params)."""
    B, No, C = yo.shape
    dev = xo.device
    if method == 'observed':
        return xo, yo, []
    # random observed pixels; drawn on CPU from `gen` so they are identical across methods/models
    pick = torch.rand(B, No, generator=gen).argsort(1)[:, :R].to(dev)
    x0 = xo.gather(1, pick[..., None].expand(-1, -1, 2))
    y0 = yo.gather(1, pick[..., None].expand(-1, -1, C))
    u_x = torch.rand(B, R, 2, generator=gen).to(dev)     # always drawn -> same RNG stream for all
    u_y = torch.rand(B, R, C, generator=gen).to(dev)
    if method == 'random':
        return x0, y0, []
    if method == 'full-uni':
        lo, hi = yo.min(1, keepdim=True).values, yo.max(1, keepdim=True).values
        x0 = 2 * u_x - 1
        y0 = lo + (hi - lo) * u_y
    xr = torch.atanh(x0.clamp(-1 + 1e-6, 1 - 1e-6)).requires_grad_()
    yr = torch.logit((y0 + 0.5).clamp(1e-6, 1 - 1e-6)).requires_grad_()
    return None, None, [xr, yr]


def decode(params):
    xr, yr = params
    return torch.tanh(xr), torch.sigmoid(yr) - 0.5


# ---------------------------------------------------------------- metrics
def region_metrics(pred_img, true_img, rows):
    """pred/true [B,C,H,W] in [0,1]; metrics on rows only (pred clipped)."""
    p = pred_img.clamp(0, 1)[:, :, rows]
    t = true_img[:, :, rows]
    mse = ((p - t) ** 2).flatten(1).mean(1)
    # raw_mse: UNclipped predictive mean, the recon_mse convention of celeba.py / emnist.py
    raw = ((pred_img[:, :, rows] - t) ** 2).flatten(1).mean(1)
    return {'mse': mse, 'raw_mse': raw, 'psnr': 10 * torch.log10(1. / mse.clamp_min(1e-10)), 'ssim': ssim_per_image(p, t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['mnist', 'celeba'], required=True)
    ap.add_argument('--model', required=True, help='cnp | tnpd | fnp')
    ap.add_argument('--method', choices=['full-ctx', 'full-uni', 'random', 'observed'], required=True)
    ap.add_argument('--R', type=int, default=0, help='not used by --method observed')
    ap.add_argument('--observed', choices=['top', 'bottom'], required=True,
                    help='half used for fitting; the other half is scored')
    ap.add_argument('--n_images', type=int, default=1000, help='0 = whole test set')
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--lr', type=float, default=5e-2)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fnp_samples', type=int, default=10)
    ap.add_argument('--tag_suffix', default='')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.method != 'observed' and a.R <= 0:
        ap.error('--R is required unless --method observed')
    dev = a.device

    rtag = '' if a.method == 'observed' else f'-R{a.R}'
    tag = f'{a.model}-{a.method}{rtag}-obs{a.observed}-s{a.seed}' + \
          (f'-e{a.epochs}' if a.epochs != 1000 and a.method in ('full-ctx', 'full-uni') else '') + a.tag_suffix
    out_dir = osp.join(OUT, a.dataset)
    part_dir = osp.join(out_dir, 'parts', tag)
    os.makedirs(part_dir, exist_ok=True)

    X, rows_idx = load_test_images(a.dataset, a.n_images)
    N, C, H, W = X.shape
    model = load_np(a.dataset, a.model, dev)
    grid = full_grid(H, W, dev)
    obs_pix, hid_pix = pixel_index(a.observed, H, W, dev), pixel_index(other(a.observed), H, W, dev)
    hid_rows, obs_rows = half_rows(other(a.observed), H), half_rows(a.observed, H)
    print(f'===> {a.dataset}/{tag}: {N} images {C}x{H}x{W}, observed {a.observed}, '
          f'{a.epochs if a.method.startswith("full") else 0} updates', flush=True)

    nb = (N + a.bs - 1) // a.bs
    t_all = time.time()
    for bi in range(nb):
        ppath = osp.join(part_dir, f'{bi:05d}.pt')
        if osp.exists(ppath):
            continue
        sl = slice(bi * a.bs, min(N, (bi + 1) * a.bs))
        x = X[sl].to(dev)
        B = x.shape[0]
        y_all = x.view(B, C, H * W).transpose(1, 2) - 0.5            # [B,HW,C] row-major
        xg = grid.unsqueeze(0).expand(B, -1, -1).contiguous()
        xo, yo = xg[:, obs_pix], y_all[:, obs_pix]

        gen = torch.Generator().manual_seed(a.seed * 1000003 + bi)   # method/model independent
        torch.manual_seed(a.seed * 1000003 + bi)
        torch.cuda.manual_seed(a.seed * 1000003 + bi)
        xc, yc, params = init_representatives(xo, yo, a.R, a.method, gen)

        t0 = time.time()
        if params:
            opt = torch.optim.Adam(params, lr=a.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
            for _ in range(a.epochs):
                opt.zero_grad()
                xc, yc = decode(params)
                fit_loss(model, a.model, make_batch(xc, yc, xo, yo)).backward()
                opt.step()
                sched.step()
            xc, yc = decode(params)
            xc, yc = xc.detach(), yc.detach()
        if dev.startswith('cuda'):
            torch.cuda.synchronize()
        fit_s = time.time() - t0

        mean, ll = predict(model, a.model, xc, yc, xg, y_all, a.fnp_samples)   # all pixels
        pred_img = mean.transpose(1, 2).reshape(B, C, H, W) + 0.5
        hid = region_metrics(pred_img, x, hid_rows)
        fit = region_metrics(pred_img, x, obs_rows)
        nll = -ll[:, hid_pix].mean(1) if ll is not None else torch.full((B,), float('nan'), device=dev)
        part = {'idx': rows_idx[sl], **{k: v.float().cpu() for k, v in hid.items()},
                'nll': nll.float().cpu(), 'fit_mse': fit['mse'].float().cpu(),
                'pred': (pred_img.clamp(0, 1) * 255).round().to(torch.uint8).cpu(),
                'fit_s_per_image': torch.full((B,), fit_s / B)}
        if a.method != 'observed':
            part.update({'xc': xc.cpu(), 'yc': yc.cpu()})
        torch.save(part, ppath + '.tmp')
        os.replace(ppath + '.tmp', ppath)
        print(f'  batch {bi + 1}/{nb}  hidden raw mse {hid["raw_mse"].mean():.5f}  hidden mse {hid["mse"].mean():.5f}  fit mse {fit["mse"].mean():.5f}  '
              f'fit {fit_s:.1f}s  elapsed {(time.time() - t_all) / 60:.1f} min', flush=True)

    # ---- merge
    parts = [torch.load(osp.join(part_dir, f'{i:05d}.pt')) for i in range(nb)]
    res = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    assert len(res['idx']) == N
    res['meta'] = {**vars(a), 'tag': tag, 'C': C, 'H': H, 'W': W}
    torch.save(res, osp.join(out_dir, f'{tag}.pt'))

    row = {'dataset': a.dataset, 'model': a.model, 'method': a.method,
           'R': a.R if a.method != 'observed' else H * W // 2, 'observed': a.observed, 'seed': a.seed,
           'epochs': a.epochs if a.method.startswith('full') else 0, 'n_images': N,
           'mse': f'{res["mse"].mean():.5f}', 'psnr': f'{res["psnr"].mean():.3f}',
           'ssim': f'{res["ssim"].mean():.4f}',
           'nll': '' if torch.isnan(res['nll']).all() else f'{res["nll"].mean():.4f}',
           'fit_mse': f'{res["fit_mse"].mean():.5f}',
           'fit_s_per_image': f'{res["fit_s_per_image"].mean():.3f}'}
    summary = osp.join(OUT, 'summary.csv')
    new = not osp.exists(summary)
    with open(summary, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        if new:
            w.writeheader()
        w.writerow(row)
    print('RESULT ' + ' '.join(f'{k}={v}' for k, v in row.items()), flush=True)


if __name__ == '__main__':
    main()
