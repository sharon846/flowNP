"""
Sample task on original images (MNIST, CelebA, ...).

Pick `--n_samples` random images from `--dataset`, learn R representative
points per image with the compress optimization (same mechanism as
classify.compress_context, copied here so this script is self-contained), and
render an n x 5 grid:

  col 0: original image
  col 1: the learned representative points only (task_to_img_single), on a
         blue background — nothing else drawn
  col 2-4: three sampled reconstructions, each a draw from
           model.sample(xc, yc, full_grid) on the learned reprs (same pred5
           mechanism as emnist.visualize_eval_batches).

With --half top/bottom the reprs are learned from the OPPOSITE half (context)
and the named half is sampled; only that half is drawn, the rest masked blue.

Channel count / spatial size are inferred from the data, so grayscale (1,28,28)
and colour (3,32,32) datasets both work. The checkpoint is loaded from
  output/results/<ns>/<model>/base/ckpt.tar
where <ns> is the dataset namespace (mnist -> emnist, celeba -> celeba).

Usage:
  python sample.py --dataset mnist --model cnp --repr_r 25 --init ctx --half top --n_samples 10
"""

# run from anywhere: put the repo root on sys.path and make it the cwd (paths are root-relative)
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import os
import os.path as osp
import argparse
import yaml
import numpy as np
import torch
import torchvision
from tqdm import tqdm
import matplotlib.pyplot as plt

from attrdictionary import AttrDict

from data.image import img_to_same_ctx_target, task_to_img_single
from utils.misc import load_module
from utils.paths import datasets_path

# FNP-style models need compress=True in forward and num_samples on predict.
FNP_FAMILY = {'fnp', 'fnpd', 'fnpj', 'rfnp', 'ndp', 'fnp_schedules'}

# compress optimization defaults
COMPRESS_EPOCHS = 700
COMPRESS_LR = 5e-2
COMPRESS_INIT = 'ctx'
OBS_NOISE = 0

# ---------- datasets ----------
#
# Each dataset provides a loader returning images as (N, C, H, W) float in
# [0, 1], plus the `ns` (namespace) under which its trained models / configs
# live: configs/<ns>/<model>.yaml and output/results/<ns>/<model>/base/ckpt.tar.
# Add a new dataset by registering one more entry here — nothing else changes.

def _load_mnist(device):
    ds = torchvision.datasets.MNIST(datasets_path, train=False, download=True)
    return ds.data.unsqueeze(1).float().div(255).to(device)   # (N, 1, 28, 28)


def _load_celeba(device):
    from data.celeba import CelebA
    ds = CelebA(train=False)
    return ds.data.float().to(device)                          # (N, 3, 32, 32) in [0,1]


DATASETS = {
    'mnist':  {'loader': _load_mnist,  'ns': 'emnist'},
    'celeba': {'loader': _load_celeba, 'ns': 'celeba'},
}


# ---------- model loading ----------

def build_model(model_name, ns, device):
    model_cls = getattr(load_module(f'models/{model_name}.py'), model_name.upper())
    with open(f'configs/{ns}/{model_name}.yaml', 'r') as f:
        config = yaml.safe_load(f)
    model = model_cls(**config)
    return model.to(device)


def load_ckpt(model, ckptfile, device):
    ckpt = torch.load(ckptfile, map_location=device)
    state = ckpt.model if hasattr(ckpt, 'model') else ckpt['model']
    model.load_state_dict(state)
    return model


# ---------- coordinate grid ----------

def full_image_xt(H, W, device='cpu'):
    """Build (H*W, 2) grid in [-1,1] matching img_to_task convention."""
    ys = torch.arange(H, device=device).float()
    xs = torch.arange(W, device=device).float()
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    g = torch.stack([2 * yy / (H - 1) - 1, 2 * xx / (W - 1) - 1], dim=-1)
    return g.view(H * W, 2)


def half_rows(half, H):
    """Row slice for a named half. 'top' = rows [0, H/2), 'bottom' = [H/2, H)."""
    h = H // 2
    return slice(0, h) if half == 'top' else slice(h, H)


def half_xt(half, H, W, device='cpu'):
    """(n, 2) coordinate grid for the named half of the image."""
    grid = full_image_xt(H, W, device).view(H, W, 2)
    return grid[half_rows(half, H)].reshape(-1, 2)


def y_to_image(y, C, H, W):
    """y: (..., H*W, C) in [-0.5, 0.5] -> (..., C, H, W) in [0,1].
    Channel-general: works for grayscale (C=1) and colour (C=3, ...)."""
    y = (y + 0.5).clamp(0, 1)
    y = y.transpose(-1, -2)                       # (..., C, H*W)
    return y.reshape(*y.shape[:-1], H, W)         # (..., C, H, W)


def chw_to_disp(img):
    """(C, H, W) array/tensor in [0,1] -> array imshow can render directly:
    2-D (H, W) for grayscale, (H, W, C) for colour."""
    if torch.is_tensor(img):
        img = img.cpu().numpy()
    if img.shape[0] == 1:
        return img[0]                            # grayscale -> 2-D
    return img.transpose(1, 2, 0)                # colour -> (H, W, C)


# ---------- compress optimization (ported from classify.py) ----------

def replace_with_representatives(batch, num_repr, init_method):
    """Build batch_tr whose xc/yc are `num_repr` learnable representative points
    and whose targets (xt/yt) are the original context points."""
    B = len(batch.xc)
    R = num_repr
    device = batch.xc.device

    # Uniform init spans the FULL image coordinate domain ([-1, 1]), not the
    # context's bounding box — otherwise in half mode (context = one half) every
    # repr would fall in the known half. Value (yc) range still comes from the
    # observed context values.
    xc_min = torch.full((1, 1, 2), -1.0, device=device)
    xc_max = torch.full((1, 1, 2), 1.0, device=device)
    yc_min = batch.yc.min(dim=1, keepdim=True).values
    yc_max = batch.yc.max(dim=1, keepdim=True).values
    new_xc = xc_min + (xc_max - xc_min) * torch.rand(B, R, 2, device=device)
    new_yc = yc_min + (yc_max - yc_min) * torch.rand(B, R, 1, device=device)

    # Points are always kept inside the image domain: x = tanh(u) in [-1,1], y = sigmoid(v) - 0.5.
    # Unconstrained points drift out of the range the NP was trained on, and the decoder sigma
    # underflows to 0 (ValueError in Normal). 'sigmoid_ctx' / 'sigmoid_uni' are kept as aliases.
    init_method = init_method.replace('sigmoid_', '')
    if init_method == 'ctx':
        n = min(num_repr, batch.xc.shape[1])
        idx = torch.randperm(batch.xc.shape[1])[:n]
        new_xc[:, :n] = batch.xc[:, idx].clone()
        new_yc[:, :n] = batch.yc[:, idx].clone()

    use_sigmoid = True

    if use_sigmoid:
        new_yc = (new_yc + 0.5).clamp(1e-6, 1 - 1e-6)
        new_yc_raw = torch.logit(new_yc)
        new_yc_raw.requires_grad_()
        new_yc = torch.sigmoid(new_yc_raw) - 0.5

        new_xc = new_xc.clamp(-1 + 1e-6, 1 - 1e-6)
        new_xc_raw = torch.atanh(new_xc)
        new_xc_raw.requires_grad_()
        new_xc = torch.tanh(new_xc_raw)
    else:
        new_yc.requires_grad_()
        new_xc.requires_grad_()

    batch_tr = type(batch)()
    batch_tr.xc = new_xc
    batch_tr.yc = new_yc
    if use_sigmoid:
        batch_tr.xc_raw = new_xc_raw
        batch_tr.yc_raw = new_yc_raw
    batch_tr.xt = batch.xc.clone()
    batch_tr.yt = batch.yc.clone()
    batch_tr.x = torch.cat([batch_tr.xc, batch_tr.xt], dim=1)
    batch_tr.y = torch.cat([batch_tr.yc, batch_tr.yt], dim=1)
    return batch_tr


def _collect_learnable_pts(batch_tr):
    pts = []
    pts.append(batch_tr.xc_raw if hasattr(batch_tr, 'xc_raw') else batch_tr.xc)
    pts.append(batch_tr.yc_raw if hasattr(batch_tr, 'yc_raw') else batch_tr.yc)
    return pts


def _decode_yc(batch):
    """If *_raw exists, recompute xc/yc from raw params and update x/y."""
    if hasattr(batch, 'yc_raw'):
        batch.yc = torch.sigmoid(batch.yc_raw) - 0.5
        if hasattr(batch, 'yt'):
            batch.y = torch.cat([batch.yc, batch.yt], dim=1)
    if hasattr(batch, 'xc_raw'):
        batch.xc = torch.tanh(batch.xc_raw)
        if hasattr(batch, 'xt'):
            batch.x = torch.cat([batch.xc, batch.xt], dim=1)


def img_to_known_half_batch(x, known_half):
    """Build a batch whose context = target = only the KNOWN half of the image,
    mirroring the img_to_task convention (xc in [-1,1], yc in [-0.5,0.5]).
    x: (B, C, H, W) in [0,1]. known_half in {'top','bottom'}."""
    B, C, H, W = x.shape
    rows = half_rows(known_half, H)
    grid = full_image_xt(H, W, x.device).view(H, W, 2)
    xc = grid[rows].reshape(1, -1, 2).expand(B, -1, -1).contiguous()      # (B, n, 2)
    yc = x[:, :, rows].reshape(B, C, -1).transpose(-2, -1) - 0.5          # (B, n, C)
    batch = AttrDict()
    batch.xc = xc
    batch.yc = yc
    batch.xt = xc.clone()
    batch.yt = yc.clone()
    batch.x = torch.cat([batch.xc, batch.xt], dim=1)
    batch.y = torch.cat([batch.yc, batch.yt], dim=1)
    return batch


def compress_context(np_model, model_name, x, R, init_method, known_half=None,
                     epochs=COMPRESS_EPOCHS, lr=COMPRESS_LR, noise=OBS_NOISE):
    """Per-image compress optimization. Learns R representative points per image
    so the NP model reconstructs its context. With known_half=None the context
    is the full image (all H*W pixels); with known_half in {'top','bottom'} only
    that half is used as context/target. Returns the optimized (xc, yc) reprs,
    detached."""
    device = x.device
    if known_half is None:
        batch = img_to_same_ctx_target(x)
    else:
        batch = img_to_known_half_batch(x, known_half)

    if OBS_NOISE > 0.:
        batch['y'] += torch.randn_like(batch['y'])*OBS_NOISE
        batch.yc = batch.y[:,:batch.xc.shape[-2]]
        batch.yt = batch.y[:,batch.xc.shape[-2]:]

    for k, v in batch.items():
        batch[k] = v.to(device)

    batch_tr = replace_with_representatives(batch, R, init_method)
    opt = torch.optim.Adam(_collect_learnable_pts(batch_tr), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    np_model.eval()
    for _ in range(epochs):
        opt.zero_grad()
        _decode_yc(batch_tr)
        if model_name in FNP_FAMILY:
            outs = np_model(batch_tr, compress=True)
            outs.loss.mean().backward()
        else:
            outs = np_model(batch_tr)
            outs.tar_nll.backward()
        opt.step()
        scheduler.step()

    _decode_yc(batch_tr)
    return batch_tr.xc.detach(), batch_tr.yc.detach()


# ---------- reconstruction ----------

def sample_pred(model, model_name, xc, yc, xt, num_samples, tnpa_samples=False):
    """pred5-style draws, exactly as in emnist.visualize_eval_batches: call
    model.sample(xc, yc, xt, num_samples) directly on the LEARNED reprs. The
    diversity comes from the model's own sampling (latent draw for stochastic
    models; per-pixel Normal draws for deterministic ones like cnp) — the
    learned context is never dropped or perturbed.

    For tnpa, tnpa_samples=True returns the actual autoregressive draws (the
    sampled yt) instead of the per-pixel predictive mean, so ambiguous regions
    show one committed completion rather than a blurred hedge over many.
    Returns (num_samples, B, N, 1)."""
    if model_name == 'tnpa' and tnpa_samples:
        y = model.sample(xc, yc, xt, num_samples=num_samples, return_samples=True)
    else:
        y = model.sample(xc, yc, xt, num_samples=num_samples)
    if y.dim() == 3:
        y = y.unsqueeze(0)
    return y


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='mnist',
                        choices=list(DATASETS),
                        help='Which dataset to sample images from.')
    parser.add_argument('--model', type=str, required=True,
                        help='Model name. Checkpoint is loaded from '
                             'output/results/<ns>/<model>/base/ckpt.tar, where '
                             '<ns> is the dataset namespace (emnist / celeba).')
    parser.add_argument('--repr_r', type=int, required=True,
                        help='Number of representative points per image.')
    parser.add_argument('--init', type=str, required=True,
                        choices=['ctx', 'uni', 'sigmoid_ctx', 'sigmoid_uni'],
                        help='ctx or uni initialization')
    parser.add_argument('--half', type=str, default=None, choices=['top', 'bottom'],
                        help="Half-image mode. None (default): learn + sample the "
                             "full image. 'top': learn the bottom half as context "
                             "and sample the top (only the top is shown, bottom "
                             "masked blue). 'bottom': learn the top, sample the "
                             "bottom (only the bottom shown, top masked blue).")
    parser.add_argument('--n_samples', type=int, required=True,
                        help='Number of random images to sample.')
    parser.add_argument('--n_recon', type=int, default=3,
                        help='Number of sampled reconstructions per image.')
    parser.add_argument('--tnpa_samples', action='store_true',
                        help='tnpa only: render actual autoregressive draws '
                             '(sampled yt) instead of the predictive mean, so '
                             'ambiguous regions show one committed completion '
                             'rather than a blurred hedge.')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output dir (default: <ckpt_dir>/sample/)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    ns = DATASETS[args.dataset]['ns']
    ckpt_dir = osp.join('output', 'results', ns, args.model, 'base')
    ckptfile = osp.join(ckpt_dir, 'ckpt.tar')
    if not osp.isfile(ckptfile):
        raise FileNotFoundError(f'ckpt.tar not found at {ckptfile}')
    print(f'Dataset: {args.dataset} (ns={ns})  Model: {args.model}  ckpt: {ckptfile}')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == 'cuda':
        torch.cuda.manual_seed(args.seed)

    model = build_model(args.model, ns, device)
    load_ckpt(model, ckptfile, device)
    model.eval()

    # images as (N, C, H, W) float in [0,1] (img_to_task convention). Channel
    # count / spatial size are derived from the data, so a colour dataset like
    # celeba (3, 32, 32) flows through unchanged.
    imgs = DATASETS[args.dataset]['loader'](device)
    C, H, W = imgs.shape[1:]
    print(f'data: N={imgs.shape[0]} C={C} H={H} W={W}')

    n = min(args.n_samples, imgs.shape[0])
    sel = np.random.default_rng(args.seed).choice(imgs.shape[0], size=n, replace=False)
    print(f'sample task: chose indices {sel.tolist()}')

    # In half mode we LEARN the opposite half and SAMPLE the requested one.
    #   --half top    -> known_half = 'bottom', sample over the top coords
    #   --half bottom -> known_half = 'top',    sample over the bottom coords
    # The sampled half is rendered via task_to_img_single, which leaves every
    # non-sampled pixel on its blue background -> the other half is masked blue.
    if args.half is None:
        known_half = None
        xt_sample = full_image_xt(H, W, device).unsqueeze(0)         # (1, H*W, 2)
    else:
        known_half = 'bottom' if args.half == 'top' else 'top'
        xt_sample = half_xt(args.half, H, W, device).unsqueeze(0)    # (1, n, 2)

    rows = []
    for idx in tqdm(sel, ascii=True, desc='sample'):
        x = imgs[int(idx):int(idx) + 1]                  # (1, C, H, W)
        orig = chw_to_disp(x[0])

        xc, yc = compress_context(model, args.model, x, args.repr_r, args.init,
                                  known_half=known_half)

        # representatives only, on a blue background -> (H, W, 3)
        repr_img = task_to_img_single(xc, yc, (C, H, W))[0].cpu().numpy().transpose(1, 2, 0)

        with torch.no_grad():
            y = sample_pred(model, args.model, xc, yc, xt_sample, args.n_recon,
                            tnpa_samples=args.tnpa_samples)
        if args.half is None:
            samp_imgs = [chw_to_disp(y_to_image(y[s, 0], C, H, W))
                         for s in range(args.n_recon)]
        else:
            # render only the sampled half; the rest stays blue (masked)
            samp_imgs = [task_to_img_single(xt_sample, y[s], (C, H, W))[0]
                         .cpu().numpy().transpose(1, 2, 0)
                         for s in range(args.n_recon)]

        rows.append((orig, repr_img, samp_imgs))

    n_cols = 2 + args.n_recon
    fig, axes = plt.subplots(n, n_cols, figsize=(n_cols * 1.3, n * 1.3))
    if n == 1:
        axes = axes[np.newaxis, :]
    axes[0, 0].set_title('original', fontsize=8)
    axes[0, 1].set_title('repr', fontsize=8)
    for s in range(args.n_recon):
        axes[0, 2 + s].set_title(f's{s + 1}', fontsize=8)
    for i, (orig, repr_img, samp_imgs) in enumerate(rows):
        axes[i, 0].imshow(orig, cmap='gray', vmin=0, vmax=1); axes[i, 0].axis('off')
        axes[i, 1].imshow(repr_img); axes[i, 1].axis('off')
        for s, img in enumerate(samp_imgs):
            axes[i, 2 + s].imshow(img, cmap='gray', vmin=0, vmax=1)
            axes[i, 2 + s].axis('off')
    plt.tight_layout()

    save_dir = args.out_dir or osp.join(ckpt_dir, 'sample')
    os.makedirs(save_dir, exist_ok=True)
    tag = f'_{args.half}' if args.half else ''
    out = osp.join(save_dir, f'sample_grid_{args.dataset}{tag}_n{n}.png')
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved sample grid to {out}')


if __name__ == '__main__':
    main()
