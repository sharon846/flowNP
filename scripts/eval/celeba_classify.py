"""
Reconstruction of CelebA (32x32 RGB) images from R representative points.

Analogue of classify.py, but instead of a classifier we train a *decoder* from
scratch that maps a small set of R (coordinate, colour) tokens to the full
image, and we measure reconstruction quality (MSE / SSIM / PSNR) instead of
accuracy.

The methods differ only in HOW the R tokens are produced from each image:

  random   : sample R uniform random pixels per image      (resampled per batch).
  full-ctx : R points learned by the compress optimization, initialized at R
             observed pixels (pretrained NP model), loaded from a save_data cache.
  full-uni : R points learned by the compress optimization, initialized uniformly,
             loaded from a save_data cache.
  values / locations / grid : the remaining COMPRESS_INITS of classify.py.
  full     : all pixels (upper bound).
Representative construction (replace_with_representatives, grid_representatives,
compress_context) is the same code as classify.py: tanh / sigmoid parametrization.
The existing caches (SAVE_DIR/{MODEL}_{ctx|uni}_{R}_*.pt) were written by an earlier
version with unconstrained coordinates/values; they are reused as is (see
LEGACY_CACHE_NAME), not re-cached.

For every method a fresh decoder is trained across epochs. Each epoch we record
train + test MSE/SSIM/PSNR and, at the end of a run, save one graph per metric
(train and test curves together) as a function of epoch.

The compress-token caches are produced by `save_data(...)` (kept from
classify.py) which writes SAVE_DIR/{MODEL}_{INIT}_{R}_{loader}.pt. learned-init runs
use these files when they exist (otherwise compress per batch); random needs no cache.

Sweeps over models, R and inits are set with command-line flags.

HOW TO RUN: see README.md ("Comparison with PPS-VAE", step 2b), e.g.
    python scripts/eval/celeba_classify.py --models cnp tnpd --R 10 25 49 --build_cache

Outputs (out_dir='output/repr_celeba'):
  - one PNG per run, {MODEL}_{INIT}_R{R}_{method}.png : a 1x3 subplot of
    MSE | PSNR | SSIM, each panel with the train and test curve vs epoch.
  - arcface_identity.csv : one row per configuration with the mean ArcFace
    cosine similarity between original and reconstructed TEST images
    (identity preservation). Requires `insightface` + `onnxruntime`; ArcFace
    weights auto-download on first use.

Requirements: a pretrained NP checkpoint at
    output/results/celeba/{MODEL}/base/ckpt.tar
(only for the NP-based methods; the random method needs no checkpoint).
"""

# run from anywhere: put the repo root on sys.path and make it the cwd (paths are root-relative)
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import os
import os.path as osp
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from data.image import img_to_same_ctx_target
from data.celeba import CelebA
from utils.misc import load_module


# ---------- global parameters ----------

R = 25                  # number of representative / sampled points
MODEL_NAME = 'cnp'      # NP model used to learn the reprs (COMPRESS_INITS)
COMPRESS_EPOCHS = 1000
COMPRESS_LR = 5e-2
COMPRESS_INIT = 'full-ctx'  # one of COMPRESS_INITS (see replace_with_representatives)
COMPRESS_INITS = ['random', 'grid', 'values', 'locations', 'full-ctx', 'full-uni']
# The caches in SAVE_DIR were written before the init names were unified with classify.py
# ('ctx' / 'uni'); they hold the full-ctx / full-uni representations, so map the names
# instead of re-caching. Every other init uses its own name.
LEGACY_CACHE_NAME = {'full-ctx': 'ctx', 'full-uni': 'uni'}
IMG_SHAPE = (3, 32, 32)  # CelebA images
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Number of epochs the (from-scratch) decoder is trained for.
DECODER_EPOCHS = 10

# FNP-style models: forward takes compress=True and exposes outs.loss instead of
# outs.tar_nll (same set as classify.py).
FNP_FAMILY = {'fnp', 'fnpd', 'fnpj', 'rfnp', 'ndp', 'fnp_schedules'}


# ---------- coordinate grid ----------

def full_image_xt(H, W, device='cpu'):
    """Build (H*W, 2) grid in [-1,1] matching img_to_task convention."""
    ys = torch.arange(H, device=device).float()
    xs = torch.arange(W, device=device).float()
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    g = torch.stack([2 * yy / (H - 1) - 1, 2 * xx / (W - 1) - 1], dim=-1)
    return g.view(H * W, 2)


# ---------- decoder (trained from scratch; R tokens -> full image) ----------

def _build_mlp(dim_in, dim_hid, dim_out, depth):
    layers = []
    d = dim_in
    for _ in range(depth - 1):
        layers += [nn.Linear(d, dim_hid), nn.ReLU()]
        d = dim_hid
    layers += [nn.Linear(d, dim_out)]
    return nn.Sequential(*layers)


class TransformerDecoder(nn.Module):
    """TNP-style decoder operating on (xc, yc) point tokens.

    The R context tokens (coordinate + colour) are embedded and passed through a
    TransformerEncoder; a set of query tokens (the full-image target coordinates)
    cross-attend to the encoded context and each query is decoded to an RGB
    value. Trained from scratch (the pretrained NP model is used only to obtain
    the R points for the NP-based methods).

    dim_y is the colour dimension (3 for CelebA RGB).
    """
    def __init__(self, dim_x=2, dim_y=3, d_model=64, emb_depth=4,
                 dim_feedforward=128, nhead=4, num_layers=6, head_depth=3):
        super().__init__()
        self.ctx_embedder = _build_mlp(dim_x + dim_y, d_model, d_model, emb_depth)
        self.qry_embedder = _build_mlp(dim_x, d_model, d_model, emb_depth)

        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout=0.0,
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout=0.0,
            batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers)

        self.head = _build_mlp(d_model, d_model, dim_y, head_depth)

    def forward(self, xc, yc, xt):
        # xc: (B, R, 2), yc: (B, R, dim_y), xt: (B, T, 2)
        ctx = self.ctx_embedder(torch.cat([xc, yc], dim=-1))   # (B, R, d)
        mem = self.encoder(ctx)                                # (B, R, d)
        qry = self.qry_embedder(xt)                            # (B, T, d)
        dec = self.decoder(qry, mem)                           # (B, T, d)
        return self.head(dec)                                  # (B, T, dim_y)


# ---------- token-set construction (random method) ----------

def _img_to_random_context(x, R):
    """random method: sample R uniform random pixels per image as (xc, yc).
    x: (B, C, H, W) in [0, 1]. Returns xc:(B, R, 2) in [-1,1],
    yc:(B, R, C) in [-0.5, 0.5] (same convention as img_to_task)."""
    B, C, H, W = x.shape
    N = H * W
    flat = x.view(B, C, N)
    idxs = torch.rand(B, N, device=x.device).argsort(-1)[:, :R]   # (B, R)
    x1 = idxs // W
    x2 = idxs % W
    xc = torch.stack([
        2 * x1.float() / (H - 1) - 1,
        2 * x2.float() / (W - 1) - 1,
    ], dim=-1)
    yc = torch.gather(flat, -1, idxs.unsqueeze(1).expand(-1, C, -1)).transpose(-2, -1) - 0.5
    return xc, yc


def img_to_full_target(x):
    """Every pixel as a (xt, yt) target token.
    x: (B, C, H, W) in [0,1]. Returns xt:(B, H*W, 2) in [-1,1],
    yt:(B, H*W, C) in [-0.5, 0.5]."""
    B, C, H, W = x.shape
    xt = full_image_xt(H, W, x.device).unsqueeze(0).expand(B, -1, -1).contiguous()
    yt = x.view(B, C, H * W).transpose(-2, -1) - 0.5
    return xt, yt


# ---------- compress optimization (same as classify.py) ----------

def grid_representatives(img, num_repr):
    """Evenly spaced g x g pixel grid (cell centers) and the image values at those pixels."""
    B, C, H, W = img.shape
    g = int(round(num_repr ** 0.5))
    if g * g != num_repr:
        raise ValueError(f'grid init requires num_repr to be a perfect square, got {num_repr}')

    rows = ((torch.arange(g, device=img.device) + 0.5) * H / g).long()
    cols = ((torch.arange(g, device=img.device) + 0.5) * W / g).long()
    r, c = torch.meshgrid(rows, cols, indexing='ij')
    r, c = r.reshape(-1), c.reshape(-1)

    # same coordinate / value conventions as img_to_task
    xc = torch.stack([2*r.float()/(H-1) - 1, 2*c.float()/(W-1) - 1], -1)
    xc = xc[None].repeat(B, 1, 1)
    yc = img[:, :, r, c].transpose(-2, -1) - 0.5
    return xc, yc


def replace_with_representatives(batch, num_repr, init_method, img=None):
    """Build batch_tr whose xc/yc are `num_repr` representative points and whose
    targets (xt/yt) are the original context points. Same as classify.py (which is
    ported from emnist.py); only the value dimension is taken from the batch (RGB).

    random: locations are context random + values are f(x,y) and fixed
    grid: locations are constant distributed over image grid + values are f(x,y) and fixed
    values: locations are context random and fixed + values are f(x,y) and learned
    locations: locations are context random and learned + values are f(x,y) and fixed
    full-ctx: locations are context random and learned + values are f(x,y) and learned.
    full-uni: locations are uniform random and learned + values are f(x,y) and learned.
    """
    B = len(batch.xc)
    R = num_repr
    device = batch.xc.device

    learn_x = init_method in ('locations', 'full-ctx', 'full-uni')
    learn_y = init_method in ('values', 'full-ctx', 'full-uni')

    if init_method == 'grid':
        assert img is not None, 'grid init requires the source images'
        new_xc, new_yc = grid_representatives(img, R)
    else:
        xc_min = batch.xc.amin(dim=(0, 1), keepdim=True)   # (1, 1, 2)
        xc_max = batch.xc.amax(dim=(0, 1), keepdim=True)
        yc_min = batch.yc.min(dim=1, keepdim=True).values
        yc_max = batch.yc.max(dim=1, keepdim=True).values
        new_xc = xc_min + (xc_max - xc_min) * torch.rand(B, R, 2, device=device)
        new_yc = yc_min + (yc_max - yc_min) * torch.rand(B, R, batch.yc.shape[-1], device=device)

        if init_method != 'full-uni':
            n = min(num_repr, batch.xc.shape[1])
            idx = torch.randperm(batch.xc.shape[1])[:n]
            new_xc[:, :n] = batch.xc[:, idx].clone()
            new_yc[:, :n] = batch.yc[:, idx].clone()

    if learn_y:
        new_yc = (new_yc + 0.5).clamp(1e-6, 1 - 1e-6)
        new_yc_raw = torch.logit(new_yc)
        new_yc_raw.requires_grad_()
        new_yc = torch.sigmoid(new_yc_raw) - 0.5

    if learn_x:
        new_xc = new_xc.clamp(-1 + 1e-6, 1 - 1e-6)
        new_xc_raw = torch.atanh(new_xc)
        new_xc_raw.requires_grad_()
        new_xc = torch.tanh(new_xc_raw)

    batch_tr = type(batch)()
    batch_tr.xc = new_xc
    batch_tr.yc = new_yc
    if learn_x:
        batch_tr.xc_raw = new_xc_raw
    if learn_y:
        batch_tr.yc_raw = new_yc_raw
    batch_tr.xt = batch.xc.clone()
    batch_tr.yt = batch.yc.clone()
    batch_tr.x = torch.cat([batch_tr.xc, batch_tr.xt], dim=1)
    batch_tr.y = torch.cat([batch_tr.yc, batch_tr.yt], dim=1)
    return batch_tr


def _collect_learnable_pts(batch_tr):
    # only *_raw tensors are learnable; empty for 'random' / 'grid'
    pts = []
    if hasattr(batch_tr, 'xc_raw'):
        pts.append(batch_tr.xc_raw)
    if hasattr(batch_tr, 'yc_raw'):
        pts.append(batch_tr.yc_raw)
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


def compress_context(np_model, x, R,
                     epochs=None, lr=None, init_method=None):
    """Per-image compress optimization (no validation / no visualization), as in
    classify.py. Learns R representative points per image so the NP model
    reconstructs the full image (context = target = all pixels). Returns the
    optimized (xc, yc) reprs, detached."""
    # resolved at call time: the __main__ loop reassigns the COMPRESS_INIT global
    init_method = init_method or COMPRESS_INIT
    epochs = epochs or COMPRESS_EPOCHS       # globals, so --compress_epochs / --compress_lr apply
    lr = lr or COMPRESS_LR
    device = x.device
    batch = img_to_same_ctx_target(x)        # xc = xt = full image, yc = yt
    for k, v in batch.items():
        batch[k] = v.to(device)

    batch_tr = replace_with_representatives(batch, R, init_method, img=x)
    learnable_pts = _collect_learnable_pts(batch_tr)
    if not learnable_pts:
        # random / grid: representatives are fixed, nothing to optimize
        return batch_tr.xc.detach(), batch_tr.yc.detach()

    opt = torch.optim.Adam(learnable_pts, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    np_model.eval()
    use_amp = device.type == 'cuda' if isinstance(device, torch.device) \
        else str(device).startswith('cuda')
    for _ in range(epochs):
        opt.zero_grad()
        _decode_yc(batch_tr)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            if MODEL_NAME in FNP_FAMILY:
                outs = np_model(batch_tr, compress=True, compute_ll=False)  # no likelihood ODE
                loss = outs.loss.mean()
            else:
                outs = np_model(batch_tr)
                loss = outs.tar_nll
        loss.backward()
        opt.step()
        scheduler.step()

    _decode_yc(batch_tr)
    return batch_tr.xc.detach(), batch_tr.yc.detach()


# ---------- precompute / cache compressed tokens (save_data - KEEP!) ----------

SAVE_DIR = 'output/compressed_celeba'  # folder where save_data writes .pt files


def _cache_path(loader_name):
    """Path of the cached compressed-token file for the current MODEL_NAME /
    COMPRESS_INIT / R globals and the given loader name."""
    init_name = LEGACY_CACHE_NAME.get(COMPRESS_INIT, COMPRESS_INIT)
    return osp.join(SAVE_DIR, f'{MODEL_NAME}_{init_name}_{R}_{loader_name}.pt')


def save_data(loader, loader_name, np_model, device=DEVICE):
    """Run the compress optimization over every batch of `loader` and save the
    resulting (xc, yc) reprs plus the full-image targets (xt, yt) to one file.

    Output path: SAVE_DIR/{MODEL_NAME}_{COMPRESS_INIT}_{R}_{loader_name}.pt
    The file holds a dict with 'xc' (N, R, 2), 'yc' (N, R, C),
    'xt' (N, H*W, 2) and 'yt' (N, H*W, C).
    Skips the optimization if that file already exists (as in classify.py)."""
    path = _cache_path(loader_name)
    if osp.exists(path):
        print(f'[save_data] {path} exists, skipping')
        return path

    xcs, ycs, xts, yts = [], [], [], []
    for x, _ in tqdm(loader, ascii=True, desc=f'save-{loader_name}'):
        x = x.to(device)
        xc, yc = compress_context(np_model, x, R)   # detached reprs
        xt, yt = img_to_full_target(x)
        xcs.append(xc.cpu())
        ycs.append(yc.cpu())
        xts.append(xt.cpu())
        yts.append(yt.cpu())

    data = {
        'xc': torch.cat(xcs, dim=0),
        'yc': torch.cat(ycs, dim=0),
        'xt': torch.cat(xts, dim=0),
        'yt': torch.cat(yts, dim=0),
    }
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save(data, path)
    print(f'[save_data] wrote {data["xc"].shape[0]} samples to {path}')
    return path


# ---------- reconstruction metrics (pure torch: MSE / PSNR / SSIM) ----------

def _gaussian_window(window_size=11, sigma=1.5, channels=3, device='cpu'):
    coords = torch.arange(window_size, device=device).float() - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(1)
    win2d = (g @ g.t()).unsqueeze(0).unsqueeze(0)          # (1,1,ws,ws)
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


def _ssim(img1, img2, window, window_size=11):
    """Mean SSIM over the batch. imgs: (B, C, H, W) in [0,1]."""
    C = img1.shape[1]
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
    return ssim_map.mean()


def recon_metrics(pred_img, true_img, window):
    """pred_img, true_img: (B, C, H, W) in [0,1].
    Returns (sum_mse, sum_psnr, sum_ssim, count) accumulated over the batch so
    epoch-level means can be formed by the caller."""
    B = pred_img.shape[0]
    # per-image MSE (mean over C,H,W)
    mse = ((pred_img - true_img) ** 2).flatten(1).mean(dim=1)          # (B,)
    psnr = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))              # (B,)
    ssim = _ssim(pred_img, true_img, window)                          # scalar mean
    return (mse.sum().item(), psnr.sum().item(), ssim.item() * B, B)


def _tokens_to_img(xt, yt, shape):
    """Rebuild a (B, C, H, W) image in [0,1] from full-grid tokens.
    Assumes xt is the row-major full grid produced by full_image_xt (so we can
    reshape directly without scatter)."""
    C, H, W = shape
    # yt: (B, H*W, C) in [-0.5, 0.5]
    img = (yt + 0.5).transpose(1, 2).reshape(-1, C, H, W)
    return img.clamp(0, 1)


# ---------- token-batch iteration per method ----------

def _iter_token_batches(loader, method, np_model, device, loader_name, desc):
    """Yield (xc, yc, xt, yt) batches for a run.

    full-ctx / full-uni / values / locations / grid (COMPRESS_INITS):
             load reprs + full-image targets from the save_data cache at
             _cache_path(loader_name) when it exists; otherwise build them per
             batch with compress_context (as classify.py does).
    random : sample R random pixels per image on the fly (resampled every epoch)
             and build full-image targets directly from the image.
    full   : context IS the whole image (all pixels preserved); context and
             target are both the full grid. No cache, np_model unused - the
             reconstruction upper bound."""
    if method in COMPRESS_INITS and method != 'random':
        path = _cache_path(loader_name)
        if not osp.exists(path):
            print(f"[cache] {path} missing: running compress_context per batch")
            for x, _ in tqdm(loader, ascii=True, desc=desc):
                x = x.to(device)
                xc, yc = compress_context(np_model, x, R, init_method=method)
                xt, yt = img_to_full_target(x)
                yield xc, yc, xt, yt
            return
        cache = torch.load(path, map_location='cpu')
        bs = loader.batch_size or 1
        N = cache['xc'].shape[0]
        for i in tqdm(range(0, N, bs), ascii=True, desc=desc):
            xc = cache['xc'][i:i + bs].to(device)
            yc = cache['yc'][i:i + bs].to(device)
            xt = cache['xt'][i:i + bs].to(device)
            yt = cache['yt'][i:i + bs].to(device)
            yield xc, yc, xt, yt
        return

    if method == 'random':
        for x, _ in tqdm(loader, ascii=True, desc=desc):
            x = x.to(device)
            xc, yc = _img_to_random_context(x, R)
            xt, yt = img_to_full_target(x)
            yield xc, yc, xt, yt
        return

    if method == 'full':
        # full-image mode: the context IS the whole image (all pixels), so the
        # image is preserved - context and target are both the full grid. No
        # cache is ever touched and np_model is irrelevant. Serves as the
        # reconstruction upper bound (the decoder sees every pixel).
        for x, _ in tqdm(loader, ascii=True, desc=desc):
            x = x.to(device)
            xt, yt = img_to_full_target(x)
            yield xt, yt, xt, yt
        return

    raise ValueError(f'unknown method: {method}')


# ---------- train / test one epoch ----------

def _run_epoch(decoder, loader, method, np_model, optimizer, device,
               window, desc, loader_name):
    is_train = optimizer is not None
    decoder.train(is_train)

    loss_sum, n = 0.0, 0
    mse_sum, psnr_sum, ssim_sum, cnt = 0.0, 0.0, 0.0, 0
    for xc, yc, xt, yt in _iter_token_batches(
            loader, method, np_model, device, loader_name, desc):
        if is_train:
            pred = decoder(xc, yc, xt)
            loss = F.mse_loss(pred, yt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                pred = decoder(xc, yc, xt)
                loss = F.mse_loss(pred, yt)

        bs = xc.size(0)
        loss_sum += loss.item() * bs
        n += bs

        with torch.no_grad():
            pred_img = _tokens_to_img(xt, pred.detach(), IMG_SHAPE)
            true_img = _tokens_to_img(xt, yt, IMG_SHAPE)
            s_mse, s_psnr, s_ssim, c = recon_metrics(pred_img, true_img, window)
            mse_sum += s_mse
            psnr_sum += s_psnr
            ssim_sum += s_ssim
            cnt += c

    return {
        'loss': loss_sum / n,
        'mse': mse_sum / cnt,
        'psnr': psnr_sum / cnt,
        'ssim': ssim_sum / cnt,
    }


# ---------- full run for one method (train + evaluate over epochs, graph) ----------

def run_method(method, train_loader, test_loader, np_model, num_classes_unused=None,
               epochs=DECODER_EPOCHS, lr=1e-3, device=DEVICE, out_dir='output/repr_celeba'):
    """Train a fresh decoder for `method`, recording train + test MSE/SSIM/PSNR
    each epoch, then save one graph per metric (train and test curves together).

    Returns the per-epoch history dict."""
    decoder = TransformerDecoder(dim_x=2, dim_y=IMG_SHAPE[0]).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    window = _gaussian_window(channels=IMG_SHAPE[0], device=device)

    history = {'train': [], 'test': []}
    for ep in range(epochs):
        tr = _run_epoch(decoder, train_loader, method, np_model, optimizer,
                        device, window, desc=f'{method}-train-ep{ep+1}',
                        loader_name='train')
        te = _run_epoch(decoder, test_loader, method, np_model, None,
                        device, window, desc=f'{method}-test-ep{ep+1}',
                        loader_name='test')
        history['train'].append(tr)
        history['test'].append(te)
        print(f'[{method}] ep{ep+1} '
              f'train mse={tr["mse"]:.4f} psnr={tr["psnr"]:.3f} ssim={tr["ssim"]:.4f} | '
              f'test mse={te["mse"]:.4f} psnr={te["psnr"]:.3f} ssim={te["ssim"]:.4f}')

    _save_graphs(history, method, out_dir)
    return history, decoder


def _save_graphs(history, method, out_dir):
    """Single 1x3 subplot PNG (MSE | PSNR | SSIM); each panel shows the train and
    test curve vs epoch. Filename encodes model / init / R / method so sweeps
    don't collide."""
    os.makedirs(out_dir, exist_ok=True)
    epochs = range(1, len(history['train']) + 1)
    tag = f'{MODEL_NAME}_{COMPRESS_INIT}_R{R}_{method}'
    metrics = ('mse', 'psnr', 'ssim')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, metrics):
        tr = [h[metric] for h in history['train']]
        te = [h[metric] for h in history['test']]
        ax.plot(epochs, tr, label='train')
        ax.plot(epochs, te, label='test')
        ax.set_xlabel('epoch')
        ax.set_ylabel(metric.upper())
        ax.set_title(metric.upper())
        ax.grid(True, alpha=0.25)
        ax.legend()

    fig.suptitle(tag)
    fig.tight_layout()
    path = osp.join(out_dir, f'{tag}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'[graph] saved {path}')


# ---------- ArcFace identity similarity (test only) ----------

# insightface's recognition model ('arcface_r100_v1' inside the buffalo_l pack)
# takes an aligned 112x112 BGR face and returns a 512-d embedding. We use it
# directly (bypassing the face detector, which would fail on tiny CelebA crops).
_ARCFACE = None


def get_arcface(device=DEVICE):
    """Lazily load the insightface buffalo_l ArcFace recognition model.

    Requires `insightface` + `onnxruntime`; weights auto-download to
    ~/.insightface on first use. Returns the recognition model (its .get_feat
    handles the model's own preprocessing: BGR, /127.5-1 normalization)."""
    global _ARCFACE
    if _ARCFACE is None:
        from insightface.app import FaceAnalysis
        use_gpu = (device.type == 'cuda') if isinstance(device, torch.device) \
            else str(device).startswith('cuda')
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu \
            else ['CPUExecutionProvider']
        app = FaceAnalysis(name='buffalo_l', providers=providers)
        # pull the recognition sub-model (key 'recognition') out of the pack
        _ARCFACE = app.models['recognition']
    return _ARCFACE


def _arcface_embed(img, arcface):
    """Embed a batch of RGB images with ArcFace.

    img: (B, C, H, W) float in [0,1] (CelebA 3x32x32). We upsample to 112x112
    and let the recognition model apply its own preprocessing. Returns an
    L2-normalized (B, 512) numpy array."""
    import numpy as np
    import cv2

    # (B, C, H, W) [0,1] RGB -> upsample to 112 -> (B, H, W, C) uint8 BGR
    up = F.interpolate(img, size=(112, 112), mode='bilinear', align_corners=False)
    arr = (up.clamp(0, 1) * 255).byte().cpu().numpy().transpose(0, 2, 3, 1)  # RGB
    embs = []
    for face in arr:
        bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
        # get_feat handles BGR->blob, resize-to-input, and normalization
        emb = arcface.get_feat(bgr).flatten()
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        embs.append(emb)
    return np.stack(embs, axis=0)


def eval_identity_similarity(decoder, method, test_loader, np_model,
                             device=DEVICE, out_dir='output/repr_celeba'):
    """Mean ArcFace cosine similarity between each original test image and its
    decoder reconstruction. One scalar per configuration; appended to a shared
    results file.

    Runs on the TEST set only, using the already-trained `decoder`."""
    import numpy as np

    arcface = get_arcface(device)
    decoder.eval()

    sim_sum, cnt = 0.0, 0
    with torch.no_grad():
        for xc, yc, xt, yt in _iter_token_batches(
                test_loader, method, np_model, device, 'test',
                desc=f'{method}-arcface'):
            pred = decoder(xc, yc, xt)
            pred_img = _tokens_to_img(xt, pred, IMG_SHAPE)
            true_img = _tokens_to_img(xt, yt, IMG_SHAPE)

            e_pred = _arcface_embed(pred_img, arcface)   # (B, 512), L2-normed
            e_true = _arcface_embed(true_img, arcface)
            cos = (e_pred * e_true).sum(axis=1)          # (B,)
            sim_sum += float(cos.sum())
            cnt += cos.shape[0]

    mean_sim = sim_sum / max(cnt, 1)
    tag = f'{MODEL_NAME}_{COMPRESS_INIT}_R{R}_{method}'
    print(f'[arcface] {tag} mean cosine similarity = {mean_sim:.4f} (N={cnt})')
    _save_identity_result(tag, method, mean_sim, cnt, out_dir)
    return mean_sim


def _save_identity_result(tag, method, mean_sim, n, out_dir):
    """Append one row per configuration to a shared CSV of ArcFace results."""
    os.makedirs(out_dir, exist_ok=True)
    path = osp.join(out_dir, 'arcface_identity.csv')
    write_header = not osp.exists(path)
    with open(path, 'a') as f:
        if write_header:
            f.write('model,init,R,method,arcface_cos_sim,n\n')
        f.write(f'{MODEL_NAME},{COMPRESS_INIT},{R},{method},{mean_sim:.6f},{n}\n')
    print(f'[arcface] appended result to {path}')


# ---------- entry point (sweeps mirror classify.py) ----------

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='CelebA reconstruction from R point tokens.')
    p.add_argument('--methods', nargs='+', default=['ours'], choices=['ours', 'random', 'full'],
                   help="ours: R points learned with the NP. random: R random pixels. "
                        "full: all 1024 pixels (upper bound).")
    p.add_argument('--models', nargs='+', default=['cnp', 'tnpd'], help="NP models used by 'ours'")
    p.add_argument('--R', nargs='+', type=int, default=[10, 25, 49])
    p.add_argument('--inits', nargs='+', default=['full-ctx', 'full-uni'],
                   choices=['grid', 'values', 'locations', 'full-ctx', 'full-uni'],
                   help="how 'ours' initialises / learns the points")
    p.add_argument('--build_cache', action='store_true',
                   help="compress the whole train + test set once and save it to output/compressed_celeba/ "
                        "before training (strongly recommended for 'ours')")
    p.add_argument('--cache_only', action='store_true', help='only build the caches, do not train')
    p.add_argument('--epochs', type=int, default=DECODER_EPOCHS, help='decoder training epochs')
    p.add_argument('--compress_epochs', type=int, default=COMPRESS_EPOCHS,
                   help='Adam steps per image when learning the points')
    p.add_argument('--compress_lr', type=float, default=COMPRESS_LR)
    p.add_argument('--arcface', action='store_true',
                   help='also measure identity preservation with ArcFace (needs insightface + onnxruntime)')
    args = p.parse_args()
    if args.cache_only:
        args.build_cache = True
    COMPRESS_EPOCHS, COMPRESS_LR = args.compress_epochs, args.compress_lr

    torch.manual_seed(0)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(0)

    train_dataset = CelebA(train=True)
    test_dataset = CelebA(train=False)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    def fit(method, np_model):
        _, decoder = run_method(method, train_loader, test_loader, np_model, epochs=args.epochs)
        if args.arcface:
            eval_identity_similarity(decoder, method, test_loader, np_model)

    if 'full' in args.methods and not args.cache_only:
        COMPRESS_INIT = 'full'
        print('==== method: full (all pixels) ====')
        fit('full', None)

    for r in args.R:
        R = r
        if 'random' in args.methods and not args.cache_only:
            COMPRESS_INIT = 'random'
            print(f'==== method: random  R: {R} ====')
            fit('random', None)
        if 'ours' not in args.methods:
            continue

        for model in args.models:
            MODEL_NAME = model
            model_cls = getattr(load_module(f'models/{MODEL_NAME}.py'), MODEL_NAME.upper())
            with open(f'configs/celeba/{MODEL_NAME}.yaml', 'r') as f:
                config = yaml.safe_load(f)
            np_model = model_cls(**config).to(DEVICE)
            ckpt = torch.load(osp.join(f'output/results/celeba/{MODEL_NAME}/base', 'ckpt.tar'),
                              map_location=DEVICE)
            np_model.load_state_dict(ckpt.model if hasattr(ckpt, 'model') else ckpt['model'])

            for init in args.inits:
                COMPRESS_INIT = init
                print(f'==== method: ours  model: {MODEL_NAME}  init: {init}  R: {R} ====')
                if args.build_cache:
                    save_data(train_loader, 'train', np_model, DEVICE)
                    save_data(test_loader, 'test', np_model, DEVICE)
                if not args.cache_only:
                    fit(init, np_model)
