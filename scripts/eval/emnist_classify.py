"""
Classification of EMNIST images via a transformer that operates on (xc, yc)
point tokens.

A single classifier architecture is used everywhere: TransformerClassifier
(MLP token embedder + TransformerEncoder + mean-pool + linear head). It takes a
variable-length set of (coordinate, value) tokens, so all three baselines below
just differ in HOW the token set is produced from each image:

  baseline1: use the image as-is  -> all 784 pixels become tokens.
  baseline2: sample R random pixels per image -> R tokens.
  ours:      run the compress optimization (emnist.py-style) on each image with
             the given NP model to learn R representative points, then use those
             R reprs as tokens. context size = target size = full image (784).

Train / evaluate with `train(...)` and `test(...)`; both take a data loader and
a baseline name and report loss + accuracy.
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

from data.image import img_to_same_ctx_target
from data.emnist import EMNIST
from utils.misc import load_module


# ---------- global parameters ----------

R = 25                 # number of representative / sampled points (baseline2, ours)
MODEL_NAME = 'tnpa'     # NP model used by the 'ours' baseline (cnp, tnpa, fnp, ...)
TARGET_SIZE = 784      # full image (28*28); context = target = TARGET_SIZE for 'ours'
COMPRESS_EPOCHS = 10
COMPRESS_LR = 5e-2
COMPRESS_INIT = 'full-ctx'  # one of COMPRESS_INITS (see replace_with_representatives)
COMPRESS_INITS = ['full-ctx', 'full-uni']
CLASS_RANGE = [0, 10]  # EMNIST classes used (num_classes = CLASS_RANGE[1] - CLASS_RANGE[0])
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# FNP-style models: forward takes compress=True and exposes outs.loss instead of
# outs.tar_nll (hardcoded copy of repr_tasks.FNP_FAMILY).
FNP_FAMILY = {'fnp', 'fnpd', 'fnpj', 'rfnp', 'ndp', 'fnp_schedules'}


# ---------- coordinate grid ----------

def full_image_xt(H=28, W=28, device='cpu'):
    """Build (H*W, 2) grid in [-1,1] matching img_to_task convention."""
    ys = torch.arange(H, device=device).float()
    xs = torch.arange(W, device=device).float()
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    g = torch.stack([2 * yy / (H - 1) - 1, 2 * xx / (W - 1) - 1], dim=-1)  # (H,W,2)
    return g.view(H * W, 2)


# ---------- transformer classifier (operates on (xc, yc) tokens directly) ----------

def _build_mlp(dim_in, dim_hid, dim_out, depth):
    """Local copy of build_mlp (same recipe as models/modules.py)."""
    layers = []
    d = dim_in
    for _ in range(depth - 1):
        layers += [nn.Linear(d, dim_hid), nn.ReLU()]
        d = dim_hid
    layers += [nn.Linear(d, dim_out)]
    return nn.Sequential(*layers)


class TransformerClassifier(nn.Module):
    """TNP-style classifier operating directly on (xc, yc) point tokens.

    Mirrors the encoder construction in models/tnp.py: an MLP embedder from
    (dim_x + dim_y) -> d_model, followed by a stack of TransformerEncoder
    layers. Token sequence length is arbitrary (number of points), independent
    of image size. We pool tokens (mean) and run a linear classification head.

    Defaults below are the values from configs/emnist/tnpa.yaml and are
    intentionally hardcoded - only num_classes is a runtime parameter.
    """
    def __init__(self, num_classes=10):
        super().__init__()
        dim_x = 2
        dim_y = 1
        d_model = 64
        emb_depth = 4
        dim_feedforward = 128
        nhead = 4
        dropout = 0.0
        num_layers = 6
        self.embedder = _build_mlp(dim_x + dim_y, d_model, d_model, emb_depth)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, xc, yc):
        # xc: (B, N, dim_x), yc: (B, N, dim_y)
        inp = torch.cat([xc, yc], dim=-1)
        emb = self.embedder(inp)
        enc = self.encoder(emb)             # no mask: every token attends to every token
        pooled = enc.mean(dim=1)            # (B, d_model)
        return self.head(pooled)


class TransformerClassifierCLS(nn.Module):
    """Same as TransformerClassifier but with a learnable [CLS] token instead of
    mean-pooling (BERT/ViT style).

    A single learnable token (not derived from any (x, y) point) is prepended to
    the point-token sequence. Since the encoder is unmasked, the CLS token
    attends to every point token and aggregates the set; only its output is fed
    to the classification head. Position carries no meaning here (coordinates
    live in xc/yc, no positional encoding), so prepending at index 0 is safe.

    Defaults match TransformerClassifier (configs/emnist/tnpa.yaml).
    """
    def __init__(self, num_classes=10):
        super().__init__()
        dim_x = 2
        dim_y = 1
        d_model = 64
        emb_depth = 4
        dim_feedforward = 128
        nhead = 4
        dropout = 0.0
        num_layers = 6
        self.embedder = _build_mlp(dim_x + dim_y, d_model, d_model, emb_depth)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, xc, yc):
        # xc: (B, N, dim_x), yc: (B, N, dim_y)
        B = xc.size(0)
        inp = torch.cat([xc, yc], dim=-1)
        emb = self.embedder(inp)                  # (B, N, d_model)
        cls = self.cls_token.expand(B, -1, -1)    # (B, 1, d_model)
        seq = torch.cat([cls, emb], dim=1)        # (B, N+1, d_model)
        enc = self.encoder(seq)                   # every token attends to every token
        cls_out = enc[:, 0]                       # (B, d_model): only the CLS token
        return self.head(cls_out)


# ---------- token-set construction (one per baseline) ----------

def img_to_full_context(x):
    """baseline1: every pixel becomes a token.
    x: (B, 1, H, W) in [0,1]. Returns xc:(B, H*W, 2) in [-1,1],
    yc:(B, H*W, 1) in [-0.5, 0.5] (same convention as img_to_task)."""
    B, C, H, W = x.shape
    xc = full_image_xt(H, W, x.device).unsqueeze(0).expand(B, -1, -1).contiguous()
    yc = x.view(B, C, H * W).transpose(-2, -1) - 0.5
    return xc, yc


def _img_to_random_context(x, R):
    """baseline2: sample R uniform random pixels per image as (xc, yc).
    x: (B, 1, H, W) in [0, 1]. Returns xc:(B, R, 2) in [-1,1], yc:(B, R, 1) in [-0.5, 0.5]."""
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


# ---------- compress optimization (ported from emnist.py, for 'ours') ----------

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
    targets (xt/yt) are the original context points. Ported from emnist.py (only
    the batch_tr branch is needed here).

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
        new_yc = yc_min + (yc_max - yc_min) * torch.rand(B, R, 1, device=device)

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
    """ours: per-image compress optimization (no validation / no visualization).

    Learns R representative points per image so the NP model reconstructs the
    full image (context = target = all 784 pixels). Returns the optimized
    (xc, yc) reprs, detached. Mirrors the optimization loop in emnist.compress."""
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
    # bfloat16 autocast on CUDA: same exponent range as fp32 so the Gaussian
    # NLL won't over/underflow and no GradScaler is needed (unlike fp16).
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


# ---------- dispatch ----------

def make_context(x, baseline, np_model=None):
    """Produce (xc, yc) tokens for a batch of images `x` per the chosen baseline."""
    if baseline == 'baseline1':
        return img_to_full_context(x)
    if baseline == 'baseline2':
        return _img_to_random_context(x, R)
    if baseline == 'ours':
        if np_model is None:
            raise ValueError("baseline 'ours' requires an np_model")
        return compress_context(np_model, x, R)
    raise ValueError(f'unknown baseline: {baseline}')


# ---------- precompute / cache compressed tokens ----------

SAVE_DIR = 'output/compressed'  # folder where save_data writes the .pt files


def _cache_path(loader_name):
    """Path of the cached compressed-token file for the current MODEL_NAME /
    COMPRESS_INIT / R globals and the given loader name."""
    return osp.join(SAVE_DIR, f'{MODEL_NAME}_{COMPRESS_INIT}_{R}_{loader_name}.pt')


def save_data(loader, loader_name, np_model, device=DEVICE, label_offset=0):
    """Run the 'ours' compress optimization over every batch of `loader` and save
    the resulting (xc, yc) tokens plus labels to one file.

    Output path: SAVE_DIR/{MODEL_NAME}_{COMPRESS_INIT}_{R}_{loader_name}.pt
    The file holds a dict with 'xc' (N, R, 2), 'yc' (N, R, 1) and 'y' (N,).
    Skips the optimization if that file already exists."""
    path = _cache_path(loader_name)
    if osp.exists(path):
        print(f'[save_data] {path} exists, skipping')
        return path

    xcs, ycs, ys = [], [], []
    for x, y in tqdm(loader, ascii=True, desc=f'save-{loader_name}'):
        x = x.to(device)
        y = (y - label_offset).to(device)
        xc, yc = make_context(x, 'ours', np_model)   # detached tensors
        xcs.append(xc.cpu())
        ycs.append(yc.cpu())
        ys.append(y.cpu())

    data = {
        'xc': torch.cat(xcs, dim=0),
        'yc': torch.cat(ycs, dim=0),
        'y': torch.cat(ys, dim=0),
    }
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save(data, path)
    print(f'[save_data] wrote {data["y"].numel()} samples to {path}')
    return path


# ---------- train / test ----------

def _iter_token_batches(loader, baseline, np_model, device, label_offset,
                        loader_name, desc):
    """Yield (xc, yc, y) batches for a run.

    For baseline 'ours' it first tries to load the cached compressed tokens at
    _cache_path(loader_name); if present, it yields batches sliced from that file
    (no compress optimization). Only when the file is missing (or for other
    baselines) does it fall back to running make_context per batch."""
    cache = None
    if baseline == 'ours' and loader_name is not None and osp.exists(_cache_path(loader_name)):
        cache = torch.load(_cache_path(loader_name), map_location='cpu')
        print(f'[cache] using {_cache_path(loader_name)}')

    if cache is not None:
        bs = loader.batch_size or 1
        N = cache['y'].numel()
        for i in tqdm(range(0, N, bs), ascii=True, desc=desc):
            xc = cache['xc'][i:i + bs].to(device)
            yc = cache['yc'][i:i + bs].to(device)
            y = cache['y'][i:i + bs].to(device)
            yield xc, yc, y
        return

    for x, y in tqdm(loader, ascii=True, desc=desc):
        x = x.to(device)
        y = (y - label_offset).to(device)
        # token construction - 'ours' runs its own inner optimization and must
        # not be wrapped in torch.no_grad(); it returns detached tensors.
        xc, yc = make_context(x, baseline, np_model)
        yield xc, yc, y


def _run_epoch(classifier, loader, baseline, np_model,
               optimizer, device, label_offset, desc, loader_name=None):
    is_train = optimizer is not None
    classifier.train(is_train)

    total, correct, loss_sum = 0, 0, 0.0
    for xc, yc, y in _iter_token_batches(
            loader, baseline, np_model, device, label_offset, loader_name, desc):
        if is_train:
            logits = classifier(xc, yc)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                logits = classifier(xc, yc)
                loss = F.cross_entropy(logits, y)

        bs = y.size(0)
        loss_sum += loss.item() * bs
        correct += (logits.argmax(-1) == y).sum().item()
        total += bs

    return loss_sum / total, correct / total


def train(classifier, loader, baseline, np_model=None,
          epochs=20, lr=1e-3, device='cuda', label_offset=0):
    """Train `classifier` on token sets produced from `loader` via `baseline`.
    Prints train loss + accuracy each epoch; returns the classifier."""
    classifier.to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)
    for ep in range(epochs):
        loss, acc = _run_epoch(
            classifier, loader, baseline, np_model,
            optimizer, device, label_offset, desc=f'train-ep{ep+1}',
            loader_name='train')
        print(f'[train] ep{ep+1} loss={loss:.4f} acc={acc:.4f}')
    return classifier


def test(classifier, loader, baseline, np_model=None,
         device='cuda', label_offset=0):
    """Evaluate `classifier` on token sets produced from `loader` via `baseline`.
    Prints test loss + accuracy; returns (loss, accuracy)."""
    classifier.to(device)
    loss, acc = _run_epoch(
        classifier, loader, baseline, np_model,
        None, device, label_offset, desc='test', loader_name='test')
    print(f'[test] loss={loss:.4f} acc={acc:.4f}')
    return loss, acc

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description='EMNIST classification from R point tokens.')
    p.add_argument('--methods', nargs='+', default=['ours'], choices=['ours', 'random', 'full'],
                   help="ours: R points learned with the NP. random: R random pixels. "
                        "full: all 784 pixels (upper bound).")
    p.add_argument('--models', nargs='+', default=['fnp'], help="NP models used by 'ours'")
    p.add_argument('--R', nargs='+', type=int, default=[9, 25, 49])
    p.add_argument('--inits', nargs='+', default=['full-ctx', 'full-uni'],
                   choices=['random', 'grid', 'values', 'locations', 'full-ctx', 'full-uni'],
                   help="how 'ours' initialises / learns the points")
    p.add_argument('--build_cache', action='store_true',
                   help="compress the whole train + test set once and save it to output/compressed/ "
                        "before training (strongly recommended for 'ours')")
    p.add_argument('--cache_only', action='store_true', help='only build the caches, do not train')
    p.add_argument('--epochs', type=int, default=20, help='classifier training epochs')
    p.add_argument('--compress_epochs', type=int, default=COMPRESS_EPOCHS,
                   help='Adam steps per image when learning the points')
    p.add_argument('--compress_lr', type=float, default=COMPRESS_LR)
    p.add_argument('--class_range', nargs=2, type=int, default=CLASS_RANGE)
    args = p.parse_args()
    if args.cache_only:
        args.build_cache = True
    COMPRESS_EPOCHS, COMPRESS_LR, CLASS_RANGE = args.compress_epochs, args.compress_lr, args.class_range

    torch.manual_seed(0)
    if DEVICE == 'cuda':
        torch.cuda.manual_seed_all(0)

    train_dataset = EMNIST(train=True, class_range=CLASS_RANGE)
    test_dataset = EMNIST(train=False, class_range=CLASS_RANGE)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    num_classes = CLASS_RANGE[1] - CLASS_RANGE[0]
    label_offset = CLASS_RANGE[0]

    def fit_and_test(baseline, np_model, title):
        print(f'==== {title} ====')
        clf = TransformerClassifierCLS(num_classes=num_classes).to(DEVICE)
        clf = train(clf, train_loader, baseline, np_model, epochs=args.epochs,
                    device=DEVICE, label_offset=label_offset)
        return test(clf, test_loader, baseline, np_model, device=DEVICE, label_offset=label_offset)

    if 'full' in args.methods and not args.cache_only:
        fit_and_test('baseline1', None, 'method: full (all pixels)')

    for r in args.R:
        R = r
        if 'random' in args.methods and not args.cache_only:
            fit_and_test('baseline2', None, f'method: random  R: {R}')
        if 'ours' not in args.methods:
            continue

        for model in args.models:
            MODEL_NAME = model
            model_cls = getattr(load_module(f'models/{MODEL_NAME}.py'), MODEL_NAME.upper())
            with open(f'configs/emnist/{MODEL_NAME}.yaml', 'r') as f:
                config = yaml.safe_load(f)
            np_model = model_cls(**config).to(DEVICE)
            ckpt = torch.load(osp.join(f'output/results/emnist/{MODEL_NAME}/base', 'ckpt.tar'),
                              map_location=DEVICE)
            np_model.load_state_dict(ckpt.model if hasattr(ckpt, 'model') else ckpt['model'])

            for init in args.inits:
                COMPRESS_INIT = init
                if args.build_cache:
                    save_data(train_loader, 'train', np_model, DEVICE, label_offset)
                    save_data(test_loader, 'test', np_model, DEVICE, label_offset)
                if not args.cache_only:
                    fit_and_test('ours', np_model, f'method: ours  model: {MODEL_NAME}  init: {init}  R: {R}')
