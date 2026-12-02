"""Experiment 2 (paper TODO, Sec. "CelebA: attribute classification from representative sets"):
macro-F1 for Chubby / Male / Oval_Face from FROZEN representative sets, on the full split
(train: all 182,637 rows of train.pt = official train+valid; test: all 19,962 rows of eval.pt).

Representations (--repr):
  np     : celeba_classify.py caches output/compressed_celeba/{model}_{ctx|uni}_{R}_{train,test}.pt
           (the only fitted NP representations of the training set; R = 10, 25, 49)
  pps    : PPS-VAE distinct selected pixels, results_full/repr/pps-M{M}-s{seed}-{train,eval}.pt
  random : R distinct uniformly random observed pixels per image, fixed per image (--repr_seed)
  full   : all 1,024 pixels (reference)
No labels are used to build any representation.

Classifier: the MNIST token Transformer of np_research/classify.py (MLP embedder 4 layers,
d_model 64, 6 pre-norm encoder layers, 4 heads, FF 128, no dropout), dim_y = 3, with a key-padding
mask so PPS-VAE's variable distinct-pixel count is handled. --pool mean (masked mean) or cls.
Fixed --epochs (20), Adam lr 1e-3, no validation and no checkpoint selection: the final model is
scored once on the test set. One multi-label head (3 logits, BCE) by default; --separate trains one
classifier per attribute. Labels: data/celeba/index_{train,eval}.pt from build_celeba_index.py.

Writes a row per attribute to results_full/classification.csv and the test logits to
results_full/cls_preds/<tag>.pt (for paired bootstrap in summarize_full.py).

    python pps-vae/eval/classify_attrs.py --repr np --model tnpd --init ctx --R 49 --seed 0
    python pps-vae/eval/classify_attrs.py --repr pps --M 49 --seed 0
    python pps-vae/eval/classify_attrs.py --repr random --R 49 --seed 0
    python pps-vae/eval/classify_attrs.py --repr full --seed 0 --bs 128
"""
import argparse
import csv
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from full_common import FULL_OUT, INDEX_DIR, REPR_DIR, grid_xt, load_images

ATTRS = ('Chubby', 'Male', 'Oval_Face')


# ---------------- classifier (np_research/classify.py TransformerClassifier, dim_y = 3) ----------------
def _build_mlp(dim_in, dim_hid, dim_out, depth):
    """Same recipe as classify.py _build_mlp (depth Linear layers, ReLU between)."""
    layers = []
    d = dim_in
    for _ in range(depth - 1):
        layers += [nn.Linear(d, dim_hid), nn.ReLU()]
        d = dim_hid
    layers += [nn.Linear(d, dim_out)]
    return nn.Sequential(*layers)


class TokenClassifier(nn.Module):
    def __init__(self, n_out, pool='mean', dim_x=2, dim_y=3, d_model=64, emb_depth=4,
                 dim_feedforward=128, nhead=4, num_layers=6):
        super().__init__()
        self.pool = pool
        self.embedder = _build_mlp(dim_x + dim_y, d_model, d_model, emb_depth)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, 0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        if pool == 'cls':
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls_token, std=0.02)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, xc, yc, mask=None):
        """mask: [B,N] bool, True = real token (None = all real)."""
        emb = self.embedder(torch.cat([xc, yc], -1))
        if self.pool == 'cls':
            emb = torch.cat([self.cls_token.expand(emb.shape[0], -1, -1), emb], 1)
            if mask is not None:
                mask = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        enc = self.encoder(emb, src_key_padding_mask=None if mask is None else ~mask)
        if self.pool == 'cls':
            return self.head(enc[:, 0])
        if mask is None:
            return self.head(enc.mean(1))
        m = mask.unsqueeze(-1).float()
        return self.head((enc * m).sum(1) / m.sum(1).clamp_min(1))


# ---------------- representations ----------------
def np_cache(model, init, R, split):
    from np_cache_eval import check_alignment, load_cache
    assert check_alignment(model, init, R, split, n_check=200), f'{model}_{init}_{R}_{split} cache misaligned'
    c = load_cache(model, init, R, split)
    return c['xc'].float().clone(), c['yc'].float().clone(), None


def pps_repr(M, seed, split):
    path = os.path.join(REPR_DIR, f'pps-M{M}-s{seed}-{split}.pt')
    if not os.path.exists(path):
        raise SystemExit(f'missing {path}: run  python pps-vae/eval/pps_full.py --M {M} --split {split} --seed {seed}')
    r = torch.load(path)
    return r['xc'], r['yc'], r['mask']


def random_repr(R, split, seed):
    imgs = load_images(split)
    g = torch.Generator().manual_seed(seed * 7919 + (0 if split == 'train' else 1))
    grid = grid_xt()
    xcs, ycs = [], []
    for i in range(0, len(imgs), 8192):
        x = imgs[i:i + 8192].float().div(255).view(-1, 3, 1024).transpose(1, 2) - 0.5
        idx = torch.rand(x.shape[0], 1024, generator=g).argsort(1)[:, :R]
        xcs.append(grid[idx]); ycs.append(x.gather(1, idx[..., None].expand(-1, -1, 3)))
    return torch.cat(xcs), torch.cat(ycs), None


class FullImages:
    """All 1,024 pixels, built per batch from uint8 images on the GPU."""
    def __init__(self, split, dev):
        self.x = load_images(split).to(dev)
        self.grid = grid_xt(dev)

    def __len__(self):
        return len(self.x)

    def batch(self, idx):
        y = self.x[idx].float().div(255).view(len(idx), 3, 1024).transpose(1, 2) - 0.5
        return self.grid.expand(len(idx), -1, -1), y, None


class Tensors:
    def __init__(self, xc, yc, mask, dev):
        self.xc, self.yc = xc.to(dev), yc.to(dev)
        self.mask = None if mask is None else mask.to(dev)

    def __len__(self):
        return len(self.xc)

    def batch(self, idx):
        return self.xc[idx], self.yc[idx], None if self.mask is None else self.mask[idx]


def labels(split, names):
    path = os.path.join(INDEX_DIR, f'index_{split}.pt')
    if not os.path.exists(path):
        raise SystemExit(f'missing {path}: run  python pps-vae/eval/build_celeba_index.py')
    d = torch.load(path)
    return d['attrs'][:, [d['attr_names'].index(n) for n in names]].float()


def macro_f1(pred, true):
    """Binary macro-F1 = mean of the F1 of the positive and of the negative class (sklearn average='macro')."""
    f1s = []
    for c in (1, 0):
        tp = ((pred == c) & (true == c)).sum().item()
        fp = ((pred == c) & (true != c)).sum().item()
        fn = ((pred != c) & (true == c)).sum().item()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return sum(f1s) / 2, f1s[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repr', choices=['np', 'pps', 'random', 'full'], required=True)
    p.add_argument('--model', choices=['cnp', 'tnpd'])
    p.add_argument('--init', choices=['ctx', 'uni'])
    p.add_argument('--R', type=int)
    p.add_argument('--M', type=int)
    p.add_argument('--pps_seed', type=int, default=0, help='which PPS-VAE sampling seed to use as input')
    p.add_argument('--repr_seed', type=int, default=0, help='random-pixel selection seed')
    p.add_argument('--seed', type=int, default=0, help='classifier seed')
    p.add_argument('--pool', choices=['mean', 'cls'], default='mean')
    p.add_argument('--attrs', nargs='+', default=list(ATTRS))
    p.add_argument('--separate', action='store_true', help='one classifier per attribute')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--max_train', type=int, default=0, help='sanity runs only')
    p.add_argument('--max_test', type=int, default=0, help='sanity runs only')
    a = p.parse_args()
    dev = 'cuda'

    if a.repr == 'np':
        assert a.model and a.init and a.R in (10, 25, 49), '--repr np needs --model --init --R {10,25,49}'
        name, budget = f'np-{a.model}-{a.init}', a.R
        tr, te = (Tensors(*np_cache(a.model, a.init, a.R, s), dev) for s in ('train', 'eval'))
    elif a.repr == 'pps':
        assert a.M, '--repr pps needs --M'
        name, budget = f'pps-s{a.pps_seed}', a.M
        tr, te = (Tensors(*pps_repr(a.M, a.pps_seed, s), dev) for s in ('train', 'eval'))
    elif a.repr == 'random':
        assert a.R, '--repr random needs --R'
        name, budget = f'random-s{a.repr_seed}', a.R
        tr, te = (Tensors(*random_repr(a.R, s, a.repr_seed), dev) for s in ('train', 'eval'))
    else:
        name, budget = 'full', 1024
        tr, te = FullImages('train', dev), FullImages('eval', dev)

    ytr, yte = labels('train', a.attrs).to(dev), labels('eval', a.attrs).to(dev)
    assert len(ytr) == len(tr) and len(yte) == len(te), 'labels and representations have different row counts'
    ntr = a.max_train or len(tr)
    nte = a.max_test or len(te)
    groups = [[n] for n in a.attrs] if a.separate else [list(a.attrs)]
    tag = f'{name}-R{budget}-{a.pool}-{"sep" if a.separate else "joint"}-c{a.seed}' + \
          (f'-tr{ntr}' if a.max_train else '')
    print(f'===> {tag}: train {ntr}, test {nte}, attrs {a.attrs}', flush=True)

    rows, logits_all = [], {}
    for grp in groups:
        cols = [a.attrs.index(n) for n in grp]
        torch.manual_seed(a.seed)
        clf = TokenClassifier(len(grp), a.pool).to(dev)
        opt = torch.optim.Adam(clf.parameters(), lr=a.lr)
        t0 = time.time()
        for ep in range(a.epochs):
            clf.train()
            perm = torch.randperm(ntr, device=dev)
            tot = 0.
            for i in range(0, ntr, a.bs):
                idx = perm[i:i + a.bs]
                xc, yc, m = tr.batch(idx)
                loss = F.binary_cross_entropy_with_logits(clf(xc, yc, m), ytr[idx][:, cols])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            print(f'  [{",".join(grp)}] epoch {ep + 1}/{a.epochs} train BCE {tot / ntr:.4f} '
                  f'({time.time() - t0:.0f}s)', flush=True)
        clf.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, nte, 1024):
                idx = torch.arange(i, min(nte, i + 1024), device=dev)
                outs.append(clf(*te.batch(idx)))
        logit = torch.cat(outs)
        for j, n in enumerate(grp):
            pred, true = (logit[:, j] > 0).long(), yte[:nte, cols[j]].long()
            f1, f1pos = macro_f1(pred, true)
            acc = (pred == true).float().mean().item()
            logits_all[n] = logit[:, j].cpu()
            rows.append({'repr': name, 'R': budget, 'model': a.model or '', 'init': a.init or '',
                         'pool': a.pool, 'heads': 'sep' if a.separate else 'joint', 'clf_seed': a.seed,
                         'attr': n, 'macro_f1': f'{100 * f1:.2f}', 'f1_pos': f'{100 * f1pos:.2f}',
                         'acc': f'{100 * acc:.2f}', 'pos_rate_test': f'{true.float().mean().item():.4f}',
                         'n_train': ntr, 'n_test': nte, 'epochs': a.epochs})
            print(f'RESULT {tag} {n}: macro-F1 {100 * f1:.2f}  F1(pos) {100 * f1pos:.2f}  acc {100 * acc:.2f}',
                  flush=True)

    os.makedirs(os.path.join(FULL_OUT, 'cls_preds'), exist_ok=True)
    torch.save({'logits': logits_all, 'labels': yte[:nte].cpu(), 'attrs': a.attrs, 'args': vars(a)},
               os.path.join(FULL_OUT, 'cls_preds', f'{tag}.pt'))
    path = os.path.join(FULL_OUT, 'classification.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            wr.writeheader()
        wr.writerows(rows)


if __name__ == '__main__':
    main()
