"""PPS-VAE on the FULL CelebA-32 split (experiments 1-3).

--split eval : reconstruct all 19,962 test images (same definitions as recon_celeba32.py: ConvCNP
               decoder mean at all 1,024 pixels, plus the paste-back variant), save per-image
               metrics + uint8 reconstructions to results_full/recon/pps-M<M>-s<seed>[-paste].pt,
               and save the representation to results_full/repr/pps-M<M>-s<seed>-eval.pt.
--split train: only save the representation of all 182,637 training images (classifier input).

Representation = the DISTINCT selected pixels (duplicates collapse, as in upstream PPS_VAE.inference),
padded to M: xc [N,M,2] in [-1,1] (row, col), yc [N,M,3] = colour - 0.5, mask [N,M] bool.
Location sampling is stochastic (Gumbel, hard=True); --seed fixes it.

    python pps-vae/eval/pps_full.py --M 49 --split eval --seed 0
    python pps-vae/eval/pps_full.py --M 49 --split train --seed 0
"""
import argparse
import os

import common  # noqa: F401  (upstream on sys.path; chdir to code/src)
import torch
from models import PPS_VAE

from full_common import REPR_DIR, ResultWriter, grid_xt, load_images, per_image_metrics, to_uint8
from recon_metrics import OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--M', type=int, required=True)
p.add_argument('--split', choices=['eval', 'train'], default='eval')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--ckpt', default='', help='default: results_celeba32/ppsvae_M{M}/last.pth')
p.add_argument('--bs', type=int, default=256)
p.add_argument('--n_images', type=int, default=0)
p.add_argument('--tag_suffix', default='')
a = p.parse_args()

dev = 'cuda'
ckpt = a.ckpt or os.path.join(OUT_DIR, f'ppsvae_M{a.M}', 'last.pth')
st = torch.load(ckpt, map_location=dev)
model = PPS_VAE(M=a.M, K=st['K'], img_ch=3, img_dim=32, pps_enc_ch=32, a_enc_ch=16, a_embed_dim=32,
                yM_dec_ch=64, yT_dec_ch=128, device=dev).to(dev)
model.load_state_dict(st['model_state_dict'])
model.eval()
print(f'===> {ckpt}: epoch {st["epoch"]}, M={a.M}, K={st["K"]}, split={a.split}, seed={a.seed}', flush=True)
if st['epoch'] < 200:
    print(f'WARNING: checkpoint is from epoch {st["epoch"]}, training is not finished', flush=True)

X = load_images(a.split)
N = a.n_images or len(X)
grid = grid_xt(dev)                                                     # [1024,2] row-major
sfx = (f'-n{a.n_images}' if a.n_images else '') + a.tag_suffix
tag = f'pps-M{a.M}-s{a.seed}{sfx}'
meta = {**vars(a), 'epoch': st['epoch'], 'K': st['K'], 'ckpt': ckpt}
if a.split == 'eval':
    w_dec, w_paste = ResultWriter(tag, meta), ResultWriter(tag + '-paste', meta)

torch.manual_seed(a.seed)
torch.cuda.manual_seed(a.seed)
xcs, ycs, masks = [], [], []
with torch.no_grad():
    for bi in range((N + a.bs - 1) // a.bs):
        idx = torch.arange(bi * a.bs, min(N, (bi + 1) * a.bs))
        y = X[idx].to(dev).float() / 255.
        B = y.shape[0]
        xl, _ = model.qxM_y(y)                                          # one-hot location samples
        xM = (torch.hstack(xl).sum(1, keepdim=True) > 0).float()        # [B,1,H,W] distinct pixels
        yM = y * xM
        # ---- representation: distinct selected pixels, padded to M ----
        flat = xM.view(B, -1)                                           # [B,1024]
        cnt = flat.sum(1).long()
        order = torch.sort(flat, dim=1, descending=True, stable=True).indices[:, :a.M]  # selected first, row-major
        valid = torch.arange(a.M, device=dev)[None] < cnt[:, None]
        xc = grid[order]                                                # [B,M,2]
        yc = y.view(B, 3, -1).transpose(1, 2).gather(1, order[..., None].expand(-1, -1, 3)) - 0.5
        xc[~valid] = 0.
        yc[~valid] = 0.
        xcs.append(xc.cpu()); ycs.append(yc.cpu()); masks.append(valid.cpu())
        if a.split == 'train':
            continue
        # ---- reconstruction (identical to recon_celeba32.py) ----
        dec = model.pyT_xMyMxT
        dist, mu, _ = dec.decoder(*dec.encoder(yM, xM))                 # [B,1024,3] row-major
        rec = mu.view(B, 32, 32, 3).permute(0, 3, 1, 2)
        ll = dist.log_prob(y.permute(0, 2, 3, 1).reshape(B, -1, 3)).mean(-1)   # all pixels
        pasted = rec * (1 - xM) + y * xM
        extra = {'distinct': cnt.float().cpu()}
        w_dec.save_part(bi, idx, per_image_metrics(rec, y, ll), to_uint8(rec), extra)
        w_paste.save_part(bi, idx, per_image_metrics(pasted, y, None), to_uint8(pasted), extra)

os.makedirs(REPR_DIR, exist_ok=True)
rep = {'xc': torch.cat(xcs), 'yc': torch.cat(ycs), 'mask': torch.cat(masks), 'meta': meta}
rpath = os.path.join(REPR_DIR, f'pps-M{a.M}-s{a.seed}{sfx}-{a.split}.pt')
torch.save(rep, rpath)
print(f'[repr] {rpath}: {N} images, mean distinct {rep["mask"].float().sum(1).mean():.2f} / {a.M}', flush=True)
if a.split == 'eval':
    w_dec.merge(N)
    w_paste.merge(N)
