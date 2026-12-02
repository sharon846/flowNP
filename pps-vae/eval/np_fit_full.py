"""Experiments 1 + 4: per-image representative fitting with a FROZEN CNP / TNPD on the FULL
CelebA-32 test set (19,962 images), Full-CTX or Full-UNI, any R, any seed.

Fitting = the paper's procedure (paper_latest.tex Sec. method; celeba.py compress mode):
  * celeba.py's own replace_with_representatives / _decode_yc / collect_learnable_pts
    (x = tanh(u), y = sigmoid(v) - 0.5; full-ctx = init at R observed pixels, full-uni = uniform)
  * context = target = all 1,024 pixels, loss = model(batch).tar_nll, fp32
  * Adam lr 5e-2, cosine annealing over 1,000 updates
Each fitting batch is optimised independently for --epochs updates with its own Adam and
cosine schedule. This is equivalent to celeba.py's single optimiser over 20 batches: Adam is
element-wise, every point gets one update per epoch, and the learning rate at epoch e is the same.
Batch size only rescales the gradient of a batch-mean loss, which Adam normalises away.

Output: results_full/recon/np-<model>-<init>-R<R>-s<seed>.pt with per-image mse/psnr/ssim/nll,
uint8 reconstructions [N,3,32,32] and the fitted representation (xc, yc).
Resumable: finished batches are kept in results_full/parts/<tag>/; re-run the same command.

    python pps-vae/eval/np_fit_full.py --model tnpd --init full-ctx --R 49
    python pps-vae/eval/np_fit_full.py --model cnp  --init full-uni --R 9 --seed 1 --n_images 2000
    python pps-vae/eval/np_fit_full.py --model fnp  --init full-ctx --R 49 --n_images 320   # vs PPS-VAE table
    python pps-vae/eval/np_fit_full.py --model fnp  --init full-ctx --R 49 --subset retrieval

FlowNP (--model fnp): the fitting loss is FNP's flow-matching loss (what celeba.py compress
backpropagates; computed without FNP.forward's unused likelihood ODE), the reconstruction is the
mean of --fnp_samples ODE samples, and nll is NaN (no validated likelihood estimator).
--subset retrieval fits only the query images of retrieval.py's split, which is all retrieval.py
needs (it skips tags that do not cover every query).
"""
import argparse
import os
import sys
import time

from full_common import NP_ROOT, ResultWriter, load_images, load_np, np_reconstruct, per_image_metrics, to_uint8

os.chdir(NP_ROOT)
sys.path.insert(0, NP_ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.join(NP_ROOT, "scripts", "train"))  # celeba.py lives in scripts/train/
import celeba as C  # noqa: E402  (np_research/celeba.py; main() is guarded)
from data.image import img_to_same_ctx_target  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', choices=['cnp', 'tnpd', 'fnp'], required=True)
p.add_argument('--init', choices=['full-ctx', 'full-uni', 'random'], required=True,
               help='random = R random observed pixels, no fitting (retrieval baseline)')
p.add_argument('--R', type=int, required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--epochs', type=int, default=1000)
p.add_argument('--lr', type=float, default=5e-2)
p.add_argument('--bs', type=int, default=64, help='images fitted together (see docstring: does not change the result)')
p.add_argument('--n_images', type=int, default=0, help='0 = all 19,962 test images; else the first n')
p.add_argument('--tag_suffix', default='', help='appended to the tag (e.g. for sanity runs)')
p.add_argument('--subset', choices=['first', 'retrieval'], default='first',
               help='first: the first --n_images test images; retrieval: only retrieval.py query images')
p.add_argument('--fnp_samples', type=int, default=10, help='FlowNP: ODE samples averaged for the mean')
a = p.parse_args()


def fit_loss(batch):
    if a.model == 'fnp':          # == FNP.forward(compress=True).loss, minus the unused likelihood ODE
        y0 = torch.randn_like(batch.yt)
        t = torch.rand(batch.yt.shape[0], batch.yt.shape[1], 1, device=batch.yt.device)
        pred = model.predict_velocity(t * batch.yt + (1 - t) * y0, t, batch)
        return F.mse_loss(pred, batch.yt - y0)
    return model(batch).tar_nll

dev = 'cuda'
tag = f'np-{a.model}-{a.init}-R{a.R}-s{a.seed}' + (f'-e{a.epochs}' if a.epochs != 1000 else '') + \
    ('-retrieval' if a.subset == 'retrieval' else (f'-n{a.n_images}' if a.n_images else '')) + a.tag_suffix
model = load_np(a.model, dev)
for prm in model.parameters():           # celeba.py backprops through the frozen model into the points
    prm.requires_grad_(False)
X = load_images('eval')
if a.subset == 'retrieval':
    from retrieval import make_split
    rows = make_split()['query'].sort().values
else:
    rows = torch.arange(a.n_images or len(X))
X = X[rows]
N = len(rows)
w = ResultWriter(tag, vars(a))
print(f'===> {tag}: {N} test images, batch {a.bs}, {a.epochs} updates, lr {a.lr}', flush=True)

t_all = time.time()
nb = (N + a.bs - 1) // a.bs
for bi in range(nb):
    if w.has(bi):
        continue
    pos = torch.arange(bi * a.bs, min(N, (bi + 1) * a.bs))
    idx = rows[pos]                                    # eval.pt row indices
    torch.manual_seed(a.seed * 1000003 + bi)          # deterministic per batch -> resumable
    torch.cuda.manual_seed(a.seed * 1000003 + bi)
    x = X[pos].to(dev).float() / 255.
    batch = img_to_same_ctx_target(x, 1024)            # celeba.py compress, 'recon' expid
    batch_tr, _ = C.replace_with_representatives(batch, a.R, a.init, img=x)
    pts = C.collect_learnable_pts([{'batch_tr': batch_tr}])
    torch.cuda.synchronize()
    t0 = time.time()
    if pts:
        opt = torch.optim.Adam(pts, lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    for _ in range(a.epochs if pts else 0):
        opt.zero_grad()
        C._decode_yc(batch_tr)
        fit_loss(batch_tr).backward()
        opt.step()
        sched.step()
    C._decode_yc(batch_tr)
    torch.cuda.synchronize()
    fit_s = time.time() - t0
    xc, yc = batch_tr.xc.detach(), batch_tr.yc.detach()
    pred, ll = np_reconstruct(model, xc, yc, x, fnp_samples=a.fnp_samples if a.model == 'fnp' else 0)
    m = per_image_metrics(pred, x, ll)
    w.save_part(bi, idx, m, to_uint8(pred),
                extra={'xc': xc.cpu(), 'yc': yc.cpu(),
                       'fit_ms_per_image': torch.full((len(idx),), 1000 * fit_s / len(idx))})
    done = bi + 1
    print(f'  batch {done}/{nb}  mse {m["mse"].mean():.5f}  fit {fit_s:.1f}s  '
          f'elapsed {(time.time() - t_all) / 60:.1f} min', flush=True)

w.merge(N)
