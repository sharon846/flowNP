"""Train upstream PPS-VAE on the SAME CelebA-32 split as np_research (data/celeba/train.pt =
official train+valid, resized 32x32; eval.pt = official test).

Model, loss and optimiser are exactly upstream's (code/src: PPS_VAE, -(yT + yM - KL), AdamW lr 2e-4
amsgrad, batch 45); only img_dim=32 and M / K change. Upstream's CelebA loader hard-codes 64x64
and the official split, so data comes from the np_research tensors instead.
Adds resume (checkpoint every epoch) because a 200-epoch run outlives most Slurm jobs.

    python pps-vae/eval/train_celeba32.py --M 25            # K defaults to sqrt(M)
"""
import argparse
import math
import os
import time

import common  # noqa: F401  (upstream on sys.path)
import torch
from models import PPS_VAE                       # upstream
from recon_metrics import CELEBA32, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--M', type=int, required=True)
p.add_argument('--K', type=int, default=0, help='points sampled in parallel per step; 0 = sqrt(M). Must divide M')
p.add_argument('--epochs', type=int, default=200)
p.add_argument('--bs', type=int, default=45)
p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--max_steps', type=int, default=0, help='smoke test: stop after this many steps')
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
K = args.K or int(round(math.sqrt(args.M)))
assert args.M % K == 0, f'K={K} must divide M={args.M}'

device = 'cuda'
torch.manual_seed(args.seed)
out = os.path.join(OUT_DIR, f'ppsvae_M{args.M}')
os.makedirs(out, exist_ok=True)


def load(split):
    x, _ = torch.load(os.path.join(CELEBA32, f'{split}.pt'))
    return x.to(torch.uint8).to(device)            # [N,3,32,32] uint8 on GPU (~560 MB train)


train, test = load('train'), load('eval')
print(f'===> CelebA-32: {len(train)} train / {len(test)} eval images, M={args.M} K={K}', flush=True)

# upstream exp_3 hyper-parameters, img_dim 32
model = PPS_VAE(M=args.M, K=K, img_ch=3, img_dim=32, pps_enc_ch=32, a_enc_ch=16, a_embed_dim=32,
                yM_dec_ch=64, yT_dec_ch=128, device=device).to(device)
opt = torch.optim.AdamW(filter(lambda q: q.requires_grad, model.parameters()), lr=args.lr, amsgrad=True)

start, train_seconds = 1, 0.
last = os.path.join(out, 'last.pth')
if os.path.exists(last):
    st = torch.load(last, map_location=device)
    model.load_state_dict(st['model_state_dict'])
    opt.load_state_dict(st['optimizer_state_dict'])
    start, train_seconds = st['epoch'] + 1, st.get('train_seconds', 0.)
    print(f'===> resumed from epoch {st["epoch"]}', flush=True)


def elbo_terms(y):
    yT, yM, kl, _ = model(y)
    return yT.mean(), yM.mean(), kl.mean()


step = 0
for epoch in range(start, args.epochs + 1):
    model.train()
    t0, s = time.time(), torch.zeros(3, device=device)
    perm = torch.randperm(len(train), device=device)
    nb = math.ceil(len(train) / args.bs)
    for i in range(nb):
        y = train[perm[i * args.bs:(i + 1) * args.bs]].float() / 255.
        opt.zero_grad()
        yT, yM, kl = elbo_terms(y)
        loss = -(yT + yM - kl)                      # identical to upstream train()
        loss.backward()
        opt.step()
        s += torch.stack([yT, yM, kl]).detach()
        step += 1
        if step % 200 == 0 or step == 1:
            print(f'  epoch {epoch} step {i + 1}/{nb} elbo {-loss.item():.1f} '
                  f'({(time.time() - t0) / (i + 1):.3f}s/step)', flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    torch.cuda.synchronize()
    train_seconds += time.time() - t0
    s = (s / (i + 1)).tolist()
    model.eval()
    with torch.no_grad():
        te = torch.zeros(3, device=device)
        for j in range(0, len(test), 256):
            te += torch.stack(elbo_terms(test[j:j + 256].float() / 255.)) * len(test[j:j + 256])
        te = (te / len(test)).tolist()
    print(f'epoch {epoch}: train elbo {s[0] + s[1] - s[2]:.1f} | eval elbo {te[0] + te[1] - te[2]:.1f} '
          f'(yT {te[0]:.1f} yM {te[1]:.1f} kl {te[2]:.1f}) | {time.time() - t0:.0f}s, '
          f'total train {train_seconds / 3600:.2f} h', flush=True)
    state = {'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': opt.state_dict(),
             'M': args.M, 'K': K, 'train_seconds': train_seconds}
    torch.save(state, last + '.tmp')
    os.replace(last + '.tmp', last)
    if epoch % 10 == 0 or epoch == args.epochs:
        torch.save(state, os.path.join(out, f'epoch_{epoch}.pth'))
    if args.max_steps and step >= args.max_steps:
        break
print(f'TRAIN_DONE M={args.M} K={K} -> {last}')
