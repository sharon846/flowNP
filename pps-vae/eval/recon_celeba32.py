"""Score a CelebA-32 PPS-VAE on the SAME images as the np_research Full-CTX runs.

Images: eval.pt[:n_images] in order (celeba.py compress mode uses batches[:20] of an unshuffled
loader with --eval_batch_size=16, i.e. the first 320 test images). Same batch size, 16.

Representation = (xM, yM) from the encoder q(xM|y) plus pixel lookup (one forward pass).
Timing: that encoder pass only, CUDA-synchronised, per image, after one warm-up batch.
NLL: -log p(y|xM,yM) of all 1024 pixels under the decoder's Gaussian, nats/pixel (decoder row only;
"decoder+ctx" pastes exact pixels, so it has no density). Not the paper's log p(y|M), which also
marginalises xM and scores yM with the prior; this is the analogue of the NP's tar_ll.
Reconstruction: ConvCNP decoder mean p(yT|xM,yM) at ALL 1024 pixels ("decoder"; the analogue of
the NP predicting every pixel from its synthetic context). "decoder+ctx" also pastes the true
context pixels back in, which upstream's likelihood effectively does (it scores only xT).

    python pps-vae/eval/recon_celeba32.py --M 25 [--ckpt PATH] [--n_images 320]
"""
import argparse
import os
import time

import common  # noqa: F401
import torch
from models import PPS_VAE                       # upstream
from recon_metrics import CELEBA32, OUT_DIR, Meter, fmt_nll, write_row

p = argparse.ArgumentParser()
p.add_argument('--M', type=int, required=True)
p.add_argument('--ckpt', default='', help='default: results_celeba32/ppsvae_M{M}/last.pth')
p.add_argument('--n_images', type=int, default=320, help='0 = whole test set')
p.add_argument('--bs', type=int, default=16)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

device = 'cuda'
ckpt = args.ckpt or os.path.join(OUT_DIR, f'ppsvae_M{args.M}', 'last.pth')
st = torch.load(ckpt, map_location=device)
K = st['K']
model = PPS_VAE(M=args.M, K=K, img_ch=3, img_dim=32, pps_enc_ch=32, a_enc_ch=16, a_embed_dim=32,
                yM_dec_ch=64, yT_dec_ch=128, device=device).to(device)
model.load_state_dict(st['model_state_dict'])
model.eval()
print(f'===> {ckpt}: epoch {st["epoch"]}, M={args.M}, K={K}, '
      f'training time {st.get("train_seconds", 0) / 3600:.2f} h', flush=True)

x, _ = torch.load(os.path.join(CELEBA32, 'eval.pt'))
x = x.to(torch.uint8)
if args.n_images:
    x = x[:args.n_images]

torch.manual_seed(args.seed)
dec, dec_ctx = Meter(), Meter()
enc_time, n_timed, npts = 0., 0, 0.
with torch.no_grad():
    for bi in range(0, len(x), args.bs):
        y = x[bi:bi + args.bs].to(device).float() / 255.
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        xM_list, _ = model.qxM_y(y)                                    # q(xM|y)
        xM = (torch.hstack(xM_list).sum(1, keepdim=True) > 0).float()  # [B,1,H,W] context mask
        yM = y * xM                                                    # pixel lookup
        torch.cuda.synchronize()
        if bi > 0:                                                     # first batch = warm-up
            enc_time += time.perf_counter() - t0
            n_timed += y.shape[0]
        npts += xM.flatten(1).sum(1).sum().item()
        dec_net = model.pyT_xMyMxT                                     # ConvCNP p(y|xM,yM)
        dist, mu, _ = dec_net.decoder(*dec_net.encoder(yM, xM))        # [B, H*W, C], row-major
        B, C, H, W = y.shape
        rec = mu.view(B, H, W, C).permute(0, 3, 1, 2)
        y_flat = y.permute(0, 2, 3, 1).reshape(B, H * W, C)
        ll = dist.log_prob(y_flat).mean(-1)          # all pixels (upstream masks out xM; we do not)
        dec.add(rec, y, ll)
        dec_ctx.add(rec * (1 - xM) + y * xM, y)

if n_timed == 0:      # a single batch: time it again now that it is warm
    torch.cuda.synchronize(); t0 = time.perf_counter()
    model.qxM_y(y); torch.cuda.synchronize()
    enc_time, n_timed = time.perf_counter() - t0, y.shape[0]
ms = 1000 * enc_time / n_timed
extra = f'epoch={st["epoch"]};K={K};distinct_pts={npts / len(x):.1f};train_h={st.get("train_seconds", 0) / 3600:.2f}'
for name, m in (('PPS-VAE (decoder)', dec), ('PPS-VAE (decoder+ctx)', dec_ctx)):
    r = m.result()
    write_row({'method': name, 'model': 'ConvCNP', 'R': args.M, 'n_images': m.n,
               'mse': f'{r["mse"]:.5f}', 'psnr': f'{r["psnr"]:.3f}', 'ssim': f'{r["ssim"]:.4f}',
               'nll': fmt_nll(r),
               'mse_raw': f'{r["mse_raw"]:.5f}', 'repr_ms_per_image': f'{ms:.3f}',
               'timing_note': f'amortised encoder forward, batch {args.bs}', 'extra': extra})
