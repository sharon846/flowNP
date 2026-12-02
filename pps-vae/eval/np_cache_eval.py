"""Score the EXISTING compressed caches output/compressed_celeba/{model}_{ctx|uni}_{R}_test.pt
(written by celeba_classify.py save_data) on the full CelebA-32 test set with the frozen NP.

These caches were fitted by celeba_classify.compress_context, which is NOT the paper's procedure:
  * unconstrained coordinates/values (no tanh/sigmoid), bfloat16 autocast, batch 32,
  * 'uni' = uniform init, 'ctx' = init at R observed pixels; budgets R = 10, 25, 49.
They are still the only fitted representations of all 182,637 TRAIN images, which the
attribute classifier (classify_attrs.py) needs, so this script also checks that each cache's
rows are aligned with data/celeba/{train,eval}.pt (via the stored full-image targets yt).

    python pps-vae/eval/np_cache_eval.py --model tnpd --init ctx --R 49
    python pps-vae/eval/np_cache_eval.py --check_only        # alignment check of all 24 caches
"""
import argparse
import os

import torch

from full_common import CACHE_DIR, ResultWriter, load_images, load_np, np_reconstruct, per_image_metrics, to_uint8


def cache_path(model, init, R, split):
    return os.path.join(CACHE_DIR, f'{model}_{init}_{R}_{"test" if split == "eval" else split}.pt')


def load_cache(model, init, R, split, keep_targets=False):
    try:
        c = torch.load(cache_path(model, init, R, split), map_location='cpu', mmap=True)
    except Exception:
        c = torch.load(cache_path(model, init, R, split), map_location='cpu')
    return c if keep_targets else {'xc': c['xc'], 'yc': c['yc']}


def check_alignment(model, init, R, split, n_check=500, imgs=None):
    """Row i of the cache must be image i of {train,eval}.pt (yt = img/255 - 0.5, row-major)."""
    c = load_cache(model, init, R, split, keep_targets=True)
    imgs = load_images(split) if imgs is None else imgs
    N = len(imgs)
    assert c['xc'].shape[0] == N, f'{split} cache has {c["xc"].shape[0]} rows, images {N}'
    assert c['xc'].shape[1] == R, f'cache R={c["xc"].shape[1]} != {R}'
    g = torch.Generator().manual_seed(0)
    idx = torch.cat([torch.arange(min(N, 100)), torch.tensor([N - 1]), torch.randint(0, N, (n_check,), generator=g)])
    yt = c['yt'][idx].float()                                       # [n, 1024, 3]
    ref = imgs[idx].float().div(255).view(len(idx), 3, -1).transpose(1, 2) - 0.5
    err = (yt - ref).abs().max().item()
    out_of_range = ((c['xc'][idx].abs() > 1).float().mean().item(),
                    ((c['yc'][idx] + 0.5 < 0) | (c['yc'][idx] + 0.5 > 1)).float().mean().item())
    ok = err < 1e-5
    print(f'[align] {os.path.basename(cache_path(model, init, R, split))}: rows={N} R={R} '
          f'max|yt-img|={err:.2e} {"OK" if ok else "MISALIGNED"} | fraction of coords outside [-1,1]: '
          f'{out_of_range[0]:.3f}, values outside [0,1]: {out_of_range[1]:.3f}', flush=True)
    return ok


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['cnp', 'tnpd'])
    p.add_argument('--init', choices=['ctx', 'uni'])
    p.add_argument('--R', type=int, choices=[10, 25, 49])
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--n_images', type=int, default=0)
    p.add_argument('--check_only', action='store_true', help='alignment check of every cache, no scoring')
    p.add_argument('--tag_suffix', default='')
    a = p.parse_args()

    if a.check_only:
        ims = {s: load_images(s) for s in ('train', 'eval')}
        bad = [(m, i, r, s) for m in ('cnp', 'tnpd') for i in ('ctx', 'uni') for r in (10, 25, 49)
               for s in ('train', 'eval') if not check_alignment(m, i, r, s, imgs=ims[s])]
        print('ALL CACHES ALIGNED' if not bad else f'MISALIGNED: {bad}')
        raise SystemExit(1 if bad else 0)

    assert a.model and a.init and a.R, '--model, --init and --R are required'
    assert check_alignment(a.model, a.init, a.R, 'eval'), 'cache rows do not match eval.pt'
    dev = 'cuda'
    model = load_np(a.model, dev)
    X = load_images('eval')
    N = a.n_images or len(X)
    c = load_cache(a.model, a.init, a.R, 'eval')
    tag = f'npcache-{a.model}-{a.init}-R{a.R}' + (f'-n{a.n_images}' if a.n_images else '') + a.tag_suffix
    w = ResultWriter(tag, {**vars(a), 'source': 'celeba_classify.py cache (unconstrained, bf16)'})
    for bi in range((N + a.bs - 1) // a.bs):
        if w.has(bi):
            continue
        idx = torch.arange(bi * a.bs, min(N, (bi + 1) * a.bs))
        x = X[idx].to(dev).float() / 255.
        xc, yc = c['xc'][idx].to(dev).float(), c['yc'][idx].to(dev).float()
        pred, ll = np_reconstruct(model, xc, yc, x)
        w.save_part(bi, idx, per_image_metrics(pred, x, ll), to_uint8(pred))
    w.merge(N)
