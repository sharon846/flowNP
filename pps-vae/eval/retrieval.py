"""Experiment 3 (paper TODO, Sec. "CelebA: identity retrieval from reconstructed queries").

Fixed split over the CelebA-32 TEST set (eval.pt identities; no identity labels are used to build
any representation): for every identity with >= 2 test images, the lowest-index image is the
QUERY and the second-lowest is that identity's GALLERY photo. The gallery holds one different
photograph per identity (the other identities are the distractors); a query image is never in
the gallery. Queries are replaced by reconstructions (results_full/recon/<tag>.pt, any method);
the gallery is always original images. ArcFace (insightface buffalo_l recognition model, images
upsampled 32 -> 112 as in celeba_classify.py, no face detector) embeds both; rank by cosine.

Reports Recall@1 / Recall@5, the original-image reference and chance (1/gallery size), with
paired bootstrap 95% CIs over queries for the difference to the original-image queries and to
--ref. Feasibility first:  python pps-vae/eval/retrieval.py --feasibility

    python pps-vae/eval/retrieval.py --tags np-tnpd-full-ctx-R49-s0 pps-M49-s0 --ref pps-M49-s0
    python pps-vae/eval/retrieval.py --all          # every reconstruction in results_full/recon
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

from full_common import FULL_OUT, RECON_DIR, load_identities, load_images

EMB_DIR = os.path.join(FULL_OUT, 'arcface')
ONNX = os.path.expanduser('~/.insightface/models/buffalo_l/w600k_r50.onnx')


def make_split():
    path = os.path.join(FULL_OUT, 'retrieval_split.pt')
    if os.path.exists(path):
        return torch.load(path)
    ids = load_identities('eval')
    first, second = {}, {}
    for i, t in enumerate(ids.tolist()):
        if t not in first:
            first[t] = i
        elif t not in second:
            second[t] = i
    elig = sorted(second)
    split = {'identities': torch.tensor(elig), 'query': torch.tensor([first[t] for t in elig]),
             'gallery': torch.tensor([second[t] for t in elig])}
    os.makedirs(FULL_OUT, exist_ok=True)
    torch.save(split, path)
    return split


class ArcFace:
    """insightface recognition model; falls back to onnxruntime on the same ONNX file."""
    def __init__(self):
        try:
            from insightface.app import FaceAnalysis
            app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            rec = app.models['recognition']
            self.run = lambda bgr_list: np.asarray(rec.get_feat(bgr_list))
            print('[arcface] insightface buffalo_l recognition model', flush=True)
        except Exception as e:                                    # noqa: BLE001
            import onnxruntime as ort
            if not os.path.exists(ONNX):
                raise SystemExit(f'insightface unavailable ({e}) and {ONNX} missing')
            so = ort.SessionOptions()
            # explicit thread counts: otherwise onnxruntime pins one thread per core and, inside the
            # container, floods the log with pthread_setaffinity_np errors
            so.intra_op_num_threads = int(os.environ.get('ORT_THREADS', min(16, os.cpu_count() or 1)))
            so.inter_op_num_threads = 1
            so.log_severity_level = 3   # errors only: the ONNX file declares batch 1 but accepts any batch
            sess = ort.InferenceSession(ONNX, sess_options=so,
                                        providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            name = sess.get_inputs()[0].name

            def run(bgr_list):     # insightface ArcFaceONNX.get_feat: swapRB, (x - 127.5) / 127.5
                b = np.stack(bgr_list)[..., ::-1].astype(np.float32)
                b = ((b - 127.5) / 127.5).transpose(0, 3, 1, 2)
                return sess.run(None, {name: np.ascontiguousarray(b)})[0]
            self.run = run
            print(f'[arcface] onnxruntime on {ONNX}, providers {sess.get_providers()}, '
                  f'{so.intra_op_num_threads} threads (insightface import failed: {e})', flush=True)

    def embed(self, imgs_u8, bs=256):
        """imgs_u8: uint8 [N,3,32,32] RGB -> L2-normalised float [N,512]."""
        out = []
        for i in range(0, len(imgs_u8), bs):
            x = imgs_u8[i:i + bs].float() / 255.
            up = F.interpolate(x, size=(112, 112), mode='bilinear', align_corners=False)
            arr = (up.clamp(0, 1) * 255).byte().numpy().transpose(0, 2, 3, 1)      # RGB HWC
            bgr = [np.ascontiguousarray(a[..., ::-1]) for a in arr]
            out.append(torch.from_numpy(np.asarray(self.run(bgr), dtype=np.float32)))
        e = torch.cat(out)
        return e / e.norm(dim=1, keepdim=True).clamp_min(1e-10)


def embeddings(name, imgs_u8, arc):
    os.makedirs(EMB_DIR, exist_ok=True)
    path = os.path.join(EMB_DIR, f'{name}.pt')
    if os.path.exists(path):
        return torch.load(path)
    e = arc.embed(imgs_u8)
    torch.save(e, path)
    return e


def hits(q, g, k):
    """correct[i] = 1 if identity i's gallery photo (index i) is in query i's top-k."""
    sim = q @ g.T
    topk = sim.topk(k, dim=1).indices
    return (topk == torch.arange(len(q))[:, None]).any(1).float()


def boot_ci(v, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(v), (n, len(v)), generator=g)
    m = v[idx].mean(1)
    return m.quantile(0.025).item(), m.quantile(0.975).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tags', nargs='*', default=[])
    p.add_argument('--all', action='store_true')
    p.add_argument('--ref', default='', help='tag for the paired comparison (besides original images)')
    p.add_argument('--feasibility', action='store_true')
    a = p.parse_args()

    split = make_split()
    X = load_images('eval')
    G = len(split['gallery'])
    ids = load_identities('eval')
    n_per = torch.bincount(ids)
    print(f'[split] test images {len(X)}, identities {len(n_per.nonzero())}, with >=2 images: {G} '
          f'(median {int(n_per[n_per > 0].median())} images per identity); queries {G}, gallery {G}, '
          f'chance Recall@1 {100 / G:.3f}%', flush=True)
    arc = ArcFace()
    g = embeddings('gallery-original', X[split['gallery']], arc)
    q0 = embeddings('query-original', X[split['query']], arc)
    h0 = {k: hits(q0, g, k) for k in (1, 5)}
    lo, hi = boot_ci(h0[1])
    print(f'[original queries] Recall@1 {100 * h0[1].mean():.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]  '
          f'Recall@5 {100 * h0[5].mean():.2f}%  (chance {100 / G:.3f}%)', flush=True)
    if a.feasibility:
        ok = h0[1].mean().item() > 10 / G
        print('FEASIBLE: original queries are well above chance' if ok else
              'NOT FEASIBLE: original 32x32 queries are near chance; omit this task (paper TODO)')
        return

    tags = sorted(f[:-3] for f in os.listdir(RECON_DIR) if f.endswith('.pt')) if a.all else a.tags
    rows, per_query = [], {'original': h0[1]}
    for t in tags:
        r = torch.load(os.path.join(RECON_DIR, f'{t}.pt'))
        pos = {int(i): j for j, i in enumerate(r['idx'].tolist())}
        if not all(int(i) in pos for i in split['query']):
            print(f'[skip] {t}: does not cover every query image (n={len(r["idx"])})')
            continue
        qi = torch.tensor([pos[int(i)] for i in split['query']])
        q = embeddings(f'query-{t}', r['recon'][qi], arc)
        h = {k: hits(q, g, k) for k in (1, 5)}
        per_query[t] = h[1]
        d = h[1] - h0[1]
        row = {'tag': t, 'n_queries': G, 'recall@1': f'{100 * h[1].mean():.2f}',
               'ci95': '[%.2f, %.2f]' % tuple(100 * c for c in boot_ci(h[1])),
               'recall@5': f'{100 * h[5].mean():.2f}',
               'diff_vs_original': f'{100 * d.mean():.2f}',
               'diff_vs_original_ci95': '[%.2f, %.2f]' % tuple(100 * c for c in boot_ci(d)),
               'original_recall@1': f'{100 * h0[1].mean():.2f}', 'chance': f'{100 / G:.3f}'}
        rows.append(row)
        print('RESULT ' + ' '.join(f'{k}={v}' for k, v in row.items()), flush=True)
    if a.ref and a.ref in per_query:
        for t, h in per_query.items():
            if t != a.ref:
                d = h - per_query[a.ref]
                print(f'[paired] {t} - {a.ref}: Recall@1 diff {100 * d.mean():.2f} '
                      f'[{100 * boot_ci(d)[0]:.2f}, {100 * boot_ci(d)[1]:.2f}]', flush=True)
    if rows:
        path = os.path.join(FULL_OUT, 'retrieval.csv')
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                wr.writeheader()
            wr.writerows(rows)


if __name__ == '__main__':
    main()
