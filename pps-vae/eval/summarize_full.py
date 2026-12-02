"""Summaries of the full-test-set experiments (reads only; recomputes nothing).

Reconstruction (experiments 1, 4): every results_full/recon/<tag>.pt ->
  * per tag: mean over images of mse / psnr / ssim / nll / mse_raw, 95% bootstrap CI of the MSE
  * per configuration (tag without -s<seed>): mean +- sd over seeds of the per-seed means
  * paired differences on the same images: for every R, each NP configuration vs PPS-VAE at
    the same seed index (MSE difference, relative %, bootstrap CI over images)
Classification (experiment 2): results_full/classification.csv -> mean +- sd over classifier seeds.

    python pps-vae/eval/summarize_full.py            # writes results_full/summary_full.csv, prints tables
"""
import csv
import os
import re
from collections import defaultdict

import torch

from full_common import FULL_OUT, RECON_DIR

KEYS = ('mse', 'psnr', 'ssim', 'nll', 'mse_raw')
PPS_M_FOR_R = {10: 9}       # the cached NP budget R=10 is compared with PPS-VAE M=9


def boot_ci(v, n=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.stack([v[torch.randint(0, len(v), (len(v),), generator=g)].mean() for _ in range(n)])
    return m.quantile(0.025).item(), m.quantile(0.975).item()


def parse(tag):
    """np-tnpd-full-ctx-R49-s0 / pps-M49-s0[-paste] / npcache-cnp-uni-R10 -> (config, R, seed)."""
    m = re.match(r'^(.*?)-(?:R|M)(\d+)(?:-s(\d+))?(.*)$', tag)
    if not m:
        return tag, None, None
    head, R, s, tail = m.groups()
    return f'{head}{tail}', int(R), (int(s) if s is not None else None)


def main():
    if not os.path.isdir(RECON_DIR):
        raise SystemExit(f'no {RECON_DIR} yet')
    tags = sorted(f[:-3] for f in os.listdir(RECON_DIR) if f.endswith('.pt'))
    data = {t: torch.load(os.path.join(RECON_DIR, f'{t}.pt')) for t in tags}
    rows = []
    for t, d in data.items():
        cfg, R, s = parse(t)
        lo, hi = boot_ci(d['mse'])
        row = {'tag': t, 'config': cfg, 'R': R, 'seed': '' if s is None else s, 'n_images': len(d['idx'])}
        for k in KEYS:
            row[k] = round((d[k].nanmean() if k == 'nll' else d[k].mean()).item(), 6)
        row['mse_ci95'] = f'[{lo:.5f}, {hi:.5f}]'
        if 'distinct' in d:
            row['distinct_pts'] = round(d['distinct'].mean().item(), 2)
        if 'fit_ms_per_image' in d:
            row['fit_ms_per_image'] = round(d['fit_ms_per_image'].mean().item(), 1)
        rows.append(row)

    # seeds
    groups = defaultdict(list)
    for r in rows:
        groups[(r['config'], r['R'], r['n_images'])].append(r)
    print('\n## Reconstruction (full test set): mean +- sd over seeds\n')
    print('| config | R | n_images | seeds | MSE | PSNR | SSIM |\n|---|---|---|---|---|---|---|')
    for (cfg, R, n), rs in sorted(groups.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0])):
        def ms(k):
            v = torch.tensor([float(r[k]) for r in rs])
            return f'{v.mean():.5f}' + (f' ± {v.std():.5f}' if len(v) > 1 else '')
        print(f'| {cfg} | {R} | {n} | {len(rs)} | {ms("mse")} | {ms("psnr")} | {ms("ssim")} |')

    # paired NP vs PPS-VAE on identical images
    print('\n## Paired MSE difference vs PPS-VAE (same images; cached NP R=10 vs PPS-VAE M=9)\n')
    print('| NP tag | PPS tag | ΔMSE (NP − PPS) | relative | 95% CI |\n|---|---|---|---|---|')
    for t, d in data.items():
        cfg, R, s = parse(t)
        if not (t.startswith('np-') or t.startswith('npcache-')):
            continue
        ref = f'pps-M{PPS_M_FOR_R.get(R, R)}-s{s if s is not None else 0}'
        if ref not in data:          # experiment 4: R = rounded PPS-VAE distinct count (e.g. 23 -> M=25)
            ref = next((u for u, e in data.items() if re.fullmatch(rf'pps-M\d+-s{s if s is not None else 0}', u)
                        and 'distinct' in e and round(e['distinct'].mean().item()) == R), None)
        if ref is None:
            continue
        pos = {int(i): j for j, i in enumerate(data[ref]['idx'].tolist())}
        common_idx = [j for j, i in enumerate(d['idx'].tolist()) if int(i) in pos]
        a_ = d['mse'][common_idx]
        b_ = data[ref]['mse'][[pos[int(d['idx'][j])] for j in common_idx]]
        diff = a_ - b_
        lo, hi = boot_ci(diff)
        print(f'| {t} | {ref} | {diff.mean():+.5f} | {100 * diff.mean() / b_.mean():+.1f}% | '
              f'[{lo:+.5f}, {hi:+.5f}] (n={len(diff)}) |')

    out = os.path.join(FULL_OUT, 'summary_full.csv')
    cols = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f'\nwrote {out}')

    cpath = os.path.join(FULL_OUT, 'classification.csv')
    if os.path.exists(cpath):
        with open(cpath) as f:
            crow = list(csv.DictReader(f))
        g = defaultdict(list)
        for r in crow:
            g[(r['repr'], r['R'], r['model'], r['init'], r['pool'], r['heads'], r['attr'], r['n_train'])].append(
                float(r['macro_f1']))
        print('\n## Attribute classification: macro-F1 (%), mean ± sd over classifier seeds\n')
        print('| repr | R | pool | heads | attr | seeds | macro-F1 |\n|---|---|---|---|---|---|---|')
        for k, v in sorted(g.items(), key=lambda kv: (kv[0][6], int(kv[0][1]), kv[0][0])):
            v = torch.tensor(v)
            print(f'| {k[0]} | {k[1]} | {k[4]} | {k[5]} | {k[6]} | {len(v)} | {v.mean():.2f}'
                  + (f' ± {v.std():.2f}' if len(v) > 1 else '') + ' |')


if __name__ == '__main__':
    main()
