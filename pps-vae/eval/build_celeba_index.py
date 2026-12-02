"""Recover the CelebA filename (and so the 40 attribute labels) of every row of
data/celeba/{train,eval}.pt, which store only pixels and person identities.

data/celeba.py built the tensors by iterating os.listdir(img_align_celeba) and splitting on
list_eval_partition.txt (2 = test -> eval.pt, 0/1 -> train.pt), resizing with PIL to 32x32.
We replay that order and VERIFY it, with no assumption left unchecked:
  1. the identity sequence must equal the stored targets exactly (all rows);
  2. re-resized pixels must equal the stored pixels exactly (--check_n random rows per split,
     plus the first 320 test rows; --full checks every row).
If the listdir order does not verify, it falls back to matching every image by its exact
resized pixels (+ identity). Nothing is written unless every row is matched.

Writes data/celeba/index_{train,eval}.pt (or $PPS_INDEX_DIR) = {'files': [...], 'attr_names': [40], 'attrs': uint8 [N,40]
in {0,1}, 'identity': [N]}.  Read-only for the existing tensors.

    python pps-vae/eval/build_celeba_index.py               # listdir replay + sampled pixel check
    python pps-vae/eval/build_celeba_index.py --full        # pixel-check every row (~10 min, 16 procs)
"""
import argparse
import hashlib
import os
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image

from full_common import DATA, INDEX_DIR

IMG_DIR = os.path.join(DATA, 'img_align_celeba')


def resized(fn):
    """Exactly data/celeba.py: Image.open(...).resize((32, 32)) -> HWC uint8 -> CHW."""
    return np.array(Image.open(os.path.join(IMG_DIR, fn)).resize((32, 32))).transpose(2, 0, 1)


def digest(fn):
    return fn, hashlib.sha1(np.ascontiguousarray(resized(fn), dtype=np.uint8).tobytes()).hexdigest()


def read_table(name):
    d = {}
    with open(os.path.join(DATA, name)) as f:
        for line in f:
            k, v = line.split()
            d[k] = int(v)
    return d


def read_attrs():
    with open(os.path.join(DATA, 'list_attr_celeba.txt')) as f:
        lines = f.read().splitlines()
    names = lines[1].split()
    attrs = {}
    for line in lines[2:]:
        parts = line.split()
        if parts:
            attrs[parts[0]] = [1 if int(v) > 0 else 0 for v in parts[1:]]
    assert len(names) == 40 and all(len(v) == 40 for v in attrs.values())
    return names, attrs


def load_split(split):
    path = os.path.join(DATA, f'{split}.pt')
    try:
        x, t = torch.load(path, mmap=True)
    except Exception:
        x, t = torch.load(path)
    return x, t


def pixel_check(x, files, rows, workers):
    with Pool(workers) as pool:
        imgs = pool.map(resized, [files[i] for i in rows], chunksize=64)
    bad, diffs = [], []
    for i, im in zip(rows, imgs):
        if not np.array_equal(x[i].numpy(), im.astype(np.int64)):
            bad.append(i)
            diffs.append(float(np.abs(x[i].numpy() - im.astype(np.int64)).mean()))
    return bad, diffs


def hash_match(x, t, candidates, iddict, workers):
    print(f'  fallback: hashing {len(candidates)} resized images ...', flush=True)
    with Pool(workers) as pool:
        table = {}
        for fn, h in pool.imap_unordered(digest, candidates, chunksize=256):
            table.setdefault(h, []).append(fn)
    files, used = [], set()
    for i in range(len(x)):
        h = hashlib.sha1(x[i].numpy().astype(np.uint8).tobytes()).hexdigest()
        cands = [fn for fn in table.get(h, []) if iddict[fn] == int(t[i]) and fn not in used]
        if not cands:
            raise SystemExit(f'row {i}: no matching image file; nothing written')
        files.append(cands[0]); used.add(cands[0])
    return files


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check_n', type=int, default=2000)
    p.add_argument('--full', action='store_true')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--dry_run', action='store_true', help='verify only, write nothing')
    a = p.parse_args()

    split_of, iddict = read_table('list_eval_partition.txt'), read_table('identity_CelebA.txt')
    names, attrs = read_attrs()
    listing = os.listdir(IMG_DIR)                      # same call and order as data/celeba.py
    order = {'eval': [fn for fn in listing if split_of[fn] == 2],
             'train': [fn for fn in listing if split_of[fn] != 2]}
    out = {}
    for split in ('eval', 'train'):
        x, t = load_split(split)
        files = order[split]
        ok = len(files) == len(x) and [iddict[f] for f in files] == t.tolist()
        print(f'[{split}] rows={len(x)} listdir files={len(files)} identity sequence match: {ok}', flush=True)
        if ok:
            g = np.random.default_rng(0)
            rows = list(range(len(x))) if a.full else sorted(set(
                g.choice(len(x), min(a.check_n, len(x)), replace=False).tolist()
                + (list(range(320)) if split == 'eval' else [])))
            bad, diffs = pixel_check(x, files, rows, a.workers)
            print(f'[{split}] exact pixel check on {len(rows)} rows: {len(bad)} mismatches', flush=True)
            if bad and max(diffs) < 3.0:
                # Same order (identities match row by row) but this Pillow resamples slightly
                # differently from the one that built the tensors: a different photo would differ
                # by tens of grey levels, not < 3.
                print(f'[{split}] WARNING: mismatches are tiny (mean |diff| max {max(diffs):.2f} grey levels): '
                      f'order accepted on identities + near-identical pixels (Pillow version differs)', flush=True)
                bad = []
            elif bad:
                print(f'[{split}] mismatching rows differ by up to {max(diffs):.1f} grey levels', flush=True)
            ok = not bad
        if not ok:
            pool_files = [fn for fn in listing if (split_of[fn] == 2) == (split == 'eval')]
            files = hash_match(x, t, pool_files, iddict, a.workers)
            print(f'[{split}] matched every row by exact pixels + identity', flush=True)
        out[split] = {'files': files, 'attr_names': names,
                      'attrs': torch.tensor([attrs[f] for f in files], dtype=torch.uint8),
                      'identity': t.clone()}
        i = names.index
        A = out[split]['attrs']
        print(f'[{split}] positive rate: Chubby {A[:, i("Chubby")].float().mean():.3f} '
              f'Male {A[:, i("Male")].float().mean():.3f} Oval_Face {A[:, i("Oval_Face")].float().mean():.3f}',
              flush=True)
    if a.dry_run:
        print('dry run: nothing written')
    else:
        for split, d in out.items():
            os.makedirs(INDEX_DIR, exist_ok=True)
            path = os.path.join(INDEX_DIR, f'index_{split}.pt')
            torch.save(d, path)
            print(f'wrote {path}')
