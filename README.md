# Neural Process Research

Neural Process (NP) models (CNP, TNP-D, FlowNP, …) trained on images, and *compression*: finding R
representative context points per image that best reconstruct it through a frozen NP.

```
models/          one file per model (models/<name>.py, class <NAME>)
configs/<data>/  model hyperparameters (configs/<data>/<name>.yaml)
data/            dataset loaders + raw data
scripts/train/   training / compression entry point per dataset (celeba.py, emnist.py, gp.py, era5.py)
scripts/eval/    evaluation: sampling figures, half completion, downstream classification / reconstruction
scripts/run/     shell scripts that chain experiments
utils/paths.py   where data and outputs live (data/, output/)
output/          everything generated (checkpoints, logs, eval sets)
```

Scripts can be run from any directory: each one switches to the repo root itself.

---

## Training a model on a dataset

Each dataset has its own script, `scripts/train/<dataset>.py`, and they all take the same flags.
A model is used in two stages:

1. **`--mode=train`**: train the NP on image completion.
2. **`--mode=compress`**: freeze the trained NP and, for each test image, optimise R representative
   points (locations and/or colours) so that the NP, given only those R points, reconstructs the image.

**Supported models:** `np`, `anp`, `cnp`, `canp`, `bnp`, `banp`, `ndp`, `tnpd`, `tnpa`, `tnpnd`,
`fnp`, `fnpd`, `fnpj`. Each needs `models/<model>.py` and `configs/<dataset>/<model>.yaml`.

| dataset | script | image | data preparation |
|---|---|---|---|
| CelebA | `scripts/train/celeba.py` | 32×32 RGB (1024 pixels) | Download CelebA ([kaggle](https://www.kaggle.com/datasets/jtasks/celebax-dataset)) into `data/celeba/`, then run `python data/celeba.py` once |
| EMNIST | `scripts/train/emnist.py` | 28×28 gray (784 pixels) | Downloaded automatically on first run. `--class_range 0 10` (default) selects the classes |

### 1. Train the NP

```bash
python scripts/train/celeba.py --mode=train --model=<model> --expid=base --obs_noise=0.01
python scripts/train/emnist.py --mode=train --model=<model> --expid=base --obs_noise=0.01
```

Replace `<model>` with any supported model, for example `cnp`, `tnpd` or `fnp`. The model is built from
`models/<model>.py` using the hyperparameters in `configs/<dataset>/<model>.yaml`.

Each training step samples a random task from an image: a random number of context pixels plus target
pixels, `max_num_points` in total. The NP learns to predict the targets from the context.

| flag | default | meaning |
|---|---|---|
| `--model` | | which model to train |
| `--expid` | `default` | run name. Outputs (`ckpt.tar`, `train_<date>.log`, `args.yaml`) go to `output/results/<dataset>/<model>/<expid>/`. **Use `base`**: compression loads its weights from there |
| `--obs_noise` | `0.0` | std of Gaussian noise added to pixel values. `0.01` adds a little noise to the images |
| `--lr` | `5e-4` | Adam learning rate (cosine schedule) |
| `--num_epochs` | 1000 | training epochs |
| `--train_batch_size` | `100` | images per training step |
| `--max_num_points` | `200` | context + target pixels sampled per training task |
| `--train_num_samples` | `4` | latent samples per step (latent models only: `np`, `anp`, `bnp`, `banp`) |
| `--eval_freq` | 200 / 10 | evaluate NLL on the test set every N epochs |
| `--save_freq` | 100 / 10 | save `ckpt.tar` every N epochs |
| `--resume` | | any value resumes from an existing `ckpt.tar`. Without it, the script refuses to overwrite an existing run |

A GPU is required, because the script always calls `model.cuda()`.

### 2. Compress: learn R representative points

`--comp_init_method` chooses how the R points start and which of their properties are optimised:

| method | initial locations | initial values | learned |
|---|---|---|---|
| `random` | random context pixels | pixel colours | nothing (baseline) |
| `grid` | √R × √R even grid (R must be a perfect square) | pixel colours | nothing (baseline) |
| `values` | random context pixels | pixel colours | colours |
| `locations` | random context pixels | pixel colours | locations |
| `full-ctx` | random context pixels | pixel colours | locations + colours |
| `full-uni` | uniform random | uniform random | locations + colours |

Example: every method with R = 9, 25 and 49 on CelebA:

```bash
for R in 9 25 49; do
  for init in random grid values locations full-ctx full-uni; do
    python scripts/train/celeba.py --mode=compress --model=<model> \
      --expid=recon_${init}_${R} --comp_init_method=$init --num_repr=$R \
      --comp_num_ctx=1024 --comp_num_tar=1024 \
      --lr=5e-2 --num_epochs=50 --obs_noise=0.01 \
      --eval_freq=5 --animate_freq=10
  done
done
```

For EMNIST, use `scripts/train/emnist.py` with `--comp_num_ctx=784 --comp_num_tar=784`.

| flag | meaning |
|---|---|
| `--num_repr` | R, the number of representative points learned per image |
| `--comp_num_ctx` | how many image pixels the R points are fitted to (the whole image is 1024 for CelebA, 784 for EMNIST) |
| `--comp_num_tar` | how many held-out pixels are used to test the reconstruction (ignored in `recon` mode, where the target is the context) |
| `--lr` | learning rate for the points. Use `5e-2` (the default of `5e-4` is meant for training) |
| `--num_epochs` | number of optimisation passes over the compressed images |
| `--eval_freq` | log the reconstruction metrics every N epochs |
| `--animate_freq` | save a PNG grid of the current reconstructions every N epochs, so you can follow how the points move |

Things to know:
- **The run loads the model trained with `--expid=base`.** If `output/results/<dataset>/<model>/<expid>/`
  does not exist, `.../<model>/base/` is copied there first. The NP weights stay frozen; only the R points change.
- **An `expid` containing `recon` switches on full-image mode.** Context and target are then the same
  `comp_num_ctx` pixels. Without `recon`, `comp_num_ctx` random pixels are the context and `comp_num_tar`
  other pixels are the target.
- Only a subset of the test set is compressed. CelebA uses the first 20 batches (320 images at the default
  batch size of 16); EMNIST uses every 200th batch.
- The log `compress_lr<lr>_<init>_ctx<..>_tar<..>_r<R>.log` and the PNG grids are written to the run folder.

---

## Half-image completion

Two scripts complete a missing half of an image from R representative points. They serve different purposes:

| | `scripts/eval/sample.py` | `scripts/eval/half_completion.py` |
|---|---|---|
| purpose | **qualitative**: a figure to look at | **quantitative**: metrics for the paper table |
| images | a few random test images (`--n_samples`) | a fixed set of 1000 test images, identical for every model and method |
| output | one PNG grid | per-image metrics (MSE, PSNR, SSIM, NLL) + one row in a summary CSV |
| full image too? | yes (omit `--half`) | no, half completion only |
| half flag | `--half top` = **sample** the top (points learned on the bottom) | `--observed top` = **observe** the top (points learned on the top, bottom predicted) |
| MNIST data | MNIST test set | EMNIST digits test split |

Both load the model trained in step 1 from `output/results/<celeba|emnist>/<model>/base/ckpt.tar`
(`--dataset mnist` uses the EMNIST model).

Note that the half flags point in opposite directions. These two commands do the same task (learn the
points on the bottom half, predict the top half):

```bash
python scripts/eval/sample.py          --dataset celeba --model <model> --repr_r 25 --init ctx  --half top --n_samples 10
python scripts/eval/half_completion.py --dataset celeba --model <model> --R 25 --method full-ctx --observed bottom
```

### Figures: `scripts/eval/sample.py`

Picks `--n_samples` random test images and learns `--repr_r` representative points for each one with
the compress optimisation (700 Adam steps, lr `5e-2`, frozen NP). It then draws samples from the NP
conditioned only on those points. The output is one PNG grid with one row per image:

| column | content |
|---|---|
| 1 | original image |
| 2 | the learned representative points only, on a blue background |
| 3… | `--n_recon` sampled reconstructions from the NP |

```bash
# full image: learn R points from the whole image, sample the whole image
python scripts/eval/sample.py --dataset celeba --model <model> --repr_r 25 --init ctx --n_samples 10

# half: learn the points from the bottom half, sample the top half
python scripts/eval/sample.py --dataset mnist --model <model> --repr_r 25 --init ctx --half top --n_samples 10
```

| flag | default | meaning |
|---|---|---|
| `--dataset` | `mnist` | `celeba` or `mnist` |
| `--model` | required | model to load |
| `--repr_r` | required | R, the number of representative points per image |
| `--init` | required | `ctx`: points start on random image pixels. `uni`: points start at uniform random locations and values (like `full-ctx` / `full-uni` above) |
| `--half` | none | `top` or `bottom`: the half to **sample**. The points are learned from the opposite half, and the rest is masked blue |
| `--n_samples` | required | number of images (rows) |
| `--n_recon` | `3` | number of sampled reconstructions per image (columns) |
| `--tnpa_samples` | off | `tnpa` only: show real autoregressive draws instead of the predictive mean |
| `--out_dir` | `<ckpt_dir>/sample/` | where to save the figure |
| `--seed` | `0` | selects which images are picked |

The figure is saved as `sample_grid_<dataset>[_<half>]_n<n>.png`. **The file name does not include
`--repr_r` or `--init`**, so runs that differ only in those overwrite each other. Use `--out_dir` to keep them apart.

### Metrics: `scripts/eval/half_completion.py`

Learns R points from the **observed** half of each image (frozen NP, Adam lr `5e-2`, cosine schedule,
`--epochs` steps), then has the NP predict the **hidden** half. Metrics are computed on hidden pixels only:
MSE, PSNR and SSIM of the predictive mean, and NLL (CNP/TNP-D only; FlowNP has no closed-form
likelihood, so its NLL is left empty). `fit_mse` is the error on the observed half.
All methods use the same images, masks and random draws, so their rows can be compared directly.

```bash
for R in 9 25 49; do
  for method in full-ctx full-uni random; do
    python scripts/eval/half_completion.py --dataset celeba --model <model> --method $method --R $R --observed top
  done
done
# reference: the whole observed half as context (no R)
python scripts/eval/half_completion.py --dataset celeba --model <model> --method observed --observed top
```

| flag | default | meaning |
|---|---|---|
| `--dataset` | required | `celeba` (first rows of `data/celeba/eval.pt`) or `mnist` (EMNIST digits, fixed random subset) |
| `--model` | required | model to load |
| `--method` | required | `full-ctx` / `full-uni`: learned locations + values, initialised as in compression. `random`: R random observed pixels, not optimised. `observed`: the whole observed half as context (an upper bound; `--R` unused) |
| `--R` | | number of representative points |
| `--observed` | required | `top` or `bottom`: the half the model **sees**. The other half is predicted |
| `--n_images` | `1000` | number of test images (`0` = whole test set) |
| `--epochs` | `1000` | optimisation steps for the points |
| `--lr` | `5e-2` | learning rate for the points |
| `--bs` | `64` | images per batch. Keep it fixed when comparing runs, because the random draws depend on the batch index |
| `--seed` | `0` | seed for the random pixels |
| `--fnp_samples` | `10` | FlowNP only: samples averaged into the predictive mean |
| `--tag_suffix` | | appended to the output name, to keep a variant separate |

Outputs go to `output/half_completion/`:
- `<dataset>/<model>-<method>-R<R>-obs<half>-s<seed>.pt`: per-image metrics, predicted images and the learned points
- `summary.csv`: one row per run, appended
- `<dataset>/parts/<tag>/`: finished batches. **Runs are resumable**: rerun the same command to continue.

The SSIM code is imported from `pps-vae/eval/recon_metrics.py`, so that file must be kept when cleaning up `pps-vae/`.

### Optional: PPS-VAE as a baseline

`pps-vae/eval/pps_half.py` adds PPS-VAE rows to the same table. It needs a trained PPS-VAE (see
"Comparison with PPS-VAE", step 1). PPS-VAE is adapted to the task by hiding the missing half from its
encoder and allowing it to select pixels only in the observed half. It is scored exactly like
`half_completion.py`, on the same images, and writes to the same `output/half_completion/summary.csv`.
As in `half_completion.py`, `--observed` names the half the model **sees**:

```bash
for M in 9 25 49; do for obs in top bottom; do
  python pps-vae/eval/pps_half.py --M $M --observed $obs
done; done
```

---

## EMNIST classification: are the R points a good summary of the image?

`scripts/eval/emnist_classify.py` tests how much information the R learned points carry. It trains a
**new small transformer from scratch** to classify the digit from the points alone (as `(x, y, value)`
tokens), and compares three inputs that use the same transformer:

| method | tokens the transformer sees |
|---|---|
| `ours` | the R points learned with a trained NP (the compression from step 2, with context = target = the whole image) |
| `random` | R random pixels, resampled every batch |
| `full` | all 784 pixels (an upper bound) |

It needs the NP checkpoint from step 1 (`output/results/emnist/<model>/base/ckpt.tar`) and prints
test accuracy to the terminal.

```bash
# A. learn the points for every train + test image once and cache them in output/compressed/
python scripts/eval/emnist_classify.py --models <model> --R 9 25 49 --cache_only

# B. train and evaluate: ours vs. random vs. all pixels
python scripts/eval/emnist_classify.py --methods ours random full --models <model> --R 9 25 49
```

Without a cache, `ours` recompresses every batch in every epoch, which is very slow. `--build_cache`
does A and B in one command. A cache file is `output/compressed/<model>_<init>_<R>_<train|test>.pt`,
and an existing one is always reused. **The name does not include `--compress_epochs` or
`--compress_lr`**, so after changing either one, delete the old files first.

| flag | default | meaning |
|---|---|---|
| `--methods` | `ours` | any of `ours`, `random`, `full` |
| `--models` | `fnp` | NP models used to learn the points for `ours` |
| `--R` | `9 25 49` | numbers of points to sweep |
| `--inits` | `full-ctx full-uni` | how `ours` starts and learns the points (same table as step 2) |
| `--build_cache` | off | build the point caches before training |
| `--cache_only` | off | only build the caches |
| `--epochs` | `20` | training epochs of the classifier |
| `--compress_epochs` | `10` | Adam steps per image when learning the points |
| `--compress_lr` | `5e-2` | learning rate when learning the points |
| `--class_range` | `0 10` | classes used (0–9 = digits) |

**The points are learned with only 10 Adam steps by default**, against 1000 in every other script,
which looks like a leftover debug value. Pass `--compress_epochs 1000` (and delete the old caches)
to match the other experiments.

---

## Comparison with PPS-VAE on CelebA-32

[PPS-VAE](https://arxiv.org/abs/2305.18485) (Prokhorov et al., ICML 2024) is the closest prior
work: it also represents an image by a few (location, value) points that a CNP-style model can
complete. The difference is that PPS-VAE trains an encoder that picks real pixels in one forward
pass, while we optimise free points per image against a frozen NP. `pps-vae/code/` is the unmodified
upstream repository; `pps-vae/eval/` holds our scripts that train and score it on **our** CelebA-32
split (`data/celeba/train.pt` / `eval.pt`), so both methods see the same images.
PPS-VAE uses M points; we compare it with our R points at M = R ∈ {9, 25, 49}.

Install the dependencies with `bash scripts/run/instructions.sh` (insightface, onnxruntime and Hugging
Face `datasets`, which the upstream code imports). Every script below can be run from any directory.

### 1. Train PPS-VAE (once per M)

```bash
for M in 9 25 49; do python pps-vae/eval/train_celeba32.py --M $M; done
```

This trains the upstream model with its own settings (200 epochs, batch 45, lr `2e-4`; `--K` points
sampled per step, default √M) and saves `pps-vae/results_celeba32/ppsvae_M<M>/last.pth` plus a
checkpoint every 10 epochs. The run is resumable. All later PPS-VAE scripts load `last.pth` by default
(`--ckpt` overrides it). Our side only needs the NP checkpoints from step 1 of training
(`output/results/celeba/<model>/base/ckpt.tar`).

### 2. Reconstruction table (320 images)

The main table: every method is scored on the same **first 320 test images** that `celeba.py`'s compress
mode uses, with MSE, PSNR, SSIM, NLL and encoding time per image. Each script appends a row to
`pps-vae/results_celeba32/summary.csv`.

```bash
for R in 9 25 49; do
  python pps-vae/eval/recon_celeba32.py --M $R                          # PPS-VAE
  python pps-vae/eval/np_fullctx_metrics.py --model <model> --R $R      # ours: Full-CTX, same procedure as step 2
done
python pps-vae/eval/np_fullimage_ctx.py --model <model>                 # reference: NP given all 1024 pixels
```

- `np_fullctx_metrics.py` takes `--model cnp|tnpd|fnp`, `--init` (default `full-ctx`), `--lr`
  (`5e-2`) and `--num_epochs` (`1000`), the same settings as compress mode.
- NLL is the negative log-likelihood of all 1024 pixels in nats per pixel (RGB summed). PPS-VAE's
  σ floor is 0.1 and TNP-D's is 0.05, so NLL is not a fair ranking between the two families. Use
  MSE/PSNR/SSIM. FlowNP has no NLL.
- Check: TNP-D Full-CTX at R = 49 should give MSE ≈ 0.0052.

### 2b. Decoder reconstruction and the CelebA point caches: `scripts/eval/celeba_classify.py`

Learns R points for **every** train and test image with a trained NP and caches them in
`output/compressed_celeba/`. These caches are the input of the attribute classifier (3b) and of
`np_cache_eval.py` (3). The script can also train a **new transformer decoder from scratch** that
rebuilds the full 32×32 image from the points alone. Comparing it with the same decoder trained on
R random pixels (`random`) or on all pixels (`full`) shows how much of the image the points carry,
independent of the NP.

```bash
# learn + cache the points (needed for 3 and 3b)
python scripts/eval/celeba_classify.py --models cnp tnpd --R 9 25 49 --cache_only

# train the decoder on each representation
python scripts/eval/celeba_classify.py --methods ours random full --models cnp tnpd --R 9 25 49
```

Each run writes a PNG of train/test MSE, PSNR and SSIM per epoch to `output/repr_celeba/`.
Cache files are `<model>_<init>_<R>_<train|test>.pt`; an existing file is always reused, and the name
does not include `--compress_epochs` or `--compress_lr`.

| flag | default | meaning |
|---|---|---|
| `--methods` | `ours` | `ours` (learned points), `random` (R random pixels), `full` (all 1024 pixels) |
| `--models` | `cnp tnpd` | NP models used to learn the points |
| `--R` | `9 25 49` | numbers of points to sweep |
| `--inits` | `full-ctx full-uni` | how the points start and are learned (same table as step 2 of training) |
| `--build_cache` / `--cache_only` | off | build the caches before training / only build them |
| `--epochs` | `10` | decoder training epochs |
| `--compress_epochs`, `--compress_lr` | `1000`, `5e-2` | optimisation of the points |
| `--arcface` | off | also report the mean ArcFace similarity between each test image and its reconstruction (`output/repr_celeba/arcface_identity.csv`) |

**The existing caches are from an older version.** They were built with unbounded points (the bug
fixed in `sample.py`) under the names `ctx`/`uni`, and are still read for `full-ctx`/`full-uni`. They
use R = 9, which is compared with PPS-VAE's M = 9. Delete them to rebuild with the current, bounded version.

### 3. Full test set (19,962 images)

The same comparison on the whole test set, with bootstrap confidence intervals and several PPS-VAE
sampling seeds. Everything is written to `pps-vae/results_full/`.

```bash
# PPS-VAE: reconstructions of the test set (3 sampling seeds) + training-set representations for 3b
for M in 9 25 49; do
  for s in 0 1 2; do python pps-vae/eval/pps_full.py --M $M --split eval --seed $s; done
  python pps-vae/eval/pps_full.py --M $M --split train --seed 0
done

# ours: fit R points for every test image (resumable)
for R in 9 25 49; do
  python pps-vae/eval/np_fit_full.py --model <model> --init full-ctx --R $R
done

# tables: per-run means with 95% CIs, sd over seeds, paired ours − PPS-VAE differences
python pps-vae/eval/summarize_full.py
```

Reconstructions are saved as `results_full/recon/<tag>.pt`, with tags `pps-M<M>-s<seed>` and
`np-<model>-<init>-R<R>-s<seed>`. `summarize_full.py` reads all of them and writes `results_full/summary_full.csv`.

`np_fit_full.py` fits new points. If you already have the `celeba_classify.py` caches
(step 2b), `pps-vae/eval/np_cache_eval.py --model cnp|tnpd --init ctx|uni --R 9|25|49`
scores those instead without fitting again. Note that these caches use R = 9, compared with M = 9.

### 3b. Attribute classification (Chubby, Male, Oval_Face)

Trains the same small token transformer as `emnist_classify.py` on each frozen representation
(all 182,637 training images) and reports macro-F1 on the test set.

```bash
# once: recover the 40 CelebA attribute labels of every row of train.pt / eval.pt
#       (needs data/celeba/list_attr_celeba.txt and img_align_celeba/)
python pps-vae/eval/build_celeba_index.py

# ours: needs the celeba_classify.py caches of the train AND test set (step 2b)

for seed in 0 1 2; do
  for R in 9 25 49; do
    python pps-vae/eval/classify_attrs.py --repr np --model tnpd --init ctx --R $R --seed $seed
    python pps-vae/eval/classify_attrs.py --repr random --R $R --seed $seed
  done
  for M in 9 25 49; do python pps-vae/eval/classify_attrs.py --repr pps --M $M --seed $seed; done
  python pps-vae/eval/classify_attrs.py --repr full --seed $seed --bs 128          # all pixels (upper bound)
done
python pps-vae/eval/summarize_full.py
```

`--repr np` reads the caches, so it is limited to what they contain: `--model cnp|tnpd`,
`--init ctx|uni`, `--R 9|25|49`. Results go to `results_full/classification.csv` (mean ± sd over
the classifier `--seed` in the summary).

### 3c. Identity retrieval

Asks whether a face rebuilt from only R points can still be **recognised as the same person**.

**Protocol.** Each identity in the CelebA test set with at least 2 photos contributes two
images: the first is the **query** and the second goes into the **gallery**. The gallery holds one
original photo per identity, and the other identities act as distractors. Each query is replaced by
its reconstruction from R points. ArcFace (insightface `buffalo_l`; images upsampled 32 → 112)
embeds the reconstructed queries and the original gallery photos. A query is a hit if its nearest
gallery photo (cosine similarity) has the same identity.
The script reports **Recall@1** and **Recall@5**, together with the score of the original
(unreconstructed) queries as an upper bound, chance level (1 / gallery size), and bootstrap 95% CIs
for the difference to the original queries.

Requirements: `insightface` and `onnxruntime` (`onnxruntime-gpu` on a CUDA machine), and the NP
checkpoint from step 1 (`output/results/celeba/<model>/base/ckpt.tar`). The ArcFace weights download to
`~/.insightface` on first use.

```bash
# 0. sanity check: are the original 32x32 queries recognisable at all? (prints FEASIBLE / NOT FEASIBLE)
python pps-vae/eval/retrieval.py --feasibility

# 1. reconstruct the query images from R learned points
for R in 9 25 49; do
  python pps-vae/eval/np_fit_full.py --model <model> --init full-ctx --R $R --subset retrieval
  python pps-vae/eval/np_fit_full.py --model <model> --init random   --R $R --subset retrieval   # baseline: R random pixels
done

# 2. score every reconstruction found in pps-vae/results_full/recon/
python pps-vae/eval/retrieval.py --all
```

**`np_fit_full.py`** learns the R points per image with the same procedure as step 2 (frozen NP,
context = target = the whole image, Adam lr `5e-2`, 1000 steps). It then saves the reconstructions to
`pps-vae/results_full/recon/np-<model>-<init>-R<R>-s<seed>[-retrieval].pt`. The run is resumable:
rerun the same command to continue.

| flag | default | meaning |
|---|---|---|
| `--model` | required | `cnp`, `tnpd` or `fnp` |
| `--init` | required | `full-ctx` / `full-uni` (as in step 2), or `random`: R random pixels, not optimised |
| `--R` | required | number of points |
| `--subset` | `first` | `retrieval`: only the query images (all `retrieval.py` needs, and much faster). `first`: the first `--n_images` test images (`0` = all 19,962) |
| `--epochs`, `--lr` | `1000`, `5e-2` | optimisation of the points |
| `--bs` | `64` | images fitted together (does not change the result; use 16 for `fnp` to save memory) |
| `--seed` | `0` | seed for the initial points |
| `--fnp_samples` | `10` | FlowNP only: samples averaged into the reconstruction |

**`retrieval.py`**

| flag | meaning |
|---|---|
| `--feasibility` | only score the original queries and say whether the task is meaningful |
| `--all` | score every reconstruction file in `pps-vae/results_full/recon/`. Files that do not cover every query are skipped |
| `--tags <tag> ...` | score only these files (file name without `.pt`) |
| `--ref <tag>` | also print the paired Recall@1 difference of every run against this one, e.g. the PPS-VAE baseline `pps-M49-s0` |

Results are printed as `RESULT ...` lines and appended to `pps-vae/results_full/retrieval.csv`. The
query/gallery split is fixed and saved to `pps-vae/results_full/retrieval_split.pt`; the ArcFace
embeddings are cached in `pps-vae/results_full/arcface/`.

PPS-VAE's `pps-M<M>-s<seed>` reconstructions from step 3 are picked up by `--all`; add `--ref pps-M49-s0` to print every method's paired difference to PPS-VAE.

`celeba_classify.py --arcface` (step 2b) measures something related but weaker: the average
ArcFace similarity between each image and its own reconstruction. Retrieval is stricter, because the
reconstruction must also be closer to the right person than to every other identity.

---

## Adding a new model

1. Write `models/<name>.py` with a class `<NAME>` (upper case). `forward(batch)` must return an
   `AttrDict` with a `loss` entry; see `models/cnp.py` for the simplest example.
2. Add `configs/<dataset>/<name>.yaml` for each dataset. Its keys are passed as `<NAME>(**config)`.
3. **Add `<name>` to the model list** in `main()` of each `scripts/train/<dataset>.py` (the
   `if args.model in [...]` line). Without it, the script crashes.
4. Train with `--expid=base`, then run compression.
