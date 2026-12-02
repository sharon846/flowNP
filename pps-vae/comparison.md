# PPS-VAE (Prokhorov, Titov & Siddharth, ICML 2024; arXiv 2305.18485) vs. paper_updated.tex

Sources in this folder: `paper.pdf` (arXiv PDF), `arxiv_src/` (LaTeX source), `code/` (github.com/exlab-research/pps-vae).

## Verdict
Same research question, different method. Both ask "which small set of (location, value) pairs
should represent an image so that a CNP-style model can complete it, and is that set useful
downstream (classification)?" Both build the context through the predictive loss and test it with
a separate classifier. So PPS-VAE is genuinely the closest prior work, and a reviewer will
raise it. How the representation is built and what it is allowed to be differ substantially,
though, so the paper is not a re-do of PPS-VAE.

## What is shared
| Aspect | PPS-VAE | Ours |
|---|---|---|
| Representation | M context points (xM, yM) | R synthetic pairs (x̃, ỹ) |
| Fitting signal | CNP likelihood of the image | NP likelihood of the image (Eq. nll) |
| Downstream probe | Frozen encoder → ConvMixer classifier | Frozen NP fits → separate set classifier |
| Baselines | Random points (PPS-RAND), global points (PPS-CAE) | random, grid |
| Datasets | CelebA, CLEVR, FER2013, tiny-ImageNet | GP, MNIST, EMNIST, CelebA |
| Budget | M ∈ {32, 64, 128} (~3% of pixels) | R ∈ {9, 25, 49} (~5-6% of pixels) |

## Where they differ
1. **Amortized vs. per-instance optimization.** PPS-VAE trains an encoder q(xM|y) once
   (`code/src/models/components/inf_model.py`, autoregressive CNN + Gumbel-softmax) and infers
   points in a single forward pass. We run 1,000 Adam steps per image, with no encoder.
2. **Joint vs. frozen model.** PPS-VAE trains the ConvCNP *together with* the point selector, so
   the CNP adapts to the learned contexts. We freeze a CNP/TNPD that was trained on random contexts.
   The context is fitted to the model, not the other way round.
3. **Values: looked up vs. free.** In PPS-VAE, `yM = y * xM` (`pps_vae.py`). Values are always
   real pixels at the chosen locations. Ours can be synthetic (σ(v)−½) and need not equal the image
   value anywhere. This is the sharpest conceptual difference.
4. **Locations: discrete vs. continuous.** PPS-VAE selects one-hot pixels on the grid (sampled with
   replacement). Ours are continuous tanh coordinates in [−1,1]².
5. **Probabilistic model.** PPS-VAE is a full VAE with ELBO, a prior p(xM|a)p(a), an abstract latent
   `a`, and p(yM|xM,a). It is a generative model over context sets. Ours has no prior; it is
   point-estimate optimization.
6. **Targets.** PPS-VAE scores only the complement pixels (xT = xM'). Our full-image runs use C = T.
7. **Architecture.** PPS-VAE relies on ConvCNP + CNN encoder (it reports MLP CNPs collapse into
   "lookup tables"). We use MLP-CNP and TNPD, so the method is backbone-agnostic.
8. **Classifier input.** PPS-VAE feeds yM as a sparse masked image to a ConvMixer (xM "did not
   help"). We feed coordinate-value pairs as a set.
9. **Extras PPS-VAE has:** changing M at inference (128→256), post-hoc 3×3 tiles, OOD probing, and
   256×256 scaling. **Extras we have:** location/value/init ablation, and the
   reconstruction-vs-classification ranking reversal.

## Implications for the manuscript
- Line 304's description is accurate. It could be sharpened with points 2-4 above: frozen backbone,
  synthetic values, and continuous coordinates.
- **Missing bridging ablation:** our `locations` variant keeps values *fixed at init* while moving.
  PPS-VAE's constraint is "move locations, values re-looked-up from the image". Adding a
  `locations+lookup` variant (bilinear sample of the image at x̃) would isolate exactly how much of
  our gain comes from synthetic values. This is the main question a PPS-VAE-aware reviewer asks.
- Synthetic contexts beating the full-context NLL (CNP, EMNIST and CelebA) suggests free values may
  exploit the frozen model. PPS-VAE avoids this by construction. Frame it as a finding or a caveat.
- A matched baseline is feasible: the PPS-VAE code supports img_dim 28 and 32 (`Qa_xMyM`), so EMNIST
  and CelebA-32 runs with M ∈ {9, 25, 49} (M must be divisible by K) are possible.
- Report encode cost: amortized forward pass vs. 1,000 steps per image.
