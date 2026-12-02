#!/usr/bin/env bash
# Setup for `python celeba_repr.py` (CelebA reconstruction from R representative points).
#
# Verified on: Ubuntu, Python 3.8, CUDA 12.1, torch 2.4.1+cu121.
# Run:  bash instructions.sh
set -euo pipefail

# ---------------------------------------------------------------------------
# 1. PyTorch (skip if already installed and CUDA-enabled)
# ---------------------------------------------------------------------------
python -c "import torch" 2>/dev/null || \
  pip install torch==2.4.1 torchvision --index-url https://download.pytorch.org/whl/cu121

# ---------------------------------------------------------------------------
# 2. Core python deps used by the repo
#    attrdictionary is required by data/image.py (AttrDict batches).
# ---------------------------------------------------------------------------
pip install attrdictionary pyyaml tqdm matplotlib numpy
# PPS-VAE comparison: the upstream code (pps-vae/code/src/dataloader.py) imports Hugging Face datasets
pip install datasets
pip install facenet_pytorch
# ---------------------------------------------------------------------------
# 3. ArcFace identity metric (eval_identity_similarity)
#    insightface runs the buffalo_l ONNX pack; weights auto-download to
#    ~/.insightface on first use. Use onnxruntime-gpu on a CUDA box,
#    plain onnxruntime otherwise.
# ---------------------------------------------------------------------------
if python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  pip install onnxruntime-gpu
else
  pip install onnxruntime
fi
pip install insightface

# ---------------------------------------------------------------------------
# 4. OpenCV — needed by insightface. Two gotchas on a headless machine:
#      * non-headless opencv needs libGL.so.1 (absent here) -> use -headless
#      * the manylinux wheels link Intel MKL (libmkl_intel_lp64.so.1), which
#        the `mkl==2021.4.0` pip package provides (newer mkl ships .so.2/.so.3)
#      * opencv-python-headless 4.8.x has a broken cv2/typing stub on py3.8
#        (cv2.dnn.DictValue) -> pin 4.12.x
#    Also make sure only ONE opencv package is installed; several of them
#    overwrite each other's cv2/ directory.
# ---------------------------------------------------------------------------
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless || true
rm -rf "$(python -c 'import site; print(site.getsitepackages()[0])')/cv2"
pip install "mkl==2021.4.0"
pip install "opencv-python-headless==4.12.0.88"

# If cv2 still cannot find libmkl_intel_lp64.so.1, expose the pip-installed one:
#   export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

# ---------------------------------------------------------------------------
# 5. Sanity check
# ---------------------------------------------------------------------------
python - <<'PY'
import torch, cv2, insightface, onnxruntime, matplotlib, yaml, tqdm
from attrdictionary import AttrDict
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("cv2", cv2.__version__, "| onnxruntime", onnxruntime.__version__,
      "| insightface", insightface.__version__)
PY

# ---------------------------------------------------------------------------
# 6. Data / checkpoints required at run time
#    - preprocessed CelebA under the datasets path (see README: download from
#      kaggle, then `python data/celeba.py`)
#    - a pretrained NP checkpoint per model, for the ctx/uni methods:
#          output/results/celeba/{cnp,tnpd}/base/ckpt.tar
#    - compressed-token caches (ctx/uni methods only):
#          output/compressed_celeba/{MODEL}_{INIT}_{R}_{train,test}.pt
#      built by uncommenting the save_data(...) calls in celeba_repr.py's
#      __main__ and running it once. The `random` method needs neither.
# ---------------------------------------------------------------------------

echo
echo "Setup done. Run with:  python celeba_repr.py"
