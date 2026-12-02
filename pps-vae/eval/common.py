"""Shared helpers for evaluating the released PPS-VAE code.

The upstream repo (../code) only ships training. These scripts rebuild the paper's evaluation
(Prokhorov et al., ICML 2024) on top of it without modifying it.
Upstream uses paths relative to code/src ("../data", "../results/"), so we chdir there.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', 'code', 'src'))
os.chdir(SRC)
sys.path.insert(0, SRC)

import torch  # noqa: E402
from main import get_data, get_model  # noqa: E402  (upstream)
from utils import load_config_file, get_inp_out_dirs  # noqa: E402  (upstream)


def resolve_config(path):
    """Accept a config path relative to the caller's cwd, to code/, or absolute."""
    for cand in (path, os.path.join(os.environ.get('PWD', ''), path),
                 os.path.join(SRC, '..', path), os.path.join(SRC, path)):
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError(path)


def load_model(config_file, ckpt, device):
    cfg = load_config_file(resolve_config(config_file))
    model = get_model(cfg, device)
    if ckpt:
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state['model_state_dict'])
        print(f'===> loaded {ckpt} (epoch {state.get("epoch")})')
    else:
        print('===> WARNING: no --ckpt given, using a RANDOMLY INITIALISED model (smoke test only)')
    model.eval()
    return cfg, model


def latest_ckpt(cfg):
    """Newest epoch_*.pth that upstream main.py saved for this config, or None."""
    _, out = get_inp_out_dirs(cfg)
    d = out['model_dir']
    eps = sorted(int(f[6:-4]) for f in os.listdir(d) if f.startswith('epoch_') and f.endswith('.pth'))
    return os.path.join(d, f'epoch_{eps[-1]}.pth') if eps else None
