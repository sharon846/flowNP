# run from anywhere: put the repo root on sys.path and make it the cwd (paths are root-relative)
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import os
import os.path as osp
import argparse
import yaml
import torch
import numpy as np
import time
import uncertainty_toolbox as uct
from attrdict import AttrDict
from tqdm import tqdm
from copy import deepcopy
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data.image import img_to_task, task_to_img, task_to_img_single, img_to_same_ctx_target
from data.emnist import EMNIST
from utils.misc import load_module
from utils.paths import results_path, evalsets_path
from utils.log import get_logger, RunningAverage

def main():
    parser = argparse.ArgumentParser()

    # Experiment
    parser.add_argument('--mode', choices=['train', 'eval', 'eval_all_metrics', 'plot', 'compress', 'plot_samples'], default='train')
    parser.add_argument('--expid', type=str, default='default')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu). If None, will use cuda if available.')

    # Data
    parser.add_argument('--max_num_points', type=int, default=200)
    parser.add_argument('--class_range', type=int, nargs='*', default=[0,10])#[10,47])

    # Model
    parser.add_argument('--model', type=str, default="tnpd")

    # Train
    parser.add_argument('--pretrain', action='store_true', default=False)
    parser.add_argument('--train_seed', type=int, default=0)
    parser.add_argument('--train_batch_size', type=int, default=100)
    parser.add_argument('--train_num_samples', type=int, default=4)
    parser.add_argument('--train_num_bs', type=int, default=10)
    parser.add_argument('--obs_noise', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--eval_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=10)

    # Compress
    parser.add_argument('--comp_num_ctx', type=int, default=50)
    parser.add_argument('--comp_num_tar', type=int, default=50)
    parser.add_argument('--num_repr', type=int, default=50)
    parser.add_argument('--comp_init_method', type=str, default='full-ctx', choices=['random', 'grid', 'values', 'locations', 'full-ctx', 'full-uni'])
    parser.add_argument('--animate_freq', type=int, default=1000)

    # random: locations are context random + values are f(x,y) and fixed
    # grid: locations are constant distributed over image grid + values are f(x,y) and fixed

    # values: locations are context random and fixed + values are f(x,y) and learned
    # locations: locations are context random and learned + values are f(x,y) and fixed

    # full-ctx: locations are context random and learned + values are f(x,y) and learned.
    # full-uni: locations are uniform random and learned + values are f(x,y) and learned.

    # Eval
    parser.add_argument('--eval_seed', type=int, default=0)
    parser.add_argument('--eval_num_bs', type=int, default=50)
    parser.add_argument('--eval_batch_size', type=int, default=32)
    parser.add_argument('--eval_num_samples', type=int, default=50)
    parser.add_argument('--eval_logfile', type=str, default=None)
    parser.add_argument('--ckptfile', type=str, default=None)

    # Plot
    parser.add_argument('--plot_seed', type=int, default=1)
    parser.add_argument('--plot_num_imgs', type=int, default=16)
    parser.add_argument('--plot_num_samples', type=int, default=5)
    parser.add_argument('--plot_num_samples_show', type=int, default=5)
    parser.add_argument('--plot_num_bs', type=int, default=50)
    parser.add_argument('--plot_num_ctx', type=int, default=100)
    parser.add_argument('--start_time', type=str, default=None)

    # OOD settings
    parser.add_argument('--t_noise', type=float, default=None)
    parser.add_argument('--eval_obs_noise', type=float, default=None) # default is same as obs_noise

    args = parser.parse_args()

    # Set device
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {args.device}")
    
    if args.eval_obs_noise is None:
        args.eval_obs_noise = args.obs_noise

    if args.expid is not None:
        args.root = osp.join(results_path, 'emnist', args.model, args.expid)
    else:
        args.root = osp.join(results_path, 'emnist', args.model)

    model_cls = getattr(load_module(f'models/{args.model}.py'), args.model.upper())
    with open(f'configs/emnist/{args.model}.yaml', 'r') as f:
        config = yaml.safe_load(f)
    if args.pretrain:
        assert args.model == 'tnpa'
        config['pretrain'] = args.pretrain

    if args.model in ["np", "anp", "cnp", "canp", "bnp", "banp", "tnpd", "tnpa", "tnpnd", "fnp", "fnpd", "fnpj", "ndp"]:
        model = model_cls(**config)
    model.cuda()

    if args.mode == 'train':
        train(args, model)
    elif args.mode == 'eval':
        eval(args, model)
    elif args.mode == 'eval_all_metrics':
        eval_all_metrics(args, model)
    elif args.mode == 'plot':
        plot(args, model)
    elif args.mode == 'plot_samples':
        plot_samples(args, model)
    elif args.mode == 'compress':
        compress(args, model)

def train(args, model):
    if osp.exists(args.root + '/ckpt.tar'):
        if args.resume is None:
            raise FileExistsError(args.root)
    else:
        os.makedirs(args.root, exist_ok=True)

    with open(osp.join(args.root, 'args.yaml'), 'w') as f:
        yaml.dump(args.__dict__, f)

    train_ds = EMNIST(train=True, class_range=args.class_range)
    train_loader = torch.utils.data.DataLoader(train_ds,
        batch_size=args.train_batch_size,
        shuffle=True, num_workers=0)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=len(train_loader)*args.num_epochs)

    if args.resume:
        ckpt = torch.load(osp.join(args.root, 'ckpt.tar'))
        model.load_state_dict(ckpt.model)
        optimizer.load_state_dict(ckpt.optimizer)
        scheduler.load_state_dict(ckpt.scheduler)
        logfilename = ckpt.logfilename
        start_epoch = ckpt.epoch
    else:
        logfilename = osp.join(args.root, 'train_{}.log'.format(
            time.strftime('%Y%m%d-%H%M')))
        start_epoch = 1

    logger = get_logger(logfilename)
    ravg = RunningAverage()

    if not args.resume:
        logger.info('Total number of parameters: {}\n'.format(
            sum(p.numel() for p in model.parameters())))

    for epoch in range(start_epoch, args.num_epochs+1):
        model.train()
        for (x, _) in tqdm(train_loader, ascii=True):
            x = x.cuda()
            batch = img_to_task(x,
                max_num_points=args.max_num_points)
            optimizer.zero_grad()

            if args.obs_noise > 0.:
                batch['y'] += torch.randn_like(batch['y'])*args.obs_noise
                batch.yc = batch.y[:,:batch.xc.shape[-2]]
                batch.yt = batch.y[:,batch.xc.shape[-2]:]
        
            if args.model in ["np", "anp", "cnp", "canp", "bnp", "banp"]:
                outs = model(batch, num_samples=args.train_num_samples)
            else:
                outs = model(batch)

            outs.loss.backward()
            optimizer.step()
            scheduler.step()

            for key, val in outs.items():
                ravg.update(key, val)

        line = f'{args.model}:{args.expid} epoch {epoch} '
        line += f'lr {optimizer.param_groups[0]["lr"]:.3e} '
        line += ravg.info()
        logger.info(line)

        if epoch % args.eval_freq == 0:
            logger.info(eval(args, model) + '\n')

        ravg.reset()

        if epoch % args.save_freq == 0 or epoch == args.num_epochs:
            ckpt = AttrDict()
            ckpt.model = model.state_dict()
            ckpt.optimizer = optimizer.state_dict()
            ckpt.scheduler = scheduler.state_dict()
            ckpt.logfilename = logfilename
            ckpt.epoch = epoch + 1
            torch.save(ckpt, osp.join(args.root, 'ckpt.tar'))

    args.mode = 'eval'
    eval(args, model)

def gen_evalset(args):

    torch.manual_seed(args.eval_seed)
    torch.cuda.manual_seed(args.eval_seed)

    eval_ds = EMNIST(train=False, class_range=args.class_range)
    eval_loader = torch.utils.data.DataLoader(eval_ds,
            batch_size=args.eval_batch_size,
            shuffle=False, num_workers=0)

    batches = []
    for x, _ in tqdm(eval_loader, ascii=True):
        if args.mode == 'compress':
            x = x.to(args.device)
            b,c,h,w = x.shape
            if 'recon' in args.expid:   # full image mode
                batch = img_to_same_ctx_target(x, num_ctx=args.comp_num_ctx)
            else:
                batch = img_to_task(
                    x, max_num_points=args.comp_num_ctx+args.comp_num_tar, 
                    num_ctx=args.comp_num_ctx, target_all=True
                )

            batch_tr, batch_te = replace_with_representatives(batch, args.num_repr, args.comp_init_method, img=x)
            batches.append({"batch_tr": batch_tr, "batch_te": batch_te, "orig": batch})
        else:
            batches.append(img_to_task(
                x, max_num_points=args.max_num_points,
                t_noise=args.t_noise)
            )

    torch.manual_seed(time.time())
    torch.cuda.manual_seed(time.time())

    path = osp.join(evalsets_path, 'emnist')
    if not osp.isdir(path):
        os.makedirs(path)

    c1, c2 = args.class_range
    filename = f'{c1}-{c2}'
    if args.t_noise is not None:
        filename += f'_{args.t_noise}'
    filename += '.tar'

    torch.save(batches, osp.join(path, filename))


def grid_representatives(img, num_repr):
    """Evenly spaced g x g pixel grid (cell centers) and the image values at those pixels."""
    B, C, H, W = img.shape
    g = int(round(num_repr ** 0.5))
    if g * g != num_repr:
        raise ValueError(f'grid init requires num_repr to be a perfect square, got {num_repr}')

    rows = ((torch.arange(g, device=img.device) + 0.5) * H / g).long()
    cols = ((torch.arange(g, device=img.device) + 0.5) * W / g).long()
    r, c = torch.meshgrid(rows, cols, indexing='ij')
    r, c = r.reshape(-1), c.reshape(-1)

    # same coordinate / value conventions as img_to_task
    xc = torch.stack([2*r.float()/(H-1) - 1, 2*c.float()/(W-1) - 1], -1)
    xc = xc[None].repeat(B, 1, 1)
    yc = img[:, :, r, c].transpose(-2, -1) - 0.5
    return xc, yc


def replace_with_representatives(batch, num_repr, init_method, img=None):
    """
    Gets:
        num_repr   - Number of inducing points
        img        - (B, C, H, W) source images, required for init_method='grid'
    Returns:
        batch_tr  - modified batch where xc,yc are targets (to learn inducing pts)
        batch_te  - modified batch where xt,yt are targets (to test inducing pts)
    """

    B = len(batch.xc)
    R = num_repr
    device = batch.xc.device

    # random: locations are context random + values are f(x,y) and fixed
    # grid: locations are constant distributed over image grid + values are f(x,y) and fixed

    # values: locations are context random and fixed + values are f(x,y) and learned
    # locations: locations are context random and learned + values are f(x,y) and fixed

    # full-ctx: locations are context random and learned + values are f(x,y) and learned.
    # full-uni: locations are uniform random and learned + values are f(x,y) and learned.
    learn_x = init_method in ('locations', 'full-ctx', 'full-uni')
    learn_y = init_method in ('values', 'full-ctx', 'full-uni')

    if init_method == 'grid':
        assert img is not None, 'grid init requires the source images'
        new_xc, new_yc = grid_representatives(img, R)
    else:
        xc_min = batch.xc.amin(dim=(0, 1), keepdim=True)   # (1, 1, 2)
        xc_max = batch.xc.amax(dim=(0, 1), keepdim=True)

        yc_min = batch.yc.min(dim=1, keepdim=True).values
        yc_max = batch.yc.max(dim=1, keepdim=True).values

        new_xc = xc_min + (xc_max - xc_min) * torch.rand(B, R, 2, device=device)
        new_yc = yc_min + (yc_max - yc_min) * torch.rand(B, R, 1, device=device)

        if init_method != 'full-uni':
            n = min(num_repr, batch.xc.shape[1])
            idx = torch.randperm(batch.xc.shape[1])[:n]
            new_xc[:, :n] = batch.xc[:, idx].clone()
            new_yc[:, :n] = batch.yc[:, idx].clone()

    new_yc_raw = new_xc_raw = None
    if learn_y:
        new_yc = (new_yc + 0.5).clamp(1e-6, 1 - 1e-6)
        new_yc_raw = torch.logit(new_yc)
        new_yc_raw.requires_grad_()
        new_yc = torch.sigmoid(new_yc_raw) - 0.5

    if learn_x:
        new_xc = new_xc.clamp(-1 + 1e-6, 1 - 1e-6)
        new_xc_raw = torch.atanh(new_xc)
        new_xc_raw.requires_grad_()
        new_xc = torch.tanh(new_xc_raw)

    batch_tr = type(batch)()
    batch_tr.xc = new_xc
    batch_tr.yc = new_yc
    if learn_x:
        batch_tr.xc_raw = new_xc_raw
    if learn_y:
        batch_tr.yc_raw = new_yc_raw
    batch_tr.xt = batch.xc.clone()
    batch_tr.yt = batch.yc.clone()
    batch_tr.x = torch.cat([batch_tr.xc, batch_tr.xt], dim=1)
    batch_tr.y = torch.cat([batch_tr.yc, batch_tr.yt], dim=1)

    batch_te = type(batch)()
    batch_te.xc = new_xc.detach()
    batch_te.yc = new_yc.detach()
    if learn_x:
        batch_te.xc_raw = new_xc_raw
    if learn_y:
        batch_te.yc_raw = new_yc_raw
    batch_te.xt = batch.xt.clone()
    batch_te.yt = batch.yt.clone()
    batch_te.x = torch.cat([batch_te.xc, batch_te.xt], dim=1)
    batch_te.y = torch.cat([batch_te.yc, batch_te.yt], dim=1)

    return batch_tr, batch_te


def collect_learnable_pts(batches):
    # only *_raw tensors are learnable; empty for 'random' / 'grid'
    lst = []
    for batch in batches:
        if hasattr(batch['batch_tr'], 'xc_raw'):
            lst.append(batch['batch_tr'].xc_raw)
        if hasattr(batch['batch_tr'], 'yc_raw'):
            lst.append(batch['batch_tr'].yc_raw)

    return lst

def _decode_yc(batch):
    """If *_raw exists, recompute xc/yc from raw params and update x/y."""
    if hasattr(batch, 'yc_raw'):
        batch.yc = torch.sigmoid(batch.yc_raw) - 0.5
        if hasattr(batch, 'yt'):
            batch.y = torch.cat([batch.yc, batch.yt], dim=1)
    if hasattr(batch, 'xc_raw'):
        batch.xc = torch.tanh(batch.xc_raw)
        if hasattr(batch, 'xt'):
            batch.x = torch.cat([batch.xc, batch.xt], dim=1)

def compress(args, model):
    # compress a trained model to find num_ind representitive points
    if args.mode != 'compress': return

    if not osp.exists(args.root):
        import shutil
        shutil.copytree(args.root.replace(args.expid, 'base'), args.root)

    ckpt = torch.load(osp.join(args.root, 'ckpt.tar'))
    
    model.load_state_dict(ckpt.model)
    
    if args.eval_logfile is None:
        eval_logfile = f'compress_lr{args.lr}_{args.comp_init_method}_ctx{args.comp_num_ctx}_tar{args.comp_num_tar}_r{args.num_repr}'
        eval_logfile += '.log'
    else:
        eval_logfile = args.eval_logfile

    os.makedirs(args.root, exist_ok=True)
    filename = os.path.join(args.root, eval_logfile)
    logger = get_logger(filename, mode='w')

    batches = gen_evalset(args)

    line = 'Compressing\n'
    torch.manual_seed(args.eval_seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed(args.eval_seed)

    ravg = RunningAverage()
    model.eval()

    learnable_pts = collect_learnable_pts(batches)
    if not learnable_pts:
        # random / grid: representatives are fixed, just evaluate them
        print("Total trainable parameters: 0")
        epoch = 0
        logger.info(eval_compression(args, model, batches, epoch, None) + '\n')
        visualize_eval_batches(args, batches, model, 1)
        ravg.reset()
        num_epochs = 0
    else:
        optimizer = torch.optim.Adam(learnable_pts, lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.num_epochs*len(batches))
        print("Total trainable parameters:", sum(p.numel() for p in learnable_pts))
        num_epochs = args.num_epochs

    for epoch in range(1, num_epochs+1):
        optimizer.zero_grad()
        for b in batches:
            optimizer.zero_grad()
            
            batch = b["batch_tr"]
            for key, val in batch.items():
                batch[key] = val.to(args.device)
            _decode_yc(batch)

            if args.model == 'fnp':
                outs = model(batch, compress=True, compute_ll=False)
                outs.loss.mean().backward()
            else:
                outs = model(batch)
                outs.tar_nll.backward()
            
            optimizer.step()
            scheduler.step()
            
            outs.n_ctx = batch.xc.shape[-2]
            outs.n_tar = batch.xt.shape[-2]
            
            for key, val in outs.items():
                ravg.update(key, val)
                
        if epoch % 2 == 0 or epoch == 1:
            line = f'emnist:{args.model}:{args.expid} step {epoch} '
            line += f'lr {optimizer.param_groups[0]["lr"]:.3e} '
            line += f"[tar_loss] "
            line += ravg.info()
            logger.info(line)
        
        if epoch % args.eval_freq == 0 or epoch == 1:
            line = eval_compression(args, model, batches, epoch, None)
            logger.info(line + '\n')

        if epoch % args.animate_freq == 0 or epoch == 1:
            visualize_eval_batches(args, batches, model, epoch)

        ravg.reset()

    torch.manual_seed(time.time())
    if args.device == 'cuda':
        torch.cuda.manual_seed(time.time())

    def get_original_loss():
        ravg.clear()  # drop compression-only keys (e.g. recon_mse) left at cnt 0 by reset()
        with torch.no_grad():
            for batch in tqdm(batches, ascii=True):
                orig_batch = AttrDict()
                orig_batch.xc = batch['batch_tr'].xt
                orig_batch.yc = batch['batch_tr'].yt
                orig_batch.xt = batch['batch_te'].xt
                orig_batch.yt = batch['batch_te'].yt
                orig_batch.x = torch.cat([orig_batch.xc, orig_batch.xt], dim=1)
                orig_batch.y = torch.cat([orig_batch.yc, orig_batch.yt], dim=1)

                for key, val in orig_batch.items():
                    orig_batch[key] = val.to(args.device)

                if args.model == 'fnp':
                    outs = model(orig_batch, compress=True)
                else:
                    outs = model(orig_batch)

                outs.n_ctx = orig_batch.xc.shape[-2]
                outs.n_tar = orig_batch.xt.shape[-2]

                for key, val in outs.items():
                    ravg.update(key, val)
            
            line = f'{args.expid}:{args.model}:{args.expid} step {epoch} '
            line += f"[original_loss] "
            line += ravg.info()
            logger.info(line)

    get_original_loss()
    return line

def predict_chunked(model, model_name, xc, yc, xt, num_samples=50, chunk=5):
    """model.predict(..., num_samples) but, for FlowNP, `chunk` samples at a time.
    FNP.predict runs its transformer on num_samples*B sequences of len(xc)+len(xc)+len(xt)
    tokens at once; 50 samples with a 784-pixel context needs >8 GiB for one attention map."""
    if model_name != 'fnp':
        return model.predict(xc, yc, xt, num_samples=num_samples)
    locs = [model.predict(xc, yc, xt, num_samples=min(chunk, num_samples - i)).loc
            for i in range(0, num_samples, chunk)]
    return torch.distributions.Normal(torch.cat(locs, 0), model.fake_output_scale)


selected_flat=None
def visualize_eval_batches(args, eval_batches, model, step):
    shape = (1, 28, 28)
    col_titles = [
        "Representatives",
        "Context pixels",
        "Predicted context",
        "True targets",
        "Model true pred"
    ]
    n = 2 if ((args.model == 'tnpa' and 'recon' in args.expid) or args.model == 'fnp') else 6

    model.eval()
    B = eval_batches[0]['batch_te'].xt.shape[0]

    global selected_flat
    if step == 1:
        selected_flat = torch.randperm(len(eval_batches) * B)[-n:]
        
        if 'single' in args.expid:
            selected_flat = selected_flat[:1]

    # --- gather (ORDER PRESERVING, correct) ---
    def _gather(key):
        rows = []
        for flat_idx in selected_flat:
            b_idx = flat_idx // B
            local_i = flat_idx % B

            src = eval_batches[b_idx][key]

            row = AttrDict()
            for k, v in src.items():
                row[k] = v[local_i:local_i + 1]

            rows.append(row)

        combined = AttrDict()
        for k in rows[0].keys():
            combined[k] = torch.cat([r[k] for r in rows], dim=0)

        return combined

    batch_tr = _gather('batch_tr')
    batch_te = _gather('batch_te')

    _decode_yc(batch_tr)
    _decode_yc(batch_te)

    # --- prediction helper ---
    def _predict(xc, yc, xt, sample = False, num_tar_samples=1):
        if sample:
            mean = model.sample(xc, yc, xt, num_samples=num_tar_samples) 
            return mean
        else:
            outs = model.predict(xc, yc, xt) if args.model == 'tnpd' else predict_chunked(model, args.model, xc, yc, xt) 
            mean = outs.mean if hasattr(outs, 'mean') else outs.loc
            if mean.dim() == 4:  # (S, B, N, C)
                mean = mean.mean(dim=0)
            return mean

    # --- build columns ---
    with torch.no_grad():
        col0 = task_to_img_single(batch_tr.xc, batch_tr.yc, shape)
        col1 = task_to_img_single(batch_tr.xt, batch_tr.yt, shape)

        pred2 = _predict(batch_tr.xc, batch_tr.yc, batch_tr.xt)
        col2 = task_to_img_single(batch_tr.xt, pred2, shape)

        col3 = task_to_img_single(batch_te.xt, batch_te.yt, shape)

        pred4 = _predict(batch_tr.xt, batch_tr.yt, batch_te.xt)
        col4 = task_to_img_single(batch_te.xt, pred4, shape)

        pred5 = _predict(batch_te.xc, batch_te.yc, batch_te.xt)
        col5 = task_to_img_single(batch_te.xt, pred5, shape)

        raw_cols = [col0, col1, col2, col3, col4, col5]
        cols = []

        for col_imgs in raw_cols:
            arr = (col_imgs.clamp(0, 1) * 255).byte().cpu().numpy()
            arr = arr.transpose(0, 2, 3, 1)  # (n, H, W, C)

            if arr.shape[-1] == 1:
                arr = arr.repeat(3, axis=-1)

            cols.append(arr)

    actual_n = cols[0].shape[0]

    # --- plotting ---
    col_titles = col_titles + [f'Target pred from repr']
    fig, axes = plt.subplots(actual_n, len(cols), figsize=(12, actual_n * 2))

    if actual_n == 1:
        axes = axes[np.newaxis, :]

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=9)

    for row in range(actual_n):
        for col_idx in range(len(cols)):
            axes[row, col_idx].imshow(cols[col_idx][row])
            axes[row, col_idx].axis('off')

    plt.tight_layout()

    plt_name = (
        f'compressed_lr{args.lr}_{args.comp_init_method}_ctx{args.comp_num_ctx}'
        f'_tar{args.comp_num_tar}_r{args.num_repr}_{step}'
    )
    save_path = osp.join(args.root, f'{plt_name}.png')

    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close(fig)

def eval_compression(args, model, eval_batches, step, ravg):
    line = f'Evaluating compression\n'
    if ravg is None:
        ravg = RunningAverage()
    
    with torch.no_grad():
        for batch_dict in tqdm(eval_batches, ascii=True):
            batch = batch_dict['batch_te']
            for key, val in batch.items():
                batch[key] = val.to(args.device)
            _decode_yc(batch)

            if args.model == 'fnp':
                outs = model(batch, reduce_ll=False, compress=True)
            else:
                outs = model(batch, reduce_ll=False)

            outs.n_ctx = batch.xc.shape[-2]
            outs.n_tar = batch.xt.shape[-2]

            if 'recon' in args.expid:
                # mse between the image predicted from the representatives and the original image
                orig = batch_dict['batch_tr']
                pred = model.predict(batch.xc, batch.yc, orig.xt.to(args.device)) if args.model == 'tnpd' \
                    else predict_chunked(model, args.model, batch.xc, batch.yc, orig.xt.to(args.device))
                mean = pred.mean if hasattr(pred, 'mean') else pred.loc
                if mean.dim() == 4:  # (S, B, N, C)
                    mean = mean.mean(dim=0)
                outs.recon_mse = ((mean - orig.yt.to(args.device)) ** 2).mean()

            for key, val in outs.items():
                if isinstance(val, torch.Tensor):
                    ravg.update(key, val.mean().item())
                else:
                    ravg.update(key, val)

    line += f'{args.expid}:{args.model}:{args.expid}'
    line += ravg.info()

    return line


def eval(args, model):
    if args.mode == 'eval':
        if args.ckptfile:
            ckpt = torch.load(args.ckptfile, map_location='cuda')
        else:    
            ckpt = torch.load(osp.join(args.root, 'ckpt.tar'))
        model.load_state_dict(ckpt.model)
        if args.eval_logfile is None:
            c1, c2 = args.class_range
            eval_logfile = f'eval_{c1}-{c2}'
            if args.t_noise is not None:
                eval_logfile += f'_{args.t_noise}'
            eval_logfile += '.log'
        else:
            eval_logfile = args.eval_logfile
        filename = osp.join(args.root, eval_logfile)
        logger = get_logger(filename, mode='w')
    else:
        logger = None

    path = osp.join(evalsets_path, 'emnist')
    c1, c2 = args.class_range
    filename = f'{c1}-{c2}'
    if args.t_noise is not None:
        filename += f'_{args.t_noise}'
    filename += '.tar'
    if not osp.isfile(osp.join(path, filename)):
        print('generating evaluation sets...')
        gen_evalset(args)

    eval_batches = torch.load(osp.join(path, filename))

    torch.manual_seed(args.eval_seed)
    torch.cuda.manual_seed(args.eval_seed)

    ravg = RunningAverage()
    model.eval()
    with torch.no_grad():
        for batch in tqdm(eval_batches, ascii=True):
            for key, val in batch.items():
                batch[key] = val.cuda()
        
            if args.eval_obs_noise > 0.:
                batch['y'] += torch.randn_like(batch['y'])*args.eval_obs_noise
                batch.yc = batch.y[:,:batch.xc.shape[-2]]
                batch.yt = batch.y[:,batch.xc.shape[-2]:]
        
            if args.model in ["np", "anp", "bnp", "banp"]:
                outs = model(batch, args.eval_num_samples)
            else:
                outs = model(batch)

            for key, val in outs.items():
                ravg.update(key, val)

    torch.manual_seed(time.time())
    torch.cuda.manual_seed(time.time())

    c1, c2 = args.class_range
    line = f'{args.model}:{args.expid} {c1}-{c2} '
    if args.t_noise is not None:
        line += f'tn {args.t_noise} '
    line += ravg.info()

    if logger is not None:
        logger.info(line)

    return line


def eval_all_metrics(args, model):
    ckpt = torch.load(os.path.join(args.root, 'ckpt.tar'), map_location='cuda')
    model.load_state_dict(ckpt.model)

    path = osp.join(evalsets_path, 'emnist')
    c1, c2 = args.class_range
    if not osp.isdir(path):
        os.makedirs(path)
    filename = f'{c1}-{c2}'
    if args.t_noise is not None:
        filename += f'_{args.t_noise}'
    filename += '.tar'
    if not osp.isfile(osp.join(path, filename)):
        print('generating evaluation sets...')
        gen_evalset(args)

    eval_batches = torch.load(osp.join(path, filename))

    torch.manual_seed(args.eval_seed)
    torch.cuda.manual_seed(args.eval_seed)

    model.eval()
    with torch.no_grad():
        ravgs = [RunningAverage() for _ in range(3)] # 3 types of metrics
        for batch in tqdm(eval_batches, ascii=True):
            for key, val in batch.items():
                batch[key] = val.cuda()
            
            if args.eval_obs_noise > 0.:
                batch['y'] += torch.randn_like(batch['y'])*args.eval_obs_noise
                batch.yc = batch.y[:,:batch.xc.shape[-2]]
                batch.yt = batch.y[:,batch.xc.shape[-2]:]
        
            if args.model in ["np", "anp", "bnp", "banp"]:
                outs = model.predict(batch.xc, batch.yc, batch.xt, num_samples=args.eval_num_samples)
                ll = model(batch, num_samples=args.eval_num_samples)
            elif args.model in ["tnpa", "tnpnd"]:
                outs = model.predict(
                    batch.xc, batch.yc, batch.xt,
                    num_samples=args.eval_num_samples
                )
                ll = model(batch)
            else:
                outs = model.predict(batch.xc, batch.yc, batch.xt)
                ll = model(batch)

            mean, std = outs.loc, outs.scale

            # shape: (num_samples, 1, num_points, 1)
            if mean.dim() == 4:
                var = std.pow(2).mean(dim=0) + mean.pow(2).mean(dim=0) - mean.mean(dim=0).pow(2)
                std = var.sqrt().squeeze(0)
                mean = mean.mean(dim=0).squeeze(0)
            
            mean, std = mean.squeeze().cpu().numpy().flatten(), std.squeeze().cpu().numpy().flatten()
            yt = batch.yt.squeeze().cpu().numpy().flatten()

            acc = uct.metrics.get_all_accuracy_metrics(mean, yt, verbose=False)
            sharpness = uct.metrics.get_all_sharpness_metrics(std, verbose=False)
            scoring_rule = {'tar_ll': ll.tar_ll.item()}

            batch_metrics = [acc, sharpness, scoring_rule]
            for i in range(len(batch_metrics)):
                ravg, batch_metric = ravgs[i], batch_metrics[i]
                for k in batch_metric.keys():
                    ravg.update(k, batch_metric[k])

    torch.manual_seed(time.time())
    torch.cuda.manual_seed(time.time())

    line = f'{args.model}:{args.expid}:{c1}-{c2} '
    if args.t_noise is not None:
        line += f'tn {args.t_noise} '
    
    line += '\n'

    for ravg in ravgs:
        line += ravg.info()
        line += '\n'

    filename = f'eval_{c1}-{c2}_all_metrics'
    if args.t_noise is not None:
        filename += f'_{args.t_noise}'
    filename += '.log'
    logger = get_logger(osp.join(results_path, 'emnist', args.model, args.expid, filename), mode='w')
    logger.info(line)

    return line

def plot(args, model):
    if args.mode == 'plot':
        if args.ckptfile:
            ckpt = torch.load(args.ckptfile, map_location='cuda')
        else:    
            ckpt = torch.load(osp.join(args.root, 'ckpt.tar'))
        model.load_state_dict(ckpt.model)

    eval_ds = EMNIST(train=False, class_range=args.class_range)
    torch.manual_seed(args.plot_seed)
    rand_ids = torch.randperm(len(eval_ds))[:args.plot_num_imgs]
    test_data = [eval_ds[i][0] for i in rand_ids]
    test_data = torch.stack(test_data, dim=0).cuda()
    batch = img_to_task(test_data, max_num_points=None, num_ctx=args.plot_num_ctx, target_all=True, ctx_mode=0)
    
    model.eval()
    with torch.no_grad():
        #start = time.time()
        if args.model in ["np", "anp", "bnp", "banp", "tnpa", "tnpnd", "fnp", "fnpd", "fnpj"]:
            outs = model.predict(batch.xc, batch.yc, batch.xt, num_samples=args.eval_num_samples)
        else:
            outs = model.predict(batch.xc, batch.yc, batch.xt)
        #print(f'sampling time {time.time()-start:.3f} secs)')

    mean = outs.mean
    # shape: (num_samples, 1, num_points, 1)
    if mean.dim() == 4:
        mean = mean.mean(dim=0)

    task_img, completed_img = task_to_img(batch.xc, batch.yc, batch.xt, mean, shape=(1,28,28))
    _, orig_img = task_to_img(batch.xc, batch.yc, batch.xt, batch.yt, shape=(1,28,28))

    task_img = (torch.min(torch.Tensor([1.]), torch.max(torch.Tensor([0.]), task_img)) * 255).int().cpu().numpy().transpose(0,2,3,1)
    completed_img = (completed_img * 255).int().cpu().numpy().transpose(0,2,3,1)
    orig_img = (torch.min(torch.Tensor([1.]), torch.max(torch.Tensor([0.]), orig_img)) * 255).int().cpu().numpy().transpose(0,2,3,1)

    c1, c2 = args.class_range
    save_dir = osp.join(args.root, f'plots_{c1}-{c2}')
    os.makedirs(save_dir, exist_ok=True)

    samples = []
    for s in range(args.plot_num_samples_show):
        s = outs.mean[s]
        _, s_img = task_to_img(batch.xc, batch.yc, batch.xt, s, shape=(1,28,28))    
        samples.append((s_img * 255).int().cpu().numpy().transpose(0,2,3,1))

    all_imgs = np.concatenate([orig_img, task_img] + samples + [completed_img], axis=2)
        
    for i in range(args.plot_num_imgs):
        Image.fromarray(orig_img[i].astype(np.uint8)).resize((128,128),Image.BILINEAR).save(save_dir + '/%d_orig.jpg' % (i+1))
        Image.fromarray(task_img[i].astype(np.uint8)).resize((128,128),Image.BILINEAR).save(save_dir + '/%d_task.jpg' % (i+1))
        Image.fromarray(completed_img[i].astype(np.uint8)).resize((128,128),Image.BILINEAR).save(save_dir + '/%d_completed.jpg' % (i+1))
        for s in range(args.plot_num_samples_show):
            Image.fromarray(samples[s][i].astype(np.uint8)).resize((128,128),Image.BILINEAR).save(save_dir + '/%d_sample_%d.jpg' % (i+1, s+1))

        Image.fromarray(all_imgs[i].astype(np.uint8)).resize((128*(3+args.plot_num_samples_show),128),Image.BILINEAR).save(save_dir + '/%d_combined.jpg' % (i+1))
    Image.fromarray(all_imgs.reshape([-1, all_imgs.shape[2], all_imgs.shape[3]]).astype(np.uint8)).resize(
        (128*(3+args.plot_num_samples_show), 128*args.plot_num_imgs),Image.BILINEAR).save(save_dir + '/all_combined.jpg')

def plot_samples(args, model):
    if args.mode == 'plot_samples':
        ckpt = torch.load(osp.join(args.root, 'ckpt.tar'))
        model.load_state_dict(ckpt.model)

    eval_ds = EMNIST(train=False, class_range=args.class_range)
    torch.manual_seed(args.plot_seed)
    rand_ids = torch.randperm(len(eval_ds))[:args.plot_num_imgs]
    test_data = [eval_ds[i][0] for i in rand_ids]
    test_data = torch.stack(test_data, dim=0).cuda()
    
    list_num_ctx = [10, 20, 50, 100, 150]
    batches = [img_to_task(test_data, max_num_points=None, num_ctx=i, target_all=True) for i in list_num_ctx]
    all_samples = []
    
    model.eval()
    with torch.no_grad():
        for batch in batches:
            if args.model in ["np", "anp", "bnp", "banp", "tnpa", "tnpnd", "fnp", "fnpd", "fnpj"]:
                samples = model.sample(batch.xc, batch.yc, batch.xt, num_samples=args.eval_num_samples)
            else:
                samples = model.sample(batch.xc, batch.yc, batch.xt)
            all_samples.append(samples)

    c1, c2 = args.class_range
    save_dir = osp.join(args.root, f'sample_plots_{c1}-{c2}')
    os.makedirs(save_dir, exist_ok=True)

    # save original images
    _, orig_img = task_to_img(batches[-1].xc, batches[-1].yc, batches[-1].xt, batches[-1].yt, shape=(1,28,28)) # (num_imgs, 32, 32, 3)
    orig_img = (orig_img * 255).int().cpu().numpy().transpose(0,2,3,1)
    for i in range(args.plot_num_imgs):
        Image.fromarray(orig_img[i].astype(np.uint8)).resize((128,128),Image.BILINEAR).save(save_dir + '/%d_orig.jpg' % (i+1))
    
    for i in range(len(list_num_ctx)):
        num_ctx = list_num_ctx[i]
        batch = batches[i]
        samples = all_samples[i]

        for j in range(args.eval_num_samples):
            task_img, completed_img = task_to_img(batch.xc, batch.yc, batch.xt, samples[j], shape=(1,28,28)) # (num_imgs, 32, 32, 3)

            task_img = (task_img * 255).int().cpu().numpy().transpose(0,2,3,1)
            completed_img = (completed_img * 255).int().cpu().numpy().transpose(0,2,3,1)

            for k in range(args.plot_num_imgs):
                Image.fromarray(task_img[k].astype(np.uint8)).resize((128,128),Image.BILINEAR).save(save_dir + '/%d_task_%d_ctx.jpg' % (k+1, num_ctx))
                Image.fromarray(completed_img[k].astype(np.uint8)).resize((128,128),Image.BILINEAR).save(save_dir + '/%d_completed_%d_ctx_%d_samples.jpg' % (k+1, num_ctx, j+1))

if __name__ == '__main__':
    main()
