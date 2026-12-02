# run from anywhere: put the repo root on sys.path and make it the cwd (paths are root-relative)
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import os
import os.path as osp
from sys import argv
import argparse
import yaml
import torch
import numpy as np
import time
import matplotlib.pyplot as plt
from attrdictionary import AttrDict
from tqdm import tqdm
import time

from data.gp import *
from utils.misc import load_module
from utils.paths import results_path, evalsets_path
from utils.log import get_logger, RunningAverage

def eval_arg(arg):
    # convert a string argument to int, float, bool, or str
    if arg.lower() in ['true', 'false']:
        return arg.lower() == 'true'
    try:
        return int(arg)
    except ValueError:
        pass
    try:
        return float(arg)
    except ValueError:
        pass
    return arg

def main():
    parser = argparse.ArgumentParser()

    # Experiment
    parser.add_argument('--mode', default='train', choices=['train', 'eval', 'compress', 'eval_all_metrics', 'plot'])
    parser.add_argument('--expname', type=str, default='default')
    parser.add_argument('--expid', type=str, default="0")
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu). If None, will use cuda if available.')
    parser.add_argument('--multi_gpu', action='store_true')

    # Data
    parser.add_argument('--max_num_points', type=int, default=100)
    parser.add_argument('--kernel', type=str, default='rbf')
    parser.add_argument('--obs_noise', type=float, default='0.')
        
    # Model
    parser.add_argument('--model', type=str, default="tnpd")
    parser.add_argument('--modelconfig', type=str, default=None, help='Specifies the model configuration file')
    parser.add_argument('--model_args', type=str, default=None, help='Additional model arguments as a comma separated list of key=value pairs, e.g. key1=val1,key2=val2')
    
    # Train
    parser.add_argument('--train_seed', type=int, default=0)
    parser.add_argument('--train_batch_size', type=int, default=16)
    parser.add_argument('--train_num_samples', type=int, default=4)
    parser.add_argument('--train_num_bs', type=int, default=10)
    parser.add_argument('--train_ctx10', type=bool, default=False)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--num_steps', type=int, default=100000)
    parser.add_argument('--print_freq', type=int, default=200)
    parser.add_argument('--eval_freq', type=int, default=10000)
    parser.add_argument('--save_freq', type=int, default=1000)

    # Eval
    parser.add_argument('--eval_seed', type=int, default=0)
    parser.add_argument('--eval_num_batches', type=int, default=100)
    parser.add_argument('--eval_batch_size', type=int, default=100)
    parser.add_argument('--eval_num_samples', type=int, default=50)
    parser.add_argument('--eval_ctx10', type=bool, default=False)
    parser.add_argument('--eval_logfile', type=str, default=None)
    parser.add_argument('--timesteps', type=int, default=0)
    parser.add_argument('--ckptfile', type=str, default=None)

    # Compress
    parser.add_argument('--comp_num_ctx', type=int, default=50)
    parser.add_argument('--comp_num_tar', type=int, default=50)
    parser.add_argument('--num_repr', type=int, default=50)
    parser.add_argument('--comp_init_method', type=str, default='uniform', choices=['uniform', 'ctx', 'full'])
    parser.add_argument('--comp_optim_method', type=str, default='nll', choices=['nll'])

    # Plot
    parser.add_argument('--plot_seed', type=int, default=0)
    parser.add_argument('--plot_batch_size', type=int, default=16)
    parser.add_argument('--plot_num_samples', type=int, default=30)
    parser.add_argument('--plot_num_ctx', type=int, default=30)
    parser.add_argument('--plot_num_tar', type=int, default=10)
    parser.add_argument('--start_time', type=str, default=None)

    # OOD settings
    parser.add_argument('--eval_kernel', type=str, default=None) # defaults to train kernel
    parser.add_argument('--eval_obs_noise', type=float, default=None) # defaults to train obs_noise
    parser.add_argument('--eval_filename', type=str, default=None)
    
    args = parser.parse_args()

    # Set device
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {args.device}")

    if args.eval_kernel is None:
        args.eval_kernel = args.kernel
    if args.eval_obs_noise is None:
        args.eval_obs_noise = args.obs_noise
    
    if args.expid is not None:
        args.root = osp.join(results_path, 'gp', args.expname, args.kernel, args.model, args.expid)
    else:
        args.root = osp.join(results_path, 'gp', args.expname, args.kernel, args.model)

    model_cls = getattr(load_module(f'models/{args.model}.py'), args.model.upper())
    modelconfig = f'configs/gp/{args.model}.yaml' if args.modelconfig is None else args.modelconfig
    with open(modelconfig, 'r') as f:
        args.model_config = yaml.safe_load(f)
    
    if args.model == 'gtgp':
        args.model_config = {'kernel': args.kernel}
    
    # if "model_args is given in command line, update model_config with all the given args (given as a list of key value pairs)"
    if args.model_args is not None:
        model_args = args.model_args.split(',')
        for arg in model_args:
            key, value = arg.split('=')
            args.model_config[key] = eval_arg(value) # use eval to convert string to appropriate type
        
    model = model_cls(**args.model_config)
    model.to(args.device)

    if args.mode == 'train':
        train(args, model)
    elif args.mode == 'eval':
        eval(args, model)
    elif args.mode == 'compress':
        compress(args, model)
    elif args.mode == 'plot':
        plot(args, model)

def train(args, model):
    if osp.exists(args.root + '/ckpt.tar'):
        if args.resume is None:
            raise FileExistsError(args.root)
    else:
        os.makedirs(args.root, exist_ok=True)

    with open(osp.join(args.root, f'args_{time.strftime("%Y%m%d-%H%M")}.yaml'), 'w') as f:
        yaml.dump(args.__dict__, f)

    path, filename = get_eval_path(args)
    if not osp.isfile(osp.join(path, filename)):
        print('generating evaluation sets...')
        gen_evalset(args)

    torch.manual_seed(args.train_seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed(args.train_seed)

    if args.kernel == 'rbf':
        kernel = RBFKernel()
    elif args.kernel == 'fixedrbf':
        kernel = FixedRBFKernel()
    elif args.kernel == 'matern':
        kernel = Matern52Kernel()
    elif args.kernel == 'fixedmatern':
        kernel = FixedMatern52Kernel()
    elif args.kernel == 'periodic':
        kernel = PeriodicKernel()
    else:
        raise ValueError(f'Invalid kernel {args.kernel}')

    sampler = GPSampler(kernel, ctx10=args.train_ctx10)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.num_steps)

    if args.resume:
        ckpt = torch.load(os.path.join(args.root, 'ckpt.tar'), weights_only=False)
        model.load_state_dict(ckpt.model)
        optimizer.load_state_dict(ckpt.optimizer)
        scheduler.load_state_dict(ckpt.scheduler)
        logfilename = ckpt.logfilename
        start_step = ckpt.step
    else:
        logfilename = os.path.join(args.root,
                f'train_{time.strftime("%Y%m%d-%H%M")}.log')
        start_step = 1

    logger = get_logger(logfilename)
    ravg = RunningAverage()

    if not args.resume:
        logger.info(f"Experiment: {args.expname}-{args.model}-{args.expid}")
        cmdline = ' '.join(argv)
        logger.info(f"Command line: {cmdline}")
        logger.info(f'Total number of parameters: {sum(p.numel() for p in model.parameters())}\n')

    for step in range(start_step, args.num_steps+1):
        model.train()
        optimizer.zero_grad()
        batch = sampler.sample(
            batch_size=args.train_batch_size,
            max_num_points=args.max_num_points,
            device=args.device)
        if args.obs_noise > 0.:
                batch['y'] += torch.randn_like(batch['y'])*args.obs_noise
                batch.yc = batch.y[:,:batch.xc.shape[-2]]
                batch.yt = batch.y[:,batch.xc.shape[-2]:]
        
        if args.model == 'tnpa':
            outs = model(batch)
        else:
            outs = model(batch, num_samples=args.train_num_samples)
        
        outs.loss.backward()
        optimizer.step()
        scheduler.step()

        for key, val in outs.items():
            ravg.update(key, val)

        if step % args.print_freq == 0:
            line = f'{args.expname}:{args.model}:{args.expid} step {step} '
            line += f'lr {optimizer.param_groups[0]["lr"]:.3e} '
            line += f"[train_loss] "
            line += ravg.info()
            logger.info(line)

            if step % args.eval_freq == 0:
                line = eval(args, model, step)
                logger.info(line + '\n')

            ravg.reset()

        if step % args.save_freq == 0 or step == args.num_steps:
            ckpt = AttrDict()
            ckpt.model = model.state_dict()
            ckpt.optimizer = optimizer.state_dict()
            ckpt.scheduler = scheduler.state_dict()
            ckpt.logfilename = logfilename
            ckpt.step = step + 1
            torch.save(ckpt, os.path.join(args.root, 'ckpt.tar'))

    args.mode = 'eval'
    eval(args, model, step)

def get_eval_path(args):
    path = osp.join(evalsets_path, 'gp')
    if args.eval_filename is not None:
        filename = args.eval_filename
    else:
        filename = f'{args.eval_kernel}-seed{args.eval_seed}' 
        if args.eval_ctx10:
            filename += f'-ctx10'
    filename += '.tar'
    return path, filename

def gen_evalset(args):
    if args.eval_kernel == 'rbf':
        kernel = RBFKernel()
    elif args.kernel == 'fixedrbf':
        kernel = FixedRBFKernel()
    elif args.eval_kernel == 'matern':
        kernel = Matern52Kernel()
    elif args.eval_kernel == 'fixedmatern':
        kernel = FixedMatern52Kernel()
    elif args.eval_kernel == 'periodic':
        kernel = PeriodicKernel()
    elif args.eval_kernel == 'gpdf':
        kernel = 'gpdf'
    elif args.eval_kernel == 'triangle':
        kernel = 'triangle'
    elif args.eval_kernel == 'step':
        kernel = 'step'
    else:
        raise ValueError(f'Invalid kernel {args.eval_kernel}')
    print(f"Generating Evaluation Sets with {args.eval_kernel} kernel")

    sampler = GPSampler(kernel, ctx10=args.eval_ctx10, seed=args.eval_seed)
    batches = []

    for i in tqdm(range(args.eval_num_batches), ascii=True):
        if args.mode == 'compress':
            batch = sampler.sample(
                batch_size=args.eval_batch_size,
                num_ctx=args.comp_num_ctx,
                num_tar=args.comp_num_tar,
                device=args.device)
            batch_tr, batch_te = replace_with_representatives(batch, args.num_repr, args.comp_init_method)
            batches.append({"batch_tr": batch_tr, "batch_te": batch_te})
        else:
            batch = sampler.sample(
                batch_size=args.eval_batch_size,
                max_num_points=args.max_num_points,
                device=args.device)
            batches.append(batch)

    torch.manual_seed(time.time())
    if args.device == 'cuda':
        torch.cuda.manual_seed(time.time())

    if args.mode == 'compress':
        return batches

    path, filename = get_eval_path(args)
    if not osp.isdir(path):
        os.makedirs(path)
    torch.save(batches, osp.join(path, filename))


def replace_with_representatives(batch, num_repr, init_method):
    """
    Gets:
        num_repr   - Number of inducing points
    Returns:
        batch_tr  - modified batch where xc,yc are targets (to learn inducing pts)
        batch_te  - modified batch where xt,yt are targets (to test inducing pts)
    """

    B = len(batch.xc)
    R = num_repr
    device = batch.xc.device

    if init_method == 'full':
        new_xc = batch.xc.clone()
        new_yc = batch.yc.clone()

    else:

        # repr points are uniform over ranges of context points.
        xc_min = batch.xc.min(dim=1, keepdim=True).values   # (B, 1, 1)
        xc_max = batch.xc.max(dim=1, keepdim=True).values

        yc_min = batch.yc.min(dim=1, keepdim=True).values
        yc_max = batch.yc.max(dim=1, keepdim=True).values

        new_xc = xc_min + (xc_max - xc_min) * torch.rand(
        B, R, 1, device=device
        )
        new_yc = yc_min + (yc_max - yc_min) * torch.rand(
            B, R, 1, device=device
        )

        if init_method == 'ctx':
            n = min(num_repr, batch.xc.shape[1])
            idx = torch.randperm(batch.xc.shape[1])[:n]

            new_xc[:, :n] = batch.xc[:, idx].clone()
            new_yc[:, :n] = batch.yc[:, idx].clone()

    new_xc.requires_grad_()
    new_yc.requires_grad_()

    batch_tr = type(batch)()
    batch_tr.xc = new_xc
    batch_tr.yc = new_yc
    batch_tr.xt = batch.xc.clone()
    batch_tr.yt = batch.yc.clone()
    batch_tr.x = torch.cat([batch_tr.xc, batch_tr.xt], dim=1)
    batch_tr.y = torch.cat([batch_tr.yc, batch_tr.yt], dim=1)

    batch_te = type(batch)()
    batch_te.xc = new_xc.detach()
    batch_te.yc = new_yc.detach()
    batch_te.xt = batch.xt.clone()
    batch_te.yt = batch.yt.clone()
    batch_te.x = torch.cat([batch_te.xc, batch_te.xt], dim=1)
    batch_te.y = torch.cat([batch_te.yc, batch_te.yt], dim=1)

    return batch_tr, batch_te

def collect_learnable_pts(batches):
    lst = []
    for batch in batches:
        lst.append(batch['batch_tr'].xc)
        lst.append(batch['batch_tr'].yc)

    return lst

def loocv_nll(batches, model, args, logger, step, k=1):

    r = RunningAverage()

    with torch.no_grad():
        for batch in tqdm(batches, ascii=True):

            xc = batch["batch_tr"].xc.to(args.device)
            yc = batch["batch_tr"].yc.to(args.device)
            xt = batch["batch_tr"].xt.to(args.device)
            yt = batch["batch_tr"].yt.to(args.device)

            B, n, dx = xc.shape
            dy = yc.shape[-1]

            # -------------------------------
            # Build LOOCV tensor
            # -------------------------------
            idx = torch.arange(n, device=args.device)
            mask = idx.unsqueeze(0) != idx.unsqueeze(1)   # (n,n)
            mask = mask.unsqueeze(0).expand(B, -1, -1)    # (B,n,n)

            xc_exp = xc.unsqueeze(1).expand(-1, n, -1, -1)
            yc_exp = yc.unsqueeze(1).expand(-1, n, -1, -1)

            xc_loocv = xc_exp[mask].view(B, n, n-1, dx)
            yc_loocv = yc_exp[mask].view(B, n, n-1, dy)

            xc_loocv = xc_loocv.view(B*n, n-1, dx)
            yc_loocv = yc_loocv.view(B*n, n-1, dy)

            xt_rep = xt.unsqueeze(1).expand(-1, n, -1, -1).reshape(B*n, -1, dx)
            yt_rep = yt.unsqueeze(1).expand(-1, n, -1, -1).reshape(B*n, -1, dy)

            batch_tr = AttrDict(
                xc=xc_loocv,
                yc=yc_loocv,
                xt=xt_rep,
                yt=yt_rep,
                x=torch.cat([xc_loocv, xt_rep], dim=1),
                y=torch.cat([yc_loocv, yt_rep], dim=1),
            )

            outs = model(batch_tr, reduce_ll=False)

            losses = outs.tar_nll.mean(dim=1).view(B, n)  # (B,n)

            # ------------------------------------
            # Pick k best removals
            # ------------------------------------
            _, remove_idx = losses.topk(k, dim=1, largest=False)  # (B,k)

            r.update("loocv_loss", losses.mean().item())

            # ------------------------------------
            # Build mask to remove k at once
            # ------------------------------------
            idx_full = torch.arange(n, device=args.device).unsqueeze(0).expand(B, n)

            keep_mask = torch.ones_like(idx_full, dtype=torch.bool)

            for i in range(k):
                keep_mask &= (idx_full != remove_idx[:, i].unsqueeze(1))

            # ------------------------------------
            # Apply removal
            # ------------------------------------
            batch["batch_tr"].xc = xc[keep_mask].view(B, n-k, dx)
            batch["batch_tr"].yc = yc[keep_mask].view(B, n-k, dy)

            batch["batch_te"].xc = batch["batch_te"].xc.to(args.device)[keep_mask].view(B, n-k, dx)
            batch["batch_te"].yc = batch["batch_te"].yc.to(args.device)[keep_mask].view(B, n-k, dy)

            # rebuild
            batch["batch_tr"].x = torch.cat(
                [batch["batch_tr"].xc, xt], dim=1)
            batch["batch_tr"].y = torch.cat(
                [batch["batch_tr"].yc, yt], dim=1)

            batch["batch_te"].x = torch.cat(
                [batch["batch_te"].xc, batch["batch_te"].xt.to(args.device)], dim=1)
            batch["batch_te"].y = torch.cat(
                [batch["batch_te"].yc, batch["batch_te"].yt.to(args.device)], dim=1)

        line = f'{args.expname}:{args.model}:{args.expid} step {step} '
        line += f"[LOOCV_REMOVE_{k}] loss {r.get('loocv_loss')}"
        logger.info(line)

        r.reset()

        print(batches[0]["batch_tr"].xc.shape[1], "representative points left")

def compress(args, model):
    # compress a trained model to find num_repr representitive points
    if args.mode != 'compress': return

    if args.ckptfile:
        ckpt = torch.load(args.ckptfile, map_location=args.device, weights_only=False)
    else:
        ckpt = torch.load(os.path.join(args.root, 'ckpt.tar'), map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt.model)

    if args.eval_logfile is None:
        eval_logfile = f'compress_lr{args.lr}_{args.comp_init_method}_ctx{args.comp_num_ctx}_tar{args.comp_num_tar}_r{args.num_repr}'
        eval_logfile += '.log'
    else:
        eval_logfile = args.eval_logfile
    os.makedirs(args.root, exist_ok=True)
    filename = os.path.join(args.root, eval_logfile)
    logger = get_logger(filename, mode='w')

    my_batch = gen_evalset(args)

    # For init_method='full'
    if args.comp_init_method == 'full':
        # num_steps should be a multiple of (num_ctx - num_repr) so that we remove one point at a time and finish at exactly num_repr points
        assert (my_batch[0]["batch_tr"].xc.shape[1] - args.num_repr) > 0, "num_repr must be less than the number of context points"
        warmup = 0
        remove_freq = (args.num_steps - warmup) // (my_batch[0]["batch_tr"].xc.shape[1] - args.num_repr)

    line = 'Compressing\n'
    torch.manual_seed(args.eval_seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed(args.eval_seed)

    optimizer = torch.optim.Adam(collect_learnable_pts(my_batch), lr=args.lr)

    if args.comp_init_method == 'full':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=remove_freq,
            T_mult=1,
            eta_min=1e-6
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.num_steps)
    ravg = RunningAverage()
    model.eval()

    total = 0
    for i, group in enumerate(optimizer.param_groups):
        n = sum(p.numel() for p in group['params'] if p.requires_grad)
        total += n

    print("Total trainable parameters:", total)

    bs = len(my_batch)
    B, n, _ = my_batch[0]["batch_tr"].xc.shape
    weights = torch.ones((bs, B, n), device=args.device) / n

    for step in range(1, args.num_steps+1):
        optimizer.zero_grad()
        idx = torch.randint(low=0, high=len(my_batch), size=(1,)).item()
        batch = my_batch[idx]["batch_tr"]
        
        for key, val in batch.items():
            batch[key] = val.to(args.device)
        
        if args.model == 'fnp':
            outs = model(batch, compress=True)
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
        
        if step % args.print_freq == 0 or step == 1:
            line = f'{args.expname}:{args.model}:{args.expid} step {step} '
            line += f'lr {optimizer.param_groups[0]["lr"]:.3e} '
            line += f"[tar_loss] "
            line += ravg.info()
            logger.info(line)

            if step % args.eval_freq == 0 or step == 1:
                line = eval_compression(args, model, my_batch, step, ravg)
                logger.info(line + '\n')

            ravg.reset()
        
        if args.comp_init_method == 'full' and step > warmup and (step - warmup) % remove_freq == 0:
            if args.comp_optim_method == 'nll':
                loocv_nll(my_batch, model, args, logger, step)
            elif args.comp_optim_method == 'coreset':
                loocv_coreset(my_batch, model, args, logger, step)
        
        #if step % args.save_freq == 0 or step == args.num_steps:
        #    ckpt = AttrDict()
        #    ckpt.model = model.state_dict()
        #    ckpt.optimizer = optimizer.state_dict()
        #    ckpt.scheduler = scheduler.state_dict()
        #    ckpt.logfilename = logfilename
        #    ckpt.step = step + 1
        #    torch.save(ckpt, os.path.join(args.root, 'ckpt.tar'))
    
    torch.manual_seed(time.time())
    if args.device == 'cuda':
        torch.cuda.manual_seed(time.time())

    def get_original_loss():
        with torch.no_grad():
            for batch in tqdm(my_batch, ascii=True):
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
            
            line = f'{args.expname}:{args.model}:{args.expid} step {step} '
            line += f"[original_loss] "
            line += ravg.info()
            logger.info(line)

    get_original_loss()
    return line

def eval_compression(args, model, eval_batches, step, ravg):
    line = f'Evaluating compression\n'
    if ravg is None:
        ravg = RunningAverage()
    with torch.no_grad():
        for batch in tqdm(eval_batches, ascii=True):
            batch = batch['batch_te']
            for key, val in batch.items():
                batch[key] = val.to(args.device)

            if args.model == 'fnp':
                outs = model(batch, compress=True)
            else:
                outs = model(batch)

            outs.n_ctx = batch.xc.shape[-2]
            outs.n_tar = batch.xt.shape[-2]

            for key, val in outs.items():
                ravg.update(key, val)

    line += f'{args.expname}:{args.model}:{args.expid} {args.eval_kernel} '
    line += ravg.info()

    plot_compress(args, model, eval_batches, step)

    return line

def eval(args, model, step=None):
    # eval a trained model on log-likelihood
    if args.mode == 'eval':
        if args.model != 'gtgp':
            if args.ckptfile:
                ckpt = torch.load(args.ckptfile, map_location=args.device, weights_only=False)
            else:    
                ckpt = torch.load(os.path.join(args.root, 'ckpt.tar'), map_location=args.device, weights_only=False)
            model.load_state_dict(ckpt.model)
            if args.timesteps>0:
                model.timesteps = args.timesteps
        if args.eval_logfile is None:
            eval_logfile = f'eval_{args.eval_kernel}'
            eval_logfile += '.log'
        else:
            eval_logfile = args.eval_logfile
        os.makedirs(args.root, exist_ok=True)
        filename = os.path.join(args.root, eval_logfile)
        logger = get_logger(filename, mode='w')
    
        
    else:
        logger = None


    path, filename = get_eval_path(args)
    if not osp.isfile(osp.join(path, filename)):
        print('generating evaluation sets...')
        gen_evalset(args)
    eval_batches = torch.load(osp.join(path, filename), weights_only=False)
    line = f'Evaluating on {path} {filename} with obs_noise {args.eval_obs_noise}'+'\n'

    if args.mode == "eval":
        torch.manual_seed(args.eval_seed)
        if args.device == 'cuda':
            torch.cuda.manual_seed(args.eval_seed)

    ravg = RunningAverage()
    model.eval()
    with torch.no_grad():
        for batch in tqdm(eval_batches, ascii=True):
            #print(batch.x.shape, batch.y.shape, len(eval_batches))
            for key, val in batch.items():
                batch[key] = val.to(args.device)
            if args.eval_obs_noise > 0.:
                batch['y'] += torch.randn_like(batch['y'])*args.eval_obs_noise
                batch.yc = batch.y[:,:batch.xc.shape[-2]]
                batch.yt = batch.y[:,batch.xc.shape[-2]:]
        
            outs = model(batch, args.eval_num_samples)
            
            outs.n_ctx = batch.xc.shape[-2]
            outs.n_tar = batch.xt.shape[-2]

            for key, val in outs.items():
                ravg.update(key, val)

    torch.manual_seed(time.time())
    if args.device == 'cuda':
        torch.cuda.manual_seed(time.time())

    line += f'{args.expname}:{args.model}:{args.expid} {args.eval_kernel} '
    line += ravg.info()

    if logger is not None:
        logger.info(line)

    plot(args, model, eval_batches, step if step is not None else '')

    return line




#####################################

def plot_compress(args, model, batch=None, suffix=''):
    # compression-only plot
    assert args.mode == 'compress'

    if batch is None:
        path, filename = get_eval_path(args)
        if not osp.isfile(osp.join(path, filename)):
            print('generating evaluation sets...')
            gen_evalset(args)
        batch = torch.load(osp.join(path, filename), weights_only=False)

        if args.eval_seed is not None:
            torch.manual_seed(args.eval_seed)
            if args.device == 'cuda':
                torch.cuda.manual_seed(args.eval_seed)

    model.eval()
    os.makedirs(args.root, exist_ok=True)

    xp = torch.linspace(-2, 2, 200).to(args.device)

    def tnp(x):
        return x.squeeze().cpu().data.numpy()

    # ---- pick (batch_tr, batch_te) for panel i --------------------------
    def pick_pair(i):
        """
        Returns (batch_tr, batch_te) for subplot i.
        Supports:
          - batch is a list: each element is a dict with keys 'batch_tr','batch_te'
          - batch is a dict: has keys 'batch_tr','batch_te'
        """
        if isinstance(batch, list):
            bb = i % len(batch)          # which eval set
            bi = i // len(batch)         # which item inside that eval set
            d = batch[bb]
            return d['batch_tr'], d['batch_te'], bi
        else:
            return batch['batch_tr'], batch['batch_te'], i
    # -------------------------------------------------------------------

    # layout
    if args.plot_batch_size > 1:
        nrows = max(args.plot_batch_size // 4, 1)
        ncols = min(4, args.plot_batch_size)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
        axes = axes.flatten()
    else:
        fig = plt.figure(figsize=(5, 5))
        axes = [plt.gca()]

    # plot each panel independently (simple + robust)
    with torch.no_grad():
        for i, ax in enumerate(axes[:args.plot_batch_size]):
            batch_tr, batch_te, bi = pick_pair(i)

            # predictions from representation points: batch_te.(xc,yc)
            py = model.predict(
                batch_te.xc[bi:bi + 1],
                batch_te.yc[bi:bi + 1],
                xp[None, :, None],
                num_samples=args.plot_num_samples
            )

            m = py.mean          # either [B,X,1] or [S,B,X,1]
            s = py.scale         # either [B,X,1] or [S,B,X,1]

            # If we have samples, collapse sample dimension for plotting
            if m.dim() == 4:  # [S,B,X,1]
                # predictive mean = average of sample means
                mu = m.mean(dim=0)  # [B,X,1]
                # predictive std: combine within-sample scale and between-sample variance
                # Var(Y) = E[Var(Y|sample)] + Var(E[Y|sample])
                var = (s**2).mean(dim=0) + m.var(dim=0, unbiased=False)
                sigma = torch.sqrt(var)  # [B,X,1]
            else:             # [B,X,1]
                mu = m
                sigma = s

            # assume standard single-sample output for plotting
            mu = mu.squeeze(0).squeeze(-1)       # [200]
            sigma = sigma.squeeze(0).squeeze(-1) # [200]

            ax.plot(tnp(xp), tnp(mu), alpha=0.5)
            ax.fill_between(
                tnp(xp),
                tnp(mu - sigma),
                tnp(mu + sigma),
                alpha=0.2,
                linewidth=0.0
            )

            # display original points:
            #   context = batch_tr.(xt, yt)
            #   target  = batch_te.(xt, yt)
            rx, ry = batch_tr.xc[bi], batch_tr.yc[bi]
            cx, cy = batch_tr.xt[bi], batch_tr.yt[bi]
            tx, ty = batch_te.xt[bi], batch_te.yt[bi]

            ax.scatter(tnp(cx), tnp(cy), color='k', label='context')
            ax.scatter(tnp(tx), tnp(ty), color='orchid', label='target')
            ax.scatter(tnp(rx), tnp(ry), color='blue', label='representative', marker='x')
            ax.legend()

    plt.tight_layout()
    plt_name = f'compressed_lr{args.lr}_{args.comp_init_method}_ctx{args.comp_num_ctx}_tar{args.comp_num_tar}_r{args.num_repr}_{suffix}'
    plt.savefig(osp.join(args.root, f'{plt_name}.png'))
    plt.show()
    plt.close()

def plot(args, model, batch=None, suffix=''):
    # could be broken if called outside of eval

    if batch is None:
        path, filename = get_eval_path(args)
        if not osp.isfile(osp.join(path, filename)):
            print('generating evaluation sets...')
            gen_evalset(args)
        batch = torch.load(osp.join(path, filename), weights_only=False)

        if args.eval_seed is not None:
            torch.manual_seed(args.eval_seed)
            if args.device == 'cuda':
                torch.cuda.manual_seed(args.eval_seed)

    if args.mode == 'plot':
        model.eval()
        os.makedirs(args.root, exist_ok=True)

    # utility to select the correct batch source -------------------------
    def resolve_batch(b, idx):
        """Return batch[idx] OR batch[idx]['batch_te'] depending on mode."""
        if args.mode == 'compress':
            return b[idx]['batch_te']
        return b[idx]
    # --------------------------------------------------------------------

    xp = torch.linspace(-2, 2, 200).to(args.device)
    with torch.no_grad():
        if type(batch) is list:
            mu = torch.zeros(args.plot_num_samples, args.plot_batch_size, xp.shape[0], 1)
            sigma = torch.zeros_like(mu)
            for b in range(args.plot_batch_size):
                bb = b % len(batch)
                bi = b // len(batch)

                source = resolve_batch(batch, bb)
                py = model.predict(
                    source.xc[bi:bi+1],
                    source.yc[bi:bi+1],
                    xp[None,:,None],
                    num_samples=args.plot_num_samples
                )
                mu[:, b:b+1], sigma[:, b:b+1] = py.mean, py.scale

            mu, sigma = mu.squeeze(0), sigma.squeeze(0)

        else:
            source = batch

            py = model.predict(
                source.xc,
                source.yc,
                xp[None,:,None].repeat(args.plot_batch_size, 1, 1),
                num_samples=args.plot_num_samples
            )
            mu, sigma = py.mean.squeeze(0), py.scale.squeeze(0)

    def tnp(x):
        return x.squeeze().cpu().data.numpy()

    def batch_item(item, index, ii):
        if type(batch) is list:
            src = resolve_batch(batch, index)
            return src[item][ii]
        else:
            return batch[item][index]

    # plotting layout
    if args.plot_batch_size > 1:
        nrows = max(args.plot_batch_size//4, 1)
        ncols = min(4, args.plot_batch_size)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows))
        axes = axes.flatten()
    else:
        fig = plt.figure(figsize=(5, 5))
        axes = [plt.gca()]

    # multi-sample case
    if mu.dim() == 4:
        for i, ax in enumerate(axes):
            ib = i % len(batch)
            ii = i // len(batch)
            for s in range(mu.shape[0]):
                ax.plot(tnp(xp), tnp(mu[s][i]), color='steelblue',
                        alpha=max(0.5/args.plot_num_samples, 0.3))
                ax.fill_between(
                    tnp(xp),
                    tnp(mu[s][i] - sigma[s][i]),
                    tnp(mu[s][i] + sigma[s][i]),
                    color='skyblue',
                    alpha=max(0.2/args.plot_num_samples, 0.02),
                    linewidth=0.0
                )
            ax.scatter(
                tnp(batch_item('xc', ib, ii)),
                tnp(batch_item('yc', ib, ii)),
                color='k', label='context', zorder=mu.shape[0]+1
            )
    else:
        for i, ax in enumerate(axes):
            ib = i % len(batch)
            ii = i // len(batch)

            ax.plot(tnp(xp), tnp(mu[i]), color='steelblue', alpha=0.5)
            ax.fill_between(
                tnp(xp),
                tnp(mu[i] - sigma[i]),
                tnp(mu[i] + sigma[i]),
                color='skyblue', alpha=0.2, linewidth=0.0
            )

            ax.scatter(tnp(batch_item('xc', ib, ii)),
                       tnp(batch_item('yc', ib, ii)),
                       color='k', label='context')

            ax.scatter(tnp(batch_item('xt', ib, ii)),
                       tnp(batch_item('yt', ib, ii)),
                       color='orchid', label='target')

            ax.legend()

    plt.tight_layout()
    plt_name = f'plot_{args.eval_seed}_{suffix}'
    plt.savefig(osp.join(args.root, f'{plt_name}.png'))
    plt.show()
    if args.mode != 'plot':
        plt.close()

if __name__ == '__main__':
    main()
