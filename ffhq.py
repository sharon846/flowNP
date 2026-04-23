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

from data.image import task_to_img, task_to_img_single
from data.ffhq import FFHQBlurDataset, ffhq_to_task
from utils.misc import load_module
from utils.paths import datasets_path, results_path, evalsets_path
from utils.log import get_logger, RunningAverage

FFHQ_ROOT = osp.join(datasets_path, 'FFHQ', 'images')
IMG_SHAPE = (3, 32, 32)


def load_ffhq(split):
    ds = FFHQBlurDataset(root=FFHQ_ROOT, split=split)
    return ds


def main():
    parser = argparse.ArgumentParser()

    # Experiment
    parser.add_argument('--mode', choices=['train', 'eval', 'eval_all_metrics', 'plot'], default='train')
    parser.add_argument('--expid', type=str, default='default')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu). If None, will use cuda if available.')

    # Data
    parser.add_argument('--max_num_points', type=int, default=200)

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
    parser.add_argument('--comp_init_method', type=str, default='uniform', choices=['uniform', 'ctx', 'sigmoid_uniform', 'sigmoid_ctx'])

    # Eval
    parser.add_argument('--eval_seed', type=int, default=0)
    parser.add_argument('--eval_num_bs', type=int, default=50)
    parser.add_argument('--eval_batch_size', type=int, default=16)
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
        args.root = osp.join(results_path, 'ffhq', args.model, args.expid)
    else:
        args.root = osp.join(results_path, 'ffhq', args.model)

    model_cls = getattr(load_module(f'models/{args.model}.py'), args.model.upper())
    with open(f'configs/ffhq/{args.model}.yaml', 'r') as f:
        config = yaml.safe_load(f)
    if args.pretrain:
        assert args.model == 'tnpa'
        config['pretrain'] = args.pretrain

    if args.model in ["np", "anp", "cnp", "canp", "bnp", "banp", "tnpd", "tnpa", "tnpnd", "fnp", "rfnp", "fnpd", "fnpj", "ndp"]:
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

    train_ds = load_ffhq(split='train')
    train_loader = torch.utils.data.DataLoader(train_ds,
        batch_size=args.train_batch_size,
        shuffle=True, num_workers=4)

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
        for (blurred, target) in tqdm(train_loader, ascii=True):
            blurred = blurred.cuda()
            target = target.cuda()
            batch = ffhq_to_task(
                blurred, target, max_num_points=args.max_num_points,
            )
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

    eval_ds = load_ffhq(split='test')
    eval_loader = torch.utils.data.DataLoader(eval_ds,
            batch_size=args.eval_batch_size,
            shuffle=False, num_workers=4)

    batches = []
    for (blurred, target) in tqdm(eval_loader, ascii=True):
        batches.append(ffhq_to_task(
            blurred, target,
            max_num_points=args.max_num_points
        ))

    torch.manual_seed(time.time())
    torch.cuda.manual_seed(time.time())

    path = osp.join(evalsets_path, 'ffhq')
    if not osp.isdir(path):
        os.makedirs(path)

    filename = 'no_noise.tar' if args.t_noise is None else f'{args.t_noise}.tar'
    torch.save(batches, osp.join(path, filename))

def eval(args, model):
    if args.mode == 'eval':
        if args.ckptfile:
            ckpt = torch.load(args.ckptfile, map_location='cuda')
        else:
            ckpt = torch.load(osp.join(args.root, 'ckpt.tar'))
        model.load_state_dict(ckpt.model)
        if args.eval_logfile is None:
            eval_logfile = 'eval'
            if args.t_noise is not None:
                eval_logfile += f'_{args.t_noise}'
            eval_logfile += '.log'
        else:
            eval_logfile = args.eval_logfile
        filename = osp.join(args.root, eval_logfile)
        logger = get_logger(filename, mode='w')
    else:
        logger = None

    path = osp.join(evalsets_path, 'ffhq')
    filename = 'no_noise.tar' if args.t_noise is None else f'{args.t_noise}.tar'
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

    line = f'{args.model}:{args.expid} '
    if args.t_noise is not None:
        line += f'tn {args.t_noise} '
    line += ravg.info()

    if logger is not None:
        logger.info(line)

    return line


def eval_all_metrics(args, model):
    ckpt = torch.load(os.path.join(args.root, 'ckpt.tar'), map_location='cuda')
    model.load_state_dict(ckpt.model)

    path = osp.join(evalsets_path, 'ffhq')
    if not osp.isdir(path):
        os.makedirs(path)
    filename = 'no_noise.tar' if args.t_noise is None else f'{args.t_noise}.tar'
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

    line = f'{args.model}:{args.expid} '
    if args.t_noise is not None:
        line += f'tn {args.t_noise} '

    line += '\n'

    for ravg in ravgs:
        line += ravg.info()
        line += '\n'

    filename = 'eval_all_metrics'
    if args.t_noise is not None:
        filename += f'_{args.t_noise}'
    filename += '.log'
    logger = get_logger(osp.join(results_path, 'ffhq', args.model, args.expid, filename), mode='w')
    logger.info(line)

    return line

def plot(args, model):
    if args.mode == 'plot':
        if args.ckptfile:
            ckpt = torch.load(args.ckptfile, map_location='cuda')
        else:
            ckpt = torch.load(osp.join(args.root, 'ckpt.tar'))
        model.load_state_dict(ckpt.model)

    eval_ds = load_ffhq(split='test')
    torch.manual_seed(args.plot_seed)
    rand_ids = torch.randperm(len(eval_ds))[:args.plot_num_imgs]
    blurred = torch.stack([eval_ds[i][0] for i in rand_ids], dim=0).cuda()
    target = torch.stack([eval_ds[i][1] for i in rand_ids], dim=0).cuda()
    batch = ffhq_to_task(blurred, target, ctx_all=True, target_all=True)
    
    model.eval()
    with torch.no_grad():
        if args.model in ["np", "anp", "bnp", "banp", "tnpa", "tnpnd", "fnp", "rfnp", "fnpd", "fnpj", "ndp"]:
            outs = model.predict(batch.xc, batch.yc, batch.xt, num_samples=args.eval_num_samples)
        else:
            outs = model.predict(batch.xc, batch.yc, batch.xt)

    mean = outs.mean
    # stochastic models return (num_samples, B, N, Dy); collapse to (B, N, Dy)
    if mean.dim() == 4:
        mean = mean.mean(dim=0)

    B = mean.shape[0]
    C, H, W = IMG_SHAPE
    # target_all=True populates xt in raster order, so mean can be reshaped
    # back to an image. mean is in ~[-0.5, 0.5] (ffhq_to_task divides by 2);
    # shift to [0, 1] for display.
    pred_grid = mean.transpose(-2, -1).reshape(B, C, H, W) + 0.5
    target_disp = (target + 1.0) / 2.0

    # Context view: scatter the blurred context-pixel values on a neutral
    # background so the caller can see which coords the model observed.
    context_img, _ = task_to_img(
        batch.xc, batch.yc, batch.xt, batch.yt, shape=IMG_SHAPE,
    )

    def to_np(t):
        return (t.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy().transpose(0, 2, 3, 1)

    context_img = to_np(context_img)
    target_img = to_np(target_disp)
    pred_img = to_np(pred_grid)

    save_dir = osp.join(args.root, 'plots')
    os.makedirs(save_dir, exist_ok=True)

    n = args.plot_num_imgs
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.array([axes])
    col_titles = ['context', 'target', 'prediction']
    for i in range(n):
        for c, img in enumerate([context_img[i], target_img[i], pred_img[i]]):
            ax = axes[i, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(col_titles[c])
    plt.tight_layout()
    out_path = osp.join(save_dir, 'plot.png')
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f'saved {out_path}')

if __name__ == '__main__':
    main()
