import os
import re
import glob
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Base plotting utilities
# ------------------------------------------------------------

def plot_on_ax(ax, steps, train_loss, eval_steps, eval_loss):
    # skip step 1 (index 0) for train loss
    ax.plot(steps[1:], train_loss[1:], label="train loss")
    ax.plot(eval_steps, eval_loss, label="eval loss")
    ax.grid(True, alpha=0.25)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(fontsize=8, loc="best")


def parse_lines(path):
    """
    Returns:
      steps       - list of step numbers from training lines (all of them)
      train_loss  - list of loss values from training lines
      eval_steps  - list of step numbers at which each eval was taken
                    (the last training step seen before "Evaluating compression")
      eval_loss   - list of loss values from "Evaluating compression" eval lines
      truth_nll   - the latest [original_loss] value, or None
    """
    steps = []
    train_loss = []
    eval_steps = []
    eval_loss = []
    truth_nll = None
    next_line_is_eval = False
    last_step = None

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()

            if stripped == "Evaluating compression":
                next_line_is_eval = True
                continue

            parts = stripped.split()
            if not parts:
                next_line_is_eval = False
                continue

            tokens = {parts[i]: parts[i + 1] for i in range(len(parts) - 1)}

            if "[LOOCV_REMOVE_1]" in tokens:
                next_line_is_eval = False
                continue

            # handle both "[original_loss] <value>" and "prefix[original_loss]" (glued prefix)
            has_original_loss = "[original_loss]" in tokens or any(
                p.endswith("[original_loss]") for p in parts
            )
            if has_original_loss:
                # take the latest one — value is always in tar_nll on this line
                if "tar_nll" in tokens:
                    try:
                        truth_nll = float(tokens["tar_nll"])
                    except ValueError:
                        pass
                elif "[original_loss]" in tokens:
                    try:
                        truth_nll = float(tokens["[original_loss]"])
                    except (ValueError, KeyError):
                        pass
                next_line_is_eval = False
                continue

            if next_line_is_eval:
                # eval result line following "Evaluating compression"
                val = None
                if "tar_nll" in tokens:
                    try:
                        val = float(tokens["tar_nll"])
                    except ValueError:
                        pass
                elif "loss" in tokens:
                    try:
                        val = float(tokens["loss"])
                    except ValueError:
                        pass
                elif "tar_ll" in tokens:
                    try:
                        val = -float(tokens["tar_ll"])
                    except ValueError:
                        pass
                if val is not None:
                    eval_steps.append(last_step if last_step is not None else 0)
                    eval_loss.append(val)
                next_line_is_eval = False
                continue

            # training line: must have "step"
            if "step" in tokens:
                try:
                    step = int(tokens["step"])
                except ValueError:
                    continue
                val = None
                if "tar_nll" in tokens:
                    try:
                        val = float(tokens["tar_nll"])
                    except ValueError:
                        pass
                elif "loss" in tokens:
                    try:
                        val = float(tokens["loss"])
                    except ValueError:
                        pass
                if val is not None:
                    last_step = step
                    steps.append(step)
                    train_loss.append(val)

    return steps, train_loss, eval_steps, eval_loss, truth_nll


# ------------------------------------------------------------
# LOG FORMAT
# compress_lr<lr>_<init>_ctx<ctx>_tar<tar>_r<r>.log
# ------------------------------------------------------------

LOG_RE = re.compile(
    r"^compress_lr([0-9.]+)_(\w+)_ctx(\d+)_tar(\d+)_r(\d+)\.log$"
)


def collect_logs_by_init(model_dir):
    """
    Returns:
      logs_by_init[init][(lr, r)] = path
      rows_by_init[init] = sorted lr
      cols_by_init[init] = sorted r
    """
    logs_by_init = {}

    for p in glob.glob(os.path.join(model_dir, "*.log")):
        name = os.path.basename(p)
        m = LOG_RE.match(name)
        if not m:
            continue

        lr = float(m.group(1))
        init_method = m.group(2)
        r = int(m.group(5))

        logs_by_init.setdefault(init_method, {})
        logs_by_init[init_method][(lr, r)] = p

    rows_by_init = {
        init: sorted({k[0] for k in logs})
        for init, logs in logs_by_init.items()
    }
    cols_by_init = {
        init: sorted({k[1] for k in logs})
        for init, logs in logs_by_init.items()
    }

    return logs_by_init, rows_by_init, cols_by_init


# ------------------------------------------------------------
# MODE 1: per-model grid (rows=lr, cols=repr), one file per (model, init)
# ------------------------------------------------------------

def plot_all_models_compress_grids_lr(
    root_dir,
    out_dir="_plots",
    figsize_per_cell=(4.8, 3.2),
    dpi=150,
    show=False,
):
    root_dir = os.path.abspath(root_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    model_names = sorted(
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    )

    if not model_names:
        raise FileNotFoundError(f"No model folders found under {root_dir}")

    for model in model_names:
        model_dir = os.path.join(root_dir, model)
        logs_by_init, rows_by_init, cols_by_init = collect_logs_by_init(model_dir)

        if not logs_by_init:
            print(f"[skip] {model}: no matching logs")
            continue

        for init_method, logs in logs_by_init.items():
            lr_vals = rows_by_init[init_method]
            r_vals = cols_by_init[init_method]

            nrows, ncols = len(lr_vals), len(r_vals)
            fig_w = max(8, ncols * figsize_per_cell[0])
            fig_h = max(3.5, nrows * figsize_per_cell[1])

            fig, axes = plt.subplots(
                nrows=nrows,
                ncols=ncols,
                figsize=(fig_w, fig_h),
                squeeze=False,
            )

            # Column headers
            for j, r in enumerate(r_vals):
                axes[0, j].set_title(f"{r} representatives", fontsize=12, pad=12)

            # Cells
            for i, lr in enumerate(lr_vals):
                for j, r in enumerate(r_vals):
                    ax = axes[i, j]
                    key = (lr, r)

                    if key not in logs:
                        ax.axis("off")
                        ax.text(0.5, 0.5, "missing", ha="center", va="center")
                        continue

                    steps, train_loss, eval_steps, eval_loss, truth_nll = parse_lines(logs[key])
                    plot_on_ax(ax, steps, train_loss, eval_steps, eval_loss)

                    if truth_nll is not None:
                        ax.text(
                            0.5, 0.98,
                            f"original loss = {truth_nll:.4f}",
                            transform=ax.transAxes,
                            ha="center", va="top",
                            fontsize=9,
                        )

            fig.suptitle(
                f"{model} - compression logs (init: {init_method})",
                fontsize=14,
            )
            fig.tight_layout(rect=[0.05, 0, 1, 0.94])

            # Row labels (lr)
            for i, lr in enumerate(lr_vals):
                bbox = axes[i, 0].get_position()
                y_center = 0.5 * (bbox.y0 + bbox.y1)
                fig.text(
                    0.015, y_center,
                    f"lr = {lr}",
                    rotation=90,
                    va="center",
                    ha="left",
                    fontsize=12,
                    weight="bold",
                )

            out_path = os.path.join(
                out_dir, f"lr_compress_grid_{model}_{init_method}.png"
            )
            fig.savefig(out_path, dpi=dpi)
            print(f"[saved] {out_path}")

            if show:
                plt.show()
            else:
                plt.close(fig)


# ------------------------------------------------------------
# MODE 2: one grid (rows=models, cols=init_methods)
#   For each (model, init_method) cell: pick the log with the best
#   (smallest) final eval loss across all matching lr/ctx/tar/r combos.
#   A text annotation below the plot shows lr, ctx, tar, repr.
# ------------------------------------------------------------

def _log_score(path):
    """
    Return a (n_eval_points, final_eval_loss) tuple for ranking logs.
    More eval points wins first (log ran longer); ties broken by lower loss.
    Returns (0, +inf) if the log has no eval data.
    """
    _, _, _, eval_loss, _ = parse_lines(path)
    if not eval_loss:
        return (0, float("inf"))
    return (len(eval_loss), eval_loss[-1])


def collect_all_logs_for_model(model_dir):
    """
    Returns list of (lr, init_method, ctx, tar, r, path) for all matching logs.
    """
    entries = []
    for p in glob.glob(os.path.join(model_dir, "*.log")):
        name = os.path.basename(p)
        m = LOG_RE.match(name)
        if not m:
            continue
        lr = float(m.group(1))
        init_method = m.group(2)
        ctx = int(m.group(3))
        tar = int(m.group(4))
        r = int(m.group(5))
        entries.append((lr, init_method, ctx, tar, r, p))
    return entries


def plot_models_vs_init_grid(
    root_dirs,
    out_path="_plots/models_vs_init_grid.png",
    figsize_per_cell=(4.8, 3.2),
    dpi=150,
    show=False,
):
    """
    One grid figure: rows = models, columns = init methods.
    For each (model, init_method) cell, picks the log file whose final
    eval loss is smallest across all root_dirs. Plots that log's curves
    and annotates with lr / ctx / tar / repr below the subplot.

    root_dirs: str or list of str — one or more directories each containing
               model subdirectories (e.g. tnpa/, cnp/, ...).
               Logs from all dirs are merged; best-loss log wins per cell.
    """
    if isinstance(root_dirs, str):
        root_dirs = [root_dirs]
    root_dirs = [os.path.abspath(d) for d in root_dirs]

    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Collect union of model names across all root dirs
    model_names_set = set()
    for root_dir in root_dirs:
        if not os.path.isdir(root_dir):
            print(f"[warn] root_dir not found, skipping: {root_dir}")
            continue
        for d in os.listdir(root_dir):
            if os.path.isdir(os.path.join(root_dir, d)):
                model_names_set.add(d)
    if not model_names_set:
        raise FileNotFoundError(f"No model folders found under any of {root_dirs}")
    model_names = sorted(model_names_set)

    # Gather best log per (model, init_method) across all root dirs
    # best_logs[(model, init)] = (lr, ctx, tar, r, path, final_eval_loss)
    best_logs = {}
    all_inits = set()

    for root_dir in root_dirs:
        if not os.path.isdir(root_dir):
            continue
        for model in model_names:
            model_dir = os.path.join(root_dir, model)
            if not os.path.isdir(model_dir):
                continue
            entries = collect_all_logs_for_model(model_dir)
            for lr, init_method, ctx, tar, r, p in entries:
                all_inits.add(init_method)
                key = (model, init_method)
                n_evals, final_loss = _log_score(p)
                # prefer logs with more eval points; break ties by lower loss
                if key not in best_logs:
                    best_logs[key] = (lr, ctx, tar, r, p, n_evals, final_loss)
                else:
                    cur_n, cur_loss = best_logs[key][5], best_logs[key][6]
                    if n_evals > cur_n or (n_evals == cur_n and final_loss < cur_loss):
                        best_logs[key] = (lr, ctx, tar, r, p, n_evals, final_loss)

    init_methods = sorted(all_inits)
    nrows = len(model_names)
    ncols = len(init_methods)

    if ncols == 0:
        raise ValueError("No init methods found in any log")

    fig_w = max(8, ncols * figsize_per_cell[0])
    fig_h = max(3.5, nrows * figsize_per_cell[1])

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(fig_w, fig_h),
        squeeze=False,
    )

    # Column headers (init methods)
    for j, init in enumerate(init_methods):
        axes[0, j].set_title(f"init: {init}", fontsize=12, pad=12)

    for i, model in enumerate(model_names):
        for j, init in enumerate(init_methods):
            ax = axes[i, j]
            key = (model, init)

            if key not in best_logs:
                ax.axis("off")
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        transform=ax.transAxes)
                continue

            lr, ctx, tar, r, path, _n_evals, final_loss = best_logs[key]
            steps, train_loss, eval_steps, eval_loss, truth_nll = parse_lines(path)
            plot_on_ax(ax, steps, train_loss, eval_steps, eval_loss)

            if truth_nll is not None:
                ax.text(
                    0.5, 0.98,
                    f"truth_nll = {truth_nll:.4f}",
                    transform=ax.transAxes,
                    ha="center", va="top",
                    fontsize=9,
                )

            # annotation below the subplot
            ax.set_xlabel(
                f"lr={lr}  ctx={ctx}  tar={tar}  repr={r}",
                fontsize=8,
            )

    fig.suptitle("Models vs Init Methods (best final eval loss)", fontsize=14)
    fig.tight_layout(rect=[0.05, 0, 1, 0.94])

    # Row labels (model names)
    for i, model in enumerate(model_names):
        bbox = axes[i, 0].get_position()
        y_center = 0.5 * (bbox.y0 + bbox.y1)
        fig.text(
            0.015, y_center,
            model,
            rotation=90,
            va="center",
            ha="left",
            fontsize=12,
            weight="bold",
        )

    fig.savefig(out_path, dpi=dpi)
    print(f"[saved] {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":
    #plot_models_vs_init_grid(
    #    root_dirs=["output/results/gp/lr_comp/rbf", "output/results/gp/loocv-nll/rbf"]
    #)

    plot_all_models_compress_grids_lr(
        root_dir="output/results/emnist/cnp"
    )
