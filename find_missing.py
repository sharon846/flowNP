import os
import glob
import re
import sys

RESULTS_DIR = "output/results/emnist"


def parse_lr(lr_str):
    """Convert lr string like '1e-2' or '5e-3' to float string like '0.01'."""
    return str(float(lr_str))


def line_to_filename(line):
    """Given a python emnist.py command line, return the expected log filename or None."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if "emnist.py" not in line:
        return None

    def get_arg(name):
        m = re.search(rf"--{name}=(\S+)", line)
        return m.group(1) if m else None

    mode = get_arg("mode")
    if mode != "compress":
        return None

    lr = get_arg("lr")
    model = get_arg("model")
    expid = get_arg("expid")
    comp_init_method = get_arg("comp_init_method")
    comp_num_ctx = get_arg("comp_num_ctx")
    comp_num_tar = get_arg("comp_num_tar")
    num_repr = get_arg("num_repr")

    if not all([lr, model, expid, comp_init_method, comp_num_ctx, comp_num_tar, num_repr]):
        return None

    lr_float = parse_lr(lr)
    filename = f"{mode}_lr{lr_float}_{comp_init_method}_ctx{comp_num_ctx}_tar{comp_num_tar}_r{num_repr}.log"
    return os.path.join(model, expid, filename)


def check_sh_file(sh_path):
    missing = []
    with open(sh_path) as f:
        for line in f:
            filename = line_to_filename(line)
            if filename is None:
                continue
            full_path = os.path.join(RESULTS_DIR, filename)
            if not os.path.exists(full_path):
                missing.append(filename)
    return missing


def main():
    sh_files = sorted(glob.glob("*.sh"))
    if not sh_files:
        print("No .sh files found.")
        return

    target_files = sys.argv[1:] if len(sys.argv) > 1 else sh_files

    for sh_file in target_files:
        missing = check_sh_file(sh_file)
        if missing:
            print(f"\n{sh_file}: {len(missing)} missing")
            for f in missing:
                print(f"  {f}")
        else:
            print(f"\n{sh_file}: all present")


if __name__ == "__main__":
    main()
