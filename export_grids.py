from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

BASE = Path("output/results/gp/smaller-bound/rbf")  # folder containing test1..test6
TESTS = ["np", "cnp", "anp", "tnpa"]  # rows
COLS = list(range(11))                       # columns
IMG_NAME = "plot_0_100000.png"
OUT_DIR = Path("grids_4x4"); OUT_DIR.mkdir(exist_ok=True, parents=True)

def split_4x4(im: Image.Image):
    W, H = im.size
    xs = np.linspace(0, W, 5, dtype=int)
    ys = np.linspace(0, H, 5, dtype=int)
    tiles = []
    for r in range(4):
        for c in range(4):
            tiles.append(im.crop((xs[c], ys[r], xs[c+1], ys[r+1])))
    return tiles

for idx in range(16):
    fig, axes = plt.subplots(len(TESTS), len(COLS),
                             figsize=(22, 12),
                             squeeze=False)

    for i, test in enumerate(TESTS):
        for j, col in enumerate(COLS):
            path = BASE/test/str(col)/IMG_NAME
            im = Image.open(path)
            tile = split_4x4(im)[idx]

            ax = axes[i, j]
            ax.imshow(tile)
            ax.axis("off")

            # column headers
            if i == 0:
                ax.set_title(f"{col/10.0:.1f}", fontsize=14)

    # add row labels to the middle of each row (outside the grid)
    for i, test in enumerate(TESTS):
        fig.text(0.02,                     # x-position in figure coords
                 (len(TESTS)-i-0.5)/len(TESTS),  # y-position (center of row)
                 test, ha="right", va="center", fontsize=14)

    plt.tight_layout(rect=[0.05, 0, 1, 0.95])  # leave space on left
    out_file = OUT_DIR / f"grid_part_{idx}.png"
    plt.savefig(out_file, dpi=150)
    plt.close(fig)
    print("Wrote", out_file)
