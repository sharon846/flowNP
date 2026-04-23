import os
import torch
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm
import random
from torch.utils.data import Dataset
from attrdictionary import AttrDict
from torch.distributions import StudentT


class FFHQBlurDataset(Dataset):
    def __init__(self, root, split="train", device="cpu"):
        self.input_dir = os.path.join(root, split, "input")
        self.target_dir = os.path.join(root, split, "target")
        self.device = device

        self.files = sorted(os.listdir(self.input_dir))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        x = torch.load(os.path.join(self.input_dir, fname))
        y = torch.load(os.path.join(self.target_dir, fname))

        #x = transforms.Resize((32, 32))(x)
        #y = transforms.Resize((32, 32))(y)

        return x.to(self.device), y.to(self.device)


def _coords_from_idxs(idxs, H, W):
    x1 = idxs // W
    x2 = idxs % W
    return torch.stack([
        2 * x1.float() / (H - 1) - 1,
        2 * x2.float() / (W - 1) - 1,
    ], dim=-1)


def ffhq_to_task(blurred, target,
                 num_ctx=None, num_tar=None,
                 max_num_points=None, target_all=False, ctx_all=False):
    """Build a context/target task from a *paired* (blurred, target) batch.

    The key difference from `img_to_task` is that context values come from the
    blurred input and target values come from the high-res target — same
    coordinate grid, different underlying images.

    Two sampling regimes:

      ctx_all=False (default, training):
        Behaves like the original `img_to_task`: sample `num_ctx + num_tar`
        random pixel coordinates, take the first num_ctx as context (values
        from `blurred`) and the rest as target (values from `target`).

      ctx_all=True (plot / full-image prediction):
        Context is the full blurred image (every pixel). Target is the full
        target image when `target_all=True`, otherwise a random subset.

    Inputs are assumed to be in [-1, 1] (native FFHQ preprocessing). y values
    are returned in roughly [-0.5, 0.5] to match the scale the other image
    scripts use (they take [0, 1] inputs and subtract 0.5).
    """
    assert blurred.shape == target.shape, \
        f"blurred/target shape mismatch: {blurred.shape} vs {target.shape}"
    B, C, H, W = blurred.shape
    num_pixels = H * W
    device = blurred.device

    blurred_flat = blurred.view(B, C, -1)
    target_flat = target.view(B, C, -1)

    def gather_values(flat, idxs):
        return torch.gather(
            flat, -1, idxs.unsqueeze(-2).expand(-1, C, -1)
        ).transpose(-2, -1) / 2.0

    batch = AttrDict()

    if ctx_all:
        all_idxs = torch.arange(num_pixels, device=device)[None].expand(B, -1).contiguous()
        xc = _coords_from_idxs(all_idxs, H, W)
        yc = gather_values(blurred_flat, all_idxs)

        if target_all:
            tar_idxs = all_idxs
        else:
            if num_tar is None:
                num_tar = torch.randint(low=3, high=num_pixels, size=[1]).item()
            tar_idxs = torch.rand(B, num_pixels, device=device).argsort(-1)[:, :num_tar]
        xt = _coords_from_idxs(tar_idxs, H, W)
        yt = gather_values(target_flat, tar_idxs)
    else:
        # Original img_to_task-style shared sampling, but yc/yt pulled from
        # different images. num_ctx == num_tar so rfnp can use yc as the
        # source (y0) of a rectified flow to yt.
        max_num_points = max_num_points or num_pixels
        if num_ctx is None:
            num_ctx = torch.randint(low=3, high=max_num_points // 2, size=[1]).item()
        num_tar = num_ctx
        num_points = num_ctx + num_tar
        idxs = torch.rand(B, num_pixels, device=device).argsort(-1)[:, :num_points]

        coords = _coords_from_idxs(idxs, H, W)
        yc_all = gather_values(blurred_flat, idxs)
        yt_all = gather_values(target_flat, idxs)

        xc = coords[:, :num_ctx]
        xt = coords[:, num_ctx:]
        yc = yc_all[:, :num_ctx]
        yt = yt_all[:, num_ctx:]

    batch.xc = xc
    batch.yc = yc
    batch.xt = xt
    batch.yt = yt
    batch.x = torch.cat([xc, xt], dim=1)
    batch.y = torch.cat([yc, yt], dim=1)
    return batch

if __name__ == "__main__":
    # =========================================================
    # Config
    # =========================================================
    RAW_DIR = "FFHQ/RAW/1"
    OUT_DIR = "FFHQ/images"

    import kagglehub
    import shutil
    import os

    # Download (goes to cache)
    path = kagglehub.dataset_download("arnaud58/flickrfaceshq-dataset-ffhq")

    # Create target folder
    os.makedirs(RAW_DIR, exist_ok=True)

    # Move dataset
    shutil.move(path, RAW_DIR)
    print("Moved dataset to:", RAW_DIR)
    os.unlink(f"{RAW_DIR}/00000.png")

    TRAIN_SIZE = None   # use all remaining
    TEST_SIZE = 2000

    image_size = 128

    # =========================================================
    # Transform
    # =========================================================
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2.0 - 1.0),
    ])

    def hard_blur(img_tensor, low_res=16):
        img = (img_tensor + 1) / 2
        small = TF.resize(img, [low_res, low_res], antialias=True)
        blurred = TF.resize(small, [image_size, image_size], antialias=True)
        return blurred * 2 - 1


    # =========================================================
    # Create folders
    # =========================================================
    for split in ["train", "test"]:
        for sub in ["input", "target"]:
            os.makedirs(f"{OUT_DIR}/{split}/{sub}", exist_ok=True)

    # =========================================================
    # Collect files
    # =========================================================
    files = [
        f for f in os.listdir(RAW_DIR)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    random.shuffle(files)

    test_files = files[:TEST_SIZE]
    train_files = files[TEST_SIZE:]

    print(f"Train: {len(train_files)}, Test: {len(test_files)}")

    # =========================================================
    # Process function
    # =========================================================
    def process_split(file_list, split):
        for i, f in enumerate(tqdm(file_list, desc=split)):
            path = os.path.join(RAW_DIR, f)

            img = Image.open(path).convert('RGB')
            img = transform(img)

            blurred = hard_blur(img)

            # Save tensors (fast + no recompute later)
            torch.save(
                blurred,
                f"{OUT_DIR}/{split}/input/{i:05d}.pt"
            )
            torch.save(
                img,
                f"{OUT_DIR}/{split}/target/{i:05d}.pt"
            )

    # =========================================================
    # Run once
    # =========================================================
    process_split(train_files, "train")
    process_split(test_files, "test")

    shutil.rmtree(RAW_DIR)
    print("✅ Preprocessing complete")