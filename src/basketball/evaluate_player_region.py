"""Split the evaluation of a basketball run into player pixels and background
pixels, using the renders saved by evaluate_basketball.py.

Players cover about 0.2% of each test image, so the full-image PSNR is almost
entirely a background score. This script reports PSNR inside the ground truth
player masks of BASKET separately. It needs no GPU.

Input:  <run_dir>/figuras/<view>.png_render.png, the raw atc_3 images and masks
Output: dict with full-image, player-region and background-region PSNR,
        averaged over the test views (views without players are skipped for
        the player-region value)
"""
import os
import numpy as np
from PIL import Image

RAW_RGB_DIR = "data/raw/Basket_Dataset/atc_3/rgb"
RAW_MASK_DIR = "data/raw/Basket_Dataset/atc_3/masks"
FRAME = 200
TEST_VIEWS = ["0005", "0008", "0027", "0087"]


def _psnr(a, b, mask=None):
    d = (a - b) ** 2
    if mask is not None:
        d = d[mask]
    return 10 * np.log10(255.0 ** 2 / d.mean())


def _load_view(view, size):
    """Ground truth image resized like gaussian-splatting does (PIL default
    resampling) and the player mask resized with nearest neighbour."""
    gt = Image.open(os.path.join(RAW_RGB_DIR, f"cam_{view}", f"{FRAME}.png")).convert("RGB")
    gt = np.asarray(gt.resize(size)).astype(float)
    mask = np.asarray(Image.open(os.path.join(RAW_MASK_DIR, f"cam_{view}", f"{FRAME}.png")).convert("RGB"))
    players = ~np.all(mask == 0, axis=-1)
    players = np.asarray(Image.fromarray(players.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
    return gt, players


def evaluate_player_region(run_dir, views=TEST_VIEWS):
    full, player, background = [], [], []
    for view in views:
        render = np.asarray(Image.open(os.path.join(run_dir, "figuras", f"{view}.png_render.png")).convert("RGB")).astype(float)
        gt, players = _load_view(view, (render.shape[1], render.shape[0]))
        full.append(_psnr(render, gt))
        background.append(_psnr(render, gt, ~players))
        if players.any():
            player.append(_psnr(render, gt, players))
    return {
        "full_psnr": float(np.mean(full)),
        "player_psnr": float(np.mean(player)),
        "background_psnr": float(np.mean(background)),
    }


if __name__ == "__main__":
    print(evaluate_player_region("data/pipeline_baloncesto/mascara_penalizada/100%/prueba1"))
