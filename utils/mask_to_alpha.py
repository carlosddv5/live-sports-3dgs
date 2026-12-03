"""Combine an RGB image and a player mask into an RGBA image.

gaussian-splatting reads the 4th channel of a training image as alpha_mask and
multiplies the render by it, so the alpha channel decides which pixels are
supervised during training.

Masks follow the BASKET convention: background is pure black (0, 0, 0) and any
other colour is a player or the ball.
"""
import numpy as np
import cv2

BACKGROUND_COLOR = (0, 0, 0)


def apply_mask_to_rgba(rgb_path, mask_path, output_path, invert=False):
    """invert=False (background model): alpha = 0 on players and 255 elsewhere,
    so players are excluded from training.
    invert=True (player model): alpha = 255 on players and 0 elsewhere, so only
    the players are supervised."""
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    if rgb.shape[:2] != mask.shape[:2]:
        raise ValueError(f"RGB {rgb.shape[:2]} and mask {mask.shape[:2]} have different sizes")

    is_background = np.all(mask == BACKGROUND_COLOR, axis=-1)
    if invert:
        alpha = np.where(is_background, 0, 255).astype(np.uint8)
    else:
        alpha = np.where(is_background, 255, 0).astype(np.uint8)

    rgba = cv2.merge([rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2], alpha])
    cv2.imwrite(output_path, rgba)
