"""Convert DA3 depth maps into the format gaussian-splatting expects for --depths:
one 16-bit PNG of INVERSE depth per camera, with the same base name as the image.
"""
import os
import numpy as np
import cv2


def save_depth_pngs(image_paths, depth_maps, output_dir, names=None):
    """image_paths: images in the same order as depth_maps.
    depth_maps: [N,H,W] depth as returned by DA3 (prediction.depth).
    names: explicit output names without extension, in the same order. If not
    given, the base name of each image is used. That works for football, where
    every camera has a unique file name, but not for BASKET, where all cameras
    share the frame name (200.png) and would overwrite each other."""
    os.makedirs(output_dir, exist_ok=True)
    if names is None:
        names = [os.path.splitext(os.path.basename(p))[0] for p in image_paths]
    for name, depth in zip(names, depth_maps):
        inv_depth = 1.0 / np.clip(depth, 1e-6, None)  # avoid division by zero
        inv_depth_16bit = (inv_depth * 65536).astype(np.uint16)
        cv2.imwrite(os.path.join(output_dir, f"{name}.png"), inv_depth_16bit)
