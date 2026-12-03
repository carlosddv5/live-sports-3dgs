"""Variant of train_players.py that also uses a Depth Anything 3 depth prior.

Same live stage (segment, train players, merge with background) plus DA3
depth maps passed to training with --depths. DA3 inference counts inside the
time budget. Used for the "masks + depth" arm of the three-arm comparison.

Input:  BASKET cameras and images, sampling CSV, camera budget level, scene
        folder, time budget in seconds, background .ply
Output: merged .ply at output_path
"""
import os
import sys
import glob
import time
import subprocess

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "depth_prior"))

from colmap_io import read_cameras, read_images, get_camera_for_image, build_extrinsics, read_camera_sampling
from run_dav3 import run_dav3
from dav3_to_depth_png import save_depth_pngs
from mask_to_alpha import apply_mask_to_rgba
from detect_and_segment_players import detect_and_segment_players
from merge_gaussian_clouds import merge_gaussian_clouds

TRAIN_PY = "gaussian-splatting/train.py"
MAKE_DEPTH_SCALE = "gaussian-splatting/utils/make_depth_scale.py"


def find_last_checkpoint(model_path):
    """Most recent .ply saved before training was stopped."""
    candidates = glob.glob(os.path.join(model_path, "point_cloud", "iteration_*", "point_cloud.ply"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.split("iteration_")[1].split(os.sep)[0]))


def _load_basket_cameras(cameras_path, images_path, raw_dir, frame, camera_ids):
    """BASKET stores images as rgb/cam_XXXX/<frame>.png instead of a flat folder."""
    cams = read_cameras(cameras_path)
    imgs = read_images(images_path)
    name_by_camera_id = {v[2]: k for k, v in imgs.items()}
    image_paths, extrinsics, intrinsics = [], [], []
    for cam_id in camera_ids:
        name = name_by_camera_id[cam_id]
        K, R, t = get_camera_for_image(name, cams, imgs)
        image_paths.append(os.path.join(raw_dir, f"cam_{cam_id:04d}", f"{frame}.png"))
        extrinsics.append(build_extrinsics(R, t))
        intrinsics.append(K)
    import numpy as np
    return image_paths, np.array(extrinsics), np.array(intrinsics)


def train_players_with_depth(cameras_path, images_path, raw_images_dir, frame, csv_path, level,
                             source_path, time_budget, output_path, background_ply_path, save_every=100):
    t0 = time.time()
    train_col = {"12%": "train_12pct", "35%": "train_35pct", "100%": "train_100pct"}[level]
    camera_ids = read_camera_sampling(csv_path, train_col) + read_camera_sampling(csv_path, "ground_truth_5pct")

    # 1. Images and cameras of this budget level
    image_paths, extrinsics, intrinsics = _load_basket_cameras(
        cameras_path, images_path, raw_images_dir, frame, camera_ids
    )

    # 2. DA3 depth prior
    prediction = run_dav3(image_paths, extrinsics, intrinsics)
    depths_dir = os.path.join(source_path, "..", "depth_maps_tmp")
    depth_names = [f"{cam_id:04d}" for cam_id in camera_ids]
    save_depth_pngs(image_paths, prediction.depth, depths_dir, names=depth_names)

    # 3. Player masks -> RGBA images where only players are supervised
    masks_dir = os.path.join(source_path, "..", "masks_tmp")
    images_masked_dir = os.path.join(source_path, "images_masked")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(images_masked_dir, exist_ok=True)
    for cam_id, path in zip(camera_ids, image_paths):
        out_name = f"{cam_id:04d}.png"  # flat name, as in the scene images.txt
        mask_path = os.path.join(masks_dir, out_name)
        rgba_path = os.path.join(images_masked_dir, out_name)
        detect_and_segment_players(path, mask_path)
        apply_mask_to_rgba(path, mask_path, rgba_path, invert=True)

    # 4. depth_params.json with gaussian-splatting's make_depth_scale.py
    subprocess.run([
        "python", MAKE_DEPTH_SCALE,
        "--base_dir", source_path, "--depths_dir", depths_dir, "--model_type", "txt",
    ], check=True)

    elapsed_so_far = time.time() - t0
    train_budget = time_budget - elapsed_so_far
    print(f"DA3 + perception + depth_params: {elapsed_so_far:.1f}s -> {train_budget:.1f}s left for training")
    if train_budget <= 0:
        raise RuntimeError(f"Perception took {elapsed_so_far:.1f}s, more than time_budget={time_budget}s")

    # 5. Train on the RGBA images plus depth, stopped by the time budget
    model_path = os.path.join(source_path, "model_tmp")
    images_rel = "images_masked"
    depths_rel = os.path.relpath(depths_dir, start=source_path)
    save_iterations = list(range(10, 500, 10)) + list(range(500, 100_000, 500))
    cmd = [
        "python", TRAIN_PY,
        "-s", source_path, "-m", model_path,
        "-i", images_rel, "--depths", depths_rel,
        "--eval",
        "--iterations", "100000",
        "--save_iterations",
    ] + [str(i) for i in save_iterations]

    try:
        subprocess.run(cmd, timeout=train_budget, check=False)
    except subprocess.TimeoutExpired:
        pass  # expected: this is how training is stopped at the time budget

    last_ply = find_last_checkpoint(model_path)
    if last_ply is None:
        raise RuntimeError(f"No checkpoint was saved within {train_budget:.1f}s")

    t_merge = time.time()
    merge_gaussian_clouds(background_ply_path, last_ply, output_path)
    print(f"Merge with background: {time.time() - t_merge:.1f}s (runs after the training timeout)")
