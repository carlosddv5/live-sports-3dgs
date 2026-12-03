"""Live stage for basketball: train the players under a fixed time budget and
merge them with the pre-trained background model.

Steps, all counted inside time_budget:
  1. Detect and segment players in every camera (YOLO26n + SAHI + SAM2).
  2. Build RGBA images where only players are supervised (alpha = 255 on players).
  3. Train gaussian-splatting on those images until the budget runs out.
  4. Merge the last saved checkpoint with the background model.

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

from colmap_io import read_cameras, read_images, get_camera_for_image, read_camera_sampling
from mask_to_alpha import apply_mask_to_rgba
from detect_and_segment_players import detect_and_segment_players
from merge_gaussian_clouds import merge_gaussian_clouds

TRAIN_PY_DEFAULT = "gaussian-splatting/train.py"


def find_last_checkpoint(model_path):
    """Most recent .ply saved before training was stopped."""
    candidates = glob.glob(os.path.join(model_path, "point_cloud", "iteration_*", "point_cloud.ply"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.split("iteration_")[1].split(os.sep)[0]))


def train_players(cameras_path, images_path, raw_images_dir, frame, csv_path, level,
                  source_path, time_budget, output_path, background_ply_path,
                  iterations=100000, train_py=TRAIN_PY_DEFAULT):
    """train_py: training script to use. train_masked.py adds the opacity
    penalty outside the player masks."""
    t0 = time.time()
    train_col = {"12%": "train_12pct", "35%": "train_35pct", "100%": "train_100pct"}[level]
    camera_ids = read_camera_sampling(csv_path, train_col) + read_camera_sampling(csv_path, "ground_truth_5pct")

    cams = read_cameras(cameras_path)
    imgs = read_images(images_path)
    name_by_camera_id = {v[2]: k for k, v in imgs.items()}

    masks_dir = os.path.join(source_path, "..", "masks_tmp_arm2")
    images_masked_dir = os.path.join(source_path, "images_masked")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(images_masked_dir, exist_ok=True)
    for cam_id in camera_ids:
        name = name_by_camera_id[cam_id]
        rgb_path = os.path.join(raw_images_dir, f"cam_{cam_id:04d}", f"{frame}.png")
        out_name = f"{cam_id:04d}.png"
        mask_path = os.path.join(masks_dir, out_name)
        rgba_path = os.path.join(images_masked_dir, out_name)
        detect_and_segment_players(rgb_path, mask_path)
        apply_mask_to_rgba(rgb_path, mask_path, rgba_path, invert=True)

    elapsed_so_far = time.time() - t0
    train_budget = time_budget - elapsed_so_far
    print(f"Perception: {elapsed_so_far:.1f}s -> {train_budget:.1f}s left for training")
    if train_budget <= 0:
        raise RuntimeError(f"Perception took {elapsed_so_far:.1f}s, more than time_budget={time_budget}s")

    model_path = os.path.join(source_path, "model_tmp_arm2")
    if os.path.exists(model_path):
        import shutil
        # Remove the previous run, otherwise find_last_checkpoint could pick up
        # an old checkpoint with a higher iteration number.
        shutil.rmtree(model_path)
    # Training is stopped by a timeout, so checkpoints are saved often: every
    # 10 iterations at the start and every 500 later. The last one before the
    # timeout is the result.
    save_iterations = list(range(10, 500, 10)) + list(range(500, 100_000, 500))
    cmd = [
        "python", train_py,
        "-s", source_path, "-m", model_path,
        "-i", "images_masked",
        "--eval",
        "--iterations", str(iterations),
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


if __name__ == "__main__":
    train_players(
        cameras_path="data/raw/Basket_Dataset/atc_3/cameras/cameras.txt",
        images_path="data/raw/Basket_Dataset/atc_3/cameras/images.txt",
        raw_images_dir="data/raw/Basket_Dataset/atc_3/rgb",
        frame=200,
        csv_path="data/raw/Basket_Dataset/atc_3/muestreo_camaras_basket_atc3.csv",
        level="12%",
        source_path="data/pipeline_baloncesto/escenas/12%",
        time_budget=300,
        output_path="data/pipeline_baloncesto/output_arm2/12%/Prueba/point_cloud.ply",
        background_ply_path="data/congelado/basket/output/point_cloud.ply",
    )
