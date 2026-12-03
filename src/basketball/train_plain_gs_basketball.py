"""Baseline for basketball: plain gaussian-splatting on the original images,
with no masks, no background model and no depth prior. The whole time budget
goes to training.

Input:  BASKET cameras and images, sampling CSV, camera budget level, scene
        folder, time budget in seconds
Output: .ply at output_path
"""
import os
import sys
import glob
import time
import shutil
import subprocess

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
from colmap_io import read_cameras, read_images, get_camera_for_image, read_camera_sampling

TRAIN_PY = "gaussian-splatting/train.py"


def find_last_checkpoint(model_path):
    """Most recent .ply saved before training was stopped."""
    candidates = glob.glob(os.path.join(model_path, "point_cloud", "iteration_*", "point_cloud.ply"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.split("iteration_")[1].split(os.sep)[0]))


def train_plain_gs_basketball(cameras_path, images_path, raw_rgb_dir, frame, csv_path, level,
                              source_path, time_budget, output_path, iterations=100000):
    train_col = {"12%": "train_12pct", "35%": "train_35pct", "100%": "train_100pct"}[level]
    camera_ids = read_camera_sampling(csv_path, train_col) + read_camera_sampling(csv_path, "ground_truth_5pct")

    cams = read_cameras(cameras_path)
    imgs = read_images(images_path)
    name_by_camera_id = {v[2]: k for k, v in imgs.items()}

    images_flat_dir = os.path.join(source_path, "images_original")
    os.makedirs(images_flat_dir, exist_ok=True)
    for cam_id in camera_ids:
        src = os.path.join(raw_rgb_dir, f"cam_{cam_id:04d}", f"{frame}.png")
        dst = os.path.join(images_flat_dir, f"{cam_id:04d}.png")
        shutil.copy(src, dst)

    model_path = os.path.join(source_path, "model_tmp_gspuro")
    if os.path.exists(model_path):
        import shutil
        # Remove the previous run, otherwise find_last_checkpoint could pick up
        # an old checkpoint with a higher iteration number.
        shutil.rmtree(model_path)
    save_iterations = list(range(10, 500, 10)) + list(range(500, 100_000, 500))
    cmd = [
        "python", TRAIN_PY,
        "-s", source_path, "-m", model_path,
        "-i", "images_original",
        "--eval",
        "--iterations", str(iterations),
        "--save_iterations",
    ] + [str(i) for i in save_iterations]

    try:
        subprocess.run(cmd, timeout=time_budget, check=False)
    except subprocess.TimeoutExpired:
        pass  # expected: this is how training is stopped at the time budget

    last_ply = find_last_checkpoint(model_path)
    if last_ply is None:
        raise RuntimeError(f"No checkpoint was saved within {time_budget}s")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.replace(last_ply, output_path)
    print(f"Saved: {output_path} (from {last_ply})")


if __name__ == "__main__":
    train_plain_gs_basketball(
        cameras_path="data/raw/Basket_Dataset/atc_3/cameras/cameras.txt",
        images_path="data/raw/Basket_Dataset/atc_3/cameras/images.txt",
        raw_rgb_dir="data/raw/Basket_Dataset/atc_3/rgb",
        frame=200,
        csv_path="data/raw/Basket_Dataset/atc_3/muestreo_camaras_basket_atc3.csv",
        level="12%",
        source_path="data/pipeline_baloncesto/escenas/12%",
        time_budget=300,
        output_path="data/pipeline_baloncesto/gs_puro/12%/Prueba/point_cloud.ply",
    )
