"""Football pipeline with a Depth Anything 3 depth prior, under a fixed time budget.

Steps, all counted inside time_budget:
  1. Run DA3 on the cameras of this level, using the known COLMAP poses.
  2. Save inverse depth PNGs and compute depth_params.json (make_depth_scale.py).
  3. Train gaussian-splatting with --depths until the remaining budget runs out.
  4. Keep the last checkpoint saved before the timeout.

Input:  camera budget level ('12%', '35%' or '100%'), total time budget in seconds
Output: .ply at output_path
"""
import os
import subprocess
import sys
import glob

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "depth_prior"))

from colmap_io import read_camera_sampling, load_scene_cameras
from run_dav3 import run_dav3
from dav3_to_depth_png import save_depth_pngs

RAW_CAMERAS = "data/raw/SN-NVS-2026/scene-5/sparse/0/cameras.bin"
RAW_IMAGES_BIN = "data/raw/SN-NVS-2026/scene-5/sparse/0/images.bin"
RAW_IMAGES_DIR = "data/raw/SN-NVS-2026/scene-5/images"
CSV_PATH = "data/raw/SN-NVS-2026/scene-5/muestreo_camaras.csv"
MAKE_DEPTH_SCALE = "gaussian-splatting/utils/make_depth_scale.py"
TRAIN_PY = "gaussian-splatting/train.py"


def find_last_checkpoint(model_path):
    """Most recent .ply saved before training was stopped."""
    candidates = glob.glob(os.path.join(model_path, "point_cloud", "iteration_*", "point_cloud.ply"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.split("iteration_")[1].split(os.sep)[0]))


def run_football_pipeline(level, time_budget, output_path, save_every=100):
    """Requires data/pipeline_futbol/escenas/<level>/ to exist.
    time_budget covers DA3 and training together, not only training."""
    import time
    t0 = time.time()

    source_path = f"data/pipeline_futbol/escenas/{level}"
    depths_dir = f"data/pipeline_futbol/depth_maps/{level}"
    model_path = f"data/pipeline_futbol/output/{level}/model_tmp"

    # 1. Cameras of this level (train + ground truth), DA3, depth PNGs
    train_col = {"12%": "train_12pct", "35%": "train_35pct", "100%": "train_100pct"}[level]
    camera_ids = read_camera_sampling(CSV_PATH, train_col) + read_camera_sampling(CSV_PATH, "ground_truth_5pct")
    image_paths, extrinsics, intrinsics = load_scene_cameras(RAW_IMAGES_DIR, RAW_CAMERAS, RAW_IMAGES_BIN, camera_ids)

    prediction = run_dav3(image_paths, extrinsics, intrinsics)
    save_depth_pngs(image_paths, prediction.depth, depths_dir)

    # 2. depth_params.json
    subprocess.run([
        "python", MAKE_DEPTH_SCALE,
        "--base_dir", source_path, "--depths_dir", depths_dir, "--model_type", "txt",
    ], check=True)

    # 3. Whatever is left of the budget goes to training
    elapsed_so_far = time.time() - t0
    train_budget = time_budget - elapsed_so_far
    print(f"DA3 + depth_params: {elapsed_so_far:.1f}s -> {train_budget:.1f}s left for training")
    if train_budget <= 0:
        raise RuntimeError(
            f"DA3 + depth_params took {elapsed_so_far:.1f}s, more than time_budget={time_budget}s. "
            "No time left for training."
        )

    # Training is stopped by a timeout, so checkpoints are saved often: every
    # 10 iterations at the start and every 500 later.
    images_rel = os.path.relpath(RAW_IMAGES_DIR, start=source_path)
    depths_rel = os.path.relpath(depths_dir, start=source_path)
    save_iterations = list(range(10, 500, 10)) + list(range(500, 100_000, 500))
    cmd = [
        "python", TRAIN_PY,
        "-s", source_path, "-m", model_path,
        "-i", images_rel, "--depths", depths_rel,
        "--eval",  # with llffhold=0 in scene/__init__.py, the test split comes from test.txt
        "--iterations", "100000",  # upper bound only, the real stop is the timeout
        "--save_iterations",
    ] + [str(i) for i in save_iterations]

    try:
        subprocess.run(cmd, timeout=train_budget, check=False)
    except subprocess.TimeoutExpired:
        pass  # expected: this is how training is stopped at the time budget

    # 4. Last checkpoint saved before the timeout
    last_ply = find_last_checkpoint(model_path)
    if last_ply is None:
        raise RuntimeError(f"No checkpoint was saved within {time_budget}s, increase the budget")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.replace(last_ply, output_path)
    print(f"Saved: {output_path} (from {last_ply})")


if __name__ == "__main__":
    run_football_pipeline(
        level="12%",
        time_budget=120,  # short smoke test
        output_path="data/pipeline_futbol/output/12%/Prueba/point_cloud.ply",
    )
