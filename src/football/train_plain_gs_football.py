"""Baseline for football: plain gaussian-splatting with no depth prior, on the
same scenes and camera split as the depth prior pipeline. The whole time
budget goes to training.

Input:  camera budget level ('12%', '35%' or '100%'), time budget in seconds
Output: .ply at output_path
"""
import os
import subprocess
import glob

TRAIN_PY = "gaussian-splatting/train.py"
RAW_IMAGES_DIR = "data/raw/SN-NVS-2026/scene-5/images"


def find_last_checkpoint(model_path):
    """Most recent .ply saved before training was stopped."""
    candidates = glob.glob(os.path.join(model_path, "point_cloud", "iteration_*", "point_cloud.ply"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.split("iteration_")[1].split(os.sep)[0]))


def train_plain_gs_football(level, time_budget, output_path):
    """Requires data/pipeline_futbol/escenas/<level>/ to exist."""
    source_path = f"data/pipeline_futbol/escenas/{level}"
    model_path = f"data/pipeline_futbol/baseline/{level}/model_tmp"
    images_rel = os.path.relpath(RAW_IMAGES_DIR, start=source_path)

    save_iterations = list(range(10, 500, 10)) + list(range(500, 100_000, 500))
    cmd = [
        "python", TRAIN_PY,
        "-s", source_path, "-m", model_path,
        "-i", images_rel,
        "--eval",
        "--iterations", "100000",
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
    train_plain_gs_football(
        level="12%",
        time_budget=1200,
        output_path="data/pipeline_futbol/baseline/12%/Prueba/point_cloud.ply",
    )
