"""Train the background model (offline stage, before the match).

Runs the original gaussian-splatting train.py on the merged scene
(atc_1 + atc_2) with players masked out. There is no time limit and no
--eval, because this model is built once before the live stage.

Input:  merged scene folder and its masked RGBA images
Output: background .ply at output_ply_path
"""
import os
import subprocess

TRAIN_PY = "gaussian-splatting/train.py"


def train_background(source_path, images_dir, output_ply_path, iterations=30000):
    model_path = os.path.join(os.path.dirname(output_ply_path), "model_tmp")
    images_rel = os.path.relpath(images_dir, start=source_path)

    cmd = [
        "python", TRAIN_PY,
        "-s", source_path, "-m", model_path,
        "-i", images_rel,
        "--iterations", str(iterations),
        "--save_iterations", str(iterations),
    ]
    subprocess.run(cmd, check=True)

    final_ply = os.path.join(model_path, "point_cloud", f"iteration_{iterations}", "point_cloud.ply")
    os.makedirs(os.path.dirname(output_ply_path), exist_ok=True)
    os.replace(final_ply, output_ply_path)
    print(f"Background model saved: {output_ply_path}")


if __name__ == "__main__":
    train_background(
        source_path="data/congelado/basket/escena_fusionada",
        images_dir="data/congelado/basket/images_masked",
        output_ply_path="data/congelado/basket/output/point_cloud.ply",
        iterations=30000,
    )
