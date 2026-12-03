"""Build one COLMAP scene per camera budget (12%, 35%, 100%) for the BASKET
test play (atc_3). Run once before the experiments.

Each scene contains the training cameras of that budget plus the 5% ground
truth cameras, which are listed in test.txt so training holds them out.

Input:  atc_3/cameras/{cameras,images}.txt and the camera sampling CSV
Output: data/pipeline_baloncesto/escenas/<level>/sparse/0/ with cameras.txt,
        images.txt, test.txt and a generated points3D.txt
"""
import sys, os, shutil, csv
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
from colmap_io import (
    read_cameras_full, read_images_full, write_cameras_txt, write_images_txt,
    read_images, generate_floor_pointcloud, write_points3D_txt,
)

CAMERAS_TXT = "data/raw/Basket_Dataset/atc_3/cameras/cameras.txt"
IMAGES_TXT = "data/raw/Basket_Dataset/atc_3/cameras/images.txt"
CSV_PATH = "data/raw/Basket_Dataset/atc_3/muestreo_camaras_basket_atc3.csv"
OUTPUT_ROOT = "data/pipeline_baloncesto/escenas"


def csv_column(column):
    with open(CSV_PATH) as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["camera_id"]) for r in rows if r[column] == "SI"]
    names = [r["image_name"] for r in rows if r[column] == "SI"]
    return ids, names


def build_level(level_name, train_column, cameras_full, images_full, images_for_bounds):
    gt_ids, gt_names = csv_column("ground_truth_5pct")
    train_ids, _ = csv_column(train_column)

    out_dir = os.path.join(OUTPUT_ROOT, level_name, "sparse", "0")
    os.makedirs(out_dir, exist_ok=True)

    write_cameras_txt(cameras_full, os.path.join(out_dir, "cameras.txt"))
    write_images_txt(images_full, train_ids + gt_ids, os.path.join(out_dir, "images.txt"))
    with open(os.path.join(out_dir, "test.txt"), "w") as f:
        f.write("\n".join(gt_names) + "\n")

    xyz, rgb = generate_floor_pointcloud(images_for_bounds)
    write_points3D_txt(xyz, rgb, os.path.join(out_dir, "points3D.txt"))

    print(f"{level_name}: {len(train_ids)} train + {len(gt_ids)} test -> {out_dir}")


if __name__ == "__main__":
    cameras_full = read_cameras_full(CAMERAS_TXT)
    images_full = read_images_full(IMAGES_TXT)
    images_for_bounds = read_images(IMAGES_TXT)

    build_level("12%", "train_12pct", cameras_full, images_full, images_for_bounds)
    build_level("35%", "train_35pct", cameras_full, images_full, images_for_bounds)
    build_level("100%", "train_100pct", cameras_full, images_full, images_for_bounds)
