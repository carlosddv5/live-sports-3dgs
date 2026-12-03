"""Merge two BASKET plays (atc_1 and atc_2) into one COLMAP scene for the
background model.

Output (<output_dir>/sparse/0/):
  cameras.txt   one copy, the intrinsics are the same in both plays
  images.txt    the 178 images of both plays, re-indexed, with the play
                folder in the image name (atc_1/0005.png)
  points3D.txt  generated floor point cloud, BASKET has no reconstruction
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
from colmap_io import (
    read_cameras_full, read_images_full, write_cameras_txt, write_images_txt,
    write_points3D_txt, generate_floor_pointcloud, read_images,
)


def merge_atc_scenes(atc1_dir, atc2_dir, output_dir):
    """atc1_dir, atc2_dir: folders with cameras.txt and images.txt of each play.
    output_dir: destination, sparse/0/ is created inside."""
    out_sparse = os.path.join(output_dir, "sparse", "0")
    os.makedirs(out_sparse, exist_ok=True)

    cameras_full = read_cameras_full(os.path.join(atc1_dir, "cameras.txt"))
    write_cameras_txt(cameras_full, os.path.join(out_sparse, "cameras.txt"))

    images_atc1 = read_images_full(os.path.join(atc1_dir, "images.txt"))
    images_atc2 = read_images_full(os.path.join(atc2_dir, "images.txt"))

    merged = {}
    new_id = 1
    for cam_id, (_, qvec, tvec, name, points2d) in images_atc1.items():
        merged[new_id] = (new_id, qvec, tvec, f"atc_1/{name}", points2d)
        new_id += 1
    for cam_id, (_, qvec, tvec, name, points2d) in images_atc2.items():
        merged[new_id] = (new_id, qvec, tvec, f"atc_2/{name}", points2d)
        new_id += 1

    # images.txt is written here instead of with write_images_txt because that
    # function is keyed by camera_id, and camera_ids repeat between the two plays.
    with open(os.path.join(out_sparse, "images.txt"), "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(merged)}\n")
        cam_ids_atc1 = list(images_atc1.keys())
        cam_ids_atc2 = list(images_atc2.keys())
        all_cam_ids = cam_ids_atc1 + cam_ids_atc2
        for (img_id, (_, qvec, tvec, name, points2d)), cam_id in zip(merged.items(), all_cam_ids):
            qw, qx, qy, qz = qvec
            tx, ty, tz = tvec
            f.write(f"{img_id} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {cam_id} {name}\n")
            f.write(" ".join(f"{x} {y} {pid}" for x, y, pid in points2d) + "\n")

    # The floor cloud only needs the camera poses to bound the area.
    images_for_bounds = read_images(os.path.join(atc1_dir, "images.txt"))
    xyz, rgb = generate_floor_pointcloud(images_for_bounds)
    write_points3D_txt(xyz, rgb, os.path.join(out_sparse, "points3D.txt"))

    print(f"Merged: {len(merged)} images (atc_1 + atc_2) -> {out_sparse}")


if __name__ == "__main__":
    merge_atc_scenes(
        atc1_dir="data/raw/Basket_Dataset/atc_1/cameras",
        atc2_dir="data/raw/Basket_Dataset/atc_2/cameras",
        output_dir="data/congelado/basket/escena_fusionada",
    )
