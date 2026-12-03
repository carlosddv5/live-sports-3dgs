"""Time Depth Anything 3 on all cameras of football scene 5 (100% level).

Used to check how much of the 1200 s budget DA3 takes at the 100% level.
Saves the prediction to one .npz for inspection.
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src", "depth_prior"))

import time
from colmap_io import read_images, load_scene_cameras
from run_dav3 import run_dav3

CAMERAS_PATH = "data/raw/SN-NVS-2026/scene-5/sparse/0/cameras.bin"
IMAGES_PATH = "data/raw/SN-NVS-2026/scene-5/sparse/0/images.bin"
IMAGES_DIR = "data/raw/SN-NVS-2026/scene-5/images"
OUTPUT_PATH = "data/pipeline_futbol/depth_maps/prueba_velocidad.npz"

imgs = read_images(IMAGES_PATH)
all_camera_ids = sorted(set(v[2] for v in imgs.values()))
print(f"Running on {len(all_camera_ids)} cameras (100%)")

image_paths, extrinsics, intrinsics = load_scene_cameras(
    IMAGES_DIR, CAMERAS_PATH, IMAGES_PATH, all_camera_ids
)

t0 = time.time()
run_dav3(image_paths, extrinsics, intrinsics, output_path=OUTPUT_PATH)
elapsed = time.time() - t0

print(f"Total time: {elapsed:.1f} s  ({elapsed/60:.1f} min)  for {len(all_camera_ids)} cameras")
print(f"Mean time per camera: {elapsed/len(all_camera_ids):.2f} s")
