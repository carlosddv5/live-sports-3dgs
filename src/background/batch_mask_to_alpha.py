"""Build the masked training images for the background model.

For every camera of one BASKET play, combines rgb/cam_XXXX/<frame>.png with
masks/cam_XXXX/<frame>.png into an RGBA image where players have alpha = 0.

Input:  <play_dir>/rgb/cam_XXXX/<frame>.png and <play_dir>/masks/cam_XXXX/<frame>.png
Output: <output_dir>/XXXX.png, named as in the merged images.txt
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
from mask_to_alpha import apply_mask_to_rgba


def batch_convert(atc_dir, frame, camera_ids, output_dir):
    """atc_dir: folder of one play (contains rgb/ and masks/).
    frame: frame number used for that play (200 for atc_1, 100 for atc_2).
    camera_ids: camera IDs to convert (0-88)."""
    os.makedirs(output_dir, exist_ok=True)
    for cam_id in camera_ids:
        cam_folder = f"cam_{cam_id:04d}"
        rgb_path = os.path.join(atc_dir, "rgb", cam_folder, f"{frame}.png")
        mask_path = os.path.join(atc_dir, "masks", cam_folder, f"{frame}.png")
        output_path = os.path.join(output_dir, f"{cam_id:04d}.png")

        if not os.path.exists(rgb_path) or not os.path.exists(mask_path):
            print(f"WARNING: missing {rgb_path} or {mask_path}, skipping cam_{cam_id:04d}")
            continue
        apply_mask_to_rgba(rgb_path, mask_path, output_path)

    print(f"{atc_dir} (frame {frame}): converted into {output_dir}")


if __name__ == "__main__":
    batch_convert(
        atc_dir="data/raw/Basket_Dataset/atc_1",
        frame=200,
        camera_ids=range(89),
        output_dir="data/congelado/basket/images_masked/atc_1",
    )
    batch_convert(
        atc_dir="data/raw/Basket_Dataset/atc_2",
        frame=100,
        camera_ids=range(89),
        output_dir="data/congelado/basket/images_masked/atc_2",
    )
