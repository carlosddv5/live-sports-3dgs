"""Render a few views of the trained background model (no players) to PNG.

Input:  background .ply, the merged scene folder and the names of the views
        to render, as they appear in its images.txt (e.g. atc_1/0010.png)
Output: <output_dir>/<view>_background.png
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "gaussian-splatting"))

import torch
from torchvision.utils import save_image

from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.camera_utils import cameraList_from_camInfos


def render_background_views(ply_path, source_path, images_dir, image_names, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    images_rel = os.path.relpath(images_dir, start=source_path)
    parser_args = type("Args", (), {
        "resolution": -1, "data_device": "cuda", "train_test_exp": False,
    })()

    scene_info = sceneLoadTypeCallbacks["Colmap"](
        os.path.abspath(source_path), images_rel, "", False, False
    )
    all_cameras = cameraList_from_camInfos(
        scene_info.train_cameras, 1.0, parser_args, False, False
    )
    cameras_by_name = {c.image_name: c for c in all_cameras}

    gaussians = GaussianModel(3)
    gaussians.load_ply(ply_path)
    # load_ply leaves active_sh_degree at 0, which would render only the base
    # colour and ignore the view-dependent terms learned during training.
    gaussians.active_sh_degree = gaussians.max_sh_degree

    pipe_args = type("Pipe", (), {
        "convert_SHs_python": False, "compute_cov3D_python": False,
        "debug": False, "antialiasing": False,
    })()
    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    for name in image_names:
        camera = cameras_by_name[name]
        render_pkg = render(camera, gaussians, pipe_args, background)
        rendered = torch.clamp(render_pkg["render"], 0.0, 1.0)
        safe_name = name.replace("/", "_").replace(".png", "")
        save_image(rendered, os.path.join(output_dir, f"{safe_name}_background.png"))
        print(f"saved: {safe_name}_background.png")


if __name__ == "__main__":
    render_background_views(
        ply_path="data/congelado/basket/output/point_cloud.ply",
        source_path="data/congelado/basket/escena_fusionada",
        images_dir="data/congelado/basket/images_masked",
        image_names=["atc_1/0010.png", "atc_2/0030.png"],
        output_dir="data/congelado/basket/output/figuras",
    )
