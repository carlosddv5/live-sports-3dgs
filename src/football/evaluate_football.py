"""Evaluate a trained football model (.ply) on the 5% ground truth cameras.

Only the test cameras are loaded (not the training images), which keeps GPU
memory low for the 100% level.

Input:  model .ply and the scene folder used for training (test cameras are
        listed in sparse/0/test.txt)
Output: <run_dir>/metricas.txt (mean and per-view PSNR, SSIM, LPIPS) and
        <run_dir>/figuras/<view>_render.png. Returns (PSNR, SSIM, LPIPS) means.
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "gaussian-splatting"))

import torch
import lpips as lpips_lib
from torchvision.utils import save_image

from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.camera_utils import cameraList_from_camInfos
from utils.loss_utils import ssim
from utils.image_utils import psnr

_lpips_model = None


def _get_lpips_model():
    global _lpips_model
    if _lpips_model is None:
        _lpips_model = lpips_lib.LPIPS(net="vgg").cuda()
    return _lpips_model


RAW_IMAGES_DIR = "data/raw/SN-NVS-2026/scene-5/images"


def evaluate_football(ply_path, source_path, run_dir):
    figures_dir = os.path.join(run_dir, "figuras")
    os.makedirs(figures_dir, exist_ok=True)

    images_rel = os.path.relpath(RAW_IMAGES_DIR, start=source_path)
    parser_args = type("Args", (), {
        "resolution": -1, "data_device": "cuda", "train_test_exp": False,
    })()

    # llffhold=0 makes the loader take the test split from sparse/0/test.txt
    # (the farthest point sampling selection) instead of every 8th camera.
    scene_info = sceneLoadTypeCallbacks["Colmap"](
        os.path.abspath(source_path), images_rel, "", True, False, llffhold=0
    )
    test_cameras = cameraList_from_camInfos(
        scene_info.test_cameras, 1.0, parser_args, False, True
    )

    gaussians = GaussianModel(3)
    gaussians.load_ply(ply_path)
    # load_ply leaves active_sh_degree at 0, which would render only the base
    # colour. Use all the spherical harmonics learned during training.
    gaussians.active_sh_degree = gaussians.max_sh_degree

    pipe_args = type("Pipe", (), {
        "convert_SHs_python": False, "compute_cov3D_python": False,
        "debug": False, "antialiasing": False,
    })()
    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    lpips_model = _get_lpips_model()
    results = []

    for camera in test_cameras:
        render_pkg = render(camera, gaussians, pipe_args, background)
        rendered = torch.clamp(render_pkg["render"], 0.0, 1.0)
        gt = torch.clamp(camera.original_image.cuda(), 0.0, 1.0)

        save_image(rendered, os.path.join(figures_dir, f"{camera.image_name}_render.png"))

        p = psnr(rendered, gt).mean().item()
        s = ssim(rendered, gt).item()
        l = lpips_model(rendered.unsqueeze(0) * 2 - 1, gt.unsqueeze(0) * 2 - 1).item()
        results.append((camera.image_name, p, s, l))
        print(f"{camera.image_name}: PSNR={p:.2f}  SSIM={s:.3f}  LPIPS={l:.3f}")

    mean_psnr = sum(r[1] for r in results) / len(results)
    mean_ssim = sum(r[2] for r in results) / len(results)
    mean_lpips = sum(r[3] for r in results) / len(results)

    with open(os.path.join(run_dir, "metricas.txt"), "w") as f:
        f.write(f"Mean PSNR: {mean_psnr:.2f}\nMean SSIM: {mean_ssim:.3f}\nMean LPIPS: {mean_lpips:.3f}\n\n")
        for name, p, s, l in results:
            f.write(f"{name}: PSNR={p:.2f}  SSIM={s:.3f}  LPIPS={l:.3f}\n")

    print(f"\nMean PSNR: {mean_psnr:.2f}  Mean SSIM: {mean_ssim:.3f}  Mean LPIPS: {mean_lpips:.3f}")
    return mean_psnr, mean_ssim, mean_lpips


if __name__ == "__main__":
    evaluate_football(
        ply_path="data/pipeline_futbol/output/12%/Prueba/point_cloud.ply",
        source_path="data/pipeline_futbol/escenas/12%",
        run_dir="data/pipeline_futbol/output/12%/Prueba",
    )
