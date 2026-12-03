"""Evaluate a trained basketball model (.ply) on the 5% ground truth cameras of
the test play (atc_3).

The ground truth images are first copied to a flat folder, because BASKET
stores them as rgb/cam_XXXX/<frame>.png and the scene loader expects flat names.

Input:  model .ply, scene folder (with sparse/0/test.txt), raw rgb folder, frame
Output: <run_dir>/metricas.txt (mean and per-view PSNR, SSIM, LPIPS) and
        <run_dir>/figuras/<view>_render.png. Returns (PSNR, SSIM, LPIPS) means.
"""
import os
import sys
import shutil
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "gaussian-splatting"))

import torch
import lpips as lpips_lib
from torchvision.utils import save_image

from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.loss_utils import ssim
from utils.image_utils import psnr

_lpips_model = None


def _get_lpips_model():
    global _lpips_model
    if _lpips_model is None:
        _lpips_model = lpips_lib.LPIPS(net="vgg").cuda()
    return _lpips_model


def flatten_ground_truth_images(raw_rgb_dir, frame, gt_names, output_dir):
    """gt_names: names as listed in test.txt (e.g. '0005.png').
    Copies raw_rgb_dir/cam_0005/<frame>.png to output_dir/0005.png."""
    os.makedirs(output_dir, exist_ok=True)
    for name in gt_names:
        cam_id = int(os.path.splitext(name)[0])
        src = os.path.join(raw_rgb_dir, f"cam_{cam_id:04d}", f"{frame}.png")
        dst = os.path.join(output_dir, name)
        shutil.copy(src, dst)


def evaluate_basketball(ply_path, source_path, raw_rgb_dir, frame, run_dir):
    figures_dir = os.path.join(run_dir, "figuras")
    os.makedirs(figures_dir, exist_ok=True)

    with open(os.path.join(source_path, "sparse", "0", "test.txt")) as f:
        gt_names = [line.strip() for line in f if line.strip()]

    gt_flat_dir = os.path.join(source_path, "ground_truth_flat")
    flatten_ground_truth_images(raw_rgb_dir, frame, gt_names, gt_flat_dir)
    images_rel = os.path.relpath(gt_flat_dir, start=source_path)

    parser_args = type("Args", (), {
        "resolution": -1, "data_device": "cuda", "train_test_exp": False,
    })()
    # With eval=False every camera in images.txt is returned as a train camera,
    # so the ground truth cameras are selected by name below.
    scene_info = sceneLoadTypeCallbacks["Colmap"](
        os.path.abspath(source_path), images_rel, "", False, False
    )
    from utils.camera_utils import cameraList_from_camInfos
    gt_set = set(gt_names)
    gt_cam_infos = [c for c in scene_info.train_cameras if os.path.basename(c.image_path) in gt_set]
    cameras = cameraList_from_camInfos(gt_cam_infos, 1.0, parser_args, False, True)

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

    for camera in cameras:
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
    evaluate_basketball(
        ply_path="data/pipeline_baloncesto/output/12%/Prueba/point_cloud.ply",
        source_path="data/pipeline_baloncesto/escenas/12%",
        raw_rgb_dir="data/raw/Basket_Dataset/atc_3/rgb",
        frame=200,
        run_dir="data/pipeline_baloncesto/output/12%/Prueba",
    )
