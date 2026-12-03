"""Run Depth Anything 3 (multi-view, pose-conditioned) on a set of cameras.

Input:  image paths plus their COLMAP extrinsics (N,4,4) and intrinsics (N,3,3)
Output: the DA3 prediction object (prediction.depth is an [N,H,W] depth array)
"""
import numpy as np


def run_dav3(image_paths, extrinsics, intrinsics, output_path=None, model_name="depth-anything/DA3-SMALL"):
    """The known COLMAP poses are passed to DA3 instead of letting it estimate
    them, so the predicted depth is consistent with the training cameras.

    output_path: optional .npz dump for inspection. The pipeline does not use
    it and keeps the prediction in memory to save time.
    """
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(model_name).to("cuda")
    prediction = model.inference(
        image=image_paths,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        align_to_input_ext_scale=True,  # keep the input poses and their scale
    )

    if output_path is not None:
        np.savez(output_path, depth=prediction.depth, conf=prediction.conf,
                  image_paths=image_paths)

    return prediction
