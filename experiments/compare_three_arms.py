"""Evaluate three basketball variants trained at the 12% level (single run each)
on the ground truth cameras: plain gaussian-splatting, masked players, and
masked players with the DA3 depth prior.
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src", "basketball"))
from evaluate_basketball import evaluate_basketball

ARMS = {
    "1_gs_puro": "data/pipeline_baloncesto/gs_puro/12%/Prueba/point_cloud.ply",
    "2_mascaras": "data/pipeline_baloncesto/output_arm2/12%/Prueba/point_cloud.ply",
    "3_mascaras_dav3": "data/pipeline_baloncesto/output/12%/Prueba/point_cloud.ply",
}

for name, ply_path in ARMS.items():
    print(f"\n{'='*40}\n{name}\n{'='*40}")
    evaluate_basketball(
        ply_path=ply_path,
        source_path="data/pipeline_baloncesto/escenas/12%",
        raw_rgb_dir="data/raw/Basket_Dataset/atc_3/rgb",
        frame=200,
        run_dir=f"data/pipeline_baloncesto/comparacion_arms/{name}",
    )
