"""Run gaussian-splatting's make_depth_scale.py for the three football scenes.
Writes depth_params.json into each escenas/<level>/sparse/0/.
"""
import subprocess

MAKE_DEPTH_SCALE = "gaussian-splatting/utils/make_depth_scale.py"
SCENES_ROOT = "data/pipeline_futbol/escenas"
DEPTH_MAPS_ROOT = "data/pipeline_futbol/depth_maps"

for level in ["12%", "35%", "100%"]:
    print(f"--- {level} ---")
    subprocess.run([
        "python", MAKE_DEPTH_SCALE,
        "--base_dir", f"{SCENES_ROOT}/{level}",
        "--depths_dir", f"{DEPTH_MAPS_ROOT}/{level}",
        "--model_type", "txt",
    ], check=True)
