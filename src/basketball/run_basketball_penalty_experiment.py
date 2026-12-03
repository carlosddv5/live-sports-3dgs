"""Masked players trained with train_masked.py, which adds an opacity penalty
outside the player masks to remove floaters. Same levels, repetitions and time
budget as run_basketball_experiment.py, so the results are comparable.

Runs that already have a metricas.txt are skipped.

Output: data/pipeline_baloncesto/mascara_penalizada/<level>/prueba<N>/
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
from train_players import train_players
from evaluate_basketball import evaluate_basketball

CAMERAS_PATH = "data/raw/Basket_Dataset/atc_3/cameras/cameras.txt"
IMAGES_PATH = "data/raw/Basket_Dataset/atc_3/cameras/images.txt"
RAW_RGB_DIR = "data/raw/Basket_Dataset/atc_3/rgb"
FRAME = 200
CSV_PATH = "data/raw/Basket_Dataset/atc_3/muestreo_camaras_basket_atc3.csv"
BACKGROUND_PLY = "data/congelado/basket/output/point_cloud.ply"
TRAIN_MASKED_PY = "gaussian-splatting/train_masked.py"

LEVELS = ["12%", "35%", "100%"]
REPETITIONS = [1, 2, 3]
TIME_BUDGET = 1200  # seconds, same as the main comparison


def run_basketball_penalty_experiment():
    for level in LEVELS:
        source_path = f"data/pipeline_baloncesto/escenas/{level}"
        for rep in REPETITIONS:
            run_dir = f"data/pipeline_baloncesto/mascara_penalizada/{level}/prueba{rep}"
            ply_path = os.path.join(run_dir, "point_cloud.ply")
            if os.path.exists(os.path.join(run_dir, "metricas.txt")):
                print(f"mascara_penalizada {level} run {rep}: already done, skipping")
                continue
            print(f"\n{'='*40}\nmascara_penalizada {level} run {rep}\n{'='*40}")
            if not os.path.exists(ply_path):
                train_players(
                    CAMERAS_PATH, IMAGES_PATH, RAW_RGB_DIR, FRAME, CSV_PATH, level,
                    source_path, TIME_BUDGET, ply_path, BACKGROUND_PLY,
                    train_py=TRAIN_MASKED_PY,
                )
            evaluate_basketball(ply_path, source_path, RAW_RGB_DIR, FRAME, run_dir)

    print("\nOpacity penalty experiment finished.")


if __name__ == "__main__":
    run_basketball_penalty_experiment()
