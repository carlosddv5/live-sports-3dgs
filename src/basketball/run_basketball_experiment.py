"""Main basketball comparison: plain gaussian-splatting vs masked players merged
with the background model, at 12%, 35% and 100% of the cameras, 3 repetitions
each, with the same time budget for both arms.

Runs that already have a metricas.txt are skipped, so the script can be
restarted after an interruption.

Output: data/pipeline_baloncesto/{gs_puro,mascaras}/<level>/prueba<N>/
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
from train_plain_gs_basketball import train_plain_gs_basketball
from train_players import train_players
from evaluate_basketball import evaluate_basketball

CAMERAS_PATH = "data/raw/Basket_Dataset/atc_3/cameras/cameras.txt"
IMAGES_PATH = "data/raw/Basket_Dataset/atc_3/cameras/images.txt"
RAW_RGB_DIR = "data/raw/Basket_Dataset/atc_3/rgb"
FRAME = 200
CSV_PATH = "data/raw/Basket_Dataset/atc_3/muestreo_camaras_basket_atc3.csv"
BACKGROUND_PLY = "data/congelado/basket/output/point_cloud.ply"

LEVELS = ["12%", "35%", "100%"]
REPETITIONS = [1, 2, 3]


def run_basketball_experiment(time_budget):
    for level in LEVELS:
        source_path = f"data/pipeline_baloncesto/escenas/{level}"
        for rep in REPETITIONS:
            # Arm 1: plain gaussian-splatting
            run_dir = f"data/pipeline_baloncesto/gs_puro/{level}/prueba{rep}"
            ply_path = os.path.join(run_dir, "point_cloud.ply")
            if os.path.exists(os.path.join(run_dir, "metricas.txt")):
                print(f"gs_puro {level} run {rep}: already done, skipping")
            else:
                print(f"\n{'='*40}\ngs_puro {level} run {rep}\n{'='*40}")
                if not os.path.exists(ply_path):
                    train_plain_gs_basketball(
                        CAMERAS_PATH, IMAGES_PATH, RAW_RGB_DIR, FRAME, CSV_PATH, level,
                        source_path, time_budget, ply_path,
                    )
                evaluate_basketball(ply_path, source_path, RAW_RGB_DIR, FRAME, run_dir)

            # Arm 2: masked players (YOLO + SAHI + SAM2) merged with the background
            run_dir2 = f"data/pipeline_baloncesto/mascaras/{level}/prueba{rep}"
            ply_path2 = os.path.join(run_dir2, "point_cloud.ply")
            if os.path.exists(os.path.join(run_dir2, "metricas.txt")):
                print(f"mascaras {level} run {rep}: already done, skipping")
            else:
                print(f"\n{'='*40}\nmascaras {level} run {rep}\n{'='*40}")
                if not os.path.exists(ply_path2):
                    train_players(
                        CAMERAS_PATH, IMAGES_PATH, RAW_RGB_DIR, FRAME, CSV_PATH, level,
                        source_path, time_budget, ply_path2, BACKGROUND_PLY,
                    )
                evaluate_basketball(ply_path2, source_path, RAW_RGB_DIR, FRAME, run_dir2)

    print("\nBasketball experiment finished.")


if __name__ == "__main__":
    TIME_BUDGET = 1200  # seconds, same as football
    run_basketball_experiment(TIME_BUDGET)
