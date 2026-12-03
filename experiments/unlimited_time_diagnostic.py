"""Diagnostic run without a time limit: 100% of the cameras, a fixed 30,000
iterations, one run per arm (plain gaussian-splatting and masked players).

Not part of the fixed-budget comparison. It checks whether the blur and
needle-like artefacts come from the short time budget or from limited camera
coverage.
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src", "basketball"))
from train_plain_gs_basketball import train_plain_gs_basketball
from train_players import train_players
from evaluate_basketball import evaluate_basketball

CAMERAS_PATH = "data/raw/Basket_Dataset/atc_3/cameras/cameras.txt"
IMAGES_PATH = "data/raw/Basket_Dataset/atc_3/cameras/images.txt"
RAW_RGB_DIR = "data/raw/Basket_Dataset/atc_3/rgb"
FRAME = 200
CSV_PATH = "data/raw/Basket_Dataset/atc_3/muestreo_camaras_basket_atc3.csv"
BACKGROUND_PLY = "data/congelado/basket/output/point_cloud.ply"
SOURCE_PATH = "data/pipeline_baloncesto/escenas/100%"
TIME_BUDGET_UNLIMITED = 999999  # large enough to always reach 30,000 iterations

print("=== Plain gaussian-splatting, 100%, 30,000 iterations, no time limit ===")
ply1 = "data/pipeline_baloncesto/diagnostico/gs_puro_100_30000/point_cloud.ply"
train_plain_gs_basketball(
    CAMERAS_PATH, IMAGES_PATH, RAW_RGB_DIR, FRAME, CSV_PATH, "100%",
    SOURCE_PATH, TIME_BUDGET_UNLIMITED, ply1, iterations=30000,
)
evaluate_basketball(ply1, SOURCE_PATH, RAW_RGB_DIR, FRAME,
                    "data/pipeline_baloncesto/diagnostico/gs_puro_100_30000")

print("\n=== Masked players, 100%, 30,000 iterations, no time limit ===")
ply2 = "data/pipeline_baloncesto/diagnostico/mascaras_100_30000/point_cloud.ply"
train_players(
    CAMERAS_PATH, IMAGES_PATH, RAW_RGB_DIR, FRAME, CSV_PATH, "100%",
    SOURCE_PATH, TIME_BUDGET_UNLIMITED, ply2, BACKGROUND_PLY, iterations=30000,
)
evaluate_basketball(ply2, SOURCE_PATH, RAW_RGB_DIR, FRAME,
                    "data/pipeline_baloncesto/diagnostico/mascaras_100_30000")

print("\nDiagnostic finished.")
