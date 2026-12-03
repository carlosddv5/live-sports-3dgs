"""Run player detection and segmentation on one BASKET image and save the mask
for visual inspection.
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src", "basketball"))
from detect_and_segment_players import detect_and_segment_players

detect_and_segment_players(
    "data/raw/Basket_Dataset/atc_3/rgb/cam_0000/200.png",
    "data/congelado/basket/prueba_mascara.png",
)
print("Done, check data/congelado/basket/prueba_mascara.png")
