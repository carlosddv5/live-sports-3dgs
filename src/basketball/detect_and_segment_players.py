"""Detect and segment players and ball in one image.

Detection: YOLO26n with SAHI sliced inference (players are small in wide shots).
Segmentation: SAM2.1 Tiny, prompted with each detected box.

Input:  image path
Output: binary mask saved in the BASKET colour convention (background black,
        players white) so mask_to_alpha.py works unchanged. Also returned as a
        boolean array.
"""
import numpy as np
import cv2

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

YOLO_MODEL_PATH = "models/yolo26n.pt"
SAM2_CHECKPOINT = "sam2/checkpoints/sam2.1_hiera_tiny.pt"
# SAM2 loads its config through hydra, which expects a path relative to the
# sam2 package, not a filesystem path.
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

_yolo_model = None
_sam2_predictor = None


def _get_models():
    """Load both models once and reuse them for every image."""
    global _yolo_model, _sam2_predictor
    if _yolo_model is None:
        _yolo_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=YOLO_MODEL_PATH,
            confidence_threshold=0.3,
            device="cuda",
        )
    if _sam2_predictor is None:
        sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device="cuda")
        _sam2_predictor = SAM2ImagePredictor(sam2_model)
    return _yolo_model, _sam2_predictor


RELEVANT_CLASSES = {"person", "sports ball"}


def detect_and_segment_players(image_path, output_mask_path, slice_size=512):
    yolo_model, sam2_predictor = _get_models()
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    result = get_sliced_prediction(
        image_path, yolo_model,
        slice_height=slice_size, slice_width=slice_size,
        overlap_height_ratio=0.2, overlap_width_ratio=0.2,
    )
    boxes = [
        p.bbox.to_xyxy() for p in result.object_prediction_list
        if p.category.name in RELEVANT_CLASSES
    ]

    mask = np.zeros(image.shape[:2], dtype=bool)
    if boxes:
        sam2_predictor.set_image(image_rgb)
        for box in boxes:
            player_mask, scores, _ = sam2_predictor.predict(box=np.array(box), multimask_output=False)
            mask |= player_mask[0].astype(bool)

    mask_rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    mask_rgb[mask] = (255, 255, 255)  # any non-black colour counts as player in mask_to_alpha
    cv2.imwrite(output_mask_path, mask_rgb)
    return mask
