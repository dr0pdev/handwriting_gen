"""
Normalize an uploaded handwriting image to the IAM line-crop convention the model
was trained on: a 64-px-tall continuous-grayscale image, aspect ratio preserved.

Mirrors data_loader/dataset.py:IAMDataset._load_style_ref exactly:
  - convert to grayscale
  - isotropic resize to img_h=64 (preserves stroke geometry)

Binarization is intentionally NOT applied here. The style encoder was trained on
continuous-valued IAM scans (200+ gray levels) and relies on gray-level gradients
(stroke width, ink pressure, tonal variation) to extract per-writer style
features. Binarizing the style input collapses all of that to two values and
measurably destroys style transfer (verified empirically: a binarized reference
makes the model fall back to a generic default style).
"""

import cv2
import numpy as np
from PIL import Image

# Matches configs/iam.yml TEST.IMG_H and IAMDataset img_h.
TARGET_HEIGHT = 64


def preprocess_style_image(file_bytes: bytes, target_height: int = TARGET_HEIGHT) -> Image.Image:
    """
    Decode arbitrary image bytes and return a model-ready grayscale PIL image
    (mode "L"): continuous grayscale, `target_height` tall, aspect ratio preserved.

    Raises ValueError if the bytes cannot be decoded as an image.
    """
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode image; please upload a valid PNG/JPG.")

    # Isotropic resize to the target height (aspect ratio preserved).
    h, w = img.shape[:2]
    new_w = max(1, round(w * target_height / h))
    img = cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA)

    # Ensure white-background convention (IAM: dark ink on light paper).
    # If the photo is mostly dark (e.g. shot on a dark surface), invert it.
    if img.mean() < 128:
        img = cv2.bitwise_not(img)

    return Image.fromarray(img, mode="L")
