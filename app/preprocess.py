"""
Normalize an uploaded handwriting image to the IAM line-crop convention the model
was trained on: a 64-px-tall, clean black-text-on-white grayscale image, with the
handwriting's aspect ratio preserved (isotropic scale only -> no style distortion).

Mirrors data_loader/dataset.py:IAMDataset._load_style_ref (grayscale, resize to
img_h=64 preserving aspect ratio) and adds Otsu binarization for the "only black
and white" look. Otsu is a per-pixel threshold, so stroke geometry/thickness is
preserved -- only gray midtones are removed (no morphological open/close).
"""

import cv2
import numpy as np
from PIL import Image

# Matches configs/iam.yml TEST.IMG_H and IAMDataset img_h.
TARGET_HEIGHT = 64


def preprocess_style_image(file_bytes: bytes, target_height: int = TARGET_HEIGHT) -> Image.Image:
    """
    Decode arbitrary image bytes and return a model-ready grayscale PIL image
    (mode "L"): binarized black text on a white background, `target_height` tall,
    aspect ratio preserved.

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

    # Otsu binarization -> two pixel values only.
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure a white background (ink is the minority class). If the image came out
    # mostly black, invert so background is white like the IAM crops.
    if (binary == 0).mean() > 0.5:
        binary = cv2.bitwise_not(binary)

    return Image.fromarray(binary, mode="L")
