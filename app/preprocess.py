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


def combine_style_arrays(
    arrays: list[np.ndarray], gap: int = 24, max_width: int = 1024
) -> np.ndarray:
    """
    Concatenate same-height grayscale style images horizontally into one wide
    reference, separated by white gaps and cropped to ``max_width``.

    Multiple samples give the style encoder more letterform coverage in a
    single pass. Horizontal concatenation is in-distribution: the training
    loader builds style references the same way (IAMDataset._concat_short_img),
    and wider references condition better (see CRITICAL_WIDTH in generate.py).

    Widest samples go first so coverage is maximized before the width cap.

    Raises ValueError if no usable arrays are given or heights differ.
    """
    arrays = [a for a in arrays if a is not None and a.size > 0]
    if not arrays:
        raise ValueError("No style images to combine.")
    heights = {a.shape[0] for a in arrays}
    if len(heights) != 1:
        raise ValueError(f"Style images must share a height, got {sorted(heights)}.")

    h = arrays[0].shape[0]
    ordered = sorted(arrays, key=lambda a: a.shape[1], reverse=True)
    gap_col = np.full((h, gap), 255, dtype=ordered[0].dtype)

    pieces: list[np.ndarray] = []
    for i, a in enumerate(ordered):
        if i:
            pieces.append(gap_col)
        pieces.append(a)
    combined = np.concatenate(pieces, axis=1)
    return combined[:, :max_width]
