"""Unit tests for prompt wrapping, page composition, and sample preprocessing.

These cover the pure-Python logic and require no model weights.
"""

import cv2
import numpy as np
from PIL import Image

from app.page_compose import compose_pages, wrap_text
from app.preprocess import TARGET_HEIGHT, preprocess_style_image

# A small allowed charset for deterministic tests (mirrors the real LETTERS subset).
ALLOWED = set(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,")


# --- wrap_text -------------------------------------------------------------

def test_wrap_respects_char_budget():
    text = "the quick brown fox jumps over the lazy dog again and again"
    lines = wrap_text(text, max_chars=20, allowed=ALLOWED)
    assert lines
    assert all(len(line) <= 20 for line in lines)
    # Round-trips the words (ignoring where breaks fall).
    assert " ".join(lines).split() == text.split()


def test_wrap_filters_disallowed_chars():
    lines = wrap_text("héllo wörld 123!", max_chars=40, allowed=ALLOWED)
    joined = "".join(lines)
    assert all(c in ALLOWED for c in joined)
    assert "hllo" in joined  # accented chars dropped, letters kept


def test_wrap_hard_splits_long_word():
    word = "a" * 50
    lines = wrap_text(word, max_chars=10, allowed=ALLOWED)
    assert all(len(line) <= 10 for line in lines)
    assert "".join(lines) == word


def test_wrap_preserves_blank_lines():
    lines = wrap_text("first\n\nsecond", max_chars=40, allowed=ALLOWED)
    assert lines == ["first", "", "second"]


# --- compose_pages ---------------------------------------------------------

def _line_img(width=300, height=64):
    return Image.new("L", (width, height), color=200)


def test_compose_single_page_dimensions():
    pages = compose_pages([_line_img() for _ in range(3)], lines_per_page=24)
    assert len(pages) == 1
    page = pages[0]
    assert page.mode == "L"
    assert page.width == 1024
    # White background present (corner pixel is the page color).
    assert page.getpixel((0, 0)) == 255


def test_compose_paginates():
    pages = compose_pages([_line_img() for _ in range(50)], lines_per_page=24)
    assert len(pages) == 3  # 24 + 24 + 2


def test_compose_empty_returns_blank_page():
    pages = compose_pages([], lines_per_page=24)
    assert len(pages) == 1
    assert pages[0].getpixel((10, 10)) == 255


# --- preprocess_style_image ------------------------------------------------

def _encode(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def test_preprocess_height_and_aspect():
    src = np.random.randint(0, 256, (120, 480), dtype=np.uint8)
    out = preprocess_style_image(_encode(src))
    assert out.mode == "L"
    assert out.height == TARGET_HEIGHT
    expected_w = round(480 * TARGET_HEIGHT / 120)
    assert abs(out.width - expected_w) <= 1


def test_preprocess_keeps_continuous_grayscale():
    # The style encoder was trained on continuous IAM grayscale; binarizing
    # the style input destroys style transfer. Output must NOT be binary.
    src = np.full((100, 400), 230, dtype=np.uint8)
    src[40:60, 50:350] = 20
    # Soft anti-aliased edges (gray midtones) like a real scan.
    src[38:40, 50:350] = 120
    src[60:62, 50:350] = 120
    out = np.array(preprocess_style_image(_encode(src)))
    assert len(np.unique(out)) > 2, "preprocess must preserve gray midtones"
    # Background (light) dominates.
    assert (out > 128).mean() > 0.5


def test_preprocess_inverts_dark_background():
    # Light text on a mostly-dark photo should be flipped to a light background.
    src = np.full((100, 400), 20, dtype=np.uint8)
    src[40:60, 50:350] = 230
    out = np.array(preprocess_style_image(_encode(src)))
    assert (out > 128).mean() > 0.5


def test_preprocess_rejects_garbage():
    try:
        preprocess_style_image(b"not an image")
    except ValueError:
        return
    raise AssertionError("expected ValueError for undecodable bytes")
