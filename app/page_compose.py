"""
Turn a free-form prompt into full pages of handwriting.

The model generates one text *line* at a time. This module (a) wraps the prompt
into per-line strings the model can render, and (b) composes the resulting line
images onto white page canvases, paginating when a page fills up.

PIL + numpy only -- no torch -- so it is unit-testable without model weights.
"""

import numpy as np
from PIL import Image

# Page layout defaults (pixels). Line images are ~64px tall (see preprocess).
PAGE_WIDTH = 1024
MARGIN_X = 48
MARGIN_TOP = 48
MARGIN_BOTTOM = 48
LINE_HEIGHT = 80          # vertical advance per line (>= line image height)
LINE_IMAGE_HEIGHT = 64    # height each generated line image is scaled to


def _resolve_allowed(allowed: set[str] | None) -> set[str]:
    if allowed is not None:
        return allowed
    # Lazy import: data_loader.dataset pulls in torch, which we avoid at module load.
    from data_loader.dataset import LETTERS

    return set(LETTERS)


def wrap_text(
    text: str, max_chars: int = 48, allowed: set[str] | None = None
) -> list[str]:
    """
    Split ``text`` into lines of at most ``max_chars`` characters.

    - Characters outside the model's charset are dropped.
    - Explicit newlines in the input are honored as line breaks.
    - Greedy word wrapping; words longer than ``max_chars`` are hard-split.
    """
    allowed_set = _resolve_allowed(allowed)
    lines: list[str] = []

    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        # Keep only renderable characters (preserve internal spacing between words).
        cleaned = "".join(c for c in raw_line if c in allowed_set)
        words = cleaned.split()
        if not words:
            lines.append("")  # preserve blank lines from the prompt
            continue

        current = ""
        for word in words:
            # Hard-split any word that cannot fit on a line by itself.
            while len(word) > max_chars:
                if current:
                    lines.append(current)
                    current = ""
                lines.append(word[:max_chars])
                word = word[max_chars:]

            if not current:
                current = word
            elif len(current) + 1 + len(word) <= max_chars:
                current += " " + word
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)

    return lines


def trim_to_first_occurrence(
    img: Image.Image,
    n_original_chars: int,
    n_padded_chars: int,
    *,
    ink_threshold: int = 200,
    search_frac: float = 0.12,
) -> Image.Image:
    """
    Crop a generated line image down to just the *first* occurrence of the text.

    The model renders every line at a fixed width, so short text is padded by
    repeating the phrase (see ``generate.pad_text``). This removes the repeated
    copies by cutting at a blank column in the inter-word gap right after the
    first copy -- far cleaner than a character-fraction crop, which lands
    mid-glyph and leaks a partial repeat (e.g. "Multiple lines M").

    The search window is asymmetric: ``search_frac`` of the width to the LEFT of
    the expected boundary, but only ~1/6 of that to the RIGHT, so the rightmost
    blank found is the gap after the first copy and never inside the second.

    Args:
        img: line image (any mode; converted to "L").
        n_original_chars: length of the user's text.
        n_padded_chars: length of the padded text actually rendered.
        ink_threshold: pixels darker than this (0 = black) count as ink.
        search_frac: backward half-width of the column search window (fraction).

    Returns:
        Cropped PIL image (mode "L"). Returned unchanged when no padding was added.
    """
    gray = img.convert("L")
    if n_padded_chars <= 0 or n_original_chars >= n_padded_chars:
        return gray

    w, h = gray.size
    if w <= 1:
        return gray

    frac = n_original_chars / n_padded_chars
    target_x = int(round(w * frac))

    ink_per_col = (np.asarray(gray) < ink_threshold).sum(axis=0)  # [w]
    back = max(8, int(round(w * search_frac)))  # search this far left of target
    fwd = max(4, back // 6)                     # small forward slack for the gap
    lo = max(1, target_x - back)
    hi = min(w, target_x + fwd + 1)

    cols = np.arange(lo, hi)
    if cols.size == 0:
        return gray.crop((0, 0, max(1, target_x), h))

    seg = ink_per_col[lo:hi]
    blanks = cols[seg == 0]
    if blanks.size:
        # Rightmost blank in the window = the inter-copy gap (the trailing
        # space after the first copy renders just past target_x).
        cut = int(blanks[-1])
    else:
        # No fully-blank column in range; cut at the least-inky one.
        cut = int(cols[np.argmin(seg)])

    cut = max(1, min(w, cut))
    return gray.crop((0, 0, cut, h))


def _scale_line(img: Image.Image, height: int) -> Image.Image:
    """Scale a line image to a fixed height, preserving aspect ratio."""
    if img.height == height:
        return img
    new_w = max(1, round(img.width * height / img.height))
    return img.resize((new_w, height), Image.LANCZOS)


def _trim_trailing_blank(img: Image.Image, ink_threshold: int = 200,
                          keep: int = 8) -> Image.Image:
    """Crop blank columns off the right edge, keeping a small margin."""
    arr = np.asarray(img.convert("L"))
    ink_cols = np.where((arr < ink_threshold).any(axis=0))[0]
    if ink_cols.size == 0:
        return img
    cut = min(img.width, int(ink_cols[-1]) + 1 + keep)
    if cut >= img.width:
        return img
    return img.crop((0, 0, cut, img.height))


def compose_pages(
    line_images: list[Image.Image],
    *,
    page_width: int = PAGE_WIDTH,
    margin_x: int = MARGIN_X,
    margin_top: int = MARGIN_TOP,
    margin_bottom: int = MARGIN_BOTTOM,
    line_height: int = LINE_HEIGHT,
    line_image_height: int = LINE_IMAGE_HEIGHT,
    lines_per_page: int = 24,
) -> list[Image.Image]:
    """
    Paste line images left-aligned onto white page canvases.

    A new page starts every ``lines_per_page`` lines. Returns one PIL image
    (mode "L") per page; returns a single blank page if there are no lines.
    """
    page_height = margin_top + lines_per_page * line_height + margin_bottom
    pages: list[Image.Image] = []

    def _new_page() -> Image.Image:
        return Image.new("L", (page_width, page_height), color=255)

    if not line_images:
        return [_new_page()]

    max_line_width = page_width - 2 * margin_x
    page = _new_page()
    row = 0
    for img in line_images:
        if row == lines_per_page:
            pages.append(page)
            page = _new_page()
            row = 0

        line = _scale_line(img.convert("L"), line_image_height)
        if line.width > max_line_width:
            # Never crop ink: drop trailing blank space first, and if the line
            # is still too wide, scale it down to fit (preserving aspect).
            line = _trim_trailing_blank(line)
            if line.width > max_line_width:
                new_h = max(1, round(line.height * max_line_width / line.width))
                line = line.resize((max_line_width, new_h), Image.LANCZOS)

        y = margin_top + row * line_height
        page.paste(line, (margin_x, y))
        row += 1

    pages.append(page)
    return pages
