"""
Turn a free-form prompt into full pages of handwriting.

The model generates one text *line* at a time. This module (a) wraps the prompt
into per-line strings the model can render, and (b) composes the resulting line
images onto white page canvases, paginating when a page fills up.

Pure Python + PIL only -- no torch -- so it is unit-testable without model weights.
"""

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


def _scale_line(img: Image.Image, height: int) -> Image.Image:
    """Scale a line image to a fixed height, preserving aspect ratio."""
    if img.height == height:
        return img
    new_w = max(1, round(img.width * height / img.height))
    return img.resize((new_w, height), Image.LANCZOS)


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
            line = line.crop((0, 0, max_line_width, line.height))

        y = margin_top + row * line_height
        page.paste(line, (margin_x, y))
        row += 1

    pages.append(page)
    return pages
