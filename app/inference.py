"""
HandwritingEngine: a lazy-loading wrapper around the existing DiffBrush inference
code (generate.py + models/ + data_loader/) that turns a prompt + a style image
into full pages of handwriting.

The model and its assets (checkpoint, VAE, Unifont glyphs) are heavy and not part
of the repo, so torch/diffusers are imported only inside load(). If an asset is
missing, load() raises EngineUnavailable with a message naming what to provide;
the rest of the app stays usable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image

from app.config import Settings
from app.page_compose import compose_pages, trim_to_first_occurrence, wrap_text

logger = logging.getLogger(__name__)

WRITER_NUMS = 496  # matches generate.py


def _norm_text(s: str) -> str:
    """Normalize text for OCR comparison: lowercase, alnum+spaces, collapsed."""
    cleaned = "".join(c if (c.isalnum() or c.isspace()) else " " for c in s.lower())
    return " ".join(cleaned.split())


def _levenshtein(a: str, b: str) -> int:
    """Edit distance via the classic two-row DP (lines are <= ~61 chars)."""
    if a == b:
        return 0
    if not a or not b:
        return len(a) + len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + (ca != cb),  # substitution
            ))
        prev = cur
    return prev[-1]


def _binarize_line(img: Image.Image) -> Image.Image:
    """
    Clean up a VAE-decoded line image with Otsu binarization.

    NOTE: this is applied to the generated OUTPUT only -- never to the style
    input (see app/preprocess.py for why binarizing the input is harmful).
    The VAE decode leaves soft gray midtones and faint background patches;
    binarizing yields crisp black-on-white ink.
    """
    arr = np.array(img.convert("L"))
    _, binary = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # If the background came out black (inverted), flip it.
    if (binary == 0).mean() > 0.5:
        binary = cv2.bitwise_not(binary)
    return Image.fromarray(binary, mode="L")


class EngineUnavailable(RuntimeError):
    """Raised when model assets required for generation are not available."""


class HandwritingEngine:
    """Loads the model once (lazily) and generates pages of handwriting."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = Lock()
        self._loaded = False
        # Populated on load():
        self._torch = None
        self._unet = None
        self._vae = None
        self._diffusion = None
        self._device = None
        self._con_symbols = None
        self._letter2index = None
        self._letters = None
        self._fixed_len = None
        # TrOCR ranker for best-of-N (lazy; only loaded when BEST_OF_N > 1)
        self._ocr_processor = None
        self._ocr_model = None
        self._ocr_failed = False

    # ------------------------------------------------------------------
    # Asset checks + loading
    # ------------------------------------------------------------------

    def missing_assets(self) -> list[str]:
        """Return human-readable descriptions of any missing required assets."""
        s = self.settings
        missing: list[str] = []
        if not s.CHECKPOINT_PATH:
            missing.append("CHECKPOINT_PATH (path to a trained UNet .pt checkpoint)")
        elif not s.resolve(s.CHECKPOINT_PATH).exists():
            missing.append(f"CHECKPOINT_PATH file not found: {s.CHECKPOINT_PATH}")
        if not s.resolve(s.UNIFONT_PATH).exists():
            missing.append(f"UNIFONT_PATH file not found: {s.UNIFONT_PATH}")
        if not s.resolve(s.CFG_PATH).exists():
            missing.append(f"CFG_PATH file not found: {s.CFG_PATH}")
        return missing

    @property
    def available(self) -> bool:
        return not self.missing_assets()

    def load(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return

            missing = self.missing_assets()
            if missing:
                raise EngineUnavailable(
                    "Generation is not configured. Missing/invalid assets:\n  - "
                    + "\n  - ".join(missing)
                )
            self._do_load()
            self._loaded = True

    def _do_load(self) -> None:
        import pickle

        import torch
        from diffusers import AutoencoderKL

        from data_loader.dataset import (
            FIXED_LEN,
            LETTERS,
            get_content_from_label,
        )
        from generate import _remap_checkpoint_keys
        from models.diffusion import Diffusion
        from models.unet import UNetModel
        from utils.config import assert_and_infer_cfg, cfg, cfg_from_file
        from utils.helpers import get_device

        s = self.settings
        self._torch = torch
        self._get_content_from_label = get_content_from_label
        self._letters = LETTERS
        self._letter2index = {c: i for i, c in enumerate(LETTERS)}
        self._fixed_len = FIXED_LEN

        cfg_from_file(str(s.resolve(s.CFG_PATH)))
        try:
            assert_and_infer_cfg()
        except Exception:  # already locked on a previous load; harmless
            pass

        device = get_device(s.DEVICE)
        logger.info("HandwritingEngine device: %s", device)

        unet = UNetModel(
            in_channels=cfg.MODEL.IN_CHANNELS,
            model_channels=cfg.MODEL.EMB_DIM,
            out_channels=cfg.MODEL.OUT_CHANNELS,
            num_res_blocks=cfg.MODEL.NUM_RES_BLOCKS,
            attention_resolutions=(1, 1),
            channel_mult=(1, 1),
            num_heads=cfg.MODEL.NUM_HEADS,
            context_dim=cfg.MODEL.EMB_DIM,
            nb_classes=WRITER_NUMS,
        ).to(device)

        ckpt = torch.load(str(s.resolve(s.CHECKPOINT_PATH)), map_location=device)
        state = ckpt.get("unet", ckpt) if isinstance(ckpt, dict) else ckpt
        state = _remap_checkpoint_keys(state)
        missing, unexpected = unet.load_state_dict(state, strict=False)
        if missing:
            logger.warning("Checkpoint missing keys: %s", missing)
        unet.eval()

        vae_path = s.VAE_PATH
        vae_kwargs = {} if Path(vae_path).is_dir() else {"subfolder": "vae"}
        vae = AutoencoderKL.from_pretrained(vae_path, **vae_kwargs).to(device)
        vae.requires_grad_(False)
        vae.eval()

        # Content glyphs (Unifont) -> stacked tensor, honoring configured path.
        with open(s.resolve(s.UNIFONT_PATH), "rb") as f:
            symbols = pickle.load(f)
        import numpy as np

        sym_map = {sym["idx"][0]: sym["mat"].astype(np.float32) for sym in symbols}
        contents = [torch.from_numpy(sym_map[ord(c)]).float() for c in LETTERS]
        contents.append(torch.zeros_like(contents[0]))  # PAD
        self._con_symbols = torch.stack(contents)

        self._unet = unet
        self._vae = vae
        self._diffusion = Diffusion(noise_steps=1000, device=device)
        self._device = device

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _get_content(self, label: str):
        return self._get_content_from_label(
            label, self._letter2index, self._con_symbols
        )

    def generate_line(self, text: str, style_tensor) -> Image.Image:
        """
        Generate one handwritten line image (PIL mode 'L') for ``text``.

        Adaptive best-of-N: candidates are sampled in diffusion batches of
        BEST_OF_CHUNK and OCR-ranked; as soon as one scores <= OCR_GOOD_ENOUGH
        (normalized edit distance to ``text``), it is returned immediately.
        Easy lines therefore cost one small chunk; only hard lines escalate
        toward the BEST_OF_N cap. This is the inference-time analogue of the
        paper's training-time content discriminators.
        """
        from generate import pad_text

        s = self.settings
        n_cap = max(1, int(s.BEST_OF_N))
        chunk = max(1, min(int(s.BEST_OF_CHUNK), n_cap))

        stripped = text.strip()
        padded = pad_text(stripped)
        content = self._get_content(padded).to(self._device)   # [1, T, 16, 16]

        if n_cap == 1:
            return self._sample_candidates(1, style_tensor, content,
                                           stripped, padded)[0]

        want = _norm_text(stripped)
        best_img, best_score = None, float("inf")
        drawn = 0
        while drawn < n_cap:
            k = min(chunk, n_cap - drawn)
            candidates = self._sample_candidates(k, style_tensor, content,
                                                 stripped, padded)
            drawn += k

            texts = self._ocr_texts(candidates, target_chars=len(stripped))
            if texts is None:           # ranking unavailable -> first sample
                return best_img if best_img is not None else candidates[0]

            scores = [
                _levenshtein(want, _norm_text(got)) / max(1, len(want))
                for got in texts
            ]
            i = min(range(len(scores)), key=scores.__getitem__)
            if scores[i] < best_score:
                best_img, best_score = candidates[i], scores[i]

            logger.info(
                "best-of %r: drawn=%d/%d chunk_scores=%s best=%.2f",
                stripped[:30], drawn, n_cap,
                [f"{x:.2f}" for x in scores], best_score,
            )
            if best_score <= s.OCR_GOOD_ENOUGH:
                break

        return best_img

    def _sample_candidates(self, n: int, style_tensor, content,
                           stripped: str, padded: str) -> list:
        """Sample n line images in one diffusion batch; trim + binarize each."""
        import torchvision

        torch = self._torch
        s = self.settings

        h_lat = style_tensor.shape[2] // 8
        w_lat = self._fixed_len // 8
        x = torch.randn(n, 4, h_lat, w_lat, device=self._device)
        styles = style_tensor.repeat(n, 1, 1, 1)
        contents = content.repeat(n, 1, 1, 1)

        sampled = self._diffusion.ddim_sample(
            self._unet, self._vae, n, x, styles, contents,
            sampling_timesteps=s.SAMPLING_TIMESTEPS, eta=s.ETA,
        )

        to_pil = torchvision.transforms.ToPILImage()
        out = []
        for i in range(n):
            img = to_pil(sampled[i]).convert("L")
            img = trim_to_first_occurrence(img, len(stripped), len(padded))
            out.append(_binarize_line(img))
        return out

    def _ocr_texts(self, images: list, target_chars: int = 96) -> list | None:
        """Transcribe candidate line images with TrOCR. None if unavailable."""
        if self._ocr_failed:
            return None
        try:
            if self._ocr_model is None:
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel
                name = self.settings.OCR_MODEL
                logger.info("Loading TrOCR ranker (%s)...", name)
                self._ocr_processor = TrOCRProcessor.from_pretrained(name)
                self._ocr_model = (
                    VisionEncoderDecoderModel.from_pretrained(name)
                    .to(self._device)
                    .eval()
                )
            pixel = self._ocr_processor(
                images=[im.convert("RGB") for im in images], return_tensors="pt"
            ).pixel_values.to(self._device)
            # Autoregressive decoding is per-token; don't let it run far past
            # the target's length (~3 chars/token, plus slack).
            max_tokens = max(16, target_chars // 2)
            with self._torch.no_grad():
                ids = self._ocr_model.generate(pixel, max_new_tokens=max_tokens)
            return self._ocr_processor.batch_decode(ids, skip_special_tokens=True)
        except Exception:  # noqa: BLE001 -- ranking is best-effort by design
            logger.exception("TrOCR ranking unavailable; using first candidate")
            self._ocr_failed = True
            return None

    def generate_page(
        self,
        prompt: str,
        style_path: str | Path | list[str | Path],
        out_dir: str | Path,
    ) -> list[Path]:
        """
        Generate full pages for ``prompt`` in the style of ``style_path``.

        ``style_path`` may be a single image or a list of images from the same
        writer; multiple images are concatenated horizontally (widest first,
        capped at the model's reference width) so the style encoder sees more
        of the writer's letterforms in one pass.

        Saves one PNG per page under ``out_dir`` and returns their paths.
        """
        self.load()

        s = self.settings
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        style_tensor = self._load_style_tensor(style_path)

        lines = wrap_text(
            prompt, max_chars=s.MAX_LINE_CHARS, allowed=set(self._letters)
        )

        line_images: list[Image.Image] = []
        with self._torch.no_grad():
            for line in lines:
                if not line.strip():
                    # Blank line -> small spacer image to preserve paragraph gaps.
                    line_images.append(Image.new("L", (1, 64), color=255))
                    continue
                line_images.append(self.generate_line(line, style_tensor))

        pages = compose_pages(line_images, lines_per_page=s.LINES_PER_PAGE)

        paths: list[Path] = []
        for i, page in enumerate(pages):
            p = out_dir / f"page_{i + 1:02d}.png"
            page.save(p)
            paths.append(p)
        return paths

    def _load_style_tensor(self, style_path: str | Path | list[str | Path]):
        """Load one or more style images into a [1, 1, 64, W] tensor."""
        from generate import load_style_image

        from app.preprocess import TARGET_HEIGHT, combine_style_arrays

        paths = (
            [style_path]
            if isinstance(style_path, (str, Path))
            else list(style_path)
        )
        if len(paths) == 1:
            return load_style_image(str(paths[0])).unsqueeze(0).to(self._device)

        arrays = []
        for p in paths:
            img = cv2.imread(str(p), flags=0)
            if img is None:
                logger.warning("Skipping unreadable style image: %s", p)
                continue
            h, w = img.shape[:2]
            if h != TARGET_HEIGHT:  # defensive; uploads are already 64-tall
                new_w = max(1, round(w * TARGET_HEIGHT / h))
                img = cv2.resize(img, (new_w, TARGET_HEIGHT),
                                 interpolation=cv2.INTER_AREA)
            arrays.append(img)

        combined = combine_style_arrays(arrays, max_width=self._fixed_len)
        logger.info("Combined %d style samples -> %dpx-wide reference",
                    len(arrays), combined.shape[1])
        tensor = self._torch.from_numpy(
            combined.astype("float32") / 255.0
        ).unsqueeze(0).unsqueeze(0)
        return tensor.to(self._device)


# --- Module-level singleton -------------------------------------------------

_engine: HandwritingEngine | None = None


def get_engine(settings: Settings) -> HandwritingEngine:
    global _engine
    if _engine is None:
        _engine = HandwritingEngine(settings)
    return _engine
