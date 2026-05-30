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

from PIL import Image

from app.config import Settings
from app.page_compose import compose_pages, wrap_text

logger = logging.getLogger(__name__)

WRITER_NUMS = 496  # matches generate.py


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
        """Generate one handwritten line image (PIL mode 'L') for ``text``."""
        import torchvision
        from generate import crop_to_original_width, pad_text

        torch = self._torch
        s = self.settings

        padded = pad_text(text)
        content = self._get_content(padded).to(self._device)

        h_lat = style_tensor.shape[2] // 8
        w_lat = self._fixed_len // 8
        x = torch.randn(1, 4, h_lat, w_lat, device=self._device)

        sampled = self._diffusion.ddim_sample(
            self._unet, self._vae, 1, x, style_tensor, content,
            sampling_timesteps=s.SAMPLING_TIMESTEPS, eta=s.ETA,
        )
        img = torchvision.transforms.ToPILImage()(sampled[0]).convert("L")
        return crop_to_original_width(img, text, padded)

    def generate_page(
        self, prompt: str, style_path: str | Path, out_dir: str | Path
    ) -> list[Path]:
        """
        Generate full pages for ``prompt`` in the style of ``style_path``.

        Saves one PNG per page under ``out_dir`` and returns their paths.
        """
        self.load()
        from generate import load_style_image

        s = self.settings
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        style_tensor = load_style_image(str(style_path)).unsqueeze(0).to(self._device)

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


# --- Module-level singleton -------------------------------------------------

_engine: HandwritingEngine | None = None


def get_engine(settings: Settings) -> HandwritingEngine:
    global _engine
    if _engine is None:
        _engine = HandwritingEngine(settings)
    return _engine
