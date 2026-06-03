"""
Application settings, loaded from environment variables (with sensible defaults).

Model assets (checkpoint, VAE, Unifont glyphs) are NOT shipped with the repo. The
app runs fine without them; only the generation endpoint requires them, and it
reports clearly which paths are missing.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root (one level above this file's package directory).
REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Web / auth ---
    SECRET_KEY: str = "dev-secret-change-me"
    DB_URL: str = "sqlite:///./app.db"
    UPLOAD_DIR: str = "uploads"

    # --- Model assets (paths on disk; relative paths resolve against REPO_ROOT) ---
    CFG_PATH: str = "configs/iam.yml"
    CHECKPOINT_PATH: str = ""          # e.g. checkpoints/checkpoint_epoch_0099.pt
    VAE_PATH: str = "runwayml/stable-diffusion-v1-5"
    UNIFONT_PATH: str = "files/unifont.pickle"
    DEVICE: str = "auto"

    # --- Generation / page layout ---
    SAMPLING_TIMESTEPS: int = 50
    ETA: float = 0.0
    MAX_LINE_CHARS: int = 48
    LINES_PER_PAGE: int = 24
    # Max candidates sampled per line. Candidates are generated in small
    # diffusion batches and OCR-ranked; sampling STOPS EARLY as soon as one
    # scores <= OCR_GOOD_ENOUGH, so this is a cap, not a fixed cost (most
    # lines finish after the first chunk). 1 = off (no OCR model loaded).
    BEST_OF_N: int = 10
    # Candidates per diffusion batch when escalating toward BEST_OF_N.
    BEST_OF_CHUNK: int = 3
    # Normalized edit distance at which a candidate is accepted immediately.
    OCR_GOOD_ENOUGH: float = 0.05
    # HuggingFace model used to rank candidates.
    OCR_MODEL: str = "microsoft/trocr-base-handwritten"

    def resolve(self, path: str) -> Path:
        """Resolve a (possibly relative) configured path against the repo root."""
        p = Path(path)
        return p if p.is_absolute() else (REPO_ROOT / p)

    @property
    def upload_path(self) -> Path:
        return self.resolve(self.UPLOAD_DIR)


@lru_cache
def get_settings() -> Settings:
    return Settings()
