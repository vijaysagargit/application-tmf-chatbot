"""Application configuration loaded from the app-local ``.env`` file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parents[1]


def _env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _resolve_path(value: str, default: str) -> Path:
    path = Path(value or default)
    if not path.is_absolute():
        path = APP_ROOT / path
    return path.resolve()


@dataclass
class Settings:
    """Runtime settings for the TMF630 chatbot."""

    app_name: str = "application-tmf-chatbot"
    base_dir: Path = field(default_factory=lambda: APP_ROOT)

    docs_dir: Path = field(default_factory=lambda: APP_ROOT / "data" / "docs")
    chroma_dir: Path = field(default_factory=lambda: APP_ROOT / "data" / "chroma")
    collection_name: str = "tmf630_chunks"

    kimi_base_url: str = ""
    kimi_api_key: str = ""
    kimi_model: str = "corp-chat-std"
    kimi_embedding_model: str = "corp-embed-v1"

    top_k: int = 5
    chunk_size: int = 1200
    chunk_overlap: int = 150
    ocr_min_text_chars: int = 30
    ocr_dpi: int = 300
    ocr_min_confidence: float = 0.5
    embedding_batch_size: int = 16
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1200
    request_timeout: float = 120.0
    app_port: int = 8010

    @property
    def kimi_configured(self) -> bool:
        return bool(
            self.kimi_base_url
            and self.kimi_api_key
            and self.kimi_embedding_model
        )

    def ensure_directories(self) -> None:
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Load settings from ``application-tmf-chatbot/.env``.

    Existing process environment variables take precedence over the file so
    tests and CI can override values without editing ``.env``.
    """

    env_path = APP_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    base_url = _env_str("KIMI_BASE_URL") or _env_str("KIMI_API_BASE")
    api_key = _env_str("KIMI_API_KEY")
    model = _env_str("KIMI_MODEL", "corp-chat-std")
    embedding_model = _env_str("KIMI_EMBEDDING_MODEL", "corp-embed-v1")

    settings = Settings(
        docs_dir=_resolve_path(_env_str("DOCS_DIR"), "data/docs"),
        chroma_dir=_resolve_path(_env_str("CHROMA_DIR"), "data/chroma"),
        collection_name=_env_str("COLLECTION_NAME", "tmf630_chunks"),
        kimi_base_url=base_url,
        kimi_api_key=api_key,
        kimi_model=model,
        kimi_embedding_model=embedding_model,
        top_k=_env_int("TOP_K", 5),
        chunk_size=_env_int("CHUNK_SIZE", 1200),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
        ocr_min_text_chars=_env_int("OCR_MIN_TEXT_CHARS", 30),
        ocr_dpi=_env_int("OCR_DPI", 300),
        ocr_min_confidence=_env_float("OCR_MIN_CONFIDENCE", 0.5),
        embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 16),
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.2),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 1200),
        request_timeout=_env_float("REQUEST_TIMEOUT", 120.0),
        app_port=_env_int("APP_PORT", 8010),
    )
    settings.ensure_directories()
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings for the current process."""

    return load_settings()


def reset_settings_cache() -> None:
    """Clear the settings cache (used by tests)."""

    get_settings.cache_clear()
