"""All configuration comes from environment variables (or a .env file)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str | None
    llm_fallback_model: str | None  # comma-separated; "none" turns all fallbacks off
    backup_provider: str | None  # a second provider, used when every model above fails
    backup_model: str | None  # comma-separated, tried in order
    backup_api_key: str
    embedding_provider: str
    embedding_model: str
    embedding_api_key: str
    faq_min_score: float
    price_input_per_m: float
    price_output_per_m: float
    data_dir: Path
    var_dir: Path


def load_settings() -> Settings:
    # Searches this project first, then its parent folders. Real env vars win.
    load_dotenv(ROOT / ".env" if (ROOT / ".env").exists() else find_dotenv())
    env = os.environ.get
    return Settings(
        llm_provider=env("LLM_PROVIDER", "gemini").strip().lower(),
        llm_model=env("LLM_MODEL", "gemini-3.5-flash-lite").strip(),
        llm_api_key=env("LLM_API_KEY", "").strip(),
        llm_base_url=env("LLM_BASE_URL") or None,
        llm_fallback_model=env("LLM_FALLBACK_MODEL") or None,
        backup_provider=env("BACKUP_LLM_PROVIDER", "").strip().lower() or None,
        backup_model=env("BACKUP_LLM_MODEL", "").strip() or None,
        backup_api_key=env("BACKUP_LLM_API_KEY", "").strip(),
        embedding_provider=env("EMBEDDING_PROVIDER", "local").strip().lower(),
        embedding_model=env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip(),
        embedding_api_key=env("EMBEDDING_API_KEY", "").strip(),
        faq_min_score=float(env("FAQ_MIN_SCORE") or 0.15),
        price_input_per_m=float(env("LLM_PRICE_INPUT_PER_M") or 0),
        price_output_per_m=float(env("LLM_PRICE_OUTPUT_PER_M") or 0),
        data_dir=Path(env("DATA_DIR") or ROOT / "data"),
        var_dir=Path(env("VAR_DIR") or ROOT / "var"),
    )
