"""Creates chat models for the configured provider."""
import dataclasses
import logging

import httpx
from langchain_core.language_models import BaseChatModel

from ..config import Settings

log = logging.getLogger(__name__)

# Providers that speak the OpenAI API at a different address.
_OPENAI_COMPATIBLE = {
    "openai": None,
    "openrouter": "https://openrouter.ai/api/v1",
    "cerebras": "https://api.cerebras.ai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "ollama": "http://localhost:11434/v1",
}
# Groq's free quota is counted per model, so fallbacks also give extra capacity.
_DEFAULT_FALLBACKS = {"groq": "openai/gpt-oss-20b,qwen/qwen3.8-27b"}
_TIMEOUT_SECONDS = 20
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"


class ConfigError(ValueError):
    """A setting in .env is missing or wrong. The message is safe to show as it is."""


def _create(settings: Settings, model: str, max_retries: int) -> BaseChatModel:
    provider, key = settings.llm_provider, settings.llm_api_key
    if not key and provider != "ollama":
        raise ConfigError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    common = {"model": model, "api_key": key or "ollama", "timeout": _TIMEOUT_SECONDS,
              "max_retries": max_retries}
    if provider == "groq":
        from langchain_groq import ChatGroq

        reasoning = {}
        if "gpt-oss" in model:
            reasoning = {"reasoning_effort": "low"}
        elif "qwen3" in model:
            reasoning = {"reasoning_format": "hidden"}
        return ChatGroq(temperature=0, base_url=settings.llm_base_url, **reasoning, **common)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Its max_retries counts every attempt, including the first one.
        return ChatGoogleGenerativeAI(**{**common, "max_retries": max_retries + 1})
    if provider in _OPENAI_COMPATIBLE:
        from langchain_openai import ChatOpenAI

        # OpenAI's reasoning models reject a custom temperature, so it is left at the default there.
        extra = {} if provider == "openai" else {"temperature": 0}
        return ChatOpenAI(base_url=settings.llm_base_url or _OPENAI_COMPATIBLE[provider], **extra, **common)
    raise ConfigError(f"Unknown LLM_PROVIDER '{provider}'")


def _names(models: str | None) -> list[str]:
    """Split a comma-separated list of model names."""
    return [name.strip() for name in (models or "").split(",") if name.strip() not in ("", "none")]


def _backups(settings: Settings) -> list[Settings]:
    """The same settings pointed at each model of the second provider, if one is configured."""
    if settings.llm_fallback_model == "none" or not settings.backup_provider:
        return []
    return [dataclasses.replace(settings, llm_provider=settings.backup_provider, llm_model=name,
                                llm_api_key=settings.backup_api_key, llm_base_url=None, backup_provider=None)
            for name in _names(settings.backup_model)]


def create_models(settings: Settings) -> list[BaseChatModel]:
    """The main model, its fallbacks, then the second provider: tried in order after an error or rate limit."""
    fallbacks = settings.llm_fallback_model or _DEFAULT_FALLBACKS.get(settings.llm_provider, "")
    names = [settings.llm_model, *_names(fallbacks)]
    chain = [(settings, name) for name in dict.fromkeys(names)]
    chain += [(backup, backup.llm_model) for backup in _backups(settings)]
    # Switching model is faster than waiting, so only the last one retries.
    last = len(chain) - 1
    return [_create(source, name, max_retries=2 if i == last else 0) for i, (source, name) in enumerate(chain)]


def check_access(settings: Settings) -> None:
    """Fail at startup if the key or model name is wrong, instead of quietly using the backup rules.

    Reads the provider's model list, which uses no LLM quota. A network problem only logs a
    warning, because the bot can still run on its fallbacks.
    """
    provider, model, key = settings.llm_provider, settings.llm_model, settings.llm_api_key
    if provider == "gemini":
        url, headers = f"{_GEMINI_URL}/models/{model.removeprefix('models/')}", {"x-goog-api-key": key}
    else:
        default = {"groq": "https://api.groq.com/openai/v1", "openai": "https://api.openai.com/v1"}
        base = settings.llm_base_url or default.get(provider) or _OPENAI_COMPATIBLE[provider]
        if provider == "groq" and settings.llm_base_url:
            base = f"{base.rstrip('/')}/openai/v1"
        url, headers = f"{base.rstrip('/')}/models", {"Authorization": f"Bearer {key}"}
    try:
        response = httpx.get(url, headers=headers, timeout=10)
        if provider == "openrouter" and response.is_success:  # its model list is public, so check the key as well
            key_check = httpx.get(url.removesuffix("models") + "key", headers=headers, timeout=10)
            response = key_check if key_check.status_code == 401 else response
    except httpx.HTTPError as error:
        log.warning("Could not reach %s to check the settings: %s", provider, type(error).__name__)
        return

    if response.status_code == 401 or (provider == "gemini" and "API key not valid" in response.text):
        raise ConfigError(f"{provider} rejected LLM_API_KEY. Check the key and LLM_PROVIDER in .env.")
    missing = ConfigError(f"{provider} has no model named '{model}' for this key. Check LLM_MODEL in .env.")
    if provider == "gemini" and response.status_code == 404:
        raise missing
    if not response.is_success:
        log.warning("Could not check the settings with %s: HTTP %s", provider, response.status_code)
        return
    if provider != "gemini" and not settings.llm_base_url:
        names = {m.get("id") for m in response.json().get("data") or []}
        if names and not names & {model, f"{model}:latest"}:
            raise missing


def check_backup(settings: Settings) -> None:
    """A wrong backup setting is reported, but doesn't stop a bot whose main model works."""
    for backup in _backups(settings):
        try:
            check_access(backup)
        except ConfigError as error:
            log.error("The backup provider will not work (BACKUP_LLM_... in .env): %s", error)
