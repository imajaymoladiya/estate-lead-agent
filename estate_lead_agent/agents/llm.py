"""Creates chat models for the configured provider."""
from langchain_core.language_models import BaseChatModel

from ..config import Settings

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


def _create(settings: Settings, model: str, max_retries: int) -> BaseChatModel:
    provider, key = settings.llm_provider, settings.llm_api_key
    if not key and provider != "ollama":
        raise ValueError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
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

        return ChatGoogleGenerativeAI(**common)
    if provider in _OPENAI_COMPATIBLE:
        from langchain_openai import ChatOpenAI

        # OpenAI's reasoning models reject a custom temperature, so it is left at the default there.
        extra = {} if provider == "openai" else {"temperature": 0}
        return ChatOpenAI(base_url=settings.llm_base_url or _OPENAI_COMPATIBLE[provider], **extra, **common)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'")


def create_models(settings: Settings) -> list[BaseChatModel]:
    """The main model, then the fallbacks, tried in order after an error or rate limit."""
    fallbacks = settings.llm_fallback_model or _DEFAULT_FALLBACKS.get(settings.llm_provider, "")
    names = [settings.llm_model, *(n.strip() for n in fallbacks.split(",") if n.strip() not in ("", "none"))]
    names = list(dict.fromkeys(names))
    # Switching model is faster than waiting, so only the last one retries.
    return [_create(settings, name, max_retries=2 if name == names[-1] else 0) for name in names]
