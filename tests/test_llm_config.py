"""Wrong settings must stop the bot with a clear message. No network is used."""
import dataclasses

import httpx
import pytest

from estate_lead_agent.agents.llm import ConfigError, check_access, create_models
from estate_lead_agent.config import load_settings


def settings(provider="groq", model="good-model", key="k", base_url=None):
    return dataclasses.replace(load_settings(), llm_provider=provider, llm_model=model, llm_api_key=key,
                               llm_base_url=base_url)


@pytest.fixture
def provider_replies(monkeypatch):
    def set_reply(status=200, body=None, error=None):
        def get(url, **kwargs):
            if error:
                raise error
            return httpx.Response(status, json=body or {}, request=httpx.Request("GET", url))
        monkeypatch.setattr(httpx, "get", get)
    return set_reply


MODELS = {"data": [{"id": "good-model"}, {"id": "llama3:latest"}]}


@pytest.mark.parametrize("provider", ["groq", "openai", "mistral", "openrouter"])
def test_rejected_key(provider_replies, provider):
    provider_replies(401)
    with pytest.raises(ConfigError, match="rejected LLM_API_KEY"):
        check_access(settings(provider))


def test_rejected_gemini_key(provider_replies):
    provider_replies(400, {"error": {"message": "API key not valid. Please pass a valid API key."}})
    with pytest.raises(ConfigError, match="rejected LLM_API_KEY"):
        check_access(settings("gemini"))


def test_unknown_model(provider_replies):
    provider_replies(200, MODELS)
    with pytest.raises(ConfigError, match="no model named 'typo'"):
        check_access(settings(model="typo"))
    provider_replies(404)
    with pytest.raises(ConfigError, match="no model named 'typo'"):
        check_access(settings("gemini", "typo"))


def test_good_settings(provider_replies):
    provider_replies(200, MODELS)
    check_access(settings())
    check_access(settings("ollama", "llama3"))
    check_access(settings(model="private-model", base_url="https://proxy.example"))  # custom lists may be partial


@pytest.mark.parametrize("reply", [{"status": 429}, {"status": 500}, {"status": 403},
                                   {"error": httpx.ConnectError("offline")}])
def test_temporary_problems_do_not_stop_the_bot(provider_replies, reply):
    provider_replies(**reply)
    check_access(settings())


def test_missing_key_and_unknown_provider():
    with pytest.raises(ConfigError, match="LLM_API_KEY is not set"):
        create_models(settings(key=""))
    with pytest.raises(ConfigError, match="Unknown LLM_PROVIDER"):
        create_models(settings("acme"))
