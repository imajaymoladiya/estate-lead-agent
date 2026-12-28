"""Wrong settings must stop the bot with a clear message. No network is used."""
import dataclasses

import httpx
import pytest

from estate_lead_agent.agents.llm import ConfigError, check_access, check_backup, create_models
from estate_lead_agent.config import load_settings


def settings(provider="groq", model="good-model", key="k", base_url=None):
    return dataclasses.replace(load_settings(), llm_provider=provider, llm_model=model, llm_api_key=key,
                               llm_base_url=base_url, llm_fallback_model=None, backup_provider=None)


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


def with_backup(**changes):
    return dataclasses.replace(settings(), backup_provider="gemini", backup_model="gemini-x", backup_api_key="g",
                               **changes)


def test_backup_provider_comes_last_and_uses_its_own_key():
    models = create_models(with_backup())
    assert [type(m).__name__ for m in models] == ["ChatGroq"] * 3 + ["ChatGoogleGenerativeAI"]
    assert models[-1].google_api_key.get_secret_value() == "g"
    assert models[0].groq_api_key.get_secret_value() == "k"
    assert [m.max_retries for m in models] == [0, 0, 0, 3]  # Gemini counts the first attempt too


def test_gemini_main_with_two_groq_backups():
    models = create_models(dataclasses.replace(settings("gemini", "gemini-x"), backup_provider="groq",
                                               backup_model="model-a, model-b", backup_api_key="g"))
    assert [type(m).__name__ for m in models] == ["ChatGoogleGenerativeAI", "ChatGroq", "ChatGroq"]
    assert [m.model_name for m in models[1:]] == ["model-a", "model-b"]
    assert models[1].groq_api_key.get_secret_value() == "g"
    assert [m.max_retries for m in models] == [1, 0, 2]  # Gemini gives up after one try, so Groq answers quickly


def test_none_turns_every_fallback_off():
    assert len(create_models(with_backup(llm_fallback_model="none"))) == 1


def test_a_wrong_backup_key_is_reported_but_does_not_stop_the_bot(provider_replies, caplog):
    provider_replies(400, {"error": {"message": "API key not valid."}})
    check_backup(with_backup())
    assert "backup provider will not work" in caplog.text
