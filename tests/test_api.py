import pytest
from fastapi.testclient import TestClient

from apps import api


@pytest.fixture
def client(chat):
    api._recent.clear()
    api.app.state.service = chat.service  # skips the lifespan, which would need an API key
    return TestClient(api.app)


def test_chat_over_http(client):
    session = client.post("/sessions").json()
    assert "How may I help you?" in session["reply"]
    url = f"/sessions/{session['session_id']}/messages"
    assert client.post(url, json={"message": "Hello"}).json()["reply"] == "Can I get your name?"
    assert client.post(url, json={"message": ""}).status_code == 422
    assert client.delete(f"/sessions/{session['session_id']}").status_code == 204
    assert client.post(url, json={"message": "Hello"}).status_code == 404


def test_rate_limit(client):
    codes = [client.post("/sessions").status_code for _ in range(api.REQUESTS_PER_MINUTE + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {200}
