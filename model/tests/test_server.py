import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setenv("PIVLEY_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("PIVLEY_API_KEY", "secret")
    import server

    with TestClient(server.app) as c:
        yield c


AUTH = {"Authorization": "Bearer secret"}
BODY = {"model": "pivley", "messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "Hi"}]}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["context_length"] == 64


def test_requires_the_key(client):
    assert client.post("/v1/chat/completions", json=BODY).status_code == 401
    assert client.post("/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_complete_reply(client):
    r = client.post("/v1/chat/completions", json={**BODY, "max_tokens": 5}, headers=AUTH)
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["finish_reason"] in ("stop", "length")
    assert data["usage"]["completion_tokens"] <= 5


def test_streamed_reply(client):
    with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True, "max_completion_tokens": 16000},
                       headers=AUTH) as r:
        assert r.status_code == 200
        lines = [line for line in r.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)


def test_rejects_bad_requests(client):
    for body in ({}, {"messages": []}, {"messages": [{"role": "assistant", "content": "x"}]},
                 {"messages": [{"role": "user", "content": "x"}], "temperature": "hot"}):
        assert client.post("/v1/chat/completions", json=body, headers=AUTH).status_code == 400


def test_reports_a_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("PIVLEY_MODEL_DIR", str(tmp_path))
    import server

    with TestClient(server.app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/v1/chat/completions", json=BODY).status_code == 503
