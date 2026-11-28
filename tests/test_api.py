from fastapi.testclient import TestClient
from src import api as api_module

client = TestClient(api_module.app)


def test_ask_returns_the_answer(monkeypatch):
    payload = {"answer": "42 [1]", "sources": [{"ref": 1, "source": "x", "page": 1}]}
    monkeypatch.setattr(api_module, "answer", lambda q: payload)
    response = client.get("/ask", params={"q": "question"})
    assert response.status_code == 200
    assert response.json() == payload


def test_ask_returns_503_when_the_index_is_unavailable(monkeypatch):
    def broken(q):
        raise RuntimeError("The paper collection is empty.")

    monkeypatch.setattr(api_module, "answer", broken)
    response = client.get("/ask", params={"q": "question"})
    assert response.status_code == 503
    assert "empty" in response.json()["detail"]


def test_ask_requires_a_non_empty_question():
    assert client.get("/ask").status_code == 422
    assert client.get("/ask", params={"q": ""}).status_code == 422
