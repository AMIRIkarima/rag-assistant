import logging
from types import SimpleNamespace

import pytest
from src import retrieve as retrieve_module


class FakeCollection:
    def __init__(self, count=2, documents=None, metadatas=None):
        self._count = count
        self._documents = documents if documents is not None else ["doc one", "doc two"]
        self._metadatas = metadatas if metadatas is not None else [{"page": 1}, {"page": 2}]

    def count(self):
        return self._count

    def query(self, query_embeddings, n_results):
        return {
            "documents": [self._documents],
            "metadatas": [self._metadatas],
            "distances": [[0.1 * (i + 1) for i in range(len(self._documents))]],
        }


@pytest.fixture
def fake_model(monkeypatch):
    model = SimpleNamespace(encode=lambda q: SimpleNamespace(tolist=lambda: [0.0, 1.0]))
    monkeypatch.setattr(retrieve_module, "_embedding_model", lambda: model)


def use_collection(monkeypatch, collection):
    monkeypatch.setattr(retrieve_module, "_collection", lambda: collection)


def test_returns_documents_paired_with_their_metadata(monkeypatch, fake_model):
    use_collection(monkeypatch, FakeCollection())
    hits = retrieve_module.retrieve("what is LIGO?", k=2)
    assert hits == [("doc one", {"page": 1}), ("doc two", {"page": 2})]


def test_empty_question_is_rejected(monkeypatch, fake_model):
    use_collection(monkeypatch, FakeCollection())
    with pytest.raises(ValueError, match="empty"):
        retrieve_module.retrieve("   ")


def test_non_positive_k_is_rejected(monkeypatch, fake_model):
    use_collection(monkeypatch, FakeCollection())
    with pytest.raises(ValueError, match="greater than zero"):
        retrieve_module.retrieve("question", k=0)


def test_empty_collection_raises_and_logs_an_error(monkeypatch, fake_model, caplog):
    use_collection(monkeypatch, FakeCollection(count=0))
    with (
        caplog.at_level(logging.ERROR, logger="src.retrieve"),
        pytest.raises(RuntimeError, match="empty"),
    ):
        retrieve_module.retrieve("question")
    assert "is empty" in caplog.text


def test_mismatched_result_lengths_are_not_silently_truncated(monkeypatch, fake_model):
    collection = FakeCollection(documents=["a", "b"], metadatas=[{"page": 1}])
    use_collection(monkeypatch, collection)
    with pytest.raises(ValueError):  # zip(strict=True)
        retrieve_module.retrieve("question")
