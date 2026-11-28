import logging
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _collection():
    logger.debug("Opening Chroma collection %s in %s", COLLECTION_NAME, CHROMA_DIR)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


@lru_cache(maxsize=1)
def _embedding_model() -> SentenceTransformer:
    logger.info("Loading embedding model %s (first query only)", EMBEDDING_MODEL)
    return SentenceTransformer(EMBEDDING_MODEL)


def retrieve(question: str, k: int = 5) -> list[tuple[str, dict]]:
    if not question.strip():
        raise ValueError("Question must not be empty.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    collection = _collection()
    if collection.count() == 0:
        logger.error("Chroma collection %s is empty", COLLECTION_NAME)
        raise RuntimeError(
            "The paper collection is empty. Index papers with `python -m src.ingest` first."
        )

    query_embedding = _embedding_model().encode(question).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    logger.debug(
        "Retrieved %d/%d chunks, distances: %s",
        len(documents),
        k,
        [round(d, 3) for d in results["distances"][0]],
    )
    return list(zip(documents, metadatas, strict=True))
