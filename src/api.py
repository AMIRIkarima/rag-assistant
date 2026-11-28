import logging

from fastapi import FastAPI, HTTPException, Query

from src.answer import answer
from src.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Scientific Paper RAG Assistant")


@app.get("/ask")
def ask(q: str = Query(min_length=1, description="Question about the indexed papers")) -> dict:
    try:
        return answer(q)
    except RuntimeError as error:
        logger.error("Cannot answer question, returning 503: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
