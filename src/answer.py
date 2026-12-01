"""Generate cited answers with Mistral from the retrieved excerpts."""

import logging
import os
import time

from dotenv import load_dotenv
from mistralai.client import Mistral

from src.config import LLM_MODEL
from src.retrieve import retrieve

logger = logging.getLogger(__name__)

load_dotenv()  # reads .env
llm = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

REFUSAL = "I cannot answer this question based on the provided excerpts."
SYSTEM = (
    "Answer using only the provided excerpts. Do not use outside knowledge. "
    "Cite every factual claim with the matching [n] reference. "
    f"If the excerpts do not contain enough information to answer, respond exactly: {REFUSAL}"
)


def generate(system: str, user: str) -> str:
    """Call the Mistral chat model, retrying up to 3 times on failure.

    The wait between attempts grows (2 s, then 4 s) to cope with free-tier
    rate limits.

    Args:
        system: The system prompt.
        user: The user prompt (excerpts and question).

    Returns:
        The text of the model reply.

    Raises:
        Exception: The error of the last attempt, if all 3 fail.
    """
    for attempt in range(3):
        try:
            logger.debug(
                "Calling %s (attempt %d/3, prompt %d chars)", LLM_MODEL, attempt + 1, len(user)
            )
            resp = llm.chat.complete(
                model=LLM_MODEL,
                max_tokens=800,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            return resp.choices[0].message.content
        except Exception:  # rate limit on the free tier
            if attempt == 2:
                logger.exception("Mistral call failed after 3 attempts")
                raise
            delay = 2 * (attempt + 1)
            logger.warning(
                "Mistral call failed (attempt %d/3), retrying in %ds", attempt + 1, delay
            )
            time.sleep(delay)


def answer(q):
    """Answer a question using only the retrieved excerpts.

    Args:
        q: The question.

    Returns:
        A dict with `answer` (text citing excerpts as [n]) and `sources`
        (one dict per excerpt with `ref`, `source`, `title` and `page`).
    """
    logger.info("Answering question (%d chars)", len(q))
    hits = retrieve(q)
    logger.debug("Retrieved %d excerpts: %s", len(hits), [m["source"] for _, m in hits])
    context = "\n\n".join(
        f"[{i + 1}] ({m['source']}, p.{m['page']})\n{d}" for i, (d, m) in enumerate(hits)
    )
    text = generate(SYSTEM, f"Excerpts:\n{context}\n\nQuestion: {q}")
    if text.strip() == REFUSAL:
        logger.warning("Model refused: excerpts did not contain enough information")
    sources = [{"ref": i + 1, **metadata} for i, (_, metadata) in enumerate(hits)]
    return {"answer": text, "sources": sources}
