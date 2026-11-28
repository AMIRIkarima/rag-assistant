"""Central logging configuration for the RAG assistant."""

import logging
import os
import sys


def setup_logging() -> None:
    """Configure the root logger from the LOG_LEVEL environment variable.

    Logs go to stderr so they do not mix with program output.
    Default level is INFO; use LOG_LEVEL=DEBUG for detailed traces.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "httpcore2",
        "chromadb",
        "sentence_transformers",
        "huggingface_hub",
        "urllib3",
        "filelock",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)
