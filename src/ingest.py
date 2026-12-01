"""Download arXiv papers, split them into chunks and index them in ChromaDB."""

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL,
    PAPER_METADATA_PATH,
    PDF_DIR,
)
from src.logging_config import setup_logging

logger = logging.getLogger(__name__)


def chunk_text(
    text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[str]:
    """Split text into overlapping chunks of at most `size` characters.

    Consecutive chunks share `overlap` characters so a sentence cut at a
    boundary still appears whole in one of them. Blank chunks are dropped.

    Args:
        text: The text to split.
        size: Maximum chunk length in characters. Must be positive.
        overlap: Characters shared by consecutive chunks. Must be
            non-negative and smaller than `size`.

    Returns:
        The non-blank chunks, in order.

    Raises:
        ValueError: If `size` or `overlap` is invalid.
    """
    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Chunk overlap must be non-negative and smaller than the chunk size.")
    step = size - overlap
    return [
        text[start : start + size]
        for start in range(0, len(text), step)
        if text[start : start + size].strip()
    ]


def _arxiv_source_id(value: str) -> str:
    """Return the arXiv ID without the URL prefix and the version suffix (v2, v3...)."""
    return re.sub(r"v\d+$", "", value.removeprefix("https://arxiv.org/abs/"))


def _download_pdf(url: str, output_path: Path) -> None:
    """Download the PDF at `url` and write it to `output_path`."""
    request = Request(url, headers={"User-Agent": "scientific-paper-rag/1.0"})
    with urlopen(request, timeout=60) as response:
        output_path.write_bytes(response.read())


def download_papers(
    max_results: int = 25, query: str = "gravitational waves LIGO detection"
) -> int:
    """Download papers from arXiv and save their titles and IDs.

    PDFs go to `PDF_DIR` and the metadata to `PAPER_METADATA_PATH`. A paper
    whose download fails is logged and skipped.

    Args:
        max_results: Maximum number of papers to fetch. Must be positive.
        query: arXiv search query.

    Returns:
        The number of papers downloaded.

    Raises:
        ValueError: If `max_results` is not positive, or a result has no PDF URL.
    """
    if max_results <= 0:
        raise ValueError("max_results must be greater than zero.")

    import arxiv

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, dict[str, str]] = {}
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    logger.info("Searching arXiv for %r (max %d results)", query, max_results)
    for paper in client.results(search):
        short_id = paper.get_short_id()
        if not paper.pdf_url:
            raise ValueError(f"arXiv result {short_id} has no PDF URL.")
        filename = f"{re.sub(r'[\\/]', '_', short_id)}.pdf"
        try:
            _download_pdf(paper.pdf_url, PDF_DIR / filename)
        except OSError:
            logger.exception("Download failed for %s, skipping", short_id)
            continue
        logger.debug("Downloaded %s as %s", short_id, filename)
        metadata[filename] = {
            "source": _arxiv_source_id(short_id),
            "title": paper.title,
        }

    PAPER_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    PAPER_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Downloaded %d papers, metadata saved to %s", len(metadata), PAPER_METADATA_PATH)
    return len(metadata)


def _load_metadata() -> dict[str, dict[str, str]]:
    """Load the `papers.json` metadata (filename -> source ID and title), or {} if absent."""
    if not PAPER_METADATA_PATH.exists():
        return {}
    with PAPER_METADATA_PATH.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected a JSON object in {PAPER_METADATA_PATH}.")
    return metadata


def ingest_papers(
    pdf_dir: Path = PDF_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """Extract, chunk, embed and index every PDF in `pdf_dir`.

    The text is extracted page by page. Chunks shorter than 200 characters
    are discarded. The rest are embedded and upserted into the ChromaDB
    collection, so running it twice does not create duplicates.

    Args:
        pdf_dir: Folder containing the PDF files.
        chunk_size: Chunk length in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        The number of chunks indexed.

    Raises:
        FileNotFoundError: If `pdf_dir` has no PDF file.
        ValueError: If no usable text could be extracted.
    """
    import chromadb
    import fitz
    from sentence_transformers import SentenceTransformer

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        logger.error("No PDF files found in %s", pdf_dir)
        raise FileNotFoundError(
            f"No PDF files found in {pdf_dir}. Add PDFs or run with --download."
        )

    logger.info("Found %d PDFs in %s, loading model %s", len(pdfs), pdf_dir, EMBEDDING_MODEL)
    model = SentenceTransformer(EMBEDDING_MODEL)
    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    paper_metadata = _load_metadata()
    indexed = 0

    for pdf_path in pdfs:
        file_metadata: dict[str, Any] = paper_metadata.get(pdf_path.name, {})
        source = str(file_metadata.get("source", _arxiv_source_id(pdf_path.stem)))
        title = str(file_metadata.get("title", pdf_path.stem))
        pdf_chunks = 0
        with fitz.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                chunks = [
                    chunk
                    for chunk in chunk_text(page.get_text(), chunk_size, chunk_overlap)
                    if len(chunk.strip()) >= 200
                ]
                if not chunks:
                    logger.debug("%s p.%d: no usable text, skipped", pdf_path.name, page_number)
                    continue

                ids = [f"{pdf_path.stem}_p{page_number}_{index}" for index in range(len(chunks))]
                metadatas = [
                    {"source": source, "title": title, "page": page_number} for _ in chunks
                ]
                embeddings = model.encode(chunks).tolist()
                collection.upsert(
                    ids=ids,
                    documents=chunks,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
                indexed += len(chunks)
                pdf_chunks += len(chunks)

        if pdf_chunks == 0:
            logger.warning("%s produced no chunks (scanned or image-only PDF?)", pdf_path.name)
        else:
            logger.info("Indexed %s: %d chunks", pdf_path.name, pdf_chunks)

    if indexed == 0:
        logger.error("No chunks extracted from any PDF in %s", pdf_dir)
        raise ValueError(
            f"No text chunks of at least 200 characters were extracted from PDFs in {pdf_dir}."
        )
    logger.info("Indexing finished: %d chunks from %d PDFs", indexed, len(pdfs))
    return indexed


def main() -> None:
    """Command-line entry point: optionally download papers, then index them."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Download arXiv papers and index local PDFs.")
    parser.add_argument(
        "--download", action="store_true", help="Download relevant papers from arXiv first."
    )
    parser.add_argument("--max-results", type=int, default=25)
    parser.add_argument("--query", default="gravitational waves LIGO detection")
    args = parser.parse_args()

    if args.download:
        print(f"Downloaded {download_papers(args.max_results, args.query)} papers.")
    print(f"Indexed {ingest_papers()} text chunks.")


if __name__ == "__main__":
    main()
