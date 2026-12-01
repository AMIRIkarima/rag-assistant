# Tutorial: Ask Questions About Scientific Papers

This tutorial shows how to install the project, build a local paper index, and ask
questions through the FastAPI service.

## 1. Install the project

From the repository root, install Python dependencies and the project:

```powershell
uv sync
```

The default `uv` environment includes the dependencies needed for indexing,
retrieval, answer generation, and the API.

## 2. Download and index papers

Download up to 25 papers about gravitational-wave detection from arXiv:

```powershell
uv run python -m src.ingest --download --max-results 25
```

The command saves PDFs under `data/pdfs/`, paper metadata under
`data/papers.json`, and the vector index under `chroma_db/`.

To index PDFs you already downloaded, place them in `data/pdfs/` and run:

```powershell
uv run python -m src.ingest
```

## 3. Configure Mistral

Set a Mistral API key in the current PowerShell session:

```powershell
$env:MISTRAL_API_KEY = "your-api-key"
```

You can also put `MISTRAL_API_KEY=your-api-key` in a local `.env` file.

## 4. Start the API

```powershell
uv run uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.
Alternatively, request an answer directly:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/ask?q=What did LIGO detect?"
```

The JSON response contains a generated answer and the source excerpts used to
support it.

## 5. Evaluate retrieval

Add questions and expected arXiv IDs to `eval/questions.jsonl`, then run:

```powershell
uv run python -m eval.run_eval
```

The evaluation reports hit@k and MRR for the configured values of k.
