# RAG Search Service

FastAPI service that serves the search UI at `/` and the search API at `/search`.

The pipeline is split into two processes:

1. **llama.cpp server** (CUDA build) runs the explanation model
   (`saidutta69/LFM2.5-8B-A1B-heretic`, Q4_K_M GGUF) and exposes an
   OpenAI-compatible API on `http://127.0.0.1:8080`.
2. **uvicorn** runs `app.py`, which loads the prebuilt index, the embedding
   model, the BM25 index and the CPU cross-encoder reranker, then calls the
   llama.cpp server for explanations.

## Setup

```bash
cd engine/rag-pipeline
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The prebuilt index (`embeddings.npy`, `chunks.tsv`) must exist in
`engine/indexing/`. If not, you can install them with

```bash
wget https://eggbert.xyz/files/embeddings.npy ../indexing/embeddings.npy
wget https://eggbert.xyz/files/chunks.tsv ../indexing/chunks.tsv
```

Start the server:

```bash
./start_llama_server.sh
```

## Run the API

```bash
.venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Open <http://127.0.0.1:8000/>. If the llama.cpp server is on another
host/port, set `LLAMA_SERVER_URL` (default `http://127.0.0.1:8080`).

## Endpoints

- `GET /` - single-file search UI
- `GET /search?query=...` - returns `{"results": [{rank, exploit_id, file, explanation}]}`
