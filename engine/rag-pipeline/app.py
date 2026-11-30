import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import rag_npy

# To run: uvicorn app:app --host 0.0.0.0 --port 8000

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

app = FastAPI( 
   title="CyberDoc Expansion Search", 
   version="1.0.0" 
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


pipeline = rag_npy.load_pipeline()  # loads the index and models once, at startup
lock = threading.Lock()  # the models can't safely handle two requests at once

@app.get("/")
async def root():
    return {"message": "Welcome to the CyberDoc Expansion Search API!", "ui": "/ui"}


@app.get("/health")
async def health():
    # The pipeline is built at import time, so a served request means it is ready.
    return {"status": "ok"}


@app.get("/v1/models")
async def models():
    """OpenAI-style listing of the local models this server runs."""
    return {
        "object": "list",
        "data": [
            {"id": rag_npy.MODEL_NAME, "object": "model", "owned_by": "local"},
            {"id": rag_npy.EMBEDDING_MODEL, "object": "model", "owned_by": "local"},
            {"id": rag_npy.RERANKER_MODEL, "object": "model", "owned_by": "local"},
        ],
    }


@app.get("/ui", include_in_schema=False)
def ui():
    """Serve the lightweight search frontend from the same origin as /search."""
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/search")
def search(query: str):
    try:
        with lock:
            results = rag_npy.search_exploits(query, *pipeline)
    except SystemExit as exc:  # rag_npy raises this when no retrieved doc is found in the corpus
        raise HTTPException(status_code=404, detail=str(exc))

    return {
        "results": [
            {
                "rank": i,
                "exploit_id": r["exploit_id"],
                "file": r["path"],
                "explanation": r["explanation"],
            }
            for i, r in enumerate(results, start=1)
        ]
    }