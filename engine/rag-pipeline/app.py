import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

import rag_npy

# To run: uvicorn app:app --host 0.0.0.0 --port 8000

app = FastAPI( 
   title="CyberDoc Expansion Search", 
   version="1.0.0" 
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


pipeline = rag_npy.load_pipeline()  # loads the index and models once, at startup
lock = threading.Lock()  # the models can't safely handle two requests at once

FRONTEND_PATH = Path(__file__).resolve().parent / "frontend.html"
app.mount("/static", StaticFiles(directory=Path(__file__).resolve().parent / "static"), name="static")  # footer logo


@app.get("/")
def root():
    return FileResponse(FRONTEND_PATH, media_type="text/html")

@app.get("/health")
def health():
    return {"status": "ok"}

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
                "score": r.get("score"),
                "keywords": r.get("keywords", []),
                "download_url": f"/download/{r['exploit_id']}",
            }
            for i, r in enumerate(results, start=1)
        ]
    }

@app.get("/download/{exploit_id}")
def download(exploit_id: str):
    """The exploit's original document (preprocessing header removed), as an attachment."""
    path = rag_npy.find_doc_by_id(exploit_id)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Exploit {exploit_id} not found")
    text = rag_npy.read_text(path)
    content = rag_npy.extract_original(text)
    return Response(
        content=text if content is None else content,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )
