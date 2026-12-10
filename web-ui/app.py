"""FastAPI backend for PinPoint Visual Retrieval & Multi-Model Comparison Web UI."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from data_loader import PinPointStore

WEB_ROOT = Path(__file__).resolve().parent
STATIC_DIR = WEB_ROOT / "static"

app = FastAPI(title="PinPoint CIR Visual Analyzer", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def no_cache_frontend(request: Request, call_next):
    """Always revalidate HTML/JS/CSS so a restarted server never serves a stale app.js."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

_store: PinPointStore | None = None


def get_store() -> PinPointStore:
    global _store
    if _store is None:
        _store = PinPointStore()
    return _store


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
def api_overview(
    model_id: str | None = Query(None),
    compare_id: str | None = Query(None),
) -> dict:
    return get_store().get_overview(model_id=model_id, compare_id=compare_id)


@app.get("/api/models")
def api_list_models() -> dict:
    s = get_store()
    return {"models": s.list_models(), "models_dir": str(s.models_dir)}


@app.post("/api/models/reload")
def api_reload_models() -> dict:
    s = get_store()
    return {"models": s.reload_all_models(), "models_dir": str(s.models_dir)}


@app.post("/api/models/upload")
async def api_upload_model(
    request: Request,
    display_name: str = Query(""),
    filename: str = Query("uploaded_model.json"),
) -> dict:
    """Accept raw JSON file bytes directly (zero python-multipart dependency required)."""
    raw_bytes = await request.body()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File tải lên rỗng.")
    try:
        info = get_store().add_uploaded_model(
            raw_bytes=raw_bytes,
            filename=filename,
            display_name=display_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "model": info, "models": get_store().list_models()}


@app.delete("/api/models/{model_id}")
def api_delete_model(model_id: str) -> dict:
    try:
        get_store().delete_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "models": get_store().list_models()}


@app.get("/api/models/sample-template")
def api_sample_template() -> JSONResponse:
    return JSONResponse(
        content=get_store().get_sample_template(),
        headers={"Content-Disposition": 'attachment; filename="sample_pinpoint_predictions.json"'},
    )


@app.get("/api/queries")
def api_queries(
    model_id: str | None = Query(None),
    compare_id: str | None = Query(None),
    split: str = Query("all"),
    category: str = Query(""),
    preset: str = Query("all"),
    search: str = Query(""),
    sort_by: str = Query("query_id"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
) -> dict:
    return get_store().list_queries(
        model_id=model_id,
        compare_id=compare_id,
        split=split,
        category=category,
        preset=preset,
        search=search,
        sort_by=sort_by,
        page=page,
        page_size=page_size,
    )


@app.get("/api/queries/{query_id}")
def api_query_detail(
    query_id: str,
    model_id: str | None = Query(None),
    compare_id: str | None = Query(None),
) -> dict:
    detail = get_store().get_query_detail(
        query_id=query_id,
        model_id=model_id,
        compare_id=compare_id,
    )
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Query '{query_id}' not found.")
    return detail


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PinPoint CIR Visual Analysis Web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--eval-dir", type=Path, default=None, help="Optional path to default Stage 1 eval directory.")
    args = parser.parse_args()

    global _store
    _store = PinPointStore(eval_dir=args.eval_dir)
    print(f"Starting PinPoint Web UI v2 at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
