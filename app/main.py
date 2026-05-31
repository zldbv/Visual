# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .parser import parse_yolo_log_text

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="YOLO Log Web Visualizer",
    description="Upload YOLO/Ultralytics log files and visualize training metrics in browser.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_logs(files: List[UploadFile] = File(...)):
    """Upload one or more YOLO training logs and return parsed metrics.

    curl example:
      curl -F "files=@tgua-yolo.log" http://127.0.0.1:8000/api/upload
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    parsed_models = []
    errors = []

    for file in files:
        name = file.filename or "uploaded.log"
        if not name.lower().endswith((".log", ".txt", ".out")):
            errors.append({"file": name, "error": "仅建议上传 .log / .txt / .out 日志文件"})
            continue

        raw = await file.read()
        if len(raw) > 30 * 1024 * 1024:
            errors.append({"file": name, "error": "文件超过 30MB，请先压缩或截取关键日志"})
            continue

        text = raw.decode("utf-8", errors="ignore")
        try:
            parsed_models.append(parse_yolo_log_text(text, filename=name))
        except Exception as exc:  # defensive: keep API responsive for batch uploads
            errors.append({"file": name, "error": str(exc)})

    if not parsed_models and errors:
        return JSONResponse(status_code=422, content={"models": [], "errors": errors})

    return {"models": parsed_models, "errors": errors}
