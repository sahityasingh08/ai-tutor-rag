import os, tempfile, uuid
from typing import Annotated

import httpx
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import config as C, extract, chunker, llm, store, rag, images

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
IMAGES = images.load_images()
IMG_VECS = None  # built on first use so the server starts even if Ollama is slow


@app.exception_handler(httpx.HTTPError)
def ollama_down(request, exc):
    return JSONResponse(
        status_code=503,
        content={"detail": "AI model unavailable. Is Ollama running?"},
    )


def get_topic(topic_id):
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")
    return topic


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
        path = t.name
    try:
        pages = extract.extract_pages(path)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(path)

    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")
    vecs = []
    for i in range(0, len(chunks), 16):  # batch to stay inside model limits
        vecs.append(llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]]))

    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, np.vstack(vecs))
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


class ChatIn(BaseModel):
    topicId: str
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)
    ]


@app.post("/chat")
def chat(body: ChatIn):
    global IMG_VECS
    chunks, vecs = get_topic(body.topicId)
    res = rag.answer(body.question, chunks, vecs)
    if IMG_VECS is None:
        IMG_VECS = images.build_image_index(IMAGES)
    img = images.pick_image(body.question, res["answer"], IMAGES, IMG_VECS, res["grounded"])
    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    get_topic(topic_id)
    return [{**i, "url": f"/static/images/{i['filename']}"} for i in IMAGES]