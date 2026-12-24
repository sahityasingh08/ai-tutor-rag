import logging, os, tempfile, threading, uuid
from functools import cache
from typing import Annotated

import httpx
import numpy as np
from fastapi import Depends, FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import config as C, extract, chunker, llm, store, rag, images, keyword


async def use_request_token(request: Request):
    if C.ON_VERCEL:  # never trust this header anywhere else
        llm.TOKEN.set(request.headers.get("x-vercel-oidc-token", ""))


app = FastAPI(title="AI Tutor", dependencies=[Depends(use_request_token)])
app.mount("/static", StaticFiles(directory="static"), name="static")
IMAGES = images.load_images()
SAMPLE_ID = "sound"
SAMPLE = None  # built on first use, kept in memory
SAMPLE_LOCK = threading.Lock()
IMG_VECS = None  # built on first use so the server starts even if Ollama is slow


@app.exception_handler(httpx.HTTPError)
def model_down(request, exc):
    logging.getLogger("uvicorn.error").error("AI model request failed: %s", exc)
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "AI model unavailable or its daily limit is used up. Try again later."
                if C.HOSTED
                else "AI model unavailable. Is Ollama running?"
            )
        },
    )


def embed_chunks(chunks):
    vecs = []
    for i in range(0, len(chunks), 16):  # batch to stay inside model limits
        vecs.append(llm.embed([C.DOC_PREFIX + c["text"] for c in chunks[i : i + 16]]))
    return np.vstack(vecs)


@cache
def sample_chunks():
    return chunker.chunk_pages(extract.extract_pages(C.SAMPLE_PDF))


def sample_topic():
    global SAMPLE
    with SAMPLE_LOCK:  # two first visitors must not both build it
        if SAMPLE is None:
            chunks = sample_chunks()
            SAMPLE = (chunks, embed_chunks(chunks))
    return SAMPLE


def get_topic(topic_id):
    if topic_id == SAMPLE_ID:
        return sample_topic()
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")
    return topic


@app.get("/")
def home():
    # no-cache: browsers check for a newer page instead of showing an old copy
    return FileResponse("static/index.html", headers={"Cache-Control": "no-cache"})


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
    try:
        vecs = embed_chunks(chunks)
    except httpx.HTTPError:
        if not C.HOSTED:
            raise
        vecs = np.zeros((0, 1))  # no embeddings: this topic uses keyword search

    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, vecs)
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


def ai_answer(topic_id, question, image_allowed):
    global IMG_VECS
    chunks, vecs = get_topic(topic_id)
    if not len(vecs):  # uploaded while the AI model was off
        return keyword_answer(topic_id, question, image_allowed)
    if IMG_VECS is None:
        IMG_VECS = images.build_image_index(IMAGES)
    diagram = images.describe_match(question, IMAGES, IMG_VECS)
    res = rag.answer(question, chunks, vecs, diagram)
    img = None
    if image_allowed:
        img = images.pick_image(question, res["answer"], IMAGES, IMG_VECS, res["grounded"])
    return res, img


def keyword_answer(topic_id, question, image_allowed):
    """Backup for the hosted site while its AI model is off."""
    sample = topic_id == SAMPLE_ID
    chunks = sample_chunks() if sample else get_topic(topic_id)[0]
    res = keyword.answer(question, chunks, IMAGES if sample else [])
    img = keyword.pick_image(question, IMAGES, res["grounded"]) if image_allowed else None
    return res, img


class ChatIn(BaseModel):
    topicId: str
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)
    ]


@app.post("/chat")
def chat(body: ChatIn):
    question, image_allowed = images.split_no_image(body.question)
    try:
        res, img = ai_answer(body.topicId, question, image_allowed)
    except httpx.HTTPError as e:
        if not C.HOSTED:
            raise
        logging.getLogger("uvicorn.error").error("Using keyword search, AI model failed: %s", e)
        res, img = keyword_answer(body.topicId, question, image_allowed)
    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3)},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    if topic_id != SAMPLE_ID:  # the sample always exists, so don't build it just for this list
        get_topic(topic_id)
    return [{**i, "url": f"/static/images/{i['filename']}"} for i in IMAGES]
