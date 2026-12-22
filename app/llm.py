import hashlib, re, time, httpx, numpy as np
from contextvars import ContextVar
from . import config as C

DIM = 256
TOKEN = ContextVar("token", default="")  # Vercel sends a fresh AI token with each request


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def _gateway(path: str, body: dict) -> dict:
    for attempt in range(3):
        r = httpx.post(
            f"{C.AI_URL}/{path}",
            headers={"Authorization": f"Bearer {TOKEN.get() or C.AI_TOKEN}"},
            json=body,
            timeout=60,
        )
        if r.status_code != 429 or attempt == 2:  # 429 = too many requests, so wait and retry
            break
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()
    return r.json()


def embed(texts: list[str]) -> np.ndarray:
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    elif C.HOSTED:
        j = _gateway("embeddings", {"model": C.EMBED_MODEL, "input": texts})
        rows = sorted(j["data"], key=lambda d: d["index"])
        m = np.array([d["embedding"] for d in rows], dtype="float32")
    else:
        # callers add C.DOC_PREFIX / C.QUERY_PREFIX
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/embed",
            json={"model": C.EMBED_MODEL, "input": texts},
            timeout=120,
        )
        r.raise_for_status()
        m = np.array(r.json()["embeddings"], dtype="float32")
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if C.HOSTED:
        body = {
            "model": C.CHAT_MODEL,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 600,
        }
        j = _gateway("chat/completions", body)
        return (j["choices"][0]["message"]["content"] or "").strip()
    r = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        timeout=180,
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": messages,
        },
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()
