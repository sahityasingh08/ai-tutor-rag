"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy}"""

import json, os, numpy as np
from . import config as C

_cache = {}


def tdir(topic_id: str) -> str:
    if not topic_id.isalnum():  # blocks path traversal like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id, chunks, vectors):
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    np.save(os.path.join(d, "vectors.npy"), vectors)


def load(topic_id):
    if topic_id in _cache:
        return _cache[topic_id]
    d = tdir(topic_id)
    path = os.path.join(d, "chunks.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        chunks = json.load(f)
    obj = (chunks, np.load(os.path.join(d, "vectors.npy")))
    _cache[topic_id] = obj
    return obj