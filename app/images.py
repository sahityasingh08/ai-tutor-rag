import json, os, re, numpy as np
from . import config as C, llm

# "give without diagram", "no image please", "don't show a picture", "text only"
NO_IMAGE = re.compile(
    r"(?:\b(?:and|but|please|with)\s+)*"
    r"(?:\b(?:give|show|answer|explain|tell)(?:\s+(?:me|it|this))*\s+)?"
    r"\b(?:without|no need (?:of|for)|no|skip"
    r"|(?:do not|don['’]?t)\s+(?:show|give|add|include|want|need)(?:\s+me)?)\s+"
    r"(?:(?:any|a|an|the)\s+)?(?:diagram|image|picture|photo|figure)s?\b(?:\s+please)?"
    r"|\b(?:text only|only text)\b",
    re.IGNORECASE,
)


def split_no_image(question):
    """Return (question without the "no diagram" words, True if an image is allowed)."""
    text, found = NO_IMAGE.subn(" ", question)
    if not found:
        return question, True
    text = " ".join(re.sub(r"\(\s*\)", " ", text).split()).strip(" ,.;:-")
    return (text if len(text) > 1 else question), False


def load_images(path="data/images.json"):
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        if not os.path.exists(os.path.join("static/images", it["filename"])):
            raise FileNotFoundError(f"missing {it['filename']}")
    return items


def image_text(it):  # what we embed: title + keywords + description
    return f"{C.DOC_PREFIX}{it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items):
    return llm.embed([image_text(i) for i in items])


def describe_match(query, items, img_vecs):
    """Description of the diagram that matches the question, or "" if none is close."""
    s = img_vecs @ llm.embed([C.QUERY_PREFIX + query])[0]
    j = int(np.argmax(s))
    return items[j]["description"] if s[j] >= C.IMG_MIN_SIM else ""


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """ONE best image or None. Score = 0.6*sim(query) + 0.4*sim(answer) + question keywords."""
    if not grounded:
        return None
    qv = llm.embed([C.QUERY_PREFIX + query, C.QUERY_PREFIX + answer_text[:500]])
    s = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])
    ql = query.lower()  # the answer's wording changes between runs, so it gets no bonus
    for j, it in enumerate(items):
        s[j] += 0.03 * sum(k.lower() in ql for k in it["keywords"])  # tie-breaker only
    j = int(np.argmax(s))
    if s[j] < C.IMG_MIN_SIM:
        return None
    return {
        **items[j],
        "url": f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3),
    }
