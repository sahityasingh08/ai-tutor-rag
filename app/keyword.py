"""Backup for the hosted site: finds chapter text by keywords when the AI model is off."""

import math, re
from collections import Counter
from . import rag

MIN_COVER = 0.5  # share of the question's word weight that the text must contain
NOTE = "The AI model is off right now, so this is the closest text from the chapter, not a written answer:"
STOP = set(
    "a an and are as at be by called can can't could did do does explain for from give hear how i in "
    "is it make makes me my of on or our show tell that the their there this to us was we what when "
    "where which who why will with you your happens happen".split()
)


# questions and tasks from the exercises, such as "What is an echo?" or "Explain how ..."
EXERCISE = re.compile(r".*\?$|(uestions? |\d+\.|explain |give |describe |find |calculate |list )", re.I | re.S)


def words(text):
    """Important words, cut to 6 letters so that 'vibrates' and 'vibration' match."""
    found = re.findall(r"[a-z']+|\d+", text.lower())
    return [w.rstrip("s")[:6] for w in found if w not in STOP and len(w) > 1]


def passages(chunks, items):
    """Every group of 3 sentences with its chunk, and every diagram description."""
    for it in items:
        yield it["description"], None
    for c in chunks:
        sentences = re.split(r"(?<=[.?!])\s+", c["text"])
        sentences = [s for s in sentences if not EXERCISE.match(s)]
        for j in range(max(1, len(sentences) - 2)):
            yield " ".join(sentences[j : j + 3]), c


def answer(question, chunks, items=()):
    groups = list(passages(chunks, items))
    counted = [Counter(words(text)) for text, _ in groups]
    asked = set(words(question))
    # rare words weigh more, as in most keyword search
    weight = {w: math.log(1 + len(groups) / (1 + sum(w in c for c in counted))) for w in asked}
    total = sum(weight.values()) or 1

    def cover(c):
        return sum(weight[w] for w in asked if w in c) / total

    def repeats(c):  # breaks ties: a text about the topic repeats its words
        return sum(weight[w] * min(c[w], 3) for w in asked)

    i = max(range(len(groups)), key=lambda i: (cover(counted[i]), repeats(counted[i])))
    score = cover(counted[i])
    if score < MIN_COVER:
        return {"answer": rag.REFUSAL, "sources": [], "grounded": False, "top_score": score}
    text, c = groups[i]
    sources = []
    if c:  # a diagram description has no page
        sources = [
            {"chunk": c["id"], "pages": c["pages"], "section": c["section"], "score": round(score, 3)}
        ]
    return {
        "answer": f"{NOTE}\n\n{text}",
        "sources": sources,
        "grounded": True,
        "top_score": score,
    }


def pick_image(question, items, grounded=True):
    """The diagram with the most keywords in the question, or None."""
    q = question.lower()
    counts = [sum(k.lower() in q for k in it["keywords"]) for it in items]
    if not grounded or not max(counts, default=0):
        return None
    it = items[counts.index(max(counts))]
    return {**it, "url": f"/static/images/{it['filename']}"}
