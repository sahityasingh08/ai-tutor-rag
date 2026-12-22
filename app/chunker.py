"""Sentence-aware chunking with overlap. Keeps page + section metadata."""

import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z][^?]{2,80})$")


def _words(s):
    return len(s.split())


def chunk_pages(pages, target_words=140, overlap_words=30):
    chunks, section = [], "Introduction"
    buf = []  # list of (sentence, page number)
    has_new = False  # True when buf holds more than just overlap

    def flush():
        nonlocal buf, has_new
        if not has_new:
            return
        text = " ".join(s for s, _ in buf).strip()
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted({page for _, page in buf}),
                    "section": section,
                }
            )
        # overlap: carry the last sentences (and their pages) forward
        tail, n = [], 0
        for s, page in reversed(buf):
            if _words(s) > overlap_words * 2:
                break  # too long to repeat
            tail.insert(0, (s, page))
            n += _words(s)
            if n >= overlap_words:
                break
        buf, has_new = tail, False

    for p in pages:
        # join hard-wrapped lines into paragraphs, but keep headings on their own
        units, para = [], []
        for ln in p["text"].split("\n"):
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):  # a heading starts a new section
                flush()
                buf, has_new = [], False
                section = u[1]
                continue
            for s in SENT.split(u):
                # very long 'sentences' (bullet lists, formulas) -> hard split by words
                w = s.split()
                for i in range(0, len(w), target_words):
                    buf.append((" ".join(w[i : i + target_words]), p["page"]))
                    has_new = True
                    if sum(_words(t) for t, _ in buf) >= target_words:
                        flush()
    flush()
    return chunks