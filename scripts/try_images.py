import numpy as np
from app import extract, chunker, llm, rag, images

chunks = chunker.chunk_pages(extract.extract_pages("Sound.pdf"))
vecs = np.vstack([llm.embed(["search_document: " + c["text"]]) for c in chunks])
items = images.load_images()
img_vecs = images.build_image_index(items)

for q in [
    "How do we produce voice?",
    "What is an echo?",
    "What is the speed of sound in air?",
    "Who won the cricket world cup?",
]:
    r = rag.answer(q, chunks, vecs)
    img = images.pick_image(q, r["answer"], items, img_vecs, r["grounded"])
    print(q, "->", (img["title"], img["score"]) if img else None)