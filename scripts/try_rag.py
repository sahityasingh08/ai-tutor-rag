import numpy as np
from app import extract, chunker, llm, rag

chunks = chunker.chunk_pages(extract.extract_pages("Sound.pdf"))
print("chunks:", len(chunks))
vecs = np.vstack([llm.embed(["search_document: " + c["text"]]) for c in chunks])
for q in ["What is an echo?", "Who won the cricket world cup?"]:
    r = rag.answer(q, chunks, vecs)
    print("\n", q, round(r["top_score"], 2), "\n", r["answer"])