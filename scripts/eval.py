"""Run the golden questions (the server is not needed).

Run: python -m scripts.eval Sound.pdf [chunk size in words]
"""

import json, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from app import config, extract, chunker, llm, rag, images

size = int(sys.argv[2]) if len(sys.argv) > 2 else 140
chunks = chunker.chunk_pages(extract.extract_pages(sys.argv[1]), target_words=size)
vecs = np.vstack(
    [
        llm.embed([config.DOC_PREFIX + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)
items = images.load_images()
img_vecs = images.build_image_index(items)
with open("tests/golden.json", encoding="utf-8") as f:
    gold = json.load(f)


def check(g):
    r = rag.answer(g["q"], chunks, vecs, images.describe_match(g["q"], items, img_vecs))
    img = images.pick_image(g["q"], r["answer"], items, img_vecs, r["grounded"])
    image_id = img["id"] if img else None
    refuse = g.get("expect_refusal", False)
    gate_ok = r["grounded"] != refuse
    # any one expected word is enough; this is a rough check, so read the answers too
    words_ok = refuse or any(w in r["answer"].lower() for w in g["expect_words"])
    return r, image_id, gate_ok, gate_ok and words_ok, image_id == g["expect_image"]


with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(check, gold))

print(f"{len(chunks)} chunks of about {size} words\n")
for g, (r, image_id, gate_ok, ans_ok, img_ok) in zip(gold, results):
    status = "OK" if ans_ok and img_ok else "CHECK"
    print(f"{status:6}{r['top_score']:.2f}  {str(image_id):8} {g['q']}")
    if status == "CHECK":
        print(f"      expected image {g['expect_image']} | answer: {r['answer'][:300]}")
n = len(gold)
print(f"\nanswer/refuse decision {sum(x[2] for x in results)}/{n}")
print(f"answer content         {sum(x[3] for x in results)}/{n}")
print(f"image                  {sum(x[4] for x in results)}/{n}")
