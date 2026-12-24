"""Edge cases for the API and the chunker. Uses fake models, so Ollama is not needed.

Run: python -m pytest
"""

import os

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import chunker, config, images, keyword, llm, rag, store
from app.main import app

client = TestClient(app)
TEXT = "Sound is produced by vibrating objects. A bell vibrates when a hammer hits it. " * 12


def make_pdf(text=""):
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_textbox(page.rect + (50, 50, -50, -50), text)
    return doc.tobytes()


def upload(data, name="chapter.pdf"):
    return client.post("/upload", files={"file": (name, data)})


def ask(question, topic_id):
    return client.post("/chat", json={"topicId": topic_id, "question": question})


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FAKE_MODELS", True)
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(store, "_cache", {})


@pytest.fixture
def topic_id():
    return upload(make_pdf(TEXT)).json()["topicId"]


# ---------- upload ----------


def test_upload_returns_topic_and_counts():
    r = upload(make_pdf(TEXT))
    assert r.status_code == 200
    assert r.json()["pages"] == 1
    assert r.json()["chunks"] >= 1


@pytest.mark.parametrize("name", ["notes.txt", "notes.pdf"])
def test_text_file_is_rejected_even_when_renamed(name):
    assert upload(b"just some text", name).status_code == 400


def test_pdf_without_text_is_rejected_and_not_stored():
    assert upload(make_pdf()).status_code == 422
    assert os.listdir(config.DATA_DIR) == []


def test_large_file_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "MAX_PDF_MB", 1)
    assert upload(b"%PDF" + b"0" * 1024 * 1024).status_code == 413


def test_same_pdf_twice_gives_two_topics():
    pdf = make_pdf(TEXT)
    assert upload(pdf).json()["topicId"] != upload(pdf).json()["topicId"]


# ---------- chat ----------


def test_unknown_topic_is_404():
    assert ask("What is sound?", "000000000000").status_code == 404


@pytest.mark.parametrize("bad_id", ["../../etc", "a/b", ""])
def test_invalid_topic_is_400(bad_id):
    assert ask("What is sound?", bad_id).status_code == 400


@pytest.mark.parametrize("question", ["", "     ", "a", "x" * 5000])
def test_bad_question_is_422(question, topic_id):
    assert ask(question, topic_id).status_code == 422


def test_low_score_refuses_without_calling_the_llm(monkeypatch, topic_id):
    monkeypatch.setattr(config, "MIN_SIM", 1.1)  # higher than any possible score
    monkeypatch.setattr(llm, "chat", lambda *a: pytest.fail("the LLM was called"))
    j = ask("Who won the cricket world cup?", topic_id).json()
    assert j["answer"] == rag.REFUSAL
    assert j["image"] is None
    assert j["sources"] == []


def test_llm_refusal_shows_no_image_or_sources(monkeypatch, topic_id):
    monkeypatch.setattr(config, "MIN_SIM", -1)
    monkeypatch.setattr(llm, "chat", lambda *a: rag.REFUSAL)
    j = ask("How does a bell make sound?", topic_id).json()
    assert j["image"] is None
    assert j["sources"] == []


def test_answer_has_one_image_and_sources(monkeypatch, topic_id):
    monkeypatch.setattr(config, "MIN_SIM", -1)
    monkeypatch.setattr(config, "IMG_MIN_SIM", -1)
    j = ask("How does a school bell make sound?", topic_id).json()
    assert isinstance(j["image"], dict)
    assert j["sources"][0]["pages"] == [1]


@pytest.mark.parametrize(
    "extra", ["give without diagram", "no image please", "Don't show me a picture", "(text only)"]
)
def test_no_image_when_the_student_asks_for_none(monkeypatch, topic_id, extra):
    monkeypatch.setattr(config, "MIN_SIM", -1)
    monkeypatch.setattr(config, "IMG_MIN_SIM", -1)  # any allowed image would be shown
    j = ask(f"How does a school bell make sound? {extra}", topic_id).json()
    assert j["image"] is None
    assert j["sources"]  # the answer itself is still given


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is an echo? give without diagram", ("What is an echo?", False)),
        ("What is an echo? (text only)", ("What is an echo?", False)),
        ("Explain echo without a diagram", ("Explain echo", False)),
        ("Why is there no sound in vacuum?", ("Why is there no sound in vacuum?", True)),
        ("Explain the diagram of vocal cords", ("Explain the diagram of vocal cords", True)),
        ("no diagram", ("no diagram", False)),
    ],
)
def test_no_image_words_are_removed_from_the_question(question, expected):
    assert images.split_no_image(question) == expected


def test_model_down_is_503(monkeypatch, topic_id):
    def fail(*args):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(llm, "embed", fail)
    r = ask("What is sound?", topic_id)
    assert r.status_code == 503
    assert "unavailable" in r.json()["detail"]


def test_matching_diagram_description_is_given_to_the_llm(monkeypatch, topic_id):
    seen = []
    monkeypatch.setattr(config, "MIN_SIM", -1)
    monkeypatch.setattr(config, "IMG_MIN_SIM", 0.3)  # fake embeddings give lower scores
    monkeypatch.setattr(llm, "chat", lambda system, user: seen.append(user) or "ok")
    ask("Which parts of musical instruments vibrate: sitar strings, flute air, drum membrane?", topic_id)
    ask("Who is the prime minister?", topic_id)
    assert "strings of a sitar" in seen[0]
    assert "[diagram]" not in seen[1]


# ---------- hosted site while its AI model is off ----------


@pytest.fixture
def hosted_without_ai(monkeypatch):
    def fail(*args):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(config, "HOSTED", True)
    monkeypatch.setattr(llm, "embed", fail)


def test_hosted_site_falls_back_to_keyword_search(hosted_without_ai):
    j = ask("How do we produce our voice?", "sound").json()
    assert j["answer"].startswith(keyword.NOTE)  # says that the AI is off
    assert "vocal cords" in j["answer"]
    assert j["image"]["id"] == "img_003"
    assert j["sources"][0]["pages"]
    assert ask("How do we produce our voice? no diagram", "sound").json()["image"] is None


def test_keyword_search_refuses_off_topic_questions(hosted_without_ai):
    j = ask("Who won the cricket world cup?", "sound").json()
    assert j["answer"] == rag.REFUSAL
    assert j["image"] is None
    assert j["sources"] == []


def test_upload_works_on_the_hosted_site_without_ai(hosted_without_ai):
    r = upload(make_pdf(TEXT))
    assert r.status_code == 200
    j = ask("What does a hammer do to a bell?", r.json()["topicId"]).json()
    assert "hammer hits it" in j["answer"]


def test_topic_still_works_after_restart(topic_id):
    store._cache.clear()  # a restart empties the memory; the files stay
    assert ask("What is sound?", topic_id).status_code == 200


# ---------- images ----------


def test_images_endpoint(topic_id):
    images = client.get(f"/images/{topic_id}").json()
    assert len(images) == 6
    for image in images:
        assert client.get(image["url"]).status_code == 200
    assert client.get("/images/000000000000").status_code == 404


# ---------- chunker ----------


def test_chunks_overlap_and_keep_their_pages():
    pages = [
        {"page": p, "text": " ".join(f"Page {p} sentence {i} has seven words." for i in range(40))}
        for p in (1, 2)
    ]
    chunks = chunker.chunk_pages(pages)
    assert len(chunks) > 2
    assert {p for c in chunks for p in c["pages"]} == {1, 2}
    for a, b in zip(chunks, chunks[1:]):
        assert b["text"].split(".")[0] in a["text"]  # starts with the end of the last one


def test_heading_starts_a_new_section():
    body = "\n".join(["Sound needs a medium such as air to travel from one place to another."] * 3)
    pages = [{"page": 1, "text": f"11.1 Production of Sound\n{body}\n11.2 Propagation of Sound\n{body}"}]
    assert [c["section"] for c in chunker.chunk_pages(pages)] == [
        "11.1 Production of Sound",
        "11.2 Propagation of Sound",
    ]


def test_very_long_sentence_is_split():
    chunks = chunker.chunk_pages([{"page": 1, "text": "word " * 1000}])
    assert max(len(c["text"].split()) for c in chunks) <= 280
