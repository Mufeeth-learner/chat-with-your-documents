"""Dependency-free tests for chunking and prompt building. Run: python test_rag.py"""
from rag import build_messages, chunk_text


def test_chunks_respect_size_and_overlap():
    text = "Sentence number one is here. " * 200
    chunks = chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_short_text_is_single_chunk():
    assert chunk_text("Hello world.", size=300, overlap=60) == ["Hello world."]


def test_empty_text():
    assert chunk_text("   ", 300, 60) == []


def test_prompt_contains_context_and_question():
    chunks = [{"text": "Refunds take 5 days.", "source": "a.txt", "page": "text"}]
    msgs = build_messages("How long are refunds?", chunks)
    assert msgs[0]["role"] == "system"
    assert "[1]" in msgs[-1]["content"] and "How long are refunds?" in msgs[-1]["content"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
