"""Core RAG pipeline: Document -> Chunking -> Embeddings -> Vector DB -> Retrieval -> LLM -> Answer."""
from io import BytesIO

COLLECTION = "documents"


# ---------- 1. Document processing ----------
def load_document(name, data):
    """Return a list of (page_label, text) from a PDF or TXT file's bytes."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        return [(f"page {i + 1}", page.extract_text() or "")
                for i, page in enumerate(reader.pages)]
    return [("text", data.decode("utf-8", errors="ignore"))]


# ---------- 2. Chunking ----------
def chunk_text(text, size=800, overlap=150):
    """Split text into overlapping chunks, preferring to end on a sentence."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# ---------- 3 + 4. Embeddings + Vector DB (ChromaDB) ----------
def get_collection(path="chroma_db"):
    """ChromaDB embeds text automatically with all-MiniLM-L6-v2 (semantic embeddings)."""
    import chromadb
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"})


def add_document(collection, name, data, size=800, overlap=150):
    """Process one file and store its chunks. Returns number of chunks added."""
    ids, docs, metas = [], [], []
    for page, text in load_document(name, data):
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{name}-{page}-{i}")
            docs.append(chunk)
            metas.append({"source": name, "page": page})
    if docs:
        collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(docs)


def clear_collection(path="chroma_db"):
    import chromadb
    client = chromadb.PersistentClient(path=path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass


# ---------- 5. Retrieval ----------
def retrieve(collection, question, k=4):
    """Return the top-k most semantically similar chunks with similarity scores."""
    if collection.count() == 0:
        return []
    res = collection.query(query_texts=[question],
                           n_results=min(k, collection.count()))
    return [{"text": t, "source": m["source"], "page": m["page"],
             "score": round(1 - d, 3)}
            for t, m, d in zip(res["documents"][0], res["metadatas"][0],
                               res["distances"][0])]


# ---------- 6. LLM answer grounded in retrieved context ----------
SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "If the answer is not in the context, say \"I couldn't find that in the "
    "uploaded documents.\" Do not make anything up. Cite passages like [1], [2]."
)


def build_messages(question, chunks, history=None):
    context = "\n\n".join(
        f"[{i}] ({c['source']}, {c['page']}) {c['text']}"
        for i, c in enumerate(chunks, 1))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += (history or [])[-6:]
    messages.append({"role": "user",
                     "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


def answer(client, question, chunks, history=None,
           model="llama-3.3-70b-versatile"):
    resp = client.chat.completions.create(
        model=model, messages=build_messages(question, chunks, history),
        temperature=0.2, max_tokens=600)
    return resp.choices[0].message.content
