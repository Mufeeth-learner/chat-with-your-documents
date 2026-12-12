# Chat With Your Documents (RAG)

Ask questions about your own PDF/TXT files. Answers are grounded in the documents,
which reduces LLM hallucinations.

## Pipeline
```
Document -> Chunking -> Embeddings -> Vector DB -> Retrieval -> LLM -> Answer
```
| Stage | Implementation |
|---|---|
| Document processing | `pypdf` for PDFs, plain read for TXT (`rag.load_document`) |
| Chunking | Overlapping character chunks that end on sentence boundaries (`rag.chunk_text`) |
| Embeddings | ChromaDB default `all-MiniLM-L6-v2` sentence embeddings |
| Vector database | ChromaDB (persistent, cosine similarity) |
| Retrieval | Top-k semantic search with similarity scores (`rag.retrieve`) |
| Generation | Groq Llama 3.3 70B, instructed to answer only from numbered context and cite `[1]`, `[2]` |

## Improving retrieval quality
- Adjustable chunk size, overlap and top-k in the sidebar
- Sentence-aware chunk boundaries so ideas are not cut mid-sentence
- "Sources used" panel shows exactly which chunks and similarity scores produced the answer
- Prompt tells the model to admit when the answer is not in the documents

## Run locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key     # Windows PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
python test_rag.py               # run tests
```
Free key: https://console.groq.com/keys. Try it with `sample_docs/company_policy.txt`
(for example: "How many days of annual leave do I get?").
The first run downloads the small embedding model (~80 MB).

## Project structure
```
app.py          Streamlit UI
rag.py          RAG pipeline
test_rag.py     tests
sample_docs/    demo document
```
