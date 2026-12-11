# Arabic Hybrid RAG: Chroma + BM25

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarnagy122/arabic-hybrid-rag-chroma-bm25/blob/main/notebooks/hybrid_rag_chroma_bm25.ipynb)

A hands-on comparison of **semantic**, **keyword** and **hybrid** retrieval on Arabic text.
The notebook loads a persisted Chroma vector store (embeddings from `BAAI/bge-m3`), rebuilds its chunks into a BM25 index, and fuses both retrievers with LangChain's `EnsembleRetriever`.

Test query (Arabic): *"ما المعارك التي خاضها عمر بن الخطاب؟"* ("Which battles did Umar ibn al-Khattab fight?")

## What the notebook does

| Step | Detail |
|---|---|
| Semantic search | Chroma retriever, `k=5`, plus `similarity_search_with_score` to inspect distances |
| Keyword search | `BM25Retriever` built from all chunks stored in Chroma, `k=5` |
| Hybrid search | `EnsembleRetriever([semantic, BM25])` with two weightings: **0.3 / 0.7** and **0.7 / 0.3** (semantic / BM25) |
| LLM | `ChatGroq` (`qwen/qwen3.8-27b`) is initialised for the generation step |

```mermaid
flowchart LR
    Q[Arabic query] --> S[Chroma<br/>bge-m3 embeddings]
    Q --> B[BM25<br/>keyword index]
    S --> E[EnsembleRetriever<br/>weighted fusion]
    B --> E
    E --> R[Top-5 chunks]
```

## Stack

LangChain · Chroma · `BAAI/bge-m3` · `rank_bm25` · Groq API · Google Colab (T4 GPU was used)

## Run it

1. Open the notebook in Colab (badge above).
2. Add a Colab secret named `GROQ_API_KEY` (key icon in the left sidebar) and enable notebook access.
3. Mount Google Drive and point `persist_directory` to **your own** Chroma store (see below).
4. Run all cells.

> Colab-specific imports (`google.colab`) are used for secrets and Drive. To run elsewhere, replace `userdata.get(...)` with `os.environ[...]`.

### About the data

The Arabic corpus and its Chroma index are **not included** in this repo. The notebook expects a Chroma store at `/content/drive/MyDrive/vector_db` built with the same embedding model. A minimal way to build one (example values):

```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)  # docs: your loaded LangChain Documents
Chroma.from_documents(chunks, embeddings, persist_directory="/content/drive/MyDrive/vector_db")
```

## Notes

- Model IDs on Groq change over time; if `qwen/qwen3.8-27b` is retired, update the `model=` argument.
- `requirements.txt` is unpinned. After a successful run, `pip freeze` to lock versions if you need reproducibility.
- Next step for this project: wire the hybrid retriever into a full generation chain and evaluate answers.

## License

MIT, see [LICENSE](LICENSE).
