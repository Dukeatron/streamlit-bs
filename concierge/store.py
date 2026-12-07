"""Steps 1c and 2 - Embed chunks, store them in FAISS, and find the 4 most similar."""
import json
from dataclasses import asdict
from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from . import config
from .chunking import Chunk, chunk_document
from .preprocess import load_documents
from .spelling import Speller

INDEX_FILE = config.INDEX_DIR / "faiss.index"
CHUNKS_FILE = config.INDEX_DIR / "chunks.json"


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBEDDING_MODEL)


def count_tokens(text: str) -> int:
    return len(embedder().tokenizer.encode(text, add_special_tokens=False, verbose=False))


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, so that inner product equals cosine similarity (AI error E2)."""
    return embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False).astype("float32")


def make_index(chunks: list[Chunk]) -> faiss.Index:
    vectors = embed([c.embedding_text for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_index() -> dict:
    """Read, clean, chunk, embed and save. Returns the counts the report asks for."""
    current, superseded = load_documents(config.DOCUMENTS_DIR)
    chunks = [c for doc in current for c in chunk_document(doc, count_tokens)]
    index = make_index(chunks)

    config.INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    CHUNKS_FILE.write_text(json.dumps([asdict(c) for c in chunks], indent=1, ensure_ascii=False))
    tokens = [c.tokens for c in chunks]
    return {
        "documents": len(current),
        "pages": sum(d.pages for d in current),
        "sections": sum(len(d.sections) for d in current),
        "chunks": len(chunks),
        "dimensions": index.d,
        "tokens_mean": round(sum(tokens) / len(tokens)),
        "tokens_max": max(tokens),
        "superseded": [f"{d.file} ({d.effective})" for d in superseded],
    }


class VectorStore:
    def __init__(self, chunks: list[Chunk] | None = None):
        """Load the saved index (building it on first use), or index `chunks` in memory."""
        if chunks is not None:
            self.chunks, self.index = chunks, make_index(chunks)
        else:
            self._load()
        self.speller = Speller([c.embedding_text for c in self.chunks], embedder().tokenizer.get_vocab())

    def _load(self) -> None:
        if not (INDEX_FILE.exists() and CHUNKS_FILE.exists()):
            build_index()
        self.index = faiss.read_index(str(INDEX_FILE))
        self.chunks = [Chunk(**c) for c in json.loads(CHUNKS_FILE.read_text())]
        if self.index.ntotal != len(self.chunks):
            raise RuntimeError("The index is out of date. Run: python scripts/build_index.py")

    def search(self, question: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        """The k best chunks for the question as typed or with its typos fixed, whichever scores higher."""
        versions = list(dict.fromkeys([question, self.speller.fix(question)]))
        scores, ids = self.index.search(embed(versions), k)
        best = scores[:, 0].argmax()
        return [(self.chunks[i], float(s)) for i, s in zip(ids[best], scores[best]) if i >= 0]
