"""Steps 1c and 2 - Embed chunks, store them in FAISS, and find the 4 most similar."""
import hashlib
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from . import config
from .chunking import Chunk, chunk_document
from .preprocess import load_documents
from .spelling import Speller

INDEX_FILE = config.INDEX_DIR / "faiss.index"
CHUNKS_FILE = config.INDEX_DIR / "chunks.json"
STAMP_FILE = config.INDEX_DIR / "built_from.txt"


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    try:        # the copy already on this computer, so a poor connection cannot stop the app starting
        return SentenceTransformer(config.EMBEDDING_MODEL, local_files_only=True)
    except Exception:
        return SentenceTransformer(config.EMBEDDING_MODEL)


def count_tokens(text: str) -> int:
    return len(embedder().tokenizer.encode(text, add_special_tokens=False, verbose=False))


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, so that inner product equals cosine similarity (AI error E2)."""
    return embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False).astype("float32")


def searchable(chunks: list[Chunk]) -> list[tuple[str, int]]:
    """Every text to embed, with the position of the chunk it leads to: each whole chunk, then each
    table row and each heading that is a question. A vector for a whole menu is too diluted to match
    "how much is a beer", and one for a whole FAQ answer is too diluted to match "i'm hungry"."""
    whole = [(c.embedding_text, i) for i, c in enumerate(chunks)]
    rows = [(row, i) for i, c in enumerate(chunks) for row in c.table_rows]
    return whole + rows + [(c.section, i) for i, c in enumerate(chunks) if c.section.endswith("?")]


def make_index(chunks: list[Chunk]) -> faiss.Index:
    vectors = embed([text for text, _ in searchable(chunks)])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def stamp() -> str:
    """Identifies the documents and code an index was built from, so an out-of-date one is noticed."""
    code = [Path(__file__).parent / f for f in ("config.py", "preprocess.py", "chunking.py", "store.py")]
    files = code + sorted(config.DOCUMENTS_DIR.glob("*.pdf"))
    return hashlib.sha256(b"".join(f.name.encode() + f.read_bytes() for f in files)).hexdigest()


def build_index() -> dict:
    """Read, clean, chunk, embed and save. Returns the counts the report asks for."""
    current, superseded = load_documents(config.DOCUMENTS_DIR)
    chunks = [c for doc in current for c in chunk_document(doc, count_tokens)]
    index = make_index(chunks)

    config.INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    CHUNKS_FILE.write_text(json.dumps([asdict(c) for c in chunks], indent=1, ensure_ascii=False))
    STAMP_FILE.write_text(stamp())
    tokens = [c.tokens for c in chunks]
    return {
        "documents": len(current),
        "pages": sum(d.pages for d in current),
        "sections": sum(len(d.sections) for d in current),
        "chunks": len(chunks),
        "vectors": index.ntotal,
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
        self.owners = [i for _, i in searchable(self.chunks)]       # vector -> its chunk
        self.speller = Speller([c.embedding_text for c in self.chunks], embedder().tokenizer.get_vocab())

    def _load(self) -> None:
        if not STAMP_FILE.exists() or STAMP_FILE.read_text() != stamp():
            build_index()
        self.index = faiss.read_index(str(INDEX_FILE))
        self.chunks = [Chunk(**c) for c in json.loads(CHUNKS_FILE.read_text())]

    def search(self, question: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        """The k best chunks for the question as typed or with its typos fixed, whichever scores higher."""
        versions = list(dict.fromkeys([question, self.speller.fix(question)]))
        scores, ids = self.index.search(embed(versions), self.index.ntotal)
        best = scores[:, 0].argmax()
        found: dict[int, float] = {}        # best first, so a chunk keeps its highest score
        for i, score in zip(ids[best], scores[best]):
            found.setdefault(self.owners[i], float(score))
        return [(self.chunks[i], score) for i, score in list(found.items())[:k]]
