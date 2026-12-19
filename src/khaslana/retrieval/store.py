"""Vector store abstractions and implementations (ChromaDB + Memory fallback)."""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from khaslana.retrieval.models import Chunk, SearchResult

logger = logging.getLogger(__name__)
_CHROMA_WARNED: bool = False


def _warn_chroma_once() -> None:
    """Warn once when falling back from ChromaDB to local JSON-backed vector storage."""
    global _CHROMA_WARNED
    if not _CHROMA_WARNED:
        logger.warning(
            "ChromaDB is not installed; falling back to local JSON-backed MemoryVectorStore. "
            'Install ChromaDB with: pip install "khaslana[embeddings]"'
        )
        _CHROMA_WARNED = True


class VectorStore(ABC):
    """Abstract interface for storing and querying chunk embeddings."""

    @abstractmethod
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add or update chunks with their vector embeddings."""
        ...

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        """Search for the most similar chunks by cosine similarity."""
        ...

    @abstractmethod
    def delete_file(self, file_path: str) -> None:
        """Delete all chunks belonging to a specific file."""
        ...

    @abstractmethod
    def get_all_chunks(self) -> list[Chunk]:
        """Retrieve all indexed chunks."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Total number of indexed chunks."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Clear the entire index."""
        ...


class MemoryVectorStore(VectorStore):
    """In-memory vector store using cosine similarity, with optional JSON file persistence."""

    def __init__(self, persist_path: Path | str | None = None) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, list[float]] = {}
        self.persist_path: Path | None = Path(persist_path) if persist_path is not None else None
        if self.persist_path is not None:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            self._load()

    def _load(self) -> None:
        """Load persisted chunks and embeddings from disk if present."""
        if self.persist_path is None or not self.persist_path.is_file():
            return
        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            for item in raw.get("chunks", []):
                chunk = Chunk.model_validate(item)
                self._chunks[chunk.id] = chunk
            for c_id, emb in raw.get("embeddings", {}).items():
                if isinstance(emb, list):
                    self._embeddings[c_id] = [float(x) for x in emb]
        except Exception as exc:
            logger.warning("Could not load persisted vector store %s: %s", self.persist_path, exc)

    def _save(self) -> None:
        """Persist chunks and embeddings to JSON if persist_path is configured."""
        if self.persist_path is None:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [c.model_dump() for c in self._chunks.values()],
            "embeddings": self._embeddings,
        }
        self.persist_path.write_text(json.dumps(payload), encoding="utf-8")

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for chunk, emb in zip(chunks, embeddings, strict=False):
            self._chunks[chunk.id] = chunk
            self._embeddings[chunk.id] = emb
        self._save()

    def _cosine_similarity(self, v1: list[float], v2: list[float]) -> float:
        if not v1 or not v2 or len(v1) != len(v2):
            return 0.0
        dot = sum(a * b for a, b in zip(v1, v2, strict=False))
        norm_a = math.sqrt(sum(a * a for a in v1))
        norm_b = math.sqrt(sum(b * b for b in v2))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        if not self._chunks:
            return []

        scored: list[tuple[float, Chunk]] = []
        for c_id, chunk in self._chunks.items():
            emb = self._embeddings[c_id]
            sim = self._cosine_similarity(query_embedding, emb)
            # Map [-1, 1] to [0, 1]
            norm_score = max(0.0, (sim + 1.0) / 2.0)
            scored.append((norm_score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[SearchResult] = []
        for score, chunk in scored[:top_k]:
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    semantic_score=score,
                )
            )
        return results

    def delete_file(self, file_path: str) -> None:
        to_del = [c_id for c_id, chunk in self._chunks.items() if chunk.file == file_path]
        for c_id in to_del:
            self._chunks.pop(c_id, None)
            self._embeddings.pop(c_id, None)
        if to_del:
            self._save()

    def get_all_chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = {}
        self._embeddings = {}
        self._save()


class ChromaVectorStore(VectorStore):
    """Persistent ChromaDB vector store."""

    def __init__(self, persist_dir: Path | str, collection_name: str = "khaslana_code") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client: Any = None
        self._collection: Any = None
        self._init_chroma()

    def _init_chroma(self) -> None:
        try:
            import chromadb  # type: ignore[import-not-found,import-untyped]
            from chromadb.config import Settings  # type: ignore[import-not-found,import-untyped]
        except ImportError as exc:
            from khaslana.core.errors import KhaslanaError

            raise KhaslanaError(
                message="ChromaDB is not installed.",
                hint=(
                    "Install with 'pip install \"khaslana[embeddings]\"' "
                    "or use '--memory' for ephemeral in-memory storage."
                ),
            ) from exc

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return

        ids = [c.id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas: list[dict[str, Any]] = []

        for c in chunks:
            metadatas.append(
                {
                    "file": c.file,
                    "start_line": c.line_range[0],
                    "end_line": c.line_range[1],
                    "language": c.language,
                    "symbol": c.symbol or "",
                    "content_hash": c.content_hash,
                    "mtime": c.mtime,
                    "callers": json.dumps(c.callers),
                    "callees": json.dumps(c.callees),
                }
            )

        # Batch upsert into Chroma
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        count = self.count()
        if count == 0:
            return []

        actual_k = min(top_k, count)
        res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=actual_k,
            include=["documents", "metadatas", "distances"],
        )

        results: list[SearchResult] = []
        if not res or not res["ids"] or not res["ids"][0]:
            return results

        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        distances = res["distances"][0]

        for c_id, doc, meta, dist in zip(ids, docs, metas, distances, strict=False):
            # Chroma returns cosine distance (0 to 2 for cosine). Similarity = 1 - (dist / 2)
            similarity = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
            raw_callers = meta.get("callers", "[]")
            raw_callees = meta.get("callees", "[]")
            callers = json.loads(raw_callers) if isinstance(raw_callers, str) else []
            callees = json.loads(raw_callees) if isinstance(raw_callees, str) else []

            chunk = Chunk(
                id=c_id,
                text=doc,
                file=meta["file"],
                line_range=(int(meta["start_line"]), int(meta["end_line"])),
                language=meta.get("language", "plaintext"),
                symbol=meta.get("symbol") or None,
                content_hash=meta.get("content_hash", ""),
                mtime=float(meta.get("mtime", 0.0)),
                callers=callers,
                callees=callees,
            )
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=similarity,
                    semantic_score=similarity,
                )
            )

        return results

    def delete_file(self, file_path: str) -> None:
        self._collection.delete(where={"file": file_path})

    def get_all_chunks(self) -> list[Chunk]:
        data = self._collection.get(include=["documents", "metadatas"])
        chunks: list[Chunk] = []
        if not data or not data["ids"]:
            return chunks

        for c_id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"], strict=False):
            raw_callers = meta.get("callers", "[]")
            raw_callees = meta.get("callees", "[]")
            callers = json.loads(raw_callers) if isinstance(raw_callers, str) else []
            callees = json.loads(raw_callees) if isinstance(raw_callees, str) else []
            chunks.append(
                Chunk(
                    id=c_id,
                    text=doc,
                    file=meta["file"],
                    line_range=(int(meta["start_line"]), int(meta["end_line"])),
                    language=meta.get("language", "plaintext"),
                    symbol=meta.get("symbol") or None,
                    content_hash=meta.get("content_hash", ""),
                    mtime=float(meta.get("mtime", 0.0)),
                    callers=callers,
                    callees=callees,
                )
            )
        return chunks

    def count(self) -> int:
        return int(self._collection.count())

    def clear(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )


def get_vector_store(
    persist_dir: Path | str,
    memory: bool = False,
    collection_name: str = "khaslana_code",
) -> VectorStore:
    """Return ChromaVectorStore when installed, else fall back to persistent MemoryVectorStore."""
    if memory:
        return MemoryVectorStore()

    persist_path = Path(persist_dir)
    memory_file = persist_path / "memory_store.json"
    # Continue using JSON fallback store if already initialized without Chroma DB
    if memory_file.is_file() and not (persist_path / "chroma.sqlite3").exists():
        return MemoryVectorStore(persist_path=memory_file)

    try:
        return ChromaVectorStore(persist_path, collection_name=collection_name)
    except Exception as exc:
        from khaslana.core.errors import KhaslanaError

        if isinstance(exc, ImportError) or (
            isinstance(exc, KhaslanaError) and "not installed" in exc.message.lower()
        ):
            _warn_chroma_once()
            return MemoryVectorStore(persist_path=memory_file)
        raise
