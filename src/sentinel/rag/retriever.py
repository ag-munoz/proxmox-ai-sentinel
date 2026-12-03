from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sentinel.rag.indexer import (
    EmbedderProtocol,
    FastEmbedAdapter,
    open_rag_db,
    serialize_float32,
)

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class RetrievedChunk(BaseModel):
    """Fragmento de infraestructura recuperado mediante búsqueda híbrida."""

    model_config = ConfigDict(frozen=True)

    chunk_id: int
    source_path: str
    file_type: str
    heading: str
    vmid: int | None = None
    content: str
    rrf_score: float
    vec_rank: int | None = None
    fts_rank: int | None = None


class RetrievalResult(BaseModel):
    """Conjunto de resultados híbridos con formateador acotado en tokens."""

    model_config = ConfigDict(frozen=True)

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)

    def to_compact_context(self, *, max_tokens: int = 450) -> str:
        """Renderiza los fragmentos más relevantes sin superar max_tokens (~3.5 chars/token)."""
        if not self.chunks:
            return "[RAG IaC] Sin fragmentos de infraestructura relevantes."

        header = "[RAG IaC] Contexto de Terraform/Ansible:"
        lines: list[str] = [header]

        for chunk in self.chunks:
            vmid_tag = f" | vmid={chunk.vmid}" if chunk.vmid is not None else ""
            block = f"--- {chunk.source_path} ({chunk.heading}{vmid_tag}) ---\n{chunk.content}"
            candidate = "\n".join([*lines, block])
            if math.ceil(len(candidate) / 3.5) <= max_tokens:
                lines.append(block)
            else:
                break

        if len(lines) == 1:
            # Si el primer chunk supera max_tokens por sí solo, recortarlo limpio
            first = self.chunks[0]
            vmid_tag = f" | vmid={first.vmid}" if first.vmid is not None else ""
            prefix = f"--- {first.source_path} ({first.heading}{vmid_tag}) ---\n"
            budget_chars = max(80, int(max_tokens * 3.5) - len(header) - len(prefix) - 10)
            lines.append(f"{prefix}{first.content[:budget_chars].rstrip()}...")

        return "\n".join(lines)


def build_safe_fts_query(raw_query: str, *, max_terms: int = 16) -> str | None:
    """Convierte texto arbitrario (con guiones, IPs o símbolos) en una consulta FTS5 segura."""
    seen: set[str] = set()
    terms: list[str] = []
    for match in _FTS_TOKEN_RE.finditer(raw_query.lower()):
        tok = match.group(0)
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok not in seen:
            seen.add(tok)
            terms.append(f'"{tok}"')
        if len(terms) >= max_terms:
            break

    return " OR ".join(terms) if terms else None


class InfraRetriever:
    """Buscador híbrido (sqlite-vec + SQLite FTS5 con Reciprocal Rank Fusion)."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedder: EmbedderProtocol | None = None,
        rrf_k: int = 60,
        vec_weight: float = 1.0,
        fts_weight: float = 1.0,
    ) -> None:
        self.db_path = db_path
        self.embedder: EmbedderProtocol = embedder or FastEmbedAdapter()
        self.rrf_k = rrf_k
        self.vec_weight = vec_weight
        self.fts_weight = fts_weight
        self._conn = open_rag_db(db_path, embedding_dim=self.embedder.dimension)

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> InfraRetriever:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        vmid: int | None = None,
        candidate_pool: int = 15,
    ) -> RetrievalResult:
        """Ejecuta búsqueda vectorial y léxica y fusiona rankings mediante RRF."""
        cleaned_query = query.strip()
        if not cleaned_query or top_k <= 0:
            return RetrievalResult(query=query, chunks=[])

        total_chunks_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        total_chunks = int(total_chunks_row["cnt"]) if total_chunks_row else 0
        if total_chunks == 0:
            return RetrievalResult(query=query, chunks=[])

        k_limit = min(max(candidate_pool, top_k * 3), total_chunks)

        vec_ranks = self._search_vector(cleaned_query, k_limit=k_limit, vmid=vmid)
        fts_ranks = self._search_fts(cleaned_query, limit=k_limit, vmid=vmid)

        candidate_ids = set(vec_ranks) | set(fts_ranks)
        if not candidate_ids:
            return RetrievalResult(query=query, chunks=[])

        scored: list[tuple[float, int]] = []
        for cid in candidate_ids:
            score = 0.0
            if cid in vec_ranks:
                score += self.vec_weight / (self.rrf_k + vec_ranks[cid])
            if cid in fts_ranks:
                score += self.fts_weight / (self.rrf_k + fts_ranks[cid])
            scored.append((score, cid))

        scored.sort(key=lambda item: (-item[0], item[1]))
        top_entries = scored[:top_k]

        placeholders = ",".join("?" for _ in top_entries)
        rows_by_id = {
            int(row["id"]): row
            for row in self._conn.execute(
                f"SELECT id, source_path, file_type, heading, vmid, content FROM chunks WHERE id IN ({placeholders})",
                [cid for _, cid in top_entries],
            )
        }

        results: list[RetrievedChunk] = []
        for score, cid in top_entries:
            row = rows_by_id.get(cid)
            if row is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    source_path=str(row["source_path"]),
                    file_type=str(row["file_type"]),
                    heading=str(row["heading"]),
                    vmid=int(row["vmid"]) if row["vmid"] is not None else None,
                    content=str(row["content"]),
                    rrf_score=round(score, 6),
                    vec_rank=vec_ranks.get(cid),
                    fts_rank=fts_ranks.get(cid),
                )
            )

        return RetrievalResult(query=query, chunks=results)

    def _search_vector(
        self,
        query: str,
        *,
        k_limit: int,
        vmid: int | None,
    ) -> dict[int, int]:
        vectors = self.embedder.embed([query])
        if not vectors:
            return {}
        query_blob = serialize_float32(vectors[0])

        rows = self._conn.execute(
            """
            WITH vec_matches AS (
                SELECT chunk_id, distance
                FROM chunks_vec
                WHERE embedding MATCH ?
                  AND k = ?
            )
            SELECT c.id AS chunk_id
            FROM vec_matches v
            JOIN chunks c ON c.id = v.chunk_id
            WHERE (? IS NULL OR c.vmid = ?)
            ORDER BY v.distance ASC
            """,
            (query_blob, k_limit, vmid, vmid),
        ).fetchall()

        return {int(row["chunk_id"]): rank for rank, row in enumerate(rows, start=1)}

    def _search_fts(
        self,
        query: str,
        *,
        limit: int,
        vmid: int | None,
    ) -> dict[int, int]:
        fts_expr = build_safe_fts_query(query)
        if not fts_expr:
            return {}

        rows = self._conn.execute(
            """
            SELECT c.id AS chunk_id
            FROM chunks_fts f
            JOIN chunks c ON c.id = CAST(f.chunk_id AS INTEGER)
            WHERE chunks_fts MATCH ?
              AND (? IS NULL OR c.vmid = ?)
            ORDER BY bm25(chunks_fts) ASC
            LIMIT ?
            """,
            (fts_expr, vmid, vmid, limit),
        ).fetchall()

        return {int(row["chunk_id"]): rank for rank, row in enumerate(rows, start=1)}