from __future__ import annotations

import hashlib
import re
import sqlite3
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import sqlite_vec
from pydantic import BaseModel, ConfigDict, Field

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".tf", ".yml", ".yaml")
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIM = 384

_TF_BLOCK_START_RE = re.compile(
    r'^(?:resource|data|module|variable|output|locals|terraform|provider)\b.*\{\s*$'
)
_YAML_TASK_START_RE = re.compile(r"^\s*-\s+name\s*:\s*(.+)$")
_YAML_TOP_KEY_RE = re.compile(r"^[a-zA-Z_][\w-]*\s*:")
_VMID_RE = re.compile(r"\bvmid\s*[:=]\s*(\d+)\b", re.IGNORECASE)


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Interfaz mínima para proveedores de embeddings densos (ONNX o mock en tests)."""

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FastEmbedAdapter:
    """Adaptador perezoso sobre fastembed (ONNX Runtime, sin dependencia de PyTorch)."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        dimension: int = DEFAULT_EMBEDDING_DIM,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.model_name = model_name
        self._dimension = dimension
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        self._model: object | None = None

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            kwargs: dict[str, object] = {"model_name": self.model_name}
            if self._cache_dir is not None:
                kwargs["cache_dir"] = self._cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = list(model.embed(list(texts)))
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]

    def unload(self) -> None:
        """Libera el modelo ONNX de RAM tras finalizar la indexación o consulta."""
        self._model = None


class ChunkRecord(BaseModel):
    """Fragmento indexable extraído de un fichero Terraform o Ansible/YAML."""

    model_config = ConfigDict(frozen=True)

    source_path: str
    file_type: str
    chunk_index: int = Field(ge=0)
    heading: str
    vmid: int | None = None
    content: str


class IndexStats(BaseModel):
    """Resumen de una ejecución de indexación incremental."""

    model_config = ConfigDict(frozen=True)

    files_scanned: int = Field(ge=0)
    files_indexed: int = Field(ge=0)
    files_skipped: int = Field(ge=0)
    files_removed: int = Field(ge=0)
    chunks_written: int = Field(ge=0)


def serialize_float32(vector: Sequence[float]) -> bytes:
    """Empaqueta una lista de floats en bytes IEEE-754 little-endian para sqlite-vec."""
    return struct.pack(f"<{len(vector)}f", *vector)


def open_rag_db(db_path: Path | str, *, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> sqlite3.Connection:
    """Abre la base SQLite, carga sqlite-vec e inicializa el esquema híbrido."""
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path_str)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")

    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)

    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS indexed_files (
            source_path TEXT PRIMARY KEY,
            file_hash TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT NOT NULL,
            file_type TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            heading TEXT NOT NULL,
            vmid INTEGER,
            content TEXT NOT NULL,
            UNIQUE(source_path, chunk_index)
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_path);
        CREATE INDEX IF NOT EXISTS idx_chunks_vmid ON chunks(vmid);

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            source_path,
            heading,
            content,
            tokenize='unicode61'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding float[{embedding_dim}]
        );
        """
    )
    conn.commit()
    return conn


def _extract_vmid(text: str) -> int | None:
    match = _VMID_RE.search(text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _split_long_block(
    text: str,
    *,
    max_chars: int = 1100,
    overlap_chars: int = 150,
) -> list[str]:
    """Divide bloques grandes respetando saltos de línea."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    lines = cleaned.splitlines()
    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            block = "\n".join(current).strip()
            if block:
                parts.append(block)
            # Conservar últimas líneas como contexto de solapamiento
            overlap: list[str] = []
            acc = 0
            for prev in reversed(current):
                if acc + len(prev) + 1 > overlap_chars:
                    break
                overlap.insert(0, prev)
                acc += len(prev) + 1
            current = [*overlap, line]
            current_len = sum(len(x) + 1 for x in current)
        else:
            current.append(line)
            current_len += line_len

    if current:
        tail = "\n".join(current).strip()
        if tail:
            parts.append(tail)

    return parts


def _chunk_terraform(source_path: str, text: str, max_chars: int) -> list[ChunkRecord]:
    """Divide un fichero HCL (.tf) por bloques de nivel superior."""
    raw_blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_heading = Path(source_path).name
    brace_depth = 0
    in_block = False

    for line in text.splitlines():
        stripped = line.strip()
        if not in_block and _TF_BLOCK_START_RE.match(stripped):
            if current_lines:
                prev_text = "\n".join(current_lines).strip()
                if prev_text:
                    raw_blocks.append((current_heading, prev_text))
                current_lines = []
            current_heading = stripped.rstrip("{").strip()
            in_block = True

        current_lines.append(line)
        brace_depth += line.count("{") - line.count("}")

        if in_block and brace_depth <= 0:
            block_text = "\n".join(current_lines).strip()
            if block_text:
                raw_blocks.append((current_heading, block_text))
            current_lines = []
            current_heading = Path(source_path).name
            brace_depth = 0
            in_block = False

    if current_lines:
        rem = "\n".join(current_lines).strip()
        if rem:
            raw_blocks.append((current_heading, rem))

    records: list[ChunkRecord] = []
    idx = 0
    for heading, block in raw_blocks:
        vmid = _extract_vmid(block)
        for sub in _split_long_block(block, max_chars=max_chars):
            records.append(
                ChunkRecord(
                    source_path=source_path,
                    file_type="tf",
                    chunk_index=idx,
                    heading=heading,
                    vmid=vmid,
                    content=sub,
                )
            )
            idx += 1
    return records


def _chunk_yaml(source_path: str, text: str, max_chars: int) -> list[ChunkRecord]:
    """Divide un fichero Ansible/YAML (.yml/.yaml) por tareas o secciones raíz."""
    raw_blocks: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_heading = Path(source_path).name

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "---":
            if current_lines:
                current_lines.append(line)
            continue

        task_match = _YAML_TASK_START_RE.match(line)
        is_top_key = not line.startswith((" ", "\t", "-", "#")) and _YAML_TOP_KEY_RE.match(line)

        if (task_match or is_top_key) and current_lines:
            block_text = "\n".join(current_lines).strip()
            if block_text:
                raw_blocks.append((current_heading, block_text))
            current_lines = []

        if task_match:
            current_heading = f"task: {task_match.group(1).strip()}"
        elif is_top_key:
            current_heading = stripped.split(":", 1)[0].strip()

        current_lines.append(line)

    if current_lines:
        rem = "\n".join(current_lines).strip()
        if rem:
            raw_blocks.append((current_heading, rem))

    records: list[ChunkRecord] = []
    idx = 0
    for heading, block in raw_blocks:
        vmid = _extract_vmid(block)
        for sub in _split_long_block(block, max_chars=max_chars):
            records.append(
                ChunkRecord(
                    source_path=source_path,
                    file_type="yml",
                    chunk_index=idx,
                    heading=heading,
                    vmid=vmid,
                    content=sub,
                )
            )
            idx += 1
    return records


def chunk_infrastructure_file(
    relative_path: str,
    content: str,
    *,
    max_chars: int = 1100,
) -> list[ChunkRecord]:
    """Trocea determinísticamente un fichero .tf o .yml/.yaml en ChunkRecords."""
    suffix = Path(relative_path).suffix.lower()
    if suffix == ".tf":
        return _chunk_terraform(relative_path, content, max_chars=max_chars)
    if suffix in (".yml", ".yaml"):
        return _chunk_yaml(relative_path, content, max_chars=max_chars)
    raise ValueError(f"Extensión de infraestructura no soportada: {relative_path}")


class InfraIndexer:
    """Indexador híbrido (SQLite FTS5 + sqlite-vec) para código IaC del homelab."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedder: EmbedderProtocol | None = None,
        max_chunk_chars: int = 1100,
    ) -> None:
        self.db_path = db_path
        self.embedder: EmbedderProtocol = embedder or FastEmbedAdapter()
        self.max_chunk_chars = max_chunk_chars
        self._conn = open_rag_db(db_path, embedding_dim=self.embedder.dimension)

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> InfraIndexer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def index_directory(self, infra_dir: Path | str) -> IndexStats:
        """Indexa de forma incremental todos los .tf y .yml/.yaml bajo infra_dir."""
        root = Path(infra_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"El directorio de infraestructura no existe: {root}")

        discovered: dict[str, Path] = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                rel_posix = path.relative_to(root).as_posix()
                discovered[rel_posix] = path

        existing_hashes = {
            row["source_path"]: row["file_hash"]
            for row in self._conn.execute("SELECT source_path, file_hash FROM indexed_files")
        }

        files_removed = 0
        for stale_path in sorted(set(existing_hashes) - set(discovered)):
            self._delete_file_entries(stale_path)
            files_removed += 1

        files_indexed = 0
        files_skipped = 0
        chunks_written = 0

        for rel_path, full_path in discovered.items():
            raw_bytes = full_path.read_bytes()
            file_hash = hashlib.sha256(raw_bytes).hexdigest()

            if existing_hashes.get(rel_path) == file_hash:
                files_skipped += 1
                continue

            text = raw_bytes.decode("utf-8", errors="replace")
            chunks = chunk_infrastructure_file(
                rel_path,
                text,
                max_chars=self.max_chunk_chars,
            )
            self._upsert_file_chunks(rel_path, file_hash, chunks)
            files_indexed += 1
            chunks_written += len(chunks)

        self._conn.commit()
        return IndexStats(
            files_scanned=len(discovered),
            files_indexed=files_indexed,
            files_skipped=files_skipped,
            files_removed=files_removed,
            chunks_written=chunks_written,
        )

    def _delete_file_entries(self, source_path: str) -> None:
        chunk_ids = [
            row["id"]
            for row in self._conn.execute(
                "SELECT id FROM chunks WHERE source_path = ?", (source_path,)
            )
        ]
        for cid in chunk_ids:
            self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            self._conn.execute("DELETE FROM chunks_vec WHERE chunk_id = ?", (cid,))
        self._conn.execute("DELETE FROM chunks WHERE source_path = ?", (source_path,))
        self._conn.execute(
            "DELETE FROM indexed_files WHERE source_path = ?", (source_path,)
        )

    def _upsert_file_chunks(
        self,
        source_path: str,
        file_hash: str,
        chunks: Sequence[ChunkRecord],
    ) -> None:
        self._delete_file_entries(source_path)

        if chunks:
            texts_to_embed = [
                f"{c.source_path} | {c.heading}\n{c.content}" for c in chunks
            ]
            embeddings = self.embedder.embed(texts_to_embed)
            if len(embeddings) != len(chunks):
                raise RuntimeError(
                    f"El embedder devolvió {len(embeddings)} vectores para {len(chunks)} chunks."
                )

            for chunk, vec in zip(chunks, embeddings, strict=True):
                if len(vec) != self.embedder.dimension:
                    raise ValueError(
                        f"Dimensión de embedding inesperada: {len(vec)} != {self.embedder.dimension}"
                    )
                cur = self._conn.execute(
                    """
                    INSERT INTO chunks (source_path, file_type, chunk_index, heading, vmid, content)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.source_path,
                        chunk.file_type,
                        chunk.chunk_index,
                        chunk.heading,
                        chunk.vmid,
                        chunk.content,
                    ),
                )
                chunk_id = int(cur.lastrowid)
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, source_path, heading, content)
                    VALUES (?, ?, ?, ?)
                    """,
                    (chunk_id, chunk.source_path, chunk.heading, chunk.content),
                )
                self._conn.execute(
                    """
                    INSERT INTO chunks_vec (chunk_id, embedding)
                    VALUES (?, ?)
                    """,
                    (chunk_id, serialize_float32(vec)),
                )

        self._conn.execute(
            """
            INSERT INTO indexed_files (source_path, file_hash, updated_at)
            VALUES (?, ?, datetime('now'))
            """,
            (source_path, file_hash),
        )