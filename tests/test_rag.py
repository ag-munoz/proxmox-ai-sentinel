from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from sentinel.rag.indexer import (
    InfraIndexer,
    chunk_infrastructure_file,
)
from sentinel.rag.retriever import (
    InfraRetriever,
    build_safe_fts_query,
)


class DeterministicFakeEmbedder:
    """Embedder determinista de 8 dimensiones basado en temas técnicos para tests sin red."""

    dimension = 8

    _TOPICS: tuple[tuple[str, ...], ...] = (
        ("memory", "ram", "swap", "2048", "3072", "oom"),
        ("jellyfin", "media", "sonarr", "torrent", "100"),
        ("proxy", "caddy", "nginx", "reverse", "101", "tls", "ssl"),
        ("runner", "ci", "github", "actions", "102"),
        ("flowy", "workflow", "103"),
        ("ia", "llama", "sentinel", "onnx", "104"),
        ("disk", "rootfs", "storage", "local-lvm"),
        ("network", "bridge", "vmbr0", "ip", "vlan"),
    )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [
                float(sum(1 for kw in keywords if kw in lowered)) + 0.05
                for keywords in self._TOPICS
            ]
            norm = math.sqrt(sum(x * x for x in vec))
            result.append([x / norm for x in vec])
        return result


def test_chunk_terraform_and_yaml_extracts_blocks_and_vmid() -> None:
    tf_content = """
resource "proxmox_virtual_environment_container" "media_lxc" {
  vm_id = 100
  node_name = "pve"
  # vmid = 100
  memory {
    dedicated = 2048
    swap      = 512
  }
}

resource "proxmox_virtual_environment_container" "ia_lxc" {
  # vmid = 104
  memory {
    dedicated = 3072
    swap      = 1024
  }
}
"""
    tf_chunks = chunk_infrastructure_file("terraform/lxc.tf", tf_content)
    assert len(tf_chunks) == 2
    assert tf_chunks[0].vmid == 100
    assert tf_chunks[1].vmid == 104
    assert "proxmox_virtual_environment_container" in tf_chunks[0].heading

    yml_content = """
---
- name: Configurar reverse proxy Caddy en proxy-lxc
  hosts: proxy
  vars:
    vmid: 101
  tasks:
    - name: Instalar paquete caddy
      ansible.builtin.apt:
        name: caddy
        state: present
"""
    yml_chunks = chunk_infrastructure_file("ansible/proxy.yml", yml_content)
    assert len(yml_chunks) == 2
    assert yml_chunks[0].vmid == 101
    assert yml_chunks[0].heading.startswith("task:")


def test_incremental_indexing_skips_unchanged_and_purges_deleted(tmp_path: Path) -> None:
    infra_dir = tmp_path / "homelab"
    infra_dir.mkdir()
    db_path = tmp_path / "data" / "rag.sqlite3"
    embedder = DeterministicFakeEmbedder()

    tf_file = infra_dir / "containers.tf"
    yml_file = infra_dir / "media.yml"
    tf_file.write_text(
        'resource "proxmox_lxc" "ia" {\n  # vmid = 104\n  memory = 2048\n}\n',
        encoding="utf-8",
    )
    yml_file.write_text(
        "- name: Deploy jellyfin\n  vars:\n    vmid: 100\n",
        encoding="utf-8",
    )

    with InfraIndexer(db_path, embedder=embedder) as indexer:
        stats1 = indexer.index_directory(infra_dir)
        assert stats1.files_scanned == 2
        assert stats1.files_indexed == 2
        assert stats1.files_skipped == 0
        assert stats1.chunks_written == 2

        # Segunda pasada sin cambios: 0 ficheros re-indexados
        stats2 = indexer.index_directory(infra_dir)
        assert stats2.files_indexed == 0
        assert stats2.files_skipped == 2
        assert stats2.chunks_written == 0

        # Modificar containers.tf y eliminar media.yml
        tf_file.write_text(
            'resource "proxmox_lxc" "ia" {\n  # vmid = 104\n  memory = 3072\n  swap = 1024\n}\n',
            encoding="utf-8",
        )
        yml_file.unlink()

        stats3 = indexer.index_directory(infra_dir)
        assert stats3.files_scanned == 1
        assert stats3.files_indexed == 1
        assert stats3.files_removed == 1

        remaining_paths = [
            row["source_path"]
            for row in indexer.connection.execute("SELECT DISTINCT source_path FROM chunks")
        ]
        assert remaining_paths == ["containers.tf"]


def test_hybrid_search_combines_vector_and_fts5_with_rrf(tmp_path: Path) -> None:
    infra_dir = tmp_path / "homelab"
    infra_dir.mkdir()
    db_path = tmp_path / "rag.sqlite3"
    embedder = DeterministicFakeEmbedder()

    (infra_dir / "lxc.tf").write_text(
        """
resource "proxmox_lxc" "media_lxc" {
  # vmid = 100
  hostname = "media-lxc"
  memory   = 2048
  rootfs   = "local-lvm:32G"
}

resource "proxmox_lxc" "proxy_lxc" {
  # vmid = 101
  hostname = "proxy-lxc"
  memory   = 512
  rootfs   = "local-lvm:8G"
}

resource "proxmox_lxc" "ia_lxc" {
  # vmid = 104
  hostname = "ia-lxc"
  memory   = 3072
  swap     = 1024
}
""",
        encoding="utf-8",
    )

    with InfraIndexer(db_path, embedder=embedder) as indexer:
        indexer.index_directory(infra_dir)

    with InfraRetriever(db_path, embedder=embedder) as retriever:
        # Consulta con guiones, números y términos semánticos
        res = retriever.search("ia-lxc memory swap 3072 llama", top_k=2)
        assert len(res.chunks) == 2
        assert res.chunks[0].vmid == 104
        assert res.chunks[0].vec_rank is not None
        assert res.chunks[0].fts_rank is not None

        # Filtro explícito por vmid
        filtered = retriever.search("memory rootfs", top_k=3, vmid=101)
        assert len(filtered.chunks) == 1
        assert filtered.chunks[0].vmid == 101

        compact = res.to_compact_context(max_tokens=200)
        assert "[RAG IaC]" in compact
        assert math.ceil(len(compact) / 3.5) <= 200


def test_safe_fts_query_handles_special_characters() -> None:
    query = 'media-lxc:192.168.1.50/api?err="timeout" (vmid=100)'
    safe = build_safe_fts_query(query)
    assert safe is not None
    assert '"media"' in safe
    assert '"192"' in safe
    assert '"100"' in safe
    assert build_safe_fts_query("--- ::: ///") is None