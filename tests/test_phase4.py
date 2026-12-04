from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from sentinel.collectors.logs import LogCollector, SSHResult
from sentinel.collectors.proxmox import ProxmoxClient
from sentinel.config import Settings
from sentinel.llm.runner import LlamaProcessResult, LlamaRunner
from sentinel.main import AlertStateStore, SentinelMonitor
from sentinel.rag.indexer import InfraIndexer
from sentinel.telegram import TelegramBot, format_status_message


class _SpyEmbedder:
    dimension = 4

    def __init__(self) -> None:
        self.unloaded = False

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [float(len(t) % 7 + 1), 1.0, 0.5, 0.25]
            norm = math.sqrt(sum(x * x for x in v))
            out.append([x / norm for x in v])
        return out

    def unload(self) -> None:
        self.unloaded = True


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict[str, object] = {
        "pve_url": "https://proxmox.local:8006",
        "pve_token_id": "sentinel@pve!monitor",
        "pve_secret": "secret-token",
        "pve_node": "pve",
        "rag_db_path": str(tmp_path / "rag.sqlite3"),
        "state_db_path": str(tmp_path / "state.sqlite3"),
        "telegram_bot_token": "123456:TEST_TOKEN",
        "telegram_allowed_chat_ids": [111222333],
        "ssh_via_proxmox_host": True,
        "proxmox_ssh_host": "192.168.1.10",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _pve_transport(*, anomalous: bool) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api2/json/nodes/pve/lxc":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"vmid": 100, "name": "media-lxc", "status": "running"},
                        {"vmid": 101, "name": "proxy-lxc", "status": "running"},
                    ]
                },
            )
        if path.endswith("/100/status/current"):
            mem = (1900 if anomalous else 900) * 1024 * 1024
            return httpx.Response(
                200,
                json={
                    "data": {
                        "vmid": 100,
                        "name": "media-lxc",
                        "status": "running",
                        "cpu": 0.89 if anomalous else 0.15,
                        "cpus": 2,
                        "mem": mem,
                        "maxmem": 2048 * 1024 * 1024,
                        "swap": 400 * 1024 * 1024 if anomalous else 0,
                        "maxswap": 512 * 1024 * 1024,
                        "disk": 10 * 1024**3,
                        "maxdisk": 32 * 1024**3,
                        "uptime": 3600,
                    }
                },
            )
        if path.endswith("/101/status/current"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "vmid": 101,
                        "name": "proxy-lxc",
                        "status": "running",
                        "cpu": 0.05,
                        "cpus": 1,
                        "mem": 200 * 1024 * 1024,
                        "maxmem": 512 * 1024 * 1024,
                        "swap": 0,
                        "maxswap": 256 * 1024 * 1024,
                        "disk": 2 * 1024**3,
                        "maxdisk": 8 * 1024**3,
                        "uptime": 7200,
                    }
                },
            )
        if path.endswith("/rrddata"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_check_fast_path_skips_llm_when_all_lxcs_healthy(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    llm_called = False

    async def fail_if_called(cmd: list[str], timeout: float) -> LlamaProcessResult:
        nonlocal llm_called
        llm_called = True
        raise AssertionError("El LLM no debe despertarse si no hay anomalías")

    runner = LlamaRunner(model_path="dummy.gguf", executor=fail_if_called)
    monitor = SentinelMonitor(
        settings,
        proxmox_factory=lambda: ProxmoxClient(
            base_url=settings.pve_url,
            token_id=settings.pve_token_id,
            token_secret="secret",
            transport=_pve_transport(anomalous=False),
        ),
        llama_runner=runner,
    )
    try:
        res = await monitor.run_check()
    finally:
        monitor.close()

    assert res.lxcs_checked == 2
    assert res.anomalous_vmids == []
    assert res.llm_invoked is False
    assert res.alerts_sent == 0
    assert llm_called is False


@pytest.mark.asyncio
async def test_check_detects_anomaly_unloads_onnx_before_llm_and_enforces_cooldown(
    tmp_path: Path,
) -> None:
    # Preparar índice RAG mínimo en disco
    infra_dir = tmp_path / "homelab"
    infra_dir.mkdir()
    (infra_dir / "lxc.tf").write_text(
        'resource "proxmox_lxc" "media" {\n  # vmid = 100\n  memory = 2048\n}\n',
        encoding="utf-8",
    )
    rag_db = tmp_path / "rag.sqlite3"
    with InfraIndexer(rag_db, embedder=_SpyEmbedder()) as indexer:
        indexer.index_directory(infra_dir)

    settings = _make_settings(tmp_path, rag_db_path=str(rag_db), alert_cooldown_seconds=3600)
    spy_embedder = _SpyEmbedder()
    onnx_unloaded_before_llm = False
    sent_telegram_messages: list[dict[str, object]] = []

    async def fake_ssh(cmd: list[str], timeout: float) -> SSHResult:
        return SSHResult(
            returncode=0,
            stdout="2026-12-04T19:00:00+0100 media-lxc jellyfin[999]: Out of memory\n",
            stderr="",
        )

    async def fake_llm(cmd: list[str], timeout: float) -> LlamaProcessResult:
        nonlocal onnx_unloaded_before_llm
        onnx_unloaded_before_llm = spy_embedder.unloaded
        payload = {
            "vmid": 100,
            "hostname": "media-lxc",
            "severity": "warning",
            "confidence": "high",
            "summary": "RAM y CPU elevadas en media-lxc.",
            "root_cause": "Jellyfin supera los 2048 MB asignados.",
            "evidence": ["RAM 92.8%", "Out of memory en journalctl"],
            "recommended_actions": ["Ampliar RAM a 3072 MB en Terraform"],
        }
        return LlamaProcessResult(
            returncode=0,
            stdout=json.dumps(payload, ensure_ascii=False),
            stderr="",
        )

    def tg_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sendMessage"):
            sent_telegram_messages.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "result": True})

    bot = TelegramBot(
        token="123456:TEST_TOKEN",
        allowed_chat_ids=[111222333],
        transport=httpx.MockTransport(tg_handler),
    )

    monitor = SentinelMonitor(
        settings,
        proxmox_factory=lambda: ProxmoxClient(
            base_url=settings.pve_url,
            token_id=settings.pve_token_id,
            token_secret="secret",
            transport=_pve_transport(anomalous=True),
        ),
        log_collector=LogCollector(via_proxmox_host=True, executor=fake_ssh),
        llama_runner=LlamaRunner(model_path="dummy.gguf", executor=fake_llm),
        embedder_factory=lambda: spy_embedder,
        telegram_bot=bot,
    )

    try:
        # Primera ejecución: dispara LLM, descarga ONNX antes de llama-cli y envía alerta Telegram
        res1 = await monitor.run_check()
        assert res1.anomalous_vmids == [100]
        assert res1.llm_invoked is True
        assert res1.alerts_sent == 1
        assert onnx_unloaded_before_llm is True
        assert len(sent_telegram_messages) == 1
        assert sent_telegram_messages[0]["chat_id"] == 111222333
        assert "ALERTA PROACTIVA" in str(sent_telegram_messages[0]["text"])

        # Segunda ejecución inmediata dentro del cooldown: no repite llamada al LLM ni spam
        res2 = await monitor.run_check()
        assert res2.anomalous_vmids == [100]
        assert res2.llm_invoked is False
        assert res2.alerts_sent == 0
        assert res2.suppressed_by_cooldown == 1
    finally:
        await bot.aclose()
        monitor.close()


@pytest.mark.asyncio
async def test_telegram_bot_enforces_whitelist_and_handles_commands(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    outgoing: list[dict[str, object]] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sendMessage"):
            outgoing.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "result": True})

    async def fake_llm(cmd: list[str], timeout: float) -> LlamaProcessResult:
        payload = {
            "vmid": 100,
            "hostname": "media-lxc",
            "severity": "healthy",
            "confidence": "high",
            "summary": "media-lxc opera dentro de parámetros normales.",
            "root_cause": "Sin errores críticos ni presión de memoria.",
            "evidence": ["RAM al 43.9%"],
            "recommended_actions": ["Mantener configuración actual"],
        }
        return LlamaProcessResult(
            returncode=0,
            stdout=json.dumps(payload, ensure_ascii=False),
            stderr="",
        )

    monitor = SentinelMonitor(
        settings,
        proxmox_factory=lambda: ProxmoxClient(
            base_url=settings.pve_url,
            token_id=settings.pve_token_id,
            token_secret="secret",
            transport=_pve_transport(anomalous=False),
        ),
        llama_runner=LlamaRunner(model_path="dummy.gguf", executor=fake_llm),
    )

    bot = TelegramBot(
        token="123456:TEST_TOKEN",
        allowed_chat_ids=[111222333],
        on_status=monitor.collect_all_details,
        on_diagnose=monitor.diagnose_target,
        transport=httpx.MockTransport(tg_handler),
    )

    try:
        updates = [
            # Chat no autorizado -> debe ignorarse por completo
            {
                "update_id": 10,
                "message": {"chat": {"id": 999999}, "text": "/estado"},
            },
            # Chat autorizado: /estado
            {
                "update_id": 11,
                "message": {"chat": {"id": 111222333}, "text": "/estado"},
            },
            # Chat autorizado: /diagnostico jellyfin
            {
                "update_id": 12,
                "message": {"chat": {"id": 111222333}, "text": "/diagnostico jellyfin"},
            },
        ]
        next_offset = await bot.process_updates(updates)
        assert next_offset == 13
        assert all(msg["chat_id"] == 111222333 for msg in outgoing)
        assert len(outgoing) == 3
        assert "Estado Homelab Proxmox" in str(outgoing[0]["text"])
        assert "Ejecutando diagnóstico efímero" in str(outgoing[1]["text"])
        assert "DIAGNÓSTICO LXC" in str(outgoing[2]["text"])
        assert "media-lxc" in str(outgoing[2]["text"])
    finally:
        await bot.aclose()
        monitor.close()


def test_alert_state_store_and_status_formatter() -> None:
    with AlertStateStore(":memory:") as store:
        assert store.should_notify("100:high_memory:warning", cooldown_seconds=600, now_ts=1000.0)
        store.mark_notified("100:high_memory:warning", now_ts=1000.0)
        assert not store.should_notify(
            "100:high_memory:warning", cooldown_seconds=600, now_ts=1200.0
        )
        assert store.should_notify(
            "100:high_memory:warning", cooldown_seconds=600, now_ts=1601.0
        )
        store.clear_vmid(100)
        assert store.should_notify("100:high_memory:warning", cooldown_seconds=600, now_ts=1200.0)

    assert "No se encontraron contenedores" in format_status_message([])