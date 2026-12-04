from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from sentinel.collectors.proxmox import ProxmoxClient
from sentinel.config import Settings
from sentinel.llm.runner import LlamaProcessResult, LlamaRunner
from sentinel.main import SentinelMonitor
from sentinel.web import SentinelWebServer


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        pve_url="https://proxmox.local:8006",
        pve_token_id="sentinel@pve!monitor",
        pve_secret="secret",
        rag_db_path=str(tmp_path / "rag.sqlite3"),
        state_db_path=str(tmp_path / "state.sqlite3"),
        web_api_token="mi-token-web",
    )


def _mock_pve() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api2/json/nodes/pve/lxc":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"vmid": 100, "name": "media-lxc", "status": "running"},
                        {"vmid": 101, "name": "proxy-lxc", "status": "running"},
                    ]
                },
            )
        if request.url.path.endswith("/100/status/current"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "vmid": 100,
                        "name": "media-lxc",
                        "status": "running",
                        "cpu": 0.22,
                        "cpus": 2,
                        "mem": 1024 * 1024 * 1024,
                        "maxmem": 2048 * 1024 * 1024,
                        "swap": 0,
                        "maxswap": 512 * 1024 * 1024,
                        "disk": 10 * 1024**3,
                        "maxdisk": 32 * 1024**3,
                        "uptime": 3600,
                    }
                },
            )
        if request.url.path.endswith("/101/status/current"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "vmid": 101,
                        "name": "proxy-lxc",
                        "status": "running",
                        "cpu": 0.05,
                        "cpus": 1,
                        "mem": 128 * 1024 * 1024,
                        "maxmem": 512 * 1024 * 1024,
                        "swap": 0,
                        "maxswap": 256 * 1024 * 1024,
                        "disk": 2 * 1024**3,
                        "maxdisk": 8 * 1024**3,
                        "uptime": 7200,
                    }
                },
            )
        return httpx.Response(200, json={"data": []})

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_ask_uses_fast_path_for_status_and_llm_for_analytical_questions(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)

    async def fake_llm(cmd: list[str], timeout: float) -> LlamaProcessResult:
        return LlamaProcessResult(
            returncode=0,
            stdout=json.dumps(
                {
                    "answer": "El contenedor que más RAM consume ahora mismo es media-lxc (100) con un 50.0% (1024/2048 MB).",
                    "confidence": "high",
                },
                ensure_ascii=False,
            ),
            stderr="",
        )

    monitor = SentinelMonitor(
        settings,
        proxmox_factory=lambda: ProxmoxClient(
            base_url=settings.pve_url,
            token_id=settings.pve_token_id,
            token_secret="secret",
            transport=_mock_pve(),
        ),
        llama_runner=LlamaRunner(model_path="dummy.gguf", executor=fake_llm),
    )

    try:
        # 1. Consulta directa de estado -> no despierta al LLM
        quick = await monitor.ask("¿Cómo está jellyfin?")
        assert quick.used_llm is False
        assert quick.target_vmid == 100
        assert "media-lxc" in quick.answer
        assert "50.0%" in quick.answer

        # 2. Consulta analítica comparativa -> usa LLM efímero con vista global
        analytical = await monitor.ask("¿Qué contenedor consume más RAM ahora mismo?")
        assert analytical.used_llm is True
        assert "media-lxc (100)" in analytical.answer
    finally:
        monitor.close()


@pytest.mark.asyncio
async def test_web_server_chat_endpoint_auth_and_html(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    monitor = SentinelMonitor(
        settings,
        proxmox_factory=lambda: ProxmoxClient(
            base_url=settings.pve_url,
            token_id=settings.pve_token_id,
            token_secret="secret",
            transport=_mock_pve(),
        ),
        llama_runner=LlamaRunner(
            model_path="dummy.gguf",
            executor=lambda cmd, t: asyncio.sleep(
                0,
                result=LlamaProcessResult(
                    returncode=0,
                    stdout='{"answer": "Todo operativo.", "confidence": "high"}',
                    stderr="",
                ),
            ),
        ),
    )
    server = SentinelWebServer(monitor, host="127.0.0.1", port=0, api_token="mi-token-web")

    try:
        await server.start()
        base = f"http://127.0.0.1:{server.bound_port}"
        async with httpx.AsyncClient(base_url=base) as client:
            # HTML del recuadro de chat
            html_res = await client.get("/")
            assert html_res.status_code == 200
            assert "proxmox-ai-sentinel" in html_res.text

            # Sin token -> 401
            unauth = await client.post("/api/chat", json={"question": "¿Cómo está proxy?"})
            assert unauth.status_code == 401

            # Con token -> 200
            ok = await client.post(
                "/api/chat",
                headers={"Authorization": "Bearer mi-token-web"},
                json={"question": "¿Cómo está proxy?"},
            )
            assert ok.status_code == 200
            body = ok.json()
            assert body["used_llm"] is False
            assert body["target_vmid"] == 101
            assert "proxy-lxc" in body["answer"]
    finally:
        await server.stop()
        monitor.close()