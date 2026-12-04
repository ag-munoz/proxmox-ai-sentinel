from __future__ import annotations

import argparse
import asyncio
import json
import sys

import httpx

from sentinel.collectors.proxmox import ProxmoxClient
from sentinel.config import Settings
from sentinel.llm.runner import LlamaProcessResult, LlamaRunner
from sentinel.main import SentinelMonitor


def _mock_pve_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api2/json/nodes/pve/lxc":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"vmid": 100, "name": "media-lxc", "status": "running"},
                        {"vmid": 101, "name": "proxy-lxc", "status": "running"},
                        {"vmid": 104, "name": "ia-lxc", "status": "running"},
                    ]
                },
            )
        metrics = {
            "100": (0.28, 2, 1650, 2048, 120, 512, 14, 32),
            "101": (0.04, 1, 140, 512, 0, 256, 2, 8),
            "104": (0.12, 4, 620, 3072, 0, 1024, 6, 16),
        }
        for vmid_str, (cpu, cpus, mem, maxmem, swap, maxswap, disk, maxdisk) in metrics.items():
            if path.endswith(f"/{vmid_str}/status/current"):
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "vmid": int(vmid_str),
                            "name": {"100": "media-lxc", "101": "proxy-lxc", "104": "ia-lxc"}[vmid_str],
                            "status": "running",
                            "cpu": cpu,
                            "cpus": cpus,
                            "mem": mem * 1024 * 1024,
                            "maxmem": maxmem * 1024 * 1024,
                            "swap": swap * 1024 * 1024,
                            "maxswap": maxswap * 1024 * 1024,
                            "disk": disk * 1024**3,
                            "maxdisk": maxdisk * 1024**3,
                            "uptime": 14400,
                        }
                    },
                )
        return httpx.Response(200, json={"data": []})

    return httpx.MockTransport(handler)


async def _mock_llm_executor(cmd: list[str], timeout: float) -> LlamaProcessResult:
    payload = {
        "answer": (
            "[Modo Mock LLM] Según la telemetría actual, media-lxc (100) es el que más RAM "
            "consume con 1650/2048 MB (80.6%), seguido de ia-lxc (20.2%) y proxy-lxc (27.3%)."
        ),
        "confidence": "high",
    }
    return LlamaProcessResult(
        returncode=0,
        stdout=json.dumps(payload, ensure_ascii=False),
        stderr="",
    )


def _build_monitor(use_mock: bool) -> SentinelMonitor:
    if use_mock:
        settings = Settings(
            pve_url="https://mock.local:8006",
            pve_token_id="sentinel@pve!mock",
            pve_secret="mock-secret",
            rag_db_path=":memory:",
            state_db_path=":memory:",
        )
        return SentinelMonitor(
            settings,
            proxmox_factory=lambda: ProxmoxClient(
                base_url=settings.pve_url,
                token_id=settings.pve_token_id,
                token_secret="mock-secret",
                transport=_mock_pve_transport(),
            ),
            llama_runner=LlamaRunner(model_path="mock.gguf", executor=_mock_llm_executor),
        )

    settings = Settings()  # type: ignore[call-arg]
    return SentinelMonitor(settings)


async def _chat_loop(use_mock: bool) -> None:
    monitor = _build_monitor(use_mock)
    mode_label = "SIMULADO (--mock)" if use_mock else "REAL (.env)"
    print(f"🛡️  proxmox-ai-sentinel — Chat CLI [{mode_label}]")
    print("Escribe tu pregunta y pulsa Enter ('salir' o Ctrl+C para terminar).\n")

    try:
        while True:
            try:
                question = await asyncio.to_thread(input, "Tú > ")
            except EOFError:
                break

            question = question.strip()
            if not question:
                continue
            if question.lower() in {"salir", "exit", "quit"}:
                break

            try:
                res = await monitor.ask(question)
                motor = "LLM efímero" if res.used_llm else "Determinista"
                print(f"\nSentinel ({motor} · {res.duration_ms} ms) >\n{res.answer}\n")
            except Exception as exc:
                print(f"\n❌ Error: {exc}\n")
    finally:
        monitor.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat interactivo en consola para sentinel")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Usa datos simulados de Proxmox y LLM sin necesitar .env ni modelo GGUF",
    )
    args = parser.parse_args()
    try:
        asyncio.run(_chat_loop(args.mock))
    except KeyboardInterrupt:
        print("\nSaliendo...")
    return 0


if __name__ == "__main__":
    sys.exit(main())