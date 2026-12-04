from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from sentinel.collectors.logs import LogCollector
from sentinel.collectors.proxmox import (
    LXCDetail,
    LXCStatusCurrent,
    LXCWarning,
    RRDSummary,
)
from sentinel.llm.prompt import PromptBuilder, PromptFormat
from sentinel.llm.runner import LlamaProcessResult, LlamaRunner


def _get_process_rss_mb() -> float | None:
    """Obtiene el RSS actual o pico del proceso en MB (Linux /proc o resource)."""
    status_file = Path("/proc/self/status")
    if status_file.is_file():
        for line in status_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss_kb / 1024.0, 2)
    except ImportError:
        return None


def _get_children_peak_rss_mb() -> float | None:
    """Obtiene el pico máximo de RSS de procesos hijos (llama-cli) en Linux."""
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        return round(rss_kb / 1024.0, 2)
    except ImportError:
        return None


def _synthetic_scenario() -> tuple[LXCDetail, str, str]:
    detail = LXCDetail(
        current=LXCStatusCurrent(
            vmid=100,
            name="media-lxc",
            status="running",
            cpu_pct=88.4,
            cpus=2,
            mem_bytes=1910 * 1024 * 1024,
            maxmem_bytes=2048 * 1024 * 1024,
            mem_pct=93.26,
            swap_bytes=480 * 1024 * 1024,
            maxswap_bytes=512 * 1024 * 1024,
            swap_pct=93.75,
            disk_bytes=18 * 1024**3,
            maxdisk_bytes=32 * 1024**3,
            disk_pct=56.25,
            uptime_seconds=14400,
        ),
        rrd=RRDSummary(
            sample_count=60,
            cpu_avg_pct=64.0,
            cpu_peak_pct=92.1,
            mem_avg_pct=84.5,
            mem_peak_pct=94.0,
            mem_trend_delta_pct=16.8,
            swap_peak_pct=93.8,
        ),
        warnings=[
            LXCWarning(
                code="high_memory",
                severity="warning",
                metric="mem_pct",
                current_value=93.26,
                threshold=85.0,
                message="RAM alta: 93.3% (umbral 85%)",
            )
        ],
    )
    raw_logs = "\n".join(
        [
            "2026-12-04T19:10:01+0100 media-lxc jellyfin[1201]: ffmpeg transcode worker killed: Cannot allocate memory",
            "2026-12-04T19:11:04+0100 media-lxc jellyfin[1201]: ffmpeg transcode worker killed: Cannot allocate memory",
            "2026-12-04T19:12:30+0100 media-lxc sonarr[890]: HTTP request timed out after 10000ms",
        ]
    )
    rag_snippet = (
        '[RAG IaC] Contexto de Terraform/Ansible:\n'
        '--- terraform/lxc.tf (resource "proxmox_virtual_environment_container" "media_lxc" | vmid=100) ---\n'
        'resource "proxmox_virtual_environment_container" "media_lxc" {\n'
        "  vm_id = 100\n"
        "  memory {\n"
        "    dedicated = 2048\n"
        "    swap      = 512\n"
        "  }\n"
        "}"
    )
    return detail, raw_logs, rag_snippet


async def run_benchmark(
    *,
    model_path: str,
    binary_path: str,
    prompt_format: PromptFormat,
    threads: int,
    context_size: int,
    max_tokens: int,
    mock: bool,
) -> dict[str, object]:
    detail, raw_logs, rag_snippet = _synthetic_scenario()

    # 1. Fase determinista (compresión de logs + construcción de prompt)
    t0 = time.perf_counter()
    collector = LogCollector()
    log_report = collector.compress_logs(raw_logs, vmid=100, hostname="media-lxc")
    builder = PromptBuilder(
        prompt_format=prompt_format,
        max_prompt_tokens=context_size - max_tokens - 64,
    )
    built_prompt = builder.build(
        "Diagnostica la saturación de memoria y swap en media-lxc",
        telemetry=detail,
        logs=log_report,
        rag_context=rag_snippet,
    )
    deterministic_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 2. Fase LLM efímera
    async def _mock_executor(cmd: list[str], timeout: float) -> LlamaProcessResult:
        await asyncio.sleep(0.05)
        fake = {
            "vmid": 100,
            "hostname": "media-lxc",
            "severity": "warning",
            "confidence": "high",
            "summary": "Saturación de RAM (93.3%) y swap (93.8%) en media-lxc por transcodificación de Jellyfin.",
            "root_cause": "Los procesos ffmpeg exceden los 2048 MB asignados en terraform/lxc.tf.",
            "evidence": [
                "RAM al 93.3% (1910/2048 MB) con tendencia +16.8%/h",
                "jellyfin: ffmpeg transcode worker killed: Cannot allocate memory (x2)",
            ],
            "recommended_actions": [
                "Aumentar memory.dedicated a 3072 MB para vmid=100 en terraform/lxc.tf",
                "Limitar hilos/sesiones simultáneas de transcodificación en Jellyfin",
            ],
        }
        return LlamaProcessResult(
            returncode=0,
            stdout=json.dumps(fake, ensure_ascii=False),
            stderr="",
        )

    runner = LlamaRunner(
        model_path=model_path,
        binary_path=binary_path,
        context_size=context_size,
        max_tokens=max_tokens,
        threads=threads,
        executor=_mock_executor if mock else None,
    )

    rss_before_mb = _get_process_rss_mb()
    run_res = await runner.generate_diagnosis(built_prompt.prompt_text)
    rss_after_mb = _get_process_rss_mb()
    llama_peak_rss_mb = _get_children_peak_rss_mb() if not mock else None

    return {
        "mode": "mock" if mock else "live_llama_cpp",
        "model": Path(model_path).name,
        "prompt_format": prompt_format,
        "threads": threads,
        "context_size": context_size,
        "prompt_tokens_est": built_prompt.estimated_tokens,
        "deterministic_prep_ms": deterministic_ms,
        "llm_cold_inference_ms": run_res.duration_ms,
        "python_peak_rss_mb": rss_after_mb or rss_before_mb,
        "llama_cli_peak_rss_mb": llama_peak_rss_mb,
        "diagnosis_severity": run_res.report.severity,
        "diagnosis_summary": run_res.report.summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark de latencia y RAM para ia-lxc")
    parser.add_argument(
        "--model",
        default="models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf",
        help="Ruta al modelo GGUF cuantizado",
    )
    parser.add_argument("--binary", default="llama-cli", help="Ruta al binario llama-cli")
    parser.add_argument(
        "--format",
        choices=("chatml", "gemma"),
        default="chatml",
        help="Plantilla de chat del modelo",
    )
    parser.add_argument("--threads", type=int, default=4, help="Hilos CPU para llama.cpp")
    parser.add_argument("--ctx", type=int, default=2048, help="Tamaño de contexto (-c)")
    parser.add_argument("--max-tokens", type=int, default=384, help="Máximo de tokens (-n)")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Simula llama-cli (útil en desarrollo sin modelo GGUF descargado)",
    )
    args = parser.parse_args()

    metrics = asyncio.run(
        run_benchmark(
            model_path=args.model,
            binary_path=args.binary,
            prompt_format=args.format,
            threads=args.threads,
            context_size=args.ctx,
            max_tokens=args.max_tokens,
            mock=args.mock,
        )
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())