from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from sentinel.collectors.logs import LXCLogReport
from sentinel.collectors.proxmox import (
    LXCDetail,
    LXCStatusCurrent,
    LXCWarning,
    RRDSummary,
)
from sentinel.llm.prompt import PromptBuilder
from sentinel.llm.runner import (
    LlamaExecutionError,
    LlamaProcessResult,
    LlamaRunner,
)
from sentinel.llm.schemas import (
    DIAGNOSIS_GBNF_GRAMMAR,
    DiagnosisParseError,
    DiagnosisReport,
)
from sentinel.rag.retriever import RetrievalResult, RetrievedChunk


def _sample_lxc_detail() -> LXCDetail:
    return LXCDetail(
        current=LXCStatusCurrent(
            vmid=100,
            name="media-lxc",
            status="running",
            cpu_pct=42.5,
            cpus=2,
            mem_bytes=1850 * 1024 * 1024,
            maxmem_bytes=2048 * 1024 * 1024,
            mem_pct=90.33,
            swap_bytes=450 * 1024 * 1024,
            maxswap_bytes=512 * 1024 * 1024,
            swap_pct=87.89,
            disk_bytes=14 * 1024**3,
            maxdisk_bytes=32 * 1024**3,
            disk_pct=43.75,
            uptime_seconds=7200,
        ),
        rrd=RRDSummary(
            sample_count=60,
            cpu_avg_pct=35.0,
            cpu_peak_pct=78.0,
            mem_avg_pct=82.0,
            mem_peak_pct=91.5,
            mem_trend_delta_pct=14.2,
            swap_peak_pct=88.0,
        ),
        warnings=[
            LXCWarning(
                code="high_memory",
                severity="warning",
                metric="mem_pct",
                current_value=90.33,
                threshold=85.0,
                message="RAM alta: 90.3% (umbral 85%)",
            )
        ],
    )


def test_gbnf_grammar_defines_root_and_matches_schema_fields() -> None:
    rule_defs = set(re.findall(r"^([a-zA-Z0-9_-]+)\s*::=", DIAGNOSIS_GBNF_GRAMMAR, re.MULTILINE))
    assert "root" in rule_defs
    assert {"severity-enum", "confidence-enum", "positive-int", "non-empty-string", "string-array", "ws"}.issubset(
        rule_defs
    )

    # Verificar que todas las claves de DiagnosisReport aparecen en la regla root
    grammar_keys = re.findall(r'\\"([a-z_]+)\\":', DIAGNOSIS_GBNF_GRAMMAR)
    assert grammar_keys == list(DiagnosisReport.model_fields.keys())


def test_diagnosis_report_parses_clean_and_noisy_llm_output() -> None:
    payload = {
        "vmid": 100,
        "hostname": "media-lxc",
        "severity": "warning",
        "confidence": "high",
        "summary": "Saturación de RAM y swap en media-lxc por transcodificación de Jellyfin.",
        "root_cause": "Jellyfin supera los 2048 MB asignados en Terraform con tendencia creciente (+14.2%/h).",
        "evidence": [
            "RAM actual al 90.3% (1850/2048 MB) y pico 1h de 91.5%",
            "Swap al 87.9% (450/512 MB)",
        ],
        "recommended_actions": [
            "Incrementar memory.dedicated a 3072 MB en terraform/lxc.tf para vmid 100",
            "Limitar sesiones simultáneas de transcodificación en Jellyfin",
        ],
    }

    # Caso 1: JSON limpio
    rep_clean = DiagnosisReport.from_llm_output(json.dumps(payload, ensure_ascii=False))
    assert rep_clean.vmid == 100
    assert rep_clean.severity == "warning"
    assert len(rep_clean.evidence) == 2

    # Caso 2: Eco del prompt con bloques Terraform { ... } antes del JSON final
    noisy = (
        '<|im_start|>user\nresource "proxmox_lxc" "media" { vmid = 100 }\n<|im_end|>\n'
        f"<|im_start|>assistant\n```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
    )
    rep_noisy = DiagnosisReport.from_llm_output(noisy)
    assert rep_noisy == rep_clean


def test_diagnosis_report_raises_on_invalid_json_or_schema() -> None:
    with pytest.raises(DiagnosisParseError, match="vacía"):
        DiagnosisReport.from_llm_output("   ")

    with pytest.raises(DiagnosisParseError, match="No se encontró"):
        DiagnosisReport.from_llm_output("Salida sin estructura JSON")

    with pytest.raises(DiagnosisParseError, match="DiagnosisReport"):
        DiagnosisReport.from_llm_output('{"vmid": 50, "severity": "unknown"}')


def test_prompt_builder_supports_chatml_and_gemma_templates() -> None:
    detail = _sample_lxc_detail()
    log_report = LXCLogReport(
        vmid=100,
        hostname="media-lxc",
        raw_line_count=4,
        unique_group_count=1,
        groups=[],
        compressed_text="[LXC 100 | media-lxc] 4 err -> 1 patrones:\n- jellyfin (x4): Out of memory",
        estimated_tokens=25,
        truncated=False,
    )
    rag_res = RetrievalResult(
        query="media-lxc memory",
        chunks=[
            RetrievedChunk(
                chunk_id=1,
                source_path="terraform/lxc.tf",
                file_type="tf",
                heading='resource "proxmox_lxc" "media"',
                vmid=100,
                content='resource "proxmox_lxc" "media" {\n  vm_id = 100\n  memory = 2048\n}',
                rrf_score=0.032,
                vec_rank=1,
                fts_rank=1,
            )
        ],
    )

    chatml_prompt = PromptBuilder(prompt_format="chatml", max_prompt_tokens=1500).build(
        "Analiza la alerta de memoria en media-lxc",
        telemetry=detail,
        logs=log_report,
        rag_context=rag_res,
    )
    assert chatml_prompt.prompt_text.startswith("<|im_start|>system\n")
    assert chatml_prompt.prompt_text.endswith("<|im_start|>assistant\n")
    assert "### TELEMETRÍA PROXMOX" in chatml_prompt.prompt_text
    assert "### LOGS JOURNALCTL" in chatml_prompt.prompt_text
    assert "### INFRAESTRUCTURA (TERRAFORM / ANSIBLE)" in chatml_prompt.prompt_text
    assert chatml_prompt.estimated_tokens <= 1500
    assert chatml_prompt.truncated_sections == []

    gemma_prompt = PromptBuilder(prompt_format="gemma", max_prompt_tokens=1500).build(
        "Analiza media-lxc",
        telemetry=detail,
    )
    assert gemma_prompt.prompt_text.startswith("<start_of_turn>user\n")
    assert "<start_of_turn>system" not in gemma_prompt.prompt_text
    assert gemma_prompt.prompt_text.endswith("<start_of_turn>model\n")
    assert gemma_prompt.estimated_tokens <= 1500


def test_prompt_builder_enforces_strict_token_ceiling_on_oversized_inputs() -> None:
    huge_logs = "\n".join(f"- worker (x1): Error crítico detallado número {i} en pipeline" for i in range(120))
    huge_rag = "\n".join(f'resource "null_resource" "r_{i}" {{ trig = "{i}" }}' for i in range(120))

    builder = PromptBuilder(prompt_format="chatml", max_prompt_tokens=650)
    built = builder.build(
        "Diagnostica fuga de memoria",
        telemetry=_sample_lxc_detail(),
        logs=huge_logs,
        rag_context=huge_rag,
    )

    assert built.estimated_tokens <= 650
    assert "logs" in built.truncated_sections
    assert "rag" in built.truncated_sections


@pytest.mark.asyncio
async def test_llama_runner_diagnose_writes_and_cleans_gbnf_grammar() -> None:
    captured_cmd: list[str] = []
    grammar_existed_during_run = False
    grammar_content_during_run = ""
    grammar_path_seen: Path | None = None

    async def fake_executor(cmd: list[str], timeout: float) -> LlamaProcessResult:
        nonlocal captured_cmd, grammar_existed_during_run, grammar_content_during_run, grammar_path_seen
        captured_cmd = cmd
        gf_idx = cmd.index("--grammar-file") + 1
        grammar_path_seen = Path(cmd[gf_idx])
        grammar_existed_during_run = grammar_path_seen.is_file()
        grammar_content_during_run = grammar_path_seen.read_text(encoding="utf-8")

        response_json = {
            "vmid": 100,
            "hostname": "media-lxc",
            "severity": "warning",
            "confidence": "high",
            "summary": "RAM al 90.3% en media-lxc por consumo sostenido de Jellyfin.",
            "root_cause": "El contenedor tiene 2048 MB asignados y muestra tendencia positiva de +14.2% en la última hora.",
            "evidence": ["RAM 1850/2048 MB (90.3%)", "Swap 87.9%"],
            "recommended_actions": ["Ampliar RAM a 3072 MB en Terraform"],
        }
        return LlamaProcessResult(
            returncode=0,
            stdout=json.dumps(response_json, ensure_ascii=False),
            stderr="",
        )

    runner = LlamaRunner(
        model_path="/models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf",
        binary_path="/usr/local/bin/llama-cli",
        context_size=2048,
        max_tokens=320,
        threads=4,
        executor=fake_executor,
    )

    result = await runner.diagnose(
        "Diagnostica media-lxc",
        telemetry=_sample_lxc_detail(),
        prompt_format="chatml",
    )

    assert result.report.vmid == 100
    assert result.report.severity == "warning"
    assert "--single-turn" in captured_cmd
    assert "--no-display-prompt" in captured_cmd
    assert "-c" in captured_cmd and captured_cmd[captured_cmd.index("-c") + 1] == "2048"
    assert grammar_existed_during_run is True
    assert "severity-enum" in grammar_content_during_run
    # El fichero temporal .gbnf debe eliminarse automáticamente tras terminar
    assert grammar_path_seen is not None
    assert not grammar_path_seen.exists()


@pytest.mark.asyncio
async def test_llama_runner_handles_timeout_nonzero_exit_and_missing_files(tmp_path: Path) -> None:
    # 1. Timeout
    async def timeout_executor(cmd: list[str], timeout: float) -> LlamaProcessResult:
        raise asyncio.TimeoutError

    runner_timeout = LlamaRunner(
        model_path="model.gguf",
        timeout=2.0,
        executor=timeout_executor,
    )
    with pytest.raises(LlamaExecutionError, match="Timeout"):
        await runner_timeout.generate_diagnosis("<|im_start|>user\nhola<|im_end|>\n")

    # 2. Código de salida != 0
    async def fail_executor(cmd: list[str], timeout: float) -> LlamaProcessResult:
        return LlamaProcessResult(returncode=1, stdout="", stderr="failed to load model")

    runner_fail = LlamaRunner(model_path="model.gguf", executor=fail_executor)
    with pytest.raises(LlamaExecutionError, match="failed to load model"):
        await runner_fail.generate_diagnosis("<|im_start|>user\nhola<|im_end|>\n")

    # 3. Validación real de rutas en disco cuando no hay mock executor
    runner_missing = LlamaRunner(
        model_path=tmp_path / "inexistente.gguf",
        binary_path=tmp_path / "llama-cli-no-existe",
    )
    with pytest.raises(LlamaExecutionError, match="modelo GGUF"):
        await runner_missing.generate_diagnosis("<|im_start|>user\nhola<|im_end|>\n")