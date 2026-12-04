from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sentinel.collectors.logs import LXCLogReport, estimate_tokens
from sentinel.collectors.proxmox import LXCDetail
from sentinel.llm.prompt import PromptBuilder, PromptFormat
from sentinel.llm.schemas import (
    DIAGNOSIS_GBNF_GRAMMAR,
    DiagnosisParseError,
    DiagnosisReport,
)
from sentinel.rag.retriever import RetrievalResult


class LlamaExecutionError(RuntimeError):
    """Error ejecutando llama.cpp (llama-cli) o validando su salida estructurada."""


@dataclass(frozen=True, slots=True)
class LlamaProcessResult:
    """Resultado crudo del subproceso llama-cli."""

    returncode: int
    stdout: str
    stderr: str


LlamaExecutor = Callable[[list[str], float], Awaitable[LlamaProcessResult]]


class LlamaRunResult(BaseModel):
    """Resultado completo de una inferencia efímera validada."""

    model_config = ConfigDict(frozen=True)

    report: DiagnosisReport
    raw_output: str
    duration_ms: int = Field(ge=0)
    prompt_tokens_est: int = Field(ge=0)


async def _default_llama_executor(cmd: list[str], timeout: float) -> LlamaProcessResult:
    """Ejecuta llama-cli de forma efímera y mata el proceso si excede timeout."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise

    return LlamaProcessResult(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=stdout_b.decode("utf-8", errors="replace"),
        stderr=stderr_b.decode("utf-8", errors="replace"),
    )


class LlamaRunner:
    """Ejecutor efímero de llama.cpp (llama-cli) con gramática GBNF estricta."""

    def __init__(
        self,
        *,
        model_path: Path | str,
        binary_path: Path | str = "llama-cli",
        context_size: int = 2048,
        max_tokens: int = 384,
        threads: int = 4,
        temperature: float = 0.1,
        top_p: float = 0.9,
        repeat_penalty: float = 1.05,
        timeout: float = 45.0,
        no_display_prompt: bool = True,
        single_turn: bool = True,
        extra_args: Sequence[str] = (),
        executor: LlamaExecutor | None = None,
        validate_paths: bool = True,
    ) -> None:
        if context_size < 512:
            raise ValueError("context_size debe ser al menos 512 tokens.")
        if max_tokens < 64:
            raise ValueError("max_tokens debe ser al menos 64 tokens.")
        if threads < 1:
            raise ValueError("threads debe ser >= 1.")

        self.model_path = Path(model_path)
        self.binary_path = str(binary_path)
        self.context_size = context_size
        self.max_tokens = max_tokens
        self.threads = threads
        self.temperature = temperature
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
        self.timeout = timeout
        self.no_display_prompt = no_display_prompt
        self.single_turn = single_turn
        self.extra_args = tuple(extra_args)
        self._executor = executor or _default_llama_executor
        self._validate_paths = validate_paths and (executor is None)

    def _check_runtime_files(self) -> None:
        if not self._validate_paths:
            return
        if not self.model_path.is_file():
            raise LlamaExecutionError(
                f"No se encuentra el modelo GGUF en: {self.model_path}"
            )
        bin_path = Path(self.binary_path)
        if not bin_path.is_file() and shutil.which(self.binary_path) is None:
            raise LlamaExecutionError(
                f"No se encuentra el binario llama-cli: {self.binary_path}"
            )

    def build_command(
        self,
        prompt: str,
        *,
        grammar_file: Path | str | None = None,
    ) -> list[str]:
        """Construye la línea de comandos exacta para llama-cli."""
        cmd = [
            self.binary_path,
            "-m",
            str(self.model_path),
            "-c",
            str(self.context_size),
            "-n",
            str(self.max_tokens),
            "-t",
            str(self.threads),
            "--temp",
            f"{self.temperature:.2f}",
            "--top-p",
            f"{self.top_p:.2f}",
            "--repeat-penalty",
            f"{self.repeat_penalty:.2f}",
        ]
        if self.no_display_prompt:
            cmd.append("--no-display-prompt")
        if self.single_turn:
            cmd.append("--single-turn")
        if grammar_file is not None:
            cmd.extend(["--grammar-file", str(grammar_file)])
        if self.extra_args:
            cmd.extend(self.extra_args)
        cmd.extend(["-p", prompt])
        return cmd

    async def generate_diagnosis(
        self,
        prompt: str,
        *,
        grammar: str = DIAGNOSIS_GBNF_GRAMMAR,
    ) -> LlamaRunResult:
        """Lanza llama-cli con gramática GBNF, valida DiagnosisReport y libera RAM al terminar."""
        self._check_runtime_files()
        prompt_tokens = estimate_tokens(prompt)
        if prompt_tokens + self.max_tokens > self.context_size:
            raise LlamaExecutionError(
                f"Presupuesto de contexto excedido ({prompt_tokens} + {self.max_tokens} > {self.context_size})"
            )

        tmp_grammar_path: Path | None = None
        started = time.perf_counter()

        try:
            if grammar.strip():
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".gbnf",
                    encoding="utf-8",
                    delete=False,
                ) as tmp_file:
                    tmp_file.write(grammar)
                    tmp_grammar_path = Path(tmp_file.name)

            cmd = self.build_command(prompt, grammar_file=tmp_grammar_path)

            try:
                proc_result = await self._executor(cmd, self.timeout)
            except asyncio.TimeoutError as exc:
                raise LlamaExecutionError(
                    f"Timeout ({self.timeout}s) ejecutando inferencia en llama-cli"
                ) from exc
            except OSError as exc:
                raise LlamaExecutionError(
                    f"No se pudo lanzar llama-cli ({self.binary_path}): {exc}"
                ) from exc

            if proc_result.returncode != 0:
                err_tail = proc_result.stderr.strip()[-300:] or f"exit code {proc_result.returncode}"
                raise LlamaExecutionError(
                    f"llama-cli finalizó con código {proc_result.returncode}: {err_tail}"
                )

            try:
                report = DiagnosisReport.from_llm_output(proc_result.stdout)
            except DiagnosisParseError as exc:
                raise LlamaExecutionError(str(exc)) from exc

            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return LlamaRunResult(
                report=report,
                raw_output=proc_result.stdout,
                duration_ms=elapsed_ms,
                prompt_tokens_est=prompt_tokens,
            )
        finally:
            if tmp_grammar_path is not None:
                tmp_grammar_path.unlink(missing_ok=True)

    async def diagnose(
        self,
        user_request: str,
        *,
        telemetry: LXCDetail | Sequence[LXCDetail] | str | None = None,
        logs: LXCLogReport | Sequence[LXCLogReport] | str | None = None,
        rag_context: RetrievalResult | str | None = None,
        prompt_builder: PromptBuilder | None = None,
        prompt_format: PromptFormat = "chatml",
        grammar: str = DIAGNOSIS_GBNF_GRAMMAR,
    ) -> LlamaRunResult:
        """Construye el prompt acotado en tokens y ejecuta el diagnóstico efímero."""
        builder = prompt_builder or PromptBuilder(
            prompt_format=prompt_format,
            max_prompt_tokens=max(300, self.context_size - self.max_tokens - 64),
        )
        built = builder.build(
            user_request,
            telemetry=telemetry,
            logs=logs,
            rag_context=rag_context,
        )
        return await self.generate_diagnosis(built.prompt_text, grammar=grammar)