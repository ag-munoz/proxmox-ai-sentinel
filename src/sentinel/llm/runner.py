from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
import codecs
from collections.abc import Awaitable, Callable, Sequence, AsyncIterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sentinel.collectors.logs import LXCLogReport
from sentinel.collectors.proxmox import LXCDetail
from sentinel.llm.prompt import PromptBuilder, PromptFormat, estimate_tokens
from sentinel.llm.schemas import (
    CHAT_GBNF_GRAMMAR,
    DIAGNOSIS_GBNF_GRAMMAR,
    ChatResponse,
    DiagnosisParseError,
    DiagnosisReport,
)
from sentinel.rag.retriever import RetrievalResult



class LlamaExecutionError(RuntimeError):
    """Error durante la invocación del subproceso llama-cli o validación de su salida."""


class LlamaProcessResult(BaseModel):
    """Resultado crudo devuelto por la ejecución de llama-cli."""

    model_config = ConfigDict(frozen=True)

    returncode: int
    stdout: str
    stderr: str


class LlamaRunResult(BaseModel):
    """Resultado de un diagnóstico estructurado validado contra DiagnosisReport."""

    model_config = ConfigDict(frozen=True)

    report: DiagnosisReport
    raw_output: str
    duration_ms: int = Field(ge=0)
    prompt_tokens_est: int = Field(ge=0)


LlamaDiagnosisResult = LlamaRunResult


class LlamaChatResult(BaseModel):
    """Resultado de una consulta conversacional validada contra ChatResponse."""

    model_config = ConfigDict(frozen=True)

    response: ChatResponse
    raw_output: str
    duration_ms: int = Field(ge=0)
    prompt_tokens_est: int = Field(ge=0)


LlamaExecutor = Callable[[list[str], float], Awaitable[LlamaProcessResult]]


class LlamaRunner:
    """Ejecutor efímero de llama.cpp (llama-cli) con gramática GBNF y liberación inmediata de RAM."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        binary_path: str | Path = "llama-cli",
        context_size: int = 2048,
        max_tokens: int = 384,
        threads: int = 4,
        timeout: float = 45.0,
        executor: LlamaExecutor | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.binary_path = Path(binary_path)
        self.context_size = context_size
        self.max_tokens = max_tokens
        self.threads = threads
        self.timeout = timeout
        self._executor: LlamaExecutor = executor or self._default_subprocess_executor

    def _check_runtime_files(self) -> None:
        if not self.model_path.is_file():
            raise LlamaExecutionError(f"No se encontró el modelo GGUF en: {self.model_path}")
        binary_str = str(self.binary_path)
        if not self.binary_path.is_file() and shutil.which(binary_str) is None:
            raise LlamaExecutionError(f"No se encontró el binario llama-cli en: {binary_str}")

    async def _default_subprocess_executor(
        self,
        cmd: list[str],
        timeout: float,
    ) -> LlamaProcessResult:
        self._check_runtime_files()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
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
            returncode=proc.returncode if proc.returncode is not None else 1,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
        )

    def build_command(
        self,
        prompt: str,
        *,
        grammar_file: Path | None = None,
    ) -> list[str]:
        cmd = [
            str(self.binary_path),
            "-m",
            str(self.model_path),
            "-c",
            str(self.context_size),
            "-n",
            str(self.max_tokens),
            "-t",
            str(self.threads),
            "--temp",
            "0.1",
            "--simple-io",
            "--single-turn",
            "--no-display-prompt",
            "-p",
            prompt,
        ]
        if grammar_file is not None:
            cmd.extend(["--grammar-file", str(grammar_file)])
        return cmd

    async def _execute_with_grammar(
        self,
        prompt: str,
        grammar: str,
    ) -> tuple[str, int, int]:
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

            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return proc_result.stdout, elapsed_ms, prompt_tokens
        finally:
            if tmp_grammar_path is not None:
                tmp_grammar_path.unlink(missing_ok=True)

    async def generate_diagnosis(
        self,
        prompt: str,
        *,
        grammar: str = DIAGNOSIS_GBNF_GRAMMAR,
    ) -> LlamaRunResult:
        """Lanza llama-cli para generar un DiagnosisReport validado."""
        raw_out, elapsed_ms, prompt_tokens = await self._execute_with_grammar(prompt, grammar)
        try:
            report = DiagnosisReport.from_llm_output(raw_out)
        except DiagnosisParseError as exc:
            raise LlamaExecutionError(str(exc)) from exc

        return LlamaRunResult(
            report=report,
            raw_output=raw_out,
            duration_ms=elapsed_ms,
            prompt_tokens_est=prompt_tokens,
        )

    async def diagnose(
        self,
        request: str,
        *,
        telemetry: LXCDetail | Sequence[LXCDetail] | str | None = None,
        logs: LXCLogReport | Sequence[LXCLogReport] | str | None = None,
        rag_context: RetrievalResult | str | None = None,
        prompt_builder: PromptBuilder | None = None,
        prompt_format: PromptFormat = "chatml",
    ) -> LlamaRunResult:
        """Construye un prompt acotado en tokens y ejecuta el diagnóstico efímero."""
        builder = prompt_builder or PromptBuilder(
            prompt_format=prompt_format,
            max_prompt_tokens=max(300, self.context_size - self.max_tokens - 64),
        )
        built = builder.build(
            request,
            telemetry=telemetry,
            logs=logs,
            rag_context=rag_context,
        )
        return await self.generate_diagnosis(built.prompt_text)

    async def generate_chat(
        self,
        prompt: str,
        *,
        grammar: str = CHAT_GBNF_GRAMMAR,
    ) -> LlamaChatResult:
        """Lanza llama-cli para responder una consulta conversacional en JSON limpio."""
        raw_out, elapsed_ms, prompt_tokens = await self._execute_with_grammar(prompt, grammar)
        try:
            chat_resp = ChatResponse.from_llm_output(raw_out)
        except DiagnosisParseError as exc:
            raise LlamaExecutionError(str(exc)) from exc

        return LlamaChatResult(
            response=chat_resp,
            raw_output=raw_out,
            duration_ms=elapsed_ms,
            prompt_tokens_est=prompt_tokens,
        )

    async def answer_question(
        self,
        question: str,
        *,
        telemetry: LXCDetail | Sequence[LXCDetail] | str | None = None,
        logs: LXCLogReport | Sequence[LXCLogReport] | str | None = None,
        rag_context: RetrievalResult | str | None = None,
        prompt_builder: PromptBuilder | None = None,
        prompt_format: PromptFormat = "chatml",
    ) -> LlamaChatResult:
        """Construye un prompt de consulta y ejecuta inferencia efímera."""
        builder = prompt_builder or PromptBuilder(
            prompt_format=prompt_format,
            max_prompt_tokens=max(300, self.context_size - self.max_tokens - 64),
        )
        built = builder.build_chat(
            question,
            telemetry=telemetry,
            logs=logs,
            rag_context=rag_context,
        )
        return await self.generate_chat(built.prompt_text)

    async def stream_prompt(self, prompt: str) -> AsyncIterator[str]:
        """Lanza llama-cli sin gramática JSON y emite fragmentos UTF-8 según se generan."""
        prompt_tokens = estimate_tokens(prompt)
        if prompt_tokens + self.max_tokens > self.context_size:
            raise LlamaExecutionError(
                f"Presupuesto de contexto excedido ({prompt_tokens} + {self.max_tokens} > {self.context_size})"
            )

        self._check_runtime_files()
        cmd = self.build_command(prompt, grammar_file=None)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        deadline = time.monotonic() + self.timeout

        try:
            assert proc.stdout is not None
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LlamaExecutionError(
                        f"Timeout ({self.timeout}s) ejecutando streaming en llama-cli"
                    )

                try:
                    chunk = await asyncio.wait_for(proc.stdout.read(64), timeout=remaining)
                except asyncio.TimeoutError as exc:
                    raise LlamaExecutionError(
                        f"Timeout ({self.timeout}s) ejecutando streaming en llama-cli"
                    ) from exc

                if not chunk:
                    break

                text = decoder.decode(chunk, final=False)
                if text:
                    yield text

            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail

            await proc.wait()
            if proc.returncode not in (0, None):
                stderr_b = await proc.stderr.read() if proc.stderr else b""
                err_tail = stderr_b.decode("utf-8", errors="replace").strip()[-300:]
                raise LlamaExecutionError(
                    f"llama-cli finalizó con código {proc.returncode}: {err_tail}"
                )
        finally:
            # Garantiza liberar los 2 GB de RAM incluso si el cliente cierra la conexión web
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def stream_question(
        self,
        question: str,
        *,
        telemetry: LXCDetail | Sequence[LXCDetail] | str | None = None,
        logs: LXCLogReport | Sequence[LXCLogReport] | str | None = None,
        rag_context: RetrievalResult | str | None = None,
        prompt_builder: PromptBuilder | None = None,
        prompt_format: PromptFormat = "chatml",
    ) -> AsyncIterator[str]:
        """Construye el prompt de chat y emite la respuesta token a token."""
        builder = prompt_builder or PromptBuilder(
            prompt_format=prompt_format,
            max_prompt_tokens=max(300, self.context_size - self.max_tokens - 64),
        )
        built = builder.build_chat_stream(
            question,
            telemetry=telemetry,
            logs=logs,
            rag_context=rag_context,
        )
        async for token_chunk in self.stream_prompt(built.prompt_text):
            yield token_chunk