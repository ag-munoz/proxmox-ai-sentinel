from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sqlite3
import sys
import time
from collections.abc import Callable, AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sentinel.collectors.logs import LogCollectionError, LogCollector
from sentinel.collectors.proxmox import LXCDetail, ProxmoxClient
from sentinel.config import Settings
from sentinel.llm.runner import LlamaRunner
from sentinel.llm.schemas import DiagnosisReport
from sentinel.rag.indexer import EmbedderProtocol, FastEmbedAdapter, IndexStats, InfraIndexer
from sentinel.rag.retriever import InfraRetriever
from sentinel.telegram import TelegramBot

logger = logging.getLogger("sentinel")

_ANALYTICAL_KEYWORDS: tuple[str, ...] = (
    "por que",
    "por qué",
    "porque",
    "error",
    "fallo",
    "log",
    "lento",
    "terraform",
    "ansible",
    "configur",
    "asignad",
    "puerto",
    "recomienda",
    "solucion",
    "diagnost",
    "analiz",
    "compar",
    "mas ram",
    "más ram",
    "mas cpu",
    "más cpu",
    "explica",
    "que pasa",
    "qué pasa",
)


@dataclass(frozen=True, slots=True)
class CheckCycleResult:
    """Resultado estructurado de una pasada periódica (--check)."""

    lxcs_checked: int
    anomalous_vmids: list[int]
    llm_invoked: bool
    alerts_sent: int
    suppressed_by_cooldown: int
    elapsed_ms: int


class ChatAnswer(BaseModel):
    """Respuesta unificada para interfaz de chat web, CLI --ask o Telegram."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: str
    used_llm: bool
    confidence: str = "high"
    target_vmid: int | None = None
    target_hostname: str | None = None
    sources: list[str] = Field(default_factory=list)
    duration_ms: int = Field(ge=0)


class AlertStateStore:
    """Almacén SQLite ligero para deduplicar alertas repetidas (cooldown) en --check."""

    def __init__(self, db_path: Path | str) -> None:
        path_str = str(db_path)
        if path_str != ":memory:":
            Path(path_str).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path_str)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alert_cooldowns (
                alert_key TEXT PRIMARY KEY,
                last_sent_ts REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> AlertStateStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def should_notify(
        self,
        alert_key: str,
        *,
        cooldown_seconds: int,
        now_ts: float | None = None,
    ) -> bool:
        """Devuelve True si no se ha notificado esta clave dentro de cooldown_seconds."""
        if cooldown_seconds <= 0:
            return True
        now = time.time() if now_ts is None else now_ts
        row = self._conn.execute(
            "SELECT last_sent_ts FROM alert_cooldowns WHERE alert_key = ?",
            (alert_key,),
        ).fetchone()
        if row is None:
            return True
        return (now - float(row[0])) >= cooldown_seconds

    def mark_notified(self, alert_key: str, *, now_ts: float | None = None) -> None:
        now = time.time() if now_ts is None else now_ts
        self._conn.execute(
            """
            INSERT INTO alert_cooldowns (alert_key, last_sent_ts)
            VALUES (?, ?)
            ON CONFLICT(alert_key) DO UPDATE SET last_sent_ts = excluded.last_sent_ts
            """,
            (alert_key, now),
        )
        self._conn.commit()

    def clear_vmid(self, vmid: int) -> None:
        """Limpia el cooldown cuando un contenedor vuelve a estado sano."""
        self._conn.execute(
            "DELETE FROM alert_cooldowns WHERE alert_key LIKE ?",
            (f"{vmid}:%",),
        )
        self._conn.commit()


class SentinelMonitor:
    """Coordinador principal: recolección determinista primero, IA local solo bajo demanda."""

    def __init__(
        self,
        settings: Settings,
        *,
        proxmox_factory: Callable[[], ProxmoxClient] | None = None,
        log_collector: LogCollector | None = None,
        llama_runner: LlamaRunner | None = None,
        embedder_factory: Callable[[], EmbedderProtocol] | None = None,
        telegram_bot: TelegramBot | None = None,
        state_store: AlertStateStore | None = None,
    ) -> None:
        self.settings = settings
        self._proxmox_factory = proxmox_factory or self._default_proxmox_client
        self.log_collector = log_collector or LogCollector(
            ssh_user=settings.ssh_user,
            ssh_key_path=settings.ssh_key_path,
            via_proxmox_host=settings.ssh_via_proxmox_host,
        )
        self.llama_runner = llama_runner or LlamaRunner(
            model_path=settings.llm_model_path,
            binary_path=settings.llama_binary_path,
            context_size=settings.llm_context_size,
            max_tokens=settings.llm_max_tokens,
            threads=settings.llm_threads,
            timeout=settings.llm_timeout,
        )
        self._embedder_factory = embedder_factory or FastEmbedAdapter
        self._telegram_bot = telegram_bot
        self._owns_state_store = state_store is None
        self.state_store = state_store or AlertStateStore(settings.state_db_path)

    def _default_proxmox_client(self) -> ProxmoxClient:
        threshold = min(
            self.settings.cpu_alert_threshold,
            self.settings.mem_alert_threshold,
        )
        return ProxmoxClient(
            base_url=self.settings.pve_url,
            token_id=self.settings.pve_token_id,
            token_secret=self.settings.pve_secret.get_secret_value(),
            node=self.settings.pve_node,
            verify_ssl=bool(self.settings.pve_verify_ssl),
            warning_threshold_pct=threshold,
        )

    def close(self) -> None:
        if self._owns_state_store:
            self.state_store.close()

    async def collect_all_details(self) -> list[LXCDetail]:
        """Obtiene telemetría y métricas RRD (1h) de todos los LXC en paralelo (<1 s)."""
        async with self._proxmox_factory() as pve:
            lxcs = await pve.list_lxcs()
            vmids = [int(item["vmid"]) for item in lxcs if "vmid" in item]
            if not vmids:
                return []
            details = await asyncio.gather(*(pve.get_lxc_detail(vmid) for vmid in vmids))
            return list(details)

    def _retrieve_rag_context(self, query: str, *, vmid: int | None = None) -> str | None:
        """Consulta el índice híbrido si existe en disco y libera ONNX de RAM inmediatamente."""
        db_path = Path(self.settings.rag_db_path)
        if not db_path.is_file():
            return None

        embedder = self._embedder_factory()
        try:
            with InfraRetriever(db_path, embedder=embedder) as retriever:
                result = retriever.search(query, top_k=3, vmid=vmid)
                if not result.chunks and vmid is not None:
                    result = retriever.search(query, top_k=3, vmid=None)
                return result.to_compact_context(max_tokens=420)
        finally:
            unload_fn = getattr(embedder, "unload", None)
            if callable(unload_fn):
                unload_fn()

    async def _collect_logs_safe(self, detail: LXCDetail) -> str:
        """Recolecta logs SSH si el LXC está activo y tiene destino configurado."""
        c = detail.current
        if c.status != "running":
            return f"[LXC {c.vmid} | {c.name}] Contenedor detenido (status={c.status}); sin logs SSH."

        target_host = self.settings.resolve_ssh_target(c.vmid)
        if not target_host:
            return f"[LXC {c.vmid} | {c.name}] Sin host SSH configurado para este CTID."

        try:
            report = await self.log_collector.collect_lxc_logs(
                vmid=c.vmid,
                target_host=target_host,
                hostname=c.name,
            )
            return report.compressed_text
        except LogCollectionError as exc:
            logger.warning("No se pudieron recolectar logs de %s (%d): %s", c.name, c.vmid, exc)
            return f"[LXC {c.vmid} | {c.name}] Error recolectando logs SSH: {exc}"

    @staticmethod
    def _format_quick_status_answer(
        details: list[LXCDetail],
        selected: LXCDetail | None,
    ) -> str:
        if selected is not None:
            c = selected.current
            base = (
                f"{c.name} (CTID {c.vmid}) está {c.status}: "
                f"CPU {c.cpu_pct:.1f}% ({c.cpus} vCPU), "
                f"RAM {c.mem_pct:.1f}% ({c.mem_bytes // (1024 * 1024)}/{c.maxmem_bytes // (1024 * 1024)} MB), "
                f"Swap {c.swap_pct:.1f}%, Disco {c.disk_pct:.1f}%."
            )
            if selected.warnings:
                warns = "; ".join(w.message for w in selected.warnings)
                return f"{base} Alertas activas: {warns}."
            return f"{base} Sin alertas activas."

        lines = [f"Estado actual de los {len(details)} contenedores LXC:"]
        for d in sorted(details, key=lambda item: item.current.vmid):
            c = d.current
            flag = "⚠️" if d.has_anomalies else "✅"
            lines.append(
                f"{flag} {c.vmid} ({c.name}) [{c.status}]: "
                f"CPU {c.cpu_pct:.1f}%, RAM {c.mem_pct:.1f}%, Swap {c.swap_pct:.1f}%, Disco {c.disk_pct:.1f}%"
            )
        return "\n".join(lines)

    async def ask(self, question: str) -> ChatAnswer:
        """Responde cualquier consulta sobre el homelab (ruta rápida o LLM efímero + RAG)."""
        started = time.perf_counter()
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("La consulta no puede estar vacía.")

        details = await self.collect_all_details()
        if not details:
            raise ValueError("No hay contenedores LXC disponibles en Proxmox.")

        by_vmid = {d.current.vmid: d for d in details}
        resolved_vmid = self.settings.resolve_vmid(cleaned_q)
        selected = by_vmid.get(resolved_vmid) if resolved_vmid is not None else None
        if selected is None:
            lowered = cleaned_q.lower()
            for d in details:
                if d.current.name.lower() in lowered:
                    selected = d
                    break

        lowered_q = cleaned_q.lower()
        needs_reasoning = any(kw in lowered_q for kw in _ANALYTICAL_KEYWORDS) or any(
            d.has_anomalies for d in ([selected] if selected else details)
        )

        # Ruta rápida determinista (<200 ms, sin despertar al LLM) para consultas directas de estado
        if not needs_reasoning:
            answer_text = self._format_quick_status_answer(details, selected)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return ChatAnswer(
                question=cleaned_q,
                answer=answer_text,
                used_llm=False,
                confidence="high",
                target_vmid=selected.current.vmid if selected else None,
                target_hostname=selected.current.name if selected else None,
                sources=["proxmox_api"],
                duration_ms=elapsed_ms,
            )

        # Ruta analítica con LLM efímero: incluye telemetría global de todos los LXC
        sources = ["proxmox_api"]
        logs_context: str | None = None
        target_for_logs = selected or next((d for d in details if d.has_anomalies), None)
        if target_for_logs is not None:
            logs_context = await self._collect_logs_safe(target_for_logs)
            sources.append(f"journalctl:{target_for_logs.current.vmid}")

        rag_vmid = selected.current.vmid if selected else None
        rag_context = self._retrieve_rag_context(cleaned_q, vmid=rag_vmid)
        if rag_context and "Sin fragmentos" not in rag_context:
            sources.append("rag_iac")

        chat_res = await self.llama_runner.answer_question(
            cleaned_q,
            telemetry=details,
            logs=logs_context,
            rag_context=rag_context,
            prompt_format=self.settings.llm_prompt_format,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return ChatAnswer(
            question=cleaned_q,
            answer=chat_res.response.answer,
            used_llm=True,
            confidence=chat_res.response.confidence,
            target_vmid=selected.current.vmid if selected else None,
            target_hostname=selected.current.name if selected else None,
            sources=sources,
            duration_ms=elapsed_ms,
        )

    async def ask_stream(self, question: str) -> AsyncIterator[dict[str, Any]]:
        """Emite eventos estructurados ('meta', 'token', 'done') para respuestas en streaming."""
        started = time.perf_counter()
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("La consulta no puede estar vacía.")

        details = await self.collect_all_details()
        if not details:
            raise ValueError("No hay contenedores LXC disponibles en Proxmox.")

        by_vmid = {d.current.vmid: d for d in details}
        resolved_vmid = self.settings.resolve_vmid(cleaned_q)
        selected = by_vmid.get(resolved_vmid) if resolved_vmid is not None else None
        if selected is None:
            lowered = cleaned_q.lower()
            for d in details:
                if d.current.name.lower() in lowered:
                    selected = d
                    break

        lowered_q = cleaned_q.lower()
        needs_reasoning = any(kw in lowered_q for kw in _ANALYTICAL_KEYWORDS) or any(
            d.has_anomalies for d in ([selected] if selected else details)
        )

        # Ruta rápida determinista: emite respuesta completa en un solo evento
        if not needs_reasoning:
            answer_text = self._format_quick_status_answer(details, selected)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            yield {
                "type": "meta",
                "used_llm": False,
                "target_vmid": selected.current.vmid if selected else None,
                "target_hostname": selected.current.name if selected else None,
                "sources": ["proxmox_api"],
            }
            yield {"type": "token", "text": answer_text}
            yield {"type": "done", "duration_ms": elapsed_ms}
            return

        # Ruta analítica con LLM efímero en streaming
        sources = ["proxmox_api"]
        logs_context: str | None = None
        target_for_logs = selected or next((d for d in details if d.has_anomalies), None)
        if target_for_logs is not None:
            logs_context = await self._collect_logs_safe(target_for_logs)
            sources.append(f"journalctl:{target_for_logs.current.vmid}")

        rag_vmid = selected.current.vmid if selected else None
        rag_context = self._retrieve_rag_context(cleaned_q, vmid=rag_vmid)
        if rag_context and "Sin fragmentos" not in rag_context:
            sources.append("rag_iac")

        yield {
            "type": "meta",
            "used_llm": True,
            "target_vmid": selected.current.vmid if selected else None,
            "target_hostname": selected.current.name if selected else None,
            "sources": sources,
        }

        async for chunk in self.llama_runner.stream_question(
            cleaned_q,
            telemetry=details,
            logs=logs_context,
            rag_context=rag_context,
            prompt_format=self.settings.llm_prompt_format,
        ):
            yield {"type": "token", "text": chunk}

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        yield {"type": "done", "duration_ms": elapsed_ms}

    async def diagnose_lxc(
        self,
        detail: LXCDetail,
        *,
        user_request: str | None = None,
    ) -> DiagnosisReport:
        """Ejecuta diagnóstico completo (logs + RAG + llama.cpp efímero) sobre un LXC."""
        c = detail.current
        request_text = (
            user_request.strip()
            if user_request and user_request.strip()
            else f"Diagnostica el estado y posibles anomalías del contenedor {c.name} (vmid={c.vmid})."
        )

        logs_context = await self._collect_logs_safe(detail)
        warn_terms = " ".join(w.code for w in detail.warnings)
        rag_query = f"{c.name} vmid {c.vmid} {warn_terms} {request_text}".strip()
        rag_context = self._retrieve_rag_context(rag_query, vmid=c.vmid)

        run_result = await self.llama_runner.diagnose(
            request_text,
            telemetry=detail,
            logs=logs_context,
            rag_context=rag_context,
            prompt_format=self.settings.llm_prompt_format,
        )
        return run_result.report

    async def diagnose_target(self, target: str | None = None) -> tuple[LXCDetail, DiagnosisReport]:
        """Resuelve un objetivo textual/numérico (o detecta el LXC anómalo) y lo diagnostica."""
        details = await self.collect_all_details()
        if not details:
            raise ValueError("No hay contenedores LXC disponibles en el nodo Proxmox.")

        by_vmid = {d.current.vmid: d for d in details}
        selected: LXCDetail | None = None

        if target and target.strip():
            resolved_vmid = self.settings.resolve_vmid(target)
            if resolved_vmid is None:
                # Buscar coincidencia parcial con el nombre real del LXC en Proxmox
                lowered = target.strip().lower()
                for d in details:
                    if lowered in d.current.name.lower():
                        selected = d
                        break
            else:
                selected = by_vmid.get(resolved_vmid)

            if selected is None:
                known = ", ".join(f"{d.current.vmid}:{d.current.name}" for d in details)
                raise ValueError(
                    f"No se encontró el contenedor '{target}'. Disponibles: {known}"
                )
        else:
            anomalous = [d for d in details if d.has_anomalies]
            if anomalous:
                selected = anomalous[0]
            else:
                known = ", ".join(f"{d.current.vmid}:{d.current.name}" for d in details)
                raise ValueError(
                    f"Todos los LXC están sanos. Indica cuál analizar (ej. /diagnostico 100). Disponibles: {known}"
                )

        user_prompt = (
            f"Diagnostica {selected.current.name} (vmid={selected.current.vmid}). "
            f"Consulta del operador: {target}"
            if target and target.strip()
            else None
        )
        report = await self.diagnose_lxc(selected, user_request=user_prompt)
        return selected, report

    async def run_check(self) -> CheckCycleResult:
        """Ejecuta una ronda de vigilancia determinista; despierta al LLM solo si hay anomalías."""
        started = time.perf_counter()
        details = await self.collect_all_details()

        anomalous: list[LXCDetail] = []
        for detail in details:
            if detail.has_anomalies:
                anomalous.append(detail)
            else:
                self.state_store.clear_vmid(detail.current.vmid)

        if not anomalous:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return CheckCycleResult(
                lxcs_checked=len(details),
                anomalous_vmids=[],
                llm_invoked=False,
                alerts_sent=0,
                suppressed_by_cooldown=0,
                elapsed_ms=elapsed_ms,
            )

        llm_invoked = False
        alerts_sent = 0
        suppressed = 0

        bot = self._telegram_bot
        owns_bot = False
        if bot is None and self.settings.telegram_bot_token is not None:
            bot = TelegramBot(
                token=self.settings.telegram_bot_token.get_secret_value(),
                allowed_chat_ids=self.settings.telegram_allowed_chat_ids,
            )
            owns_bot = True

        try:
            for detail in anomalous:
                vmid = detail.current.vmid
                codes_sig = "+".join(sorted(f"{w.code}:{w.severity}" for w in detail.warnings))
                alert_key = f"{vmid}:{codes_sig}"

                if not self.state_store.should_notify(
                    alert_key,
                    cooldown_seconds=self.settings.alert_cooldown_seconds,
                ):
                    suppressed += 1
                    continue

                report = await self.diagnose_lxc(detail)
                llm_invoked = True
                self.state_store.mark_notified(alert_key)

                if bot is not None:
                    sent = await bot.broadcast_alert(detail, report)
                    alerts_sent += sent
                else:
                    logger.warning(
                        "Anomalía diagnosticada en %s (%d) [%s]: %s",
                        detail.current.name,
                        vmid,
                        report.severity,
                        report.summary,
                    )
        finally:
            if owns_bot and bot is not None:
                await bot.aclose()

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return CheckCycleResult(
            lxcs_checked=len(details),
            anomalous_vmids=[d.current.vmid for d in anomalous],
            llm_invoked=llm_invoked,
            alerts_sent=alerts_sent,
            suppressed_by_cooldown=suppressed,
            elapsed_ms=elapsed_ms,
        )

    def index_infrastructure(self, infra_dir: Path | str | None = None) -> IndexStats:
        """Indexa de forma incremental Terraform/Ansible y descarga ONNX al finalizar."""
        target_dir = infra_dir or self.settings.infra_repo_path
        if not target_dir:
            raise ValueError("No se ha especificado ruta al repositorio de infraestructura.")

        embedder = self._embedder_factory()
        try:
            with InfraIndexer(self.settings.rag_db_path, embedder=embedder) as indexer:
                return indexer.index_directory(target_dir)
        finally:
            unload_fn = getattr(embedder, "unload", None)
            if callable(unload_fn):
                unload_fn()

    def build_telegram_bot(self) -> TelegramBot:
        """Construye el bot de Telegram conectado a los handlers de SentinelMonitor."""
        if self.settings.telegram_bot_token is None:
            raise ValueError("TELEGRAM_BOT_TOKEN no está configurado en .env.")

        async def _index_wrapper() -> str:
            stats = await asyncio.to_thread(self.index_infrastructure)
            return (
                f"Indexación completada: {stats.files_indexed} actualizados, "
                f"{stats.files_skipped} sin cambios, {stats.chunks_written} chunks."
            )

        return TelegramBot(
            token=self.settings.telegram_bot_token.get_secret_value(),
            allowed_chat_ids=self.settings.telegram_allowed_chat_ids,
            on_status=self.collect_all_details,
            on_diagnose=self.diagnose_target,
            on_index=_index_wrapper,
            on_ask=self.ask,
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sentinel",
        description="proxmox-ai-sentinel — Agente AIOps determinista + LLM efímero",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Ejecuta una comprobación rápida (ideal para systemd timer cada 10 min).",
    )
    mode.add_argument(
        "--bot",
        action="store_true",
        help="Inicia el bot interactivo de Telegram en modo long-polling.",
    )
    mode.add_argument(
        "--web",
        action="store_true",
        help="Inicia el servidor HTTP de consultas (/api/chat y recuadro web).",
    )
    mode.add_argument(
        "--ask",
        metavar="QUESTION",
        help="Formula una pregunta en lenguaje natural sobre el estado o IaC del homelab.",
    )
    mode.add_argument(
        "--diagnose",
        metavar="TARGET",
        help="Ejecuta un diagnóstico bajo demanda sobre un servicio o CTID (ej. media o 100).",
    )
    mode.add_argument(
        "--index",
        nargs="?",
        const="__FROM_SETTINGS__",
        metavar="DIR",
        help="Indexa el repositorio Terraform/Ansible en SQLite FTS5 + sqlite-vec.",
    )
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    settings = Settings()  # type: ignore[call-arg]
    monitor = SentinelMonitor(settings)
    try:
        if args.check:
            result = await monitor.run_check()
            logger.info(
                "Check completado en %dms: %d LXC revisados, anomalías=%s, llm=%s, alertas=%d",
                result.elapsed_ms,
                result.lxcs_checked,
                result.anomalous_vmids,
                result.llm_invoked,
                result.alerts_sent,
            )
            return 0

        if args.ask is not None:
            ans = await monitor.ask(args.ask)
            print(json.dumps(ans.model_dump(), ensure_ascii=False, indent=2))
            return 0

        if args.diagnose is not None:
            _, report = await monitor.diagnose_target(args.diagnose)
            print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
            return 0

        if args.index is not None:
            repo_dir = None if args.index == "__FROM_SETTINGS__" else args.index
            stats = monitor.index_infrastructure(repo_dir)
            print(json.dumps(stats.model_dump(), ensure_ascii=False, indent=2))
            return 0

        if args.web:
            from sentinel.web import SentinelWebServer

            token = (
                settings.web_api_token.get_secret_value()
                if settings.web_api_token is not None
                else None
            )
            server = SentinelWebServer(
                monitor,
                host=settings.web_host,
                port=settings.web_port,
                cors_origins=settings.web_cors_origins,
                api_token=token,
            )
            await server.serve_forever()
            return 0

        if args.bot:
            async with monitor.build_telegram_bot() as bot:
                logger.info("Iniciando bot de Telegram de proxmox-ai-sentinel...")
                await bot.run_polling()
            return 0

        return 1
    finally:
        monitor.close()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _parse_args(argv)
    try:
        return asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        logger.error("Error fatal en sentinel: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())