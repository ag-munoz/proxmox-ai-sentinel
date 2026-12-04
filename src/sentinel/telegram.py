from __future__ import annotations

import asyncio
import html
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx

from sentinel.collectors.proxmox import LXCDetail
from sentinel.llm.schemas import DiagnosisReport

logger = logging.getLogger(__name__)

StatusHandler = Callable[[], Awaitable[list[LXCDetail]]]
DiagnoseHandler = Callable[[str], Awaitable[tuple[LXCDetail, DiagnosisReport]]]
IndexHandler = Callable[[], Awaitable[str]]
AskHandler = Callable[[str], Awaitable[Any]]

_SEVERITY_ICON: dict[str, str] = {
    "healthy": "🟢",
    "warning": "🟡",
    "critical": "🔴",
}


def format_status_message(details: Sequence[LXCDetail]) -> str:
    """Formatea en HTML compacto el estado determinista de todos los LXC."""
    if not details:
        return "ℹ️ No se encontraron contenedores LXC en el nodo Proxmox."

    anomalies = sum(1 for d in details if d.has_anomalies)
    header_icon = "🟡" if anomalies else "🟢"
    lines: list[str] = [
        f"{header_icon} <b>Estado Homelab Proxmox</b> ({len(details)} LXC, {anomalies} con alertas)"
    ]

    for d in sorted(details, key=lambda item: item.current.vmid):
        c = d.current
        icon = "🔴" if any(w.severity == "critical" for w in d.warnings) else (
            "🟡" if d.has_anomalies else "🟢"
        )
        name = html.escape(c.name)
        status = html.escape(c.status)
        lines.append(
            f"\n{icon} <b>{c.vmid} ({name})</b> [{status}]\n"
            f"   CPU: <code>{c.cpu_pct:.1f}%</code> | "
            f"RAM: <code>{c.mem_pct:.1f}%</code> | "
            f"Swap: <code>{c.swap_pct:.1f}%</code> | "
            f"Disk: <code>{c.disk_pct:.1f}%</code>"
        )
        for warn in d.warnings:
            lines.append(f"   ⚠️ {html.escape(warn.message)}")

    return "\n".join(lines)


def format_diagnosis_message(
    detail: LXCDetail,
    report: DiagnosisReport,
    *,
    is_alert: bool = False,
) -> str:
    """Formatea un DiagnosisReport estructurado en HTML seguro para Telegram."""
    sev_icon = _SEVERITY_ICON.get(report.severity, "⚪")
    prefix = "🚨 <b>ALERTA PROACTIVA</b>" if is_alert else "🩺 <b>DIAGNÓSTICO LXC</b>"
    hostname = html.escape(report.hostname)
    summary = html.escape(report.summary)
    root_cause = html.escape(report.root_cause)

    c = detail.current
    lines: list[str] = [
        f"{prefix} — {sev_icon} <b>{report.vmid} ({hostname})</b>",
        f"Gravedad: <code>{report.severity.upper()}</code> | Confianza: <code>{report.confidence}</code>",
        f"Métricas: CPU <code>{c.cpu_pct:.1f}%</code> | RAM <code>{c.mem_pct:.1f}%</code> | Swap <code>{c.swap_pct:.1f}%</code>",
        "",
        f"<b>Resumen:</b> {summary}",
        f"<b>Causa raíz:</b> {root_cause}",
    ]

    if report.evidence:
        lines.append("\n<b>Evidencias:</b>")
        for item in report.evidence:
            lines.append(f"• {html.escape(item)}")

    if report.recommended_actions:
        lines.append("\n<b>Acciones recomendadas:</b>")
        for idx, action in enumerate(report.recommended_actions, start=1):
            lines.append(f"{idx}. {html.escape(action)}")

    return "\n".join(lines)


class TelegramBot:
    """Cliente asíncrono minimalista para Telegram Bot API (long-polling, chat y alertas)."""

    def __init__(
        self,
        *,
        token: str,
        allowed_chat_ids: Sequence[int],
        on_status: StatusHandler | None = None,
        on_diagnose: DiagnoseHandler | None = None,
        on_index: IndexHandler | None = None,
        on_ask: AskHandler | None = None,
        poll_timeout: int = 25,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not token.strip():
            raise ValueError("El token del bot de Telegram no puede estar vacío.")
        self.allowed_chat_ids = set(allowed_chat_ids)
        self.on_status = on_status
        self.on_diagnose = on_diagnose
        self.on_index = on_index
        self.on_ask = on_ask
        self.poll_timeout = poll_timeout

        base_url = f"https://api.telegram.org/bot{token.strip()}"
        client_kwargs: dict[str, Any] = {
            "base_url": base_url,
            "timeout": float(poll_timeout + 10),
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = httpx.AsyncClient(**client_kwargs)

    async def __aenter__(self) -> TelegramBot:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _api_call(self, method: str, payload: dict[str, Any]) -> Any:
        response = await self._client.post(f"/{method}", json=payload)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(f"Telegram API error en {method}: {data}")
        return data.get("result")

    async def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        parse_mode: str | None = "HTML",
    ) -> None:
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text[:4090],
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        await self._api_call("sendMessage", payload)

    async def send_chat_action(self, chat_id: int, action: str = "typing") -> None:
        try:
            await self._api_call("sendChatAction", {"chat_id": chat_id, "action": action})
        except Exception:
            # Acción visual no crítica
            pass

    async def broadcast_alert(self, detail: LXCDetail, report: DiagnosisReport) -> int:
        """Envía una alerta proactiva a todos los chat_id autorizados."""
        if not self.allowed_chat_ids:
            logger.warning("No hay telegram_allowed_chat_ids configurados; alerta omitida.")
            return 0

        text = format_diagnosis_message(detail, report, is_alert=True)
        sent = 0
        for chat_id in sorted(self.allowed_chat_ids):
            await self.send_message(chat_id, text)
            sent += 1
        return sent

    async def get_updates(self, *, offset: int | None = None) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": self.poll_timeout,
            "allowed_updates": ["message"],
        }
        if offset is not None:
            payload["offset"] = offset
        result = await self._api_call("getUpdates", payload)
        return result if isinstance(result, list) else []

    async def process_updates(self, updates: Sequence[dict[str, Any]]) -> int | None:
        """Procesa un lote de updates de Telegram y devuelve el siguiente offset."""
        next_offset: int | None = None

        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                next_offset = update_id + 1

            message = update.get("message")
            if not isinstance(message, dict):
                continue

            chat = message.get("chat")
            text = message.get("text")
            if not isinstance(chat, dict) or not isinstance(text, str):
                continue

            chat_id = chat.get("id")
            if not isinstance(chat_id, int) or chat_id not in self.allowed_chat_ids:
                logger.warning("Mensaje ignorado desde chat no autorizado: %s", chat_id)
                continue

            await self._handle_command(chat_id, text.strip())

        return next_offset

    async def _handle_command(self, chat_id: int, raw_text: str) -> None:
        if not raw_text:
            return

        # Cualquier mensaje sin "/" se trata como consulta en lenguaje natural
        if not raw_text.startswith("/"):
            if self.on_ask is None:
                await self.send_message(
                    chat_id,
                    "⚠️ Modo consulta libre no configurado. Usa <code>/estado</code> o <code>/diagnostico &lt;servicio|vmid&gt;</code>.",
                )
                return
            await self.send_chat_action(chat_id, "typing")
            try:
                result = await self.on_ask(raw_text)
                answer_text = result.answer if hasattr(result, "answer") else str(result)
                await self.send_message(chat_id, html.escape(answer_text))
            except ValueError as exc:
                await self.send_message(chat_id, f"⚠️ {html.escape(str(exc))}")
            except Exception as exc:
                logger.exception("Error respondiendo consulta libre en Telegram")
                await self.send_message(
                    chat_id,
                    f"❌ Error procesando consulta: <code>{html.escape(str(exc))}</code>",
                )
            return

        parts = raw_text.split(maxsplit=1)
        cmd_token = parts[0].split("@", 1)[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd_token in ("/start", "/help"):
            help_text = (
                "🤖 <b>proxmox-ai-sentinel</b>\n"
                "Escribe cualquier pregunta directamente en lenguaje natural o usa:\n"
                "• <code>/estado</code> — Telemetría rápida de todos los LXC (sin LLM)\n"
                "• <code>/diagnostico &lt;servicio|vmid&gt;</code> — Análisis con logs, IaC e IA local\n"
                "• <code>/indexar</code> — Re-indexar repositorio Terraform/Ansible"
            )
            await self.send_message(chat_id, help_text)
            return

        if cmd_token in ("/estado", "/status"):
            if self.on_status is None:
                await self.send_message(chat_id, "⚠️ Handler /estado no configurado.")
                return
            try:
                details = await self.on_status()
                await self.send_message(chat_id, format_status_message(details))
            except Exception as exc:
                logger.exception("Error ejecutando /estado")
                await self.send_message(
                    chat_id, f"❌ Error consultando Proxmox: <code>{html.escape(str(exc))}</code>"
                )
            return

        if cmd_token in ("/diagnostico", "/diag", "/diagnose"):
            if self.on_diagnose is None:
                await self.send_message(chat_id, "⚠️ Handler /diagnostico no configurado.")
                return
            await self.send_chat_action(chat_id, "typing")
            target_label = html.escape(arg) if arg else "contenedor con anomalías"
            await self.send_message(
                chat_id,
                f"⏳ Ejecutando diagnóstico efímero sobre <b>{target_label}</b>...",
            )
            try:
                detail, report = await self.on_diagnose(arg)
                await self.send_message(
                    chat_id,
                    format_diagnosis_message(detail, report, is_alert=False),
                )
            except ValueError as exc:
                await self.send_message(chat_id, f"⚠️ {html.escape(str(exc))}")
            except Exception as exc:
                logger.exception("Error ejecutando /diagnostico")
                await self.send_message(
                    chat_id,
                    f"❌ Fallo durante el diagnóstico: <code>{html.escape(str(exc))}</code>",
                )
            return

        if cmd_token == "/indexar":
            if self.on_index is None:
                await self.send_message(chat_id, "⚠️ Indexación RAG no configurada.")
                return
            await self.send_chat_action(chat_id, "typing")
            try:
                summary = await self.on_index()
                await self.send_message(chat_id, f"✅ {html.escape(summary)}")
            except Exception as exc:
                logger.exception("Error ejecutando /indexar")
                await self.send_message(
                    chat_id, f"❌ Error indexando IaC: <code>{html.escape(str(exc))}</code>"
                )
            return

        await self.send_message(
            chat_id,
            "Comando no reconocido. Escribe tu pregunta directamente o usa <code>/estado</code>.",
        )

    async def run_polling(self, *, stop_event: asyncio.Event | None = None) -> None:
        """Bucle continuo de long-polling hasta recibir stop_event o cancelación."""
        offset: int | None = None
        while stop_event is None or not stop_event.is_set():
            try:
                updates = await self.get_updates(offset=offset)
                if updates:
                    next_offset = await self.process_updates(updates)
                    if next_offset is not None:
                        offset = next_offset
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Error transitorio en polling de Telegram: %s", exc)
                await asyncio.sleep(3.0)