from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from sentinel.main import SentinelMonitor

logger = logging.getLogger("sentinel.web")

_CHAT_HTML = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>proxmox-ai-sentinel · Consulta</title>
  <style>
    :root { color-scheme: dark; --bg: #0f172a; --card: #1e293b; --accent: #38bdf8; --text: #f1f5f9; --muted: #94a3b8; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); display: grid; place-items: center; min-height: 100vh; padding: 1rem; }
    .box { width: 100%; max-width: 720px; background: var(--card); border-radius: 12px; padding: 1.25rem; box-shadow: 0 10px 30px rgba(0,0,0,.35); }
    h1 { margin: 0 0 .25rem; font-size: 1.15rem; }
    p.sub { margin: 0 0 1rem; color: var(--muted); font-size: .85rem; }
    #log { height: 340px; overflow-y: auto; background: #0b1120; border-radius: 8px; padding: .9rem; display: flex; flex-direction: column; gap: .75rem; margin-bottom: .9rem; white-space: pre-wrap; line-height: 1.45; font-size: .92rem; }
    .msg-u { align-self: flex-end; background: #1d4ed8; padding: .55rem .8rem; border-radius: 10px; max-width: 82%; }
    .msg-a { align-self: flex-start; background: #1e293b; border: 1px solid #334155; padding: .65rem .85rem; border-radius: 10px; max-width: 90%; }
    .meta { display: block; margin-top: .35rem; font-size: .75rem; color: var(--muted); }
    form { display: flex; gap: .5rem; }
    input { flex: 1; background: #0b1120; border: 1px solid #334155; color: var(--text); border-radius: 8px; padding: .65rem .8rem; font-size: .95rem; }
    button { background: var(--accent); color: #0f172a; border: 0; border-radius: 8px; padding: 0 1.1rem; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: .55; cursor: wait; }
  </style>
</head>
<body>
  <div class="box">
    <h1>🛡️ proxmox-ai-sentinel</h1>
    <p class="sub">Pregunta por el estado de tus LXC, errores en logs o configuración en Terraform/Ansible.</p>
    <div id="log"><div class="msg-a">Hola. Puedes preguntarme cosas como <i>"¿Cómo está jellyfin?"</i>, <i>"¿Qué contenedor consume más RAM?"</i> o <i>"¿Hay errores en proxy-lxc?"</i>.</div></div>
    <form id="f">
      <input id="q" placeholder="Escribe tu consulta sobre el homelab..." autocomplete="off" required />
      <button id="btn" type="submit">Preguntar</button>
    </form>
  </div>
  <script>
    const log = document.getElementById('log'), form = document.getElementById('f'), q = document.getElementById('q'), btn = document.getElementById('btn');
    function add(cls, text, meta) {
      const d = document.createElement('div'); d.className = cls; d.textContent = text;
      if (meta) { const m = document.createElement('span'); m.className = 'meta'; m.textContent = meta; d.appendChild(m); }
      log.appendChild(d); log.scrollTop = log.scrollHeight;
    }
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const question = q.value.trim(); if (!question) return;
      q.value = ''; btn.disabled = true; add('msg-u', question);
      try {
        const res = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question }) });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Error HTTP ' + res.status);
        add('msg-a', data.answer, `${data.used_llm ? 'LLM efímero' : 'Determinista'} · ${data.duration_ms} ms · fuentes: ${data.sources.join(', ')}`);
      } catch (err) {
        add('msg-a', '❌ ' + err.message);
      } finally { btn.disabled = false; q.focus(); }
    });
  </script>
</body>
</html>
"""


class SentinelWebServer:
    """Servidor HTTP asíncrono ligero (sin dependencias extra) para consultas tipo chat."""

    def __init__(
        self,
        monitor: SentinelMonitor,
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        cors_origins: str = "*",
        api_token: str | None = None,
    ) -> None:
        self.monitor = monitor
        self.host = host
        self.port = port
        self.cors_origins = cors_origins
        self.api_token = api_token
        self._server: asyncio.AbstractServer | None = None

    @property
    def bound_port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        logger.info("Servidor Web de consultas escuchando en http://%s:%d", self.host, self.bound_port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    def _is_authorized(self, headers: dict[str, str]) -> bool:
        if not self.api_token:
            return True
        auth = headers.get("authorization", "")
        return auth == f"Bearer {self.api_token}"

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
            lines = raw_head.decode("utf-8", errors="replace").split("\r\n")
            request_line = lines[0].split()
            if len(request_line) < 2:
                await self._send_json(writer, 400, {"error": "Bad Request"})
                return

            method, raw_path = request_line[0].upper(), request_line[1].split("?", 1)[0]
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_length = int(headers.get("content-length", "0"))
            body_bytes = (
                await asyncio.wait_for(reader.readexactly(content_length), timeout=10.0)
                if content_length > 0
                else b""
            )

            if method == "OPTIONS":
                await self._send_raw(writer, 204, "text/plain; charset=utf-8", b"")
                return

            if method == "GET" and raw_path == "/health":
                await self._send_json(writer, 200, {"status": "ok"})
                return

            if method == "GET" and raw_path == "/":
                await self._send_raw(
                    writer, 200, "text/html; charset=utf-8", _CHAT_HTML.encode("utf-8")
                )
                return

            if not self._is_authorized(headers):
                await self._send_json(writer, 401, {"error": "Unauthorized"})
                return

            if method == "GET" and raw_path == "/api/status":
                details = await self.monitor.collect_all_details()
                await self._send_json(
                    writer,
                    200,
                    {"lxcs": [d.model_dump() for d in details]},
                )
                return

            if method == "POST" and raw_path == "/api/chat":
                try:
                    payload: Any = json.loads(body_bytes.decode("utf-8"))
                except ValueError:
                    await self._send_json(writer, 400, {"error": "JSON inválido"})
                    return

                question = payload.get("question") if isinstance(payload, dict) else None
                if not isinstance(question, str) or not question.strip():
                    await self._send_json(writer, 400, {"error": "Campo 'question' requerido"})
                    return

                chat_answer = await self.monitor.ask(question.strip())
                await self._send_json(writer, 200, chat_answer.model_dump())
                return

            await self._send_json(writer, 404, {"error": "Not Found"})
        except Exception as exc:
            logger.exception("Error atendiendo petición HTTP")
            try:
                await self._send_json(writer, 500, {"error": str(exc)})
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, data: Any) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        await self._send_raw(writer, status, "application/json; charset=utf-8", raw)

    async def _send_raw(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        reasons = {200: "OK", 204: "No Content", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found", 500: "Internal Server Error"}
        head = (
            f"HTTP/1.1 {status} {reasons.get(status, 'OK')}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Access-Control-Allow-Origin: {self.cors_origins}\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8")
        writer.write(head + body)
        await writer.drain()