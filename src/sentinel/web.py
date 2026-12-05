from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from sentinel.main import SentinelMonitor

logger = logging.getLogger(__name__)

_CHAT_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>proxmox-ai-sentinel · Chat</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --user-bg: #0369a1;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      justify-content: center;
      min-height: 100vh;
      padding: 16px;
    }
    .app {
      width: 100%;
      max-width: 760px;
      display: flex;
      flex-direction: column;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      height: calc(100vh - 32px);
    }
    header {
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    header h1 {
      margin: 0;
      font-size: 1rem;
      font-weight: 600;
    }
    header input {
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 0.8rem;
      width: 190px;
    }
    #messages {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .msg {
      max-width: 85%;
      padding: 10px 14px;
      border-radius: 10px;
      line-height: 1.45;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 0.94rem;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--user-bg);
    }
    .msg.bot {
      align-self: flex-start;
      background: var(--bg);
      border: 1px solid var(--border);
    }
    .meta {
      display: block;
      font-size: 0.75rem;
      color: var(--muted);
      margin-bottom: 4px;
    }
    form {
      display: flex;
      gap: 8px;
      padding: 12px;
      border-top: 1px solid var(--border);
      background: var(--panel);
    }
    form input {
      flex: 1;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 0.95rem;
    }
    form button {
      background: var(--accent);
      color: #0f172a;
      border: 0;
      border-radius: 8px;
      padding: 0 18px;
      font-weight: 600;
      cursor: pointer;
    }
    form button:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <h1>🛡️ proxmox-ai-sentinel (Streaming SSE)</h1>
      <input id="token" type="password" placeholder="Bearer token (opcional)" />
    </header>
    <div id="messages">
      <div class="msg bot">
        <span class="meta">Sistema</span>
        Pregunta por el estado de tus contenedores LXC o pide un análisis sobre logs e infraestructura.
      </div>
    </div>
    <form id="chat-form">
      <input id="question" type="text" placeholder="Ej: ¿Cómo está jellyfin? o ¿Qué LXC consume más RAM?" autocomplete="off" required />
      <button id="send-btn" type="submit">Enviar</button>
    </form>
  </div>

  <script>
    const messagesEl = document.getElementById("messages");
    const formEl = document.getElementById("chat-form");
    const inputEl = document.getElementById("question");
    const tokenEl = document.getElementById("token");
    const btnEl = document.getElementById("send-btn");

    function appendMessage(role, metaText, bodyText = "") {
      const wrap = document.createElement("div");
      wrap.className = `msg ${role}`;

      const meta = document.createElement("span");
      meta.className = "meta";
      meta.textContent = metaText;

      const body = document.createElement("div");
      body.textContent = bodyText;

      wrap.appendChild(meta);
      wrap.appendChild(body);
      messagesEl.appendChild(wrap);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return { meta, body };
    }

    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const question = inputEl.value.trim();
      if (!question) return;

      inputEl.value = "";
      btnEl.disabled = true;
      appendMessage("user", "Tú", question);

      const botMsg = appendMessage("bot", "Conectando...", "");
      const headers = { "Content-Type": "application/json" };
      const token = tokenEl.value.trim();
      if (token) {
        headers["Authorization"] = `Bearer ${token}`;
      }

      try {
        const res = await fetch("/api/chat/stream", {
          method: "POST",
          headers,
          body: JSON.stringify({ question }),
        });

        if (!res.ok) {
          let errText = `HTTP ${res.status}`;
          try {
            const errJson = await res.json();
            if (errJson.error) errText = errJson.error;
          } catch (_) {}
          throw new Error(errText);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let fullText = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const events = buffer.split("\\n\\n");
          buffer = events.pop() || "";

          for (const rawEvent of events) {
            if (!rawEvent.startsWith("data: ")) continue;
            const msg = JSON.parse(rawEvent.slice(6));

            if (msg.type === "meta") {
              const engine = msg.used_llm ? "LLM efímero" : "Determinista";
              botMsg.meta.textContent = engine;
            } else if (msg.type === "token") {
              fullText += msg.text;
              botMsg.body.textContent = fullText;
              messagesEl.scrollTop = messagesEl.scrollHeight;
            } else if (msg.type === "done") {
              botMsg.meta.textContent += ` · ${msg.duration_ms} ms`;
            } else if (msg.type === "error") {
              botMsg.meta.textContent = "Error";
              botMsg.body.textContent = msg.error;
            }
          }
        }
      } catch (err) {
        botMsg.meta.textContent = "Error";
        botMsg.body.textContent = err.message;
      } finally {
        btnEl.disabled = false;
        inputEl.focus();
      }
    });
  </script>
</body>
</html>
"""


class SentinelWebServer:
    """Servidor HTTP asíncrono sin dependencias externas para /api/chat, SSE y UI web."""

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
        self.api_token = api_token.strip() if api_token and api_token.strip() else None
        self._server: asyncio.AbstractServer | None = None

    @property
    def bound_port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
        )
        sockets = self._server.sockets
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        logger.info("Servidor web sentinel escuchando en http://%s:%d", self.host, self.port)
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def aclose(self) -> None:
        await self.stop()

    def _is_authorized(self, headers: dict[str, str]) -> bool:
        if self.api_token is None:
            return True
        auth = headers.get("authorization", "")
        return auth == f"Bearer {self.api_token}"

    def _base_headers(self, content_type: str, content_length: int) -> list[str]:
        return [
            f"Content-Type: {content_type}",
            f"Content-Length: {content_length}",
            f"Access-Control-Allow-Origin: {self.cors_origins}",
            "Access-Control-Allow-Methods: GET, POST, OPTIONS",
            "Access-Control-Allow-Headers: Content-Type, Authorization",
            "Connection: close",
        ]

    async def _send_raw(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        reason = {
            200: "OK",
            204: "No Content",
            400: "Bad Request",
            401: "Unauthorized",
            404: "Not Found",
            405: "Method Not Allowed",
            500: "Internal Server Error",
        }.get(status, "OK")
        lines = [f"HTTP/1.1 {status} {reason}", *self._base_headers(content_type, len(body)), "", ""]
        writer.write("\r\n".join(lines).encode("utf-8") + body)
        await writer.drain()

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, Any],
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await self._send_raw(writer, status, "application/json; charset=utf-8", body)

    async def _start_sse(self, writer: asyncio.StreamWriter) -> None:
        headers = [
            "HTTP/1.1 200 OK",
            "Content-Type: text/event-stream; charset=utf-8",
            "Cache-Control: no-cache",
            "X-Accel-Buffering: no",
            f"Access-Control-Allow-Origin: {self.cors_origins}",
            "Access-Control-Allow-Methods: GET, POST, OPTIONS",
            "Access-Control-Allow-Headers: Content-Type, Authorization",
            "Connection: close",
            "",
            "",
        ]
        writer.write("\r\n".join(headers).encode("utf-8"))
        await writer.drain()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except Exception:
            writer.close()
            return

        try:
            head_text = raw_head.decode("utf-8", errors="replace")
            lines = head_text.split("\r\n")
            request_line = lines[0].split()
            if len(request_line) < 2:
                await self._send_json(writer, 400, {"error": "Bad Request"})
                return

            method = request_line[0].upper()
            raw_path = urlsplit(request_line[1]).path

            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if method == "OPTIONS":
                await self._send_raw(writer, 204, "text/plain; charset=utf-8", b"")
                return

            content_length = int(headers.get("content-length", "0") or "0")
            body_bytes = b""
            if content_length > 0:
                if content_length > 65536:
                    await self._send_json(writer, 400, {"error": "Payload demasiado grande"})
                    return
                body_bytes = await asyncio.wait_for(
                    reader.readexactly(content_length), timeout=10.0
                )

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

            if method == "POST" and raw_path == "/api/chat/stream":
                try:
                    payload = json.loads(body_bytes.decode("utf-8"))
                except ValueError:
                    await self._send_json(writer, 400, {"error": "JSON inválido"})
                    return

                question = payload.get("question") if isinstance(payload, dict) else None
                if not isinstance(question, str) or not question.strip():
                    await self._send_json(writer, 400, {"error": "Campo 'question' requerido"})
                    return

                await self._start_sse(writer)
                try:
                    async for event in self.monitor.ask_stream(question.strip()):
                        line = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                        writer.write(line.encode("utf-8"))
                        await writer.drain()
                except (ConnectionResetError, BrokenPipeError):
                    return
                except Exception as exc:
                    err_event = {"type": "error", "error": str(exc)}
                    writer.write(
                        f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n".encode("utf-8")
                    )
                    await writer.drain()
                return

            await self._send_json(writer, 404, {"error": "Not Found"})
        except ValueError as exc:
            await self._send_json(writer, 400, {"error": str(exc)})
        except Exception as exc:
            logger.exception("Error atendiendo petición HTTP")
            await self._send_json(writer, 500, {"error": str(exc)})
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass