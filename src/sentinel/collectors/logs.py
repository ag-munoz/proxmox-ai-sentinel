from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class LogCollectionError(RuntimeError):
    """Error al recolectar logs de un contenedor LXC vía SSH."""


@dataclass(frozen=True, slots=True)
class SSHResult:
    """Resultado de la ejecución de un comando remoto por SSH."""

    returncode: int
    stdout: str
    stderr: str


SSHExecutor = Callable[[list[str], float], Awaitable[SSHResult]]


class LogEntryGroup(BaseModel):
    """Grupo deduplicado de entradas de journalctl con la misma firma estructural."""

    model_config = ConfigDict(frozen=True)

    unit: str
    sample_message: str
    count: int = Field(ge=1)
    first_seen: str | None = None
    last_seen: str | None = None


class LXCLogReport(BaseModel):
    """Resumen comprimido de errores de journalctl listo para contexto LLM."""

    model_config = ConfigDict(frozen=True)

    vmid: int
    hostname: str
    raw_line_count: int = Field(ge=0)
    unique_group_count: int = Field(ge=0)
    groups: list[LogEntryGroup] = Field(default_factory=list)
    compressed_text: str
    estimated_tokens: int = Field(ge=0)
    truncated: bool = False


# Banners informativos emitidos por journalctl que no son errores reales
_JOURNAL_BANNER_RE = re.compile(
    r"^--\s+(?:No entries|Logs begin at|Journal begins at|Boot [0-9a-f]+)\b.*--$",
    re.IGNORECASE,
)

# Cabecera short-iso ("2026-12-03T22:14:01+0100 host unit[123]: msg")
# o syslog clásico ("Dec  3 22:14:01 host unit[123]: msg")
_SYSLOG_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+"
    r"(?P<host>\S+)\s+"
    r"(?P<unit>[^\s\[:]+)(?:\[(?P<pid>\d+)\])?:\s*"
    r"(?P<msg>.*)$"
)

# Patrones variables a colapsar para deduplicación (mantiene IP:puerto y rutas)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_INLINE_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
    r"|\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b"
)
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{16,}\b")
_BRACKET_NUM_RE = re.compile(r"\[\d+\]")
_STANDALONE_NUM_RE = re.compile(r"(?<![\w.:/-])\d+(?![\w.:/-])")

# Ruido benigno habitual en contenedores LXC no privilegiados de Proxmox
DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    r"Failed to reset devices\.list",
    r"sysctl: permission denied on key",
)


def estimate_tokens(text: str) -> int:
    """Estima tokens de forma conservadora (~3.5 chars/token para logs técnicos)."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.5)


def _compact_timestamp(raw_ts: str | None) -> str | None:
    """Reduce un timestamp ISO o syslog a HH:MM:SS para ahorrar tokens."""
    if not raw_ts:
        return None
    if "T" in raw_ts:
        time_part = raw_ts.split("T", 1)[1]
        return time_part[:8]
    parts = raw_ts.split()
    return parts[-1][:8] if parts else raw_ts


def _normalize_signature(message: str) -> str:
    """Genera una firma canónica colapsando valores efímeros del mensaje."""
    sig = _UUID_RE.sub("<UUID>", message)
    sig = _INLINE_TS_RE.sub("<TS>", sig)
    sig = _HEX_RE.sub("<HEX>", sig)
    sig = _BRACKET_NUM_RE.sub("[<N>]", sig)
    sig = _STANDALONE_NUM_RE.sub("<N>", sig)
    return " ".join(sig.split())


def _truncate_sample(message: str, max_chars: int = 200) -> str:
    """Recorta mensajes excesivamente largos (p. ej. volcados JSON) sin romper formato."""
    clean = " ".join(message.split())
    if len(clean) <= max_chars:
        return clean
    return f"{clean[: max_chars - 3]}..."


async def _default_ssh_executor(cmd: list[str], timeout: float) -> SSHResult:
    """Ejecuta el cliente OpenSSH del sistema como subproceso asíncrono."""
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

    return SSHResult(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=stdout_b.decode("utf-8", errors="replace"),
        stderr=stderr_b.decode("utf-8", errors="replace"),
    )


class LogCollector:
    """Recolector y compresor determinista de logs journalctl para contenedores LXC."""

    def __init__(
        self,
        *,
        ssh_user: str = "root",
        ssh_key_path: Path | str | None = None,
        ssh_port: int = 22,
        connect_timeout: int = 5,
        command_timeout: float = 10.0,
        lines: int = 100,
        priority: str = "err..emerg",
        max_tokens: int = 380,
        via_proxmox_host: bool = False,
        ignore_patterns: Sequence[str] = DEFAULT_IGNORE_PATTERNS,
        executor: SSHExecutor | None = None,
    ) -> None:
        if max_tokens < 60:
            raise ValueError("max_tokens debe ser al menos 60 para alojar cabecera y contexto.")
        self.ssh_user = ssh_user
        self.ssh_key_path = str(ssh_key_path) if ssh_key_path is not None else None
        self.ssh_port = ssh_port
        self.connect_timeout = connect_timeout
        self.command_timeout = command_timeout
        self.lines = lines
        self.priority = priority
        self.max_tokens = max_tokens
        self.via_proxmox_host = via_proxmox_host
        self._ignore_regexes = tuple(re.compile(p) for p in ignore_patterns)
        self._executor = executor or _default_ssh_executor

    def build_ssh_command(self, vmid: int, target_host: str) -> list[str]:
        """Construye el comando SSH de solo lectura hacia el LXC o nodo Proxmox."""
        journal_cmd = (
            f"journalctl -p {self.priority} -n {self.lines} --no-pager -o short-iso"
        )
        remote_cmd = (
            f"pct exec {vmid} -- {journal_cmd}"
            if self.via_proxmox_host
            else journal_cmd
        )

        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            "-p",
            str(self.ssh_port),
        ]
        if self.ssh_key_path:
            cmd.extend(["-i", self.ssh_key_path])
        cmd.extend([f"{self.ssh_user}@{target_host}", remote_cmd])
        return cmd

    async def collect_lxc_logs(
        self,
        vmid: int,
        target_host: str,
        *,
        hostname: str | None = None,
    ) -> LXCLogReport:
        """Extrae vía SSH los últimos errores de journalctl y los comprime."""
        resolved_name = hostname or f"lxc-{vmid}"
        cmd = self.build_ssh_command(vmid=vmid, target_host=target_host)

        try:
            result = await self._executor(cmd, self.command_timeout)
        except asyncio.TimeoutError as exc:
            raise LogCollectionError(
                f"Timeout ({self.command_timeout}s) recolectando logs de {resolved_name} ({vmid})"
            ) from exc
        except OSError as exc:
            raise LogCollectionError(
                f"Fallo ejecutando SSH hacia {target_host} para {resolved_name} ({vmid}): {exc}"
            ) from exc

        if result.returncode != 0:
            err_detail = result.stderr.strip() or f"exit code {result.returncode}"
            raise LogCollectionError(
                f"SSH devolvió error para {resolved_name} ({vmid}): {err_detail}"
            )

        return self.compress_logs(
            result.stdout,
            vmid=vmid,
            hostname=resolved_name,
        )

    def compress_logs(
        self,
        raw_output: str,
        *,
        vmid: int,
        hostname: str,
    ) -> LXCLogReport:
        """Filtra, deduplica y comprime salida de journalctl bajo el límite de tokens."""
        parsed_entries: list[tuple[str | None, str, str]] = []

        for raw_line in raw_output.splitlines():
            line = raw_line.strip()
            if not line or _JOURNAL_BANNER_RE.match(line):
                continue
            if any(rx.search(line) for rx in self._ignore_regexes):
                continue

            match = _SYSLOG_LINE_RE.match(line)
            if match:
                ts = _compact_timestamp(match.group("ts"))
                unit = match.group("unit")
                msg = match.group("msg").strip() or line
            else:
                ts = None
                unit = "journal"
                msg = line

            parsed_entries.append((ts, unit, msg))

        raw_count = len(parsed_entries)
        if raw_count == 0:
            empty_text = f"[LXC {vmid} | {hostname}] 0 errores en journalctl."
            return LXCLogReport(
                vmid=vmid,
                hostname=hostname,
                raw_line_count=0,
                unique_group_count=0,
                groups=[],
                compressed_text=empty_text,
                estimated_tokens=estimate_tokens(empty_text),
                truncated=False,
            )

        # Agrupar por (unidad, firma_normalizada) preservando orden de aparición
        buckets: dict[tuple[str, str], dict[str, object]] = {}
        for ts, unit, msg in parsed_entries:
            sig = _normalize_signature(msg)
            key = (unit, sig)
            if key not in buckets:
                buckets[key] = {
                    "unit": unit,
                    "sample": _truncate_sample(msg),
                    "count": 1,
                    "first_seen": ts,
                    "last_seen": ts,
                }
            else:
                bucket = buckets[key]
                bucket["count"] = int(bucket["count"]) + 1
                if ts is not None:
                    if bucket["first_seen"] is None:
                        bucket["first_seen"] = ts
                    bucket["last_seen"] = ts

        groups = [
            LogEntryGroup(
                unit=str(b["unit"]),
                sample_message=str(b["sample"]),
                count=int(b["count"]),
                first_seen=b["first_seen"],  # type: ignore[arg-type]
                last_seen=b["last_seen"],  # type: ignore[arg-type]
            )
            for b in buckets.values()
        ]
        # Priorizar patrones más frecuentes y luego más recientes
        groups.sort(key=lambda g: (g.count, g.last_seen or ""), reverse=True)

        header = (
            f"[LXC {vmid} | {hostname}] {raw_count} err -> {len(groups)} patrones:"
        )
        lines_out: list[str] = [header]
        included_groups: list[LogEntryGroup] = []
        truncated = False

        for idx, grp in enumerate(groups):
            line_str = self._format_group_line(grp)
            remaining = len(groups) - (idx + 1)
            reserve_footer = (
                f"\n... (+{remaining} patrones omitidos)" if remaining > 0 else ""
            )
            candidate = "\n".join([*lines_out, line_str]) + reserve_footer

            if estimate_tokens(candidate) <= self.max_tokens:
                lines_out.append(line_str)
                included_groups.append(grp)
            else:
                omitted = len(groups) - idx
                footer = f"... (+{omitted} patrones omitidos)"
                if estimate_tokens("\n".join([*lines_out, footer])) <= self.max_tokens:
                    lines_out.append(footer)
                truncated = True
                break

        compressed_text = "\n".join(lines_out)
        return LXCLogReport(
            vmid=vmid,
            hostname=hostname,
            raw_line_count=raw_count,
            unique_group_count=len(groups),
            groups=included_groups,
            compressed_text=compressed_text,
            estimated_tokens=estimate_tokens(compressed_text),
            truncated=truncated,
        )

    @staticmethod
    def _format_group_line(group: LogEntryGroup) -> str:
        """Formatea un grupo deduplicado en una línea compacta."""
        if group.first_seen and group.last_seen and group.first_seen != group.last_seen:
            time_span = f", {group.first_seen}..{group.last_seen}"
        elif group.first_seen:
            time_span = f", {group.first_seen}"
        else:
            time_span = ""

        count_tag = f"x{group.count}" if group.count > 1 else "x1"
        return f"- {group.unit} ({count_tag}{time_span}): {group.sample_message}"