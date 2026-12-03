from __future__ import annotations

import asyncio
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field


class ProxmoxAPIError(RuntimeError):
    """Error de comunicación, autenticación o respuesta inválida de la API de Proxmox VE."""


class LXCStatusCurrent(BaseModel):
    """Instantánea actual de /nodes/{node}/lxc/{vmid}/status/current."""

    model_config = ConfigDict(frozen=True)

    vmid: int
    name: str
    status: str
    cpu_pct: float = Field(ge=0.0)
    cpus: int = Field(ge=1)
    mem_bytes: int = Field(ge=0)
    maxmem_bytes: int = Field(ge=0)
    mem_pct: float = Field(ge=0.0)
    swap_bytes: int = Field(ge=0)
    maxswap_bytes: int = Field(ge=0)
    swap_pct: float = Field(ge=0.0)
    disk_bytes: int = Field(ge=0)
    maxdisk_bytes: int = Field(ge=0)
    disk_pct: float = Field(ge=0.0)
    uptime_seconds: int = Field(ge=0)


class RRDSummary(BaseModel):
    """Agregado determinista de la última hora desde /rrddata?timeframe=hour."""

    model_config = ConfigDict(frozen=True)

    sample_count: int = Field(ge=0)
    cpu_avg_pct: float = Field(ge=0.0)
    cpu_peak_pct: float = Field(ge=0.0)
    mem_avg_pct: float = Field(ge=0.0)
    mem_peak_pct: float = Field(ge=0.0)
    mem_trend_delta_pct: float = 0.0
    swap_peak_pct: float = Field(ge=0.0)


class LXCWarning(BaseModel):
    """Anomalía detectada de forma determinista antes de invocar al LLM."""

    model_config = ConfigDict(frozen=True)

    code: str
    severity: Literal["warning", "critical"]
    metric: str
    current_value: float
    threshold: float
    message: str


class LXCDetail(BaseModel):
    """Estado consolidado, métricas RRD (1h) y alertas evaluadas de un contenedor LXC."""

    model_config = ConfigDict(frozen=True)

    current: LXCStatusCurrent
    rrd: RRDSummary
    warnings: list[LXCWarning] = Field(default_factory=list)

    @property
    def has_anomalies(self) -> bool:
        return len(self.warnings) > 0

    def to_compact_context(self) -> str:
        """Formatea telemetría mínima en texto plano para inyectar en el prompt del LLM."""
        c = self.current
        r = self.rrd
        mem_mb = c.mem_bytes / (1024 * 1024)
        maxmem_mb = c.maxmem_bytes / (1024 * 1024)
        swap_mb = c.swap_bytes / (1024 * 1024)
        maxswap_mb = c.maxswap_bytes / (1024 * 1024)
        disk_gb = c.disk_bytes / (1024**3)
        maxdisk_gb = c.maxdisk_bytes / (1024**3)

        lines = [
            f"[LXC {c.vmid} | {c.name}] status={c.status} uptime={c.uptime_seconds}s",
            f"- CPU: {c.cpu_pct:.1f}% ({c.cpus} vCPU) | 1h avg={r.cpu_avg_pct:.1f}% peak={r.cpu_peak_pct:.1f}%",
            f"- RAM: {mem_mb:.0f}/{maxmem_mb:.0f} MB ({c.mem_pct:.1f}%) | 1h peak={r.mem_peak_pct:.1f}% delta={r.mem_trend_delta_pct:+.1f}%",
            f"- Swap: {swap_mb:.0f}/{maxswap_mb:.0f} MB ({c.swap_pct:.1f}%) | Disk: {disk_gb:.1f}/{maxdisk_gb:.1f} GB ({c.disk_pct:.1f}%)",
        ]
        if self.warnings:
            warn_str = "; ".join(w.message for w in self.warnings)
            lines.append(f"- Alertas activas: {warn_str}")
        return "\n".join(lines)


def _safe_pct(used: float | int | None, total: float | int | None) -> float:
    """Calcula porcentaje evitando divisiones por cero y valores nulos."""
    if used is None or total is None or total <= 0:
        return 0.0
    return round((float(used) / float(total)) * 100.0, 2)


def evaluate_warnings(
    current: LXCStatusCurrent,
    rrd: RRDSummary | None = None,
    *,
    threshold_pct: float = 85.0,
    critical_pct: float = 95.0,
    swap_threshold_pct: float = 80.0,
) -> list[LXCWarning]:
    """Evalúa métricas actuales e históricas contra umbrales deterministas."""
    warnings: list[LXCWarning] = []

    if current.status != "running":
        warnings.append(
            LXCWarning(
                code="lxc_not_running",
                severity="critical",
                metric="status",
                current_value=0.0,
                threshold=1.0,
                message=f"Contenedor {current.name} ({current.vmid}) en estado '{current.status}'",
            )
        )
        return warnings

    # 1. Memoria RAM actual
    if current.mem_pct >= threshold_pct:
        sev: Literal["warning", "critical"] = (
            "critical" if current.mem_pct >= critical_pct else "warning"
        )
        warnings.append(
            LXCWarning(
                code="high_memory",
                severity=sev,
                metric="mem_pct",
                current_value=current.mem_pct,
                threshold=threshold_pct,
                message=f"RAM alta: {current.mem_pct:.1f}% (umbral {threshold_pct:.0f}%)",
            )
        )
    elif rrd is not None and rrd.mem_peak_pct >= threshold_pct:
        warnings.append(
            LXCWarning(
                code="memory_peak_1h",
                severity="warning",
                metric="mem_peak_pct",
                current_value=rrd.mem_peak_pct,
                threshold=threshold_pct,
                message=f"Pico de RAM en 1h: {rrd.mem_peak_pct:.1f}% (actual {current.mem_pct:.1f}%)",
            )
        )

    # 2. CPU actual y media sostenida en 1 hora
    if current.cpu_pct >= threshold_pct:
        sev = "critical" if current.cpu_pct >= critical_pct else "warning"
        warnings.append(
            LXCWarning(
                code="high_cpu",
                severity=sev,
                metric="cpu_pct",
                current_value=current.cpu_pct,
                threshold=threshold_pct,
                message=f"CPU alta: {current.cpu_pct:.1f}% (umbral {threshold_pct:.0f}%)",
            )
        )
    elif rrd is not None and rrd.cpu_avg_pct >= threshold_pct:
        warnings.append(
            LXCWarning(
                code="sustained_high_cpu",
                severity="warning",
                metric="cpu_avg_pct",
                current_value=rrd.cpu_avg_pct,
                threshold=threshold_pct,
                message=f"CPU media sostenida 1h: {rrd.cpu_avg_pct:.1f}% (umbral {threshold_pct:.0f}%)",
            )
        )

    # 3. Presión de Swap (solo si el LXC tiene swap asignado)
    if current.maxswap_bytes > 0 and current.swap_pct >= swap_threshold_pct:
        warnings.append(
            LXCWarning(
                code="high_swap",
                severity="warning",
                metric="swap_pct",
                current_value=current.swap_pct,
                threshold=swap_threshold_pct,
                message=f"Swap elevado: {current.swap_pct:.1f}% (umbral {swap_threshold_pct:.0f}%)",
            )
        )

    # 4. Disco rootfs
    if current.disk_pct >= threshold_pct:
        sev = "critical" if current.disk_pct >= critical_pct else "warning"
        warnings.append(
            LXCWarning(
                code="high_disk",
                severity=sev,
                metric="disk_pct",
                current_value=current.disk_pct,
                threshold=threshold_pct,
                message=f"Disco rootfs lleno al {current.disk_pct:.1f}% (umbral {threshold_pct:.0f}%)",
            )
        )

    return warnings


class ProxmoxClient:
    """Cliente asíncrono de solo lectura para la API REST de Proxmox VE."""

    def __init__(
        self,
        *,
        base_url: str,
        token_id: str,
        token_secret: str,
        node: str = "pve",
        verify_ssl: bool = False,
        timeout: float = 10.0,
        warning_threshold_pct: float = 85.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.node = node
        self.warning_threshold_pct = warning_threshold_pct
        normalized_base = base_url.rstrip("/")
        if not normalized_base.endswith("/api2/json"):
            normalized_base = f"{normalized_base}/api2/json"

        headers = {
            "Authorization": f"PVEAPIToken={token_id}={token_secret}",
            "Accept": "application/json",
        }
        client_kwargs: dict[str, Any] = {
            "base_url": normalized_base,
            "headers": headers,
            "timeout": timeout,
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        else:
            client_kwargs["verify"] = verify_ssl

        self._client = httpx.AsyncClient(**client_kwargs)

    async def __aenter__(self) -> ProxmoxClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        try:
            response = await self._client.get(path, params=params)
        except httpx.HTTPError as exc:
            raise ProxmoxAPIError(f"Error de red consultando Proxmox ({path}): {exc}") from exc

        if response.status_code in (401, 403):
            raise ProxmoxAPIError(
                f"Acceso denegado ({response.status_code}) en {path}. Verifica token PVEAuditor."
            )
        if response.status_code >= 400:
            raise ProxmoxAPIError(
                f"Proxmox API devolvió HTTP {response.status_code} en {path}: {response.text[:200]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProxmoxAPIError(f"Respuesta JSON inválida en {path}") from exc

        if not isinstance(payload, dict) or "data" not in payload:
            raise ProxmoxAPIError(f"Estructura inesperada sin clave 'data' en {path}")

        return payload["data"]

    async def list_lxcs(self) -> list[dict[str, Any]]:
        """Lista todos los contenedores LXC registrados en el nodo."""
        data = await self._get(f"/nodes/{self.node}/lxc")
        if not isinstance(data, list):
            raise ProxmoxAPIError("Se esperaba una lista de LXC en /nodes/{node}/lxc")
        return sorted(data, key=lambda item: int(item.get("vmid", 0)))

    async def get_lxc_detail(
        self,
        vmid: int,
        *,
        threshold_pct: float | None = None,
    ) -> LXCDetail:
        """Obtiene /status/current y /rrddata?timeframe=hour en paralelo y evalúa alertas."""
        status_path = f"/nodes/{self.node}/lxc/{vmid}/status/current"
        rrd_path = f"/nodes/{self.node}/lxc/{vmid}/rrddata"

        raw_status, raw_rrd = await asyncio.gather(
            self._get(status_path),
            self._get(rrd_path, params={"timeframe": "hour"}),
        )

        if not isinstance(raw_status, dict):
            raise ProxmoxAPIError(f"Payload inválido en {status_path}")
        if not isinstance(raw_rrd, list):
            raise ProxmoxAPIError(f"Payload inválido en {rrd_path}")

        current = self._parse_status_current(vmid=vmid, raw=raw_status)
        rrd = self._summarize_rrd(raw_rrd, fallback_maxmem=current.maxmem_bytes)
        effective_threshold = (
            threshold_pct if threshold_pct is not None else self.warning_threshold_pct
        )
        warnings = evaluate_warnings(
            current=current,
            rrd=rrd,
            threshold_pct=effective_threshold,
        )

        return LXCDetail(current=current, rrd=rrd, warnings=warnings)

    @staticmethod
    def _parse_status_current(vmid: int, raw: dict[str, Any]) -> LXCStatusCurrent:
        mem = int(raw.get("mem") or 0)
        maxmem = int(raw.get("maxmem") or 0)
        swap = int(raw.get("swap") or 0)
        maxswap = int(raw.get("maxswap") or 0)
        disk = int(raw.get("disk") or 0)
        maxdisk = int(raw.get("maxdisk") or 0)
        cpu_frac = float(raw.get("cpu") or 0.0)

        return LXCStatusCurrent(
            vmid=int(raw.get("vmid") or vmid),
            name=str(raw.get("name") or f"lxc-{vmid}"),
            status=str(raw.get("status") or "unknown"),
            cpu_pct=round(cpu_frac * 100.0, 2),
            cpus=max(1, int(raw.get("cpus") or 1)),
            mem_bytes=mem,
            maxmem_bytes=maxmem,
            mem_pct=_safe_pct(mem, maxmem),
            swap_bytes=swap,
            maxswap_bytes=maxswap,
            swap_pct=_safe_pct(swap, maxswap),
            disk_bytes=disk,
            maxdisk_bytes=maxdisk,
            disk_pct=_safe_pct(disk, maxdisk),
            uptime_seconds=max(0, int(raw.get("uptime") or 0)),
        )

    @staticmethod
    def _summarize_rrd(
        samples: list[dict[str, Any]],
        *,
        fallback_maxmem: int = 0,
    ) -> RRDSummary:
        cpu_vals: list[float] = []
        mem_pcts: list[float] = []
        swap_pcts: list[float] = []

        for point in samples:
            if not isinstance(point, dict):
                continue

            raw_cpu = point.get("cpu")
            if isinstance(raw_cpu, (int, float)):
                cpu_vals.append(round(float(raw_cpu) * 100.0, 2))

            raw_mem = point.get("mem")
            raw_maxmem = point.get("maxmem") or fallback_maxmem
            if isinstance(raw_mem, (int, float)) and raw_maxmem:
                mem_pcts.append(_safe_pct(raw_mem, raw_maxmem))

            raw_swap = point.get("swap")
            raw_maxswap = point.get("maxswap")
            if isinstance(raw_swap, (int, float)) and raw_maxswap:
                swap_pcts.append(_safe_pct(raw_swap, raw_maxswap))

        valid_count = max(len(cpu_vals), len(mem_pcts))
        if valid_count == 0:
            return RRDSummary(
                sample_count=0,
                cpu_avg_pct=0.0,
                cpu_peak_pct=0.0,
                mem_avg_pct=0.0,
                mem_peak_pct=0.0,
                mem_trend_delta_pct=0.0,
                swap_peak_pct=0.0,
            )

        cpu_avg = round(sum(cpu_vals) / len(cpu_vals), 2) if cpu_vals else 0.0
        cpu_peak = max(cpu_vals) if cpu_vals else 0.0
        mem_avg = round(sum(mem_pcts) / len(mem_pcts), 2) if mem_pcts else 0.0
        mem_peak = max(mem_pcts) if mem_pcts else 0.0
        swap_peak = max(swap_pcts) if swap_pcts else 0.0

        # Diferencia entre el último tercio y el primer tercio de la hora (detecta fugas graduales)
        mem_delta = 0.0
        if len(mem_pcts) >= 6:
            window = max(1, len(mem_pcts) // 3)
            early_avg = sum(mem_pcts[:window]) / window
            late_avg = sum(mem_pcts[-window:]) / window
            mem_delta = round(late_avg - early_avg, 2)

        return RRDSummary(
            sample_count=valid_count,
            cpu_avg_pct=cpu_avg,
            cpu_peak_pct=cpu_peak,
            mem_avg_pct=mem_avg,
            mem_peak_pct=mem_peak,
            mem_trend_delta_pct=mem_delta,
            swap_peak_pct=swap_peak,
        )