from __future__ import annotations

import httpx
import pytest

from sentinel.collectors.proxmox import (
    LXCStatusCurrent,
    ProxmoxAPIError,
    ProxmoxClient,
    RRDSummary,
    evaluate_warnings,
)


def _build_mock_client(
    handler: httpx.MockTransport | object,
    *,
    threshold_pct: float = 85.0,
) -> ProxmoxClient:
    transport = (
        handler
        if isinstance(handler, httpx.MockTransport)
        else httpx.MockTransport(handler)  # type: ignore[arg-type]
    )
    return ProxmoxClient(
        base_url="https://proxmox.local:8006",
        token_id="sentinel@pve!monitor",
        token_secret="super-secret-uuid",
        node="pve",
        warning_threshold_pct=threshold_pct,
        transport=transport,
    )


@pytest.mark.asyncio
async def test_list_lxcs_sends_pve_api_token_header() -> None:
    captured_auth: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_auth
        captured_auth = request.headers.get("Authorization")
        assert request.url.path == "/api2/json/nodes/pve/lxc"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"vmid": 104, "name": "ia-lxc", "status": "running"},
                    {"vmid": 100, "name": "media-lxc", "status": "running"},
                ]
            },
        )

    async with _build_mock_client(handler) as client:
        lxcs = await client.list_lxcs()

    assert captured_auth == "PVEAPIToken=sentinel@pve!monitor=super-secret-uuid"
    assert [item["vmid"] for item in lxcs] == [100, 104]


@pytest.mark.asyncio
async def test_get_lxc_detail_healthy_with_null_rrd_points() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api2/json/nodes/pve/lxc/100/status/current":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "vmid": 100,
                        "name": "media-lxc",
                        "status": "running",
                        "cpu": 0.185,
                        "cpus": 2,
                        "mem": 1024 * 1024 * 1024,  # 1 GB
                        "maxmem": 2 * 1024 * 1024 * 1024,  # 2 GB -> 50%
                        "swap": 64 * 1024 * 1024,
                        "maxswap": 512 * 1024 * 1024,  # 12.5%
                        "disk": 8 * 1024**3,
                        "maxdisk": 20 * 1024**3,  # 40%
                        "uptime": 86400,
                    }
                },
            )
        if request.url.path == "/api2/json/nodes/pve/lxc/100/rrddata":
            assert request.url.params.get("timeframe") == "hour"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"time": 1700000000, "cpu": None, "mem": None, "maxmem": None},
                        {
                            "time": 1700000060,
                            "cpu": 0.10,
                            "mem": 800 * 1024 * 1024,
                            "maxmem": 2 * 1024 * 1024 * 1024,
                        },
                        {
                            "time": 1700000120,
                            "cpu": 0.30,
                            "mem": 1200 * 1024 * 1024,
                            "maxmem": 2 * 1024 * 1024 * 1024,
                        },
                    ]
                },
            )
        return httpx.Response(404)

    async with _build_mock_client(handler) as client:
        detail = await client.get_lxc_detail(100)

    assert detail.current.vmid == 100
    assert detail.current.name == "media-lxc"
    assert detail.current.cpu_pct == 18.5
    assert detail.current.mem_pct == 50.0
    assert detail.rrd.sample_count == 2
    assert detail.rrd.cpu_avg_pct == 20.0
    assert detail.rrd.cpu_peak_pct == 30.0
    assert detail.rrd.mem_peak_pct == 58.59
    assert detail.has_anomalies is False
    assert detail.warnings == []
    assert "[LXC 100 | media-lxc]" in detail.to_compact_context()


@pytest.mark.asyncio
async def test_get_lxc_detail_triggers_warnings_above_85_percent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/status/current"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "vmid": 104,
                        "name": "ia-lxc",
                        "status": "running",
                        "cpu": 0.91,  # 91% -> alerta
                        "cpus": 2,
                        "mem": 1850 * 1024 * 1024,
                        "maxmem": 2048 * 1024 * 1024,  # 90.33% -> alerta
                        "swap": 900 * 1024 * 1024,
                        "maxswap": 1024 * 1024 * 1024,  # 87.89% -> alerta
                        "disk": 14 * 1024**3,
                        "maxdisk": 16 * 1024**3,  # 87.5% -> alerta
                        "uptime": 3600,
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "time": 1700000000 + i * 60,
                        "cpu": 0.88,
                        "mem": (1600 + i * 30) * 1024 * 1024,
                        "maxmem": 2048 * 1024 * 1024,
                    }
                    for i in range(6)
                ]
            },
        )

    async with _build_mock_client(handler, threshold_pct=85.0) as client:
        detail = await client.get_lxc_detail(104)

    codes = {w.code for w in detail.warnings}
    assert detail.has_anomalies is True
    assert codes == {"high_memory", "high_cpu", "high_swap", "high_disk"}
    assert detail.rrd.mem_trend_delta_pct > 0
    assert "Alertas activas:" in detail.to_compact_context()


def test_evaluate_warnings_stopped_and_historical_spike() -> None:
    stopped = LXCStatusCurrent(
        vmid=102,
        name="runner-lxc",
        status="stopped",
        cpu_pct=0.0,
        cpus=2,
        mem_bytes=0,
        maxmem_bytes=1024 * 1024 * 1024,
        mem_pct=0.0,
        swap_bytes=0,
        maxswap_bytes=512 * 1024 * 1024,
        swap_pct=0.0,
        disk_bytes=2 * 1024**3,
        maxdisk_bytes=10 * 1024**3,
        disk_pct=20.0,
        uptime_seconds=0,
    )
    stopped_warnings = evaluate_warnings(stopped)
    assert len(stopped_warnings) == 1
    assert stopped_warnings[0].code == "lxc_not_running"
    assert stopped_warnings[0].severity == "critical"

    # Contenedor sano ahora mismo (60% RAM, 30% CPU) pero con pico de RAM >85% en la última hora
    recovered = stopped.model_copy(
        update={"status": "running", "mem_pct": 60.0, "cpu_pct": 30.0}
    )
    rrd_with_spike = RRDSummary(
        sample_count=60,
        cpu_avg_pct=45.0,
        cpu_peak_pct=78.0,
        mem_avg_pct=72.0,
        mem_peak_pct=89.5,
        mem_trend_delta_pct=-12.0,
        swap_peak_pct=15.0,
    )
    spike_warnings = evaluate_warnings(recovered, rrd_with_spike, threshold_pct=85.0)
    assert [w.code for w in spike_warnings] == ["memory_peak_1h"]


@pytest.mark.asyncio
async def test_proxmox_api_raises_on_auth_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="authentication failure")

    async with _build_mock_client(handler) as client:
        with pytest.raises(ProxmoxAPIError, match="401"):
            await client.get_lxc_detail(101)