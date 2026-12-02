import httpx
import pytest

from sentinel.collectors.proxmox import ProxmoxClient


@pytest.mark.asyncio
async def test_get_all_lxc_parses_metrics_and_sorts_by_vmid() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # Comprueba autenticación y endpoint construido
        assert request.headers["Authorization"] == "PVEAPIToken=sentinel@pve!monitor=secret-uuid"
        assert request.url.path == "/api2/json/nodes/pve/lxc"

        # Devuelve contenedores desordenados a propósito para probar el sort
        payload = {
            "data": [
                {
                    "vmid": 103,
                    "name": "flowy-lxc",
                    "status": "running",
                    "cpu": 0.0421,
                    "mem": 1090204467,      # ~1039.7 MB
                    "maxmem": 2147483648,   # 2048.0 MB
                    "uptime": 86400,
                },
                {
                    "vmid": 100,
                    "name": "media-lxc",
                    "status": "running",
                    "cpu": 0.005,
                    "mem": 964794777,       # ~920.1 MB
                    "maxmem": 2147483648,   # 2048.0 MB
                    "uptime": 172800,
                },
            ]
        }
        return httpx.Response(200, json=payload)

    client = ProxmoxClient(
        base_url="https://pve.local:8006",
        token_id="sentinel@pve!monitor",
        token_secret="secret-uuid",
        node="pve",
        transport=httpx.MockTransport(handler),
    )

    try:
        containers = await client.get_all_lxc()
    finally:
        await client.close()

    assert len(containers) == 2
    assert [c.vmid for c in containers] == [100, 103]

    media = containers[0]
    assert media.name == "media-lxc"
    assert media.cpu_percent == 0.5
    assert media.mem_used_mb == 920.1
    assert media.mem_total_mb == 2048.0
    assert media.mem_percent == 44.9


@pytest.mark.asyncio
async def test_get_all_lxc_handles_stopped_container_defaults() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        payload = {
            "data": [
                {
                    "vmid": 102,
                    "status": "stopped",
                    "maxmem": 1073741824,  # 1024 MB; sin 'name', 'cpu', 'mem' ni 'uptime'
                }
            ]
        }
        return httpx.Response(200, json=payload)

    client = ProxmoxClient(
        base_url="https://pve.local:8006",
        token_id="sentinel@pve!monitor",
        token_secret="secret-uuid",
        node="pve",
        transport=httpx.MockTransport(handler),
    )

    try:
        containers = await client.get_all_lxc()
    finally:
        await client.close()

    assert containers[0].name == "ct-102"
    assert containers[0].cpu_percent == 0.0
    assert containers[0].mem_used_mb == 0.0
    assert containers[0].mem_percent == 0.0


@pytest.mark.asyncio
async def test_get_all_lxc_raises_on_unauthorized() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"data": None})

    client = ProxmoxClient(
        base_url="https://pve.local:8006",
        token_id="sentinel@pve!monitor",
        token_secret="wrong-secret",
        node="pve",
        transport=httpx.MockTransport(handler),
    )

    try:
        with pytest.raises(httpx.HTTPStatusError):
            await client.get_all_lxc()
    finally:
        await client.close()