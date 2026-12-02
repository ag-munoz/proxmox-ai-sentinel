import httpx
from pydantic import BaseModel


class LXCStatus(BaseModel):
    vmid: int
    name: str
    status: str
    cpu_percent: float
    mem_used_mb: float
    mem_total_mb: float
    mem_percent: float
    uptime_seconds: int


class ProxmoxClient:
    def __init__(self, base_url: str, token_id: str, token_secret: str, node: str, verify_ssl: bool | str = False, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.node = node
        self._client = httpx.AsyncClient(
            base_url=f"{base_url.rstrip('/')}/api2/json",
            headers={"Authorization": f"PVEAPIToken={token_id}={token_secret}"},
            verify=verify_ssl,
            timeout=10.0,
            transport=transport
        )

    async def get_all_lxc(self) -> list[LXCStatus]:
        response = await self._client.get(f"/nodes/{self.node}/lxc")
        response.raise_for_status()
        raw_items = response.json()["data"]

        containers: list[LXCStatus] = []
        for item in raw_items:
            mem_used = item.get("mem", 0) / (1024**2)
            mem_total = item.get("maxmem", 1) / (1024**2)
            containers.append(
                LXCStatus(
                    vmid=item["vmid"],
                    name=item.get("name", f"ct-{item['vmid']}"),
                    status=item["status"],
                    cpu_percent=round(item.get("cpu", 0.0) * 100, 1),
                    mem_used_mb=round(mem_used, 1),
                    mem_total_mb=round(mem_total, 1),
                    mem_percent=round((mem_used / mem_total) * 100, 1),
                    uptime_seconds=item.get("uptime", 0),
                )
            )
        return sorted(containers, key=lambda c: c.vmid)

    async def close(self) -> None:
        await self._client.aclose()