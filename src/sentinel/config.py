from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Conexión con Proxmox
    pve_url: str
    pve_token_id: str
    pve_secret: SecretStr
    pve_node: str = "pve"
    pve_verify_ssl: bool | str = False

    # Umbrales para alertas proactivas sin despertar al LLM
    cpu_alert_threshold: float = Field(default=85.0, ge=1.0, le=100.0)
    mem_alert_threshold: float = Field(default=85.0, ge=1.0, le=100.0)

    # Enrutador determinista: mapea palabras clave de servicios a su CTID real
    service_map: dict[str, int] = {
        "jellyfin": 100,
        "sonarr": 100,
        "torrent": 100,
        "media": 100,
        "proxy": 101,
        "runner": 102,
        "flowy": 103,
        "ia": 104,
    }

    def resolve_vmid(self, text: str) -> int | None:
        """Busca si el texto del usuario menciona algún servicio conocido."""
        normalized = text.lower()
        for keyword, vmid in self.service_map.items():
            if keyword in normalized:
                return vmid
        return None