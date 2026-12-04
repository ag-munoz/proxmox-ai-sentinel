from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_VMID_TOKEN_RE = re.compile(r"\b(\d{3,6})\b")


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
    pve_verify_ssl: bool = False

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

    # Recolección SSH de logs journalctl
    ssh_user: str = "root"
    ssh_key_path: str | None = None
    ssh_via_proxmox_host: bool = False
    proxmox_ssh_host: str | None = None
    lxc_hosts: dict[int, str] = Field(default_factory=dict)

    # RAG local híbrido (Terraform / Ansible)
    rag_db_path: str = "data/rag.sqlite3"
    infra_repo_path: str | None = None

    # Inferencia local efímera (llama.cpp)
    llm_model_path: str = "models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf"
    llama_binary_path: str = "llama-cli"
    llm_prompt_format: Literal["chatml", "gemma"] = "chatml"
    llm_context_size: int = Field(default=2048, ge=512)
    llm_max_tokens: int = Field(default=384, ge=64)
    llm_threads: int = Field(default=4, ge=1)
    llm_timeout: float = Field(default=45.0, gt=0.0)

    # Bot de Telegram y vigilancia periódica
    telegram_bot_token: SecretStr | None = None
    telegram_allowed_chat_ids: list[int] = Field(default_factory=list)
    alert_cooldown_seconds: int = Field(default=3600, ge=0)
    state_db_path: str = "data/sentinel_state.sqlite3"

    # Bot de Telegram y vigilancia periódica
    telegram_bot_token: SecretStr | None = None
    telegram_allowed_chat_ids: list[int] = Field(default_factory=list)
    alert_cooldown_seconds: int = Field(default=3600, ge=0)
    state_db_path: str = "data/sentinel_state.sqlite3"

    # API HTTP / Recuadro de chat Web
    web_host: str = "0.0.0.0"
    web_port: int = Field(default=8080, ge=1, le=65535)
    web_cors_origins: str = "*"
    web_api_token: SecretStr | None = None

    def resolve_vmid(self, text: str) -> int | None:
        """Busca si el texto menciona un servicio conocido o un CTID numérico explícito."""
        normalized = text.lower()
        for keyword, vmid in self.service_map.items():
            if keyword in normalized:
                return vmid
        match = _VMID_TOKEN_RE.search(normalized)
        if match:
            return int(match.group(1))
        return None

    def resolve_ssh_target(self, vmid: int) -> str | None:
        """Devuelve el destino SSH (host Proxmox en modo pct exec o IP/DNS del LXC)."""
        if self.ssh_via_proxmox_host:
            return self.proxmox_ssh_host
        return self.lxc_hosts.get(vmid)