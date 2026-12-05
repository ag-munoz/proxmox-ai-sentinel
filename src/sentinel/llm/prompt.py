from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sentinel.collectors.logs import LXCLogReport, estimate_tokens
from sentinel.collectors.proxmox import LXCDetail
from sentinel.rag.retriever import RetrievalResult

PromptFormat = Literal["chatml", "gemma"]

DEFAULT_SYSTEM_PROMPT = (
    "Eres sentinel, un agente AIOps experto en Proxmox VE, contenedores LXC, Terraform y Ansible. "
    "Analiza únicamente los datos proporcionados (telemetría, logs journalctl y contexto IaC). "
    "No inventes métricas, rutas ni servicios que no aparezcan en el contexto. "
    "Responde exclusivamente con un objeto JSON válido que cumpla el esquema solicitado, en español, "
    "con acciones seguras y concretas."
)

CHAT_SYSTEM_PROMPT = (
    "Eres sentinel, el asistente AIOps del homelab en Proxmox VE. "
    "Responde de forma clara, directa y concisa en español usando únicamente la telemetría, "
    "logs e infraestructura (Terraform/Ansible) proporcionados. "
    "Si un dato no aparece en el contexto, dilo sin inventarlo. "
    'Devuelve exclusivamente un JSON válido con las claves "answer" y "confidence".'
)

CHAT_STREAM_SYSTEM_PROMPT = (
    "Eres sentinel, el asistente AIOps del homelab en Proxmox VE. "
    "Responde de forma clara, directa y concisa en español usando únicamente la telemetría, "
    "logs e infraestructura (Terraform/Ansible) proporcionados. "
    "Si un dato no aparece en el contexto, dilo sin inventarlo. "
    "Responde directamente en texto plano o Markdown ligero, sin envolver la salida en JSON."
)


class BuiltPrompt(BaseModel):
    """Prompt formateado y acotado en tokens listo para pasar a llama-cli."""

    model_config = ConfigDict(frozen=True)

    format: PromptFormat
    prompt_text: str
    estimated_tokens: int = Field(ge=0)
    truncated_sections: list[str] = Field(default_factory=list)


def _trim_to_token_budget(text: str, max_tokens: int) -> tuple[str, bool]:
    """Recorta text para que estimate_tokens(text) <= max_tokens sin cortar en mitad de línea si es posible."""
    cleaned = text.strip()
    if not cleaned:
        return "", False
    if max_tokens <= 0:
        return "", True
    if estimate_tokens(cleaned) <= max_tokens:
        return cleaned, False

    max_chars = max(24, int(max_tokens * 3.5) - 18)
    candidate = cleaned[:max_chars]
    last_nl = candidate.rfind("\n")
    if last_nl > max_chars // 2:
        candidate = candidate[:last_nl]

    trimmed = f"{candidate.rstrip()}\n...[recortado]"
    while estimate_tokens(trimmed) > max_tokens and len(candidate) > 16:
        candidate = candidate[: max(16, len(candidate) - 32)]
        trimmed = f"{candidate.rstrip()}\n...[recortado]"

    return trimmed, True


def _coerce_telemetry(telemetry: LXCDetail | Sequence[LXCDetail] | str | None) -> str:
    if telemetry is None:
        return ""
    if isinstance(telemetry, str):
        return telemetry.strip()
    if isinstance(telemetry, LXCDetail):
        return telemetry.to_compact_context()
    return "\n\n".join(item.to_compact_context() for item in telemetry).strip()


def _coerce_logs(logs: LXCLogReport | Sequence[LXCLogReport] | str | None) -> str:
    if logs is None:
        return ""
    if isinstance(logs, str):
        return logs.strip()
    if isinstance(logs, LXCLogReport):
        return logs.compressed_text.strip()
    return "\n\n".join(item.compressed_text.strip() for item in logs).strip()


def _coerce_rag(rag_context: RetrievalResult | str | None, *, max_tokens: int) -> str:
    if rag_context is None:
        return ""
    if isinstance(rag_context, str):
        return rag_context.strip()
    return rag_context.to_compact_context(max_tokens=max_tokens).strip()


class PromptBuilder:
    """Construye prompts compactos para ChatML (Qwen2.5) o Gemma-2 bajo un techo estricto de tokens."""

    def __init__(
        self,
        *,
        prompt_format: PromptFormat = "chatml",
        max_prompt_tokens: int = 1500,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        telemetry_budget: int = 420,
        logs_budget: int = 400,
        rag_budget: int = 450,
    ) -> None:
        if max_prompt_tokens < 300:
            raise ValueError("max_prompt_tokens debe ser al menos 300 para alojar instrucciones y contexto.")
        self.prompt_format: PromptFormat = prompt_format
        self.max_prompt_tokens = max_prompt_tokens
        self.system_prompt = system_prompt.strip()
        self.telemetry_budget = telemetry_budget
        self.logs_budget = logs_budget
        self.rag_budget = rag_budget

    def render_template(self, system_text: str, user_text: str) -> str:
        """Envuelve instrucciones de sistema y usuario en la plantilla de chat del modelo."""
        if self.prompt_format == "chatml":
            return (
                f"<|im_start|>system\n{system_text}<|im_end|>\n"
                f"<|im_start|>user\n{user_text}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        if self.prompt_format == "gemma":
            # Gemma-2-it no usa rol 'system' separado; se antepone dentro del turno 'user'.
            return (
                "<start_of_turn>user\n"
                f"{system_text}\n\n{user_text}<end_of_turn>\n"
                "<start_of_turn>model\n"
            )
        raise ValueError(f"Formato de prompt no soportado: {self.prompt_format}")

    def build(
        self,
        user_request: str,
        *,
        telemetry: LXCDetail | Sequence[LXCDetail] | str | None = None,
        logs: LXCLogReport | Sequence[LXCLogReport] | str | None = None,
        rag_context: RetrievalResult | str | None = None,
    ) -> BuiltPrompt:
        """Ensambla telemetría, logs e IaC respetando max_prompt_tokens."""
        truncated: list[str] = []

        clean_request, req_cut = _trim_to_token_budget(user_request, max_tokens=180)
        if not clean_request:
            clean_request = "Diagnostica el estado actual del contenedor LXC."
        if req_cut:
            truncated.append("user_request")

        # Calcular tokens fijos del armazón de plantilla y cabecera de tarea
        base_user = f"Solicitud: {clean_request}\n\nDiagnóstico JSON:"
        overhead_tokens = estimate_tokens(self.render_template(self.system_prompt, base_user)) + 12
        remaining_budget = max(90, self.max_prompt_tokens - overhead_tokens)

        # Asignar presupuesto proporcional si la suma de techos individuales excede remaining_budget
        raw_telem = _coerce_telemetry(telemetry)
        raw_logs = _coerce_logs(logs)
        raw_rag = _coerce_rag(rag_context, max_tokens=min(self.rag_budget, remaining_budget))

        active_weights: list[tuple[str, str, int]] = []
        if raw_telem:
            active_weights.append(("telemetry", raw_telem, self.telemetry_budget))
        if raw_logs:
            active_weights.append(("logs", raw_logs, self.logs_budget))
        if raw_rag:
            active_weights.append(("rag", raw_rag, self.rag_budget))

        total_desired = sum(w for _, _, w in active_weights)
        scale = min(1.0, remaining_budget / total_desired) if total_desired > 0 else 1.0

        sections: list[str] = [f"Solicitud: {clean_request}"]

        for name, content, desired_budget in active_weights:
            section_budget = max(40, int(desired_budget * scale))
            fitted, was_cut = _trim_to_token_budget(content, max_tokens=section_budget)
            if was_cut:
                truncated.append(name)
            if fitted:
                label = {
                    "telemetry": "### TELEMETRÍA PROXMOX",
                    "logs": "### LOGS JOURNALCTL",
                    "rag": "### INFRAESTRUCTURA (TERRAFORM / ANSIBLE)",
                }[name]
                sections.append(f"{label}\n{fitted}")

        sections.append("Diagnóstico JSON:")
        user_block = "\n\n".join(sections)
        rendered = self.render_template(self.system_prompt, user_block)

        # Guardia final por si el redondeo de cabeceras superó max_prompt_tokens
        if estimate_tokens(rendered) > self.max_prompt_tokens:
            excess = estimate_tokens(rendered) - self.max_prompt_tokens + 10
            trimmed_user, _ = _trim_to_token_budget(
                user_block,
                max_tokens=max(60, estimate_tokens(user_block) - excess),
            )
            rendered = self.render_template(self.system_prompt, trimmed_user)
            if "prompt_total" not in truncated:
                truncated.append("prompt_total")

        return BuiltPrompt(
            format=self.prompt_format,
            prompt_text=rendered,
            estimated_tokens=estimate_tokens(rendered),
            truncated_sections=truncated,
        )
    
    CHAT_SYSTEM_PROMPT = (
    "Eres sentinel, el asistente AIOps del homelab en Proxmox VE. "
    "Responde de forma clara, directa y concisa en español usando únicamente la telemetría, "
    "logs e infraestructura (Terraform/Ansible) proporcionados. "
    "Si un dato no aparece en el contexto, dilo sin inventarlo. "
    'Devuelve exclusivamente un JSON válido con las claves "answer" y "confidence".'
    )

    def build_chat(
        self,
        question: str,
        *,
        telemetry: LXCDetail | Sequence[LXCDetail] | str | None = None,
        logs: LXCLogReport | Sequence[LXCLogReport] | str | None = None,
        rag_context: RetrievalResult | str | None = None,
    ) -> BuiltPrompt:
        """Construye un prompt acotado en tokens para responder preguntas en lenguaje natural."""
        original_system = self.system_prompt
        try:
            self.system_prompt = CHAT_SYSTEM_PROMPT
            built = self.build(
                question,
                telemetry=telemetry,
                logs=logs,
                rag_context=rag_context,
            )
            prompt_text = built.prompt_text.replace(
                "Diagnóstico JSON:",
                "Respuesta JSON:",
            )
            return BuiltPrompt(
                format=built.format,
                prompt_text=prompt_text,
                estimated_tokens=estimate_tokens(prompt_text),
                truncated_sections=built.truncated_sections,
            )
        finally:
            self.system_prompt = original_system

    def build_chat_stream(
        self,
        question: str,
        *,
        telemetry: LXCDetail | Sequence[LXCDetail] | str | None = None,
        logs: LXCLogReport | Sequence[LXCLogReport] | str | None = None,
        rag_context: RetrievalResult | str | None = None,
    ) -> BuiltPrompt:
        """Construye un prompt de consulta para salida en streaming (texto directo sin JSON)."""
        original_system = self.system_prompt
        try:
            self.system_prompt = CHAT_STREAM_SYSTEM_PROMPT
            return self.build(
                question,
                telemetry=telemetry,
                logs=logs,
                rag_context=rag_context,
            )
        finally:
            self.system_prompt = original_system