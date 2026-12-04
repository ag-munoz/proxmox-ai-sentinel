from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SeverityLevel = Literal["healthy", "warning", "critical"]
ConfidenceLevel = Literal["low", "medium", "high"]

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)

# Gramática GBNF para llama.cpp (--grammar-file).
# Fuerza JSON estricto con las claves exactas de DiagnosisReport y sin alucinaciones de esquema.
DIAGNOSIS_GBNF_GRAMMAR: str = r"""
root ::= "{" ws
  "\"vmid\":" ws positive-int "," ws
  "\"hostname\":" ws non-empty-string "," ws
  "\"severity\":" ws severity-enum "," ws
  "\"confidence\":" ws confidence-enum "," ws
  "\"summary\":" ws non-empty-string "," ws
  "\"root_cause\":" ws non-empty-string "," ws
  "\"evidence\":" ws string-array "," ws
  "\"recommended_actions\":" ws string-array
ws "}" ws

severity-enum ::= "\"healthy\"" | "\"warning\"" | "\"critical\""
confidence-enum ::= "\"low\"" | "\"medium\"" | "\"high\""

positive-int ::= [1-9] [0-9]*

non-empty-string ::= "\"" string-char+ "\""
string-array ::= "[" ws (non-empty-string ("," ws non-empty-string)*)? ws "]"

string-char ::= [^"\\\x00-\x1f] | "\\" escape-seq
escape-seq ::= ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]

ws ::= [ \t\n\r]*
""".strip() + "\n"


class DiagnosisParseError(ValueError):
    """Error al extraer o validar el JSON estructurado devuelto por el LLM."""


class DiagnosisReport(BaseModel):
    """Diagnóstico estructurado generado por el modelo local cuantizado."""

    model_config = ConfigDict(frozen=True)

    vmid: int = Field(ge=100, description="CTID del contenedor LXC evaluado")
    hostname: str = Field(min_length=1, max_length=64, description="Nombre del LXC")
    severity: SeverityLevel = Field(description="Gravedad global: healthy, warning o critical")
    confidence: ConfidenceLevel = Field(description="Confianza del diagnóstico: low, medium o high")
    summary: str = Field(min_length=1, max_length=240, description="Resumen ejecutivo breve")
    root_cause: str = Field(
        min_length=1,
        max_length=450,
        description="Causa raíz probable sustentada por métricas, logs e IaC",
    )
    evidence: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Evidencias concretas extraídas del contexto proporcionado",
    )
    recommended_actions: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Acciones seguras de verificación o remediación en Terraform/Ansible",
    )

    @classmethod
    def from_llm_output(cls, raw_output: str) -> DiagnosisReport:
        """Extrae y valida el objeto JSON DiagnosisReport desde la salida cruda de llama-cli."""
        cleaned = raw_output.strip()
        if not cleaned:
            raise DiagnosisParseError("La salida del LLM está vacía.")

        # Si viene envuelto en bloque markdown ```json ... ```
        fence_match = _CODE_FENCE_RE.search(cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        candidate_payload = _extract_last_json_object(cleaned)
        try:
            return cls.model_validate(candidate_payload)
        except ValidationError as exc:
            raise DiagnosisParseError(
                f"El JSON del LLM no cumple el esquema DiagnosisReport: {exc}"
            ) from exc


def _extract_last_json_object(text: str) -> dict[str, Any]:
    """Localiza el último objeto JSON válido en text (inmune a llaves { } previas en el prompt)."""
    decoder = json.JSONDecoder()
    brace_positions = [idx for idx, ch in enumerate(text) if ch == "{"]
    if not brace_positions:
        raise DiagnosisParseError("No se encontró ningún objeto JSON en la salida del LLM.")

    last_dict: dict[str, Any] | None = None
    for pos in reversed(brace_positions):
        try:
            obj, _ = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            # Priorizar el objeto que contenga las claves esperadas del diagnóstico
            if "vmid" in obj and "severity" in obj:
                return obj
            if last_dict is None:
                last_dict = obj

    if last_dict is not None:
        return last_dict

    raise DiagnosisParseError(
        f"No se pudo decodificar un JSON válido desde la salida del LLM: {text[:240]!r}"
    )