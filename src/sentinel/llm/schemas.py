from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SeverityLevel = Literal["healthy", "warning", "critical"]
ConfidenceLevel = Literal["low", "medium", "high"]

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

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
string-array ::= "[" ws "]" | "[" ws non-empty-string ("," ws non-empty-string)* ws "]"
string-char ::= [^"\\\x00-\x1f] | "\\" escape-seq
escape-seq ::= ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
ws ::= [ \t\n\r]*
""".strip() + "\n"

CHAT_GBNF_GRAMMAR: str = r"""
root ::= "{" ws
  "\"answer\":" ws non-empty-string "," ws
  "\"confidence\":" ws confidence-enum
ws "}" ws

confidence-enum ::= "\"low\"" | "\"medium\"" | "\"high\""
non-empty-string ::= "\"" string-char+ "\""
string-char ::= [^"\\\x00-\x1f] | "\\" escape-seq
escape-seq ::= ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
ws ::= [ \t\n\r]*
""".strip() + "\n"


class DiagnosisParseError(ValueError):
    """Error al parsear o validar la salida JSON estructurada del LLM."""


def _extract_last_json_object(text: str) -> dict[str, Any]:
    """Extrae el último objeto JSON válido de una salida que pueda contener ruido previo."""
    decoder = json.JSONDecoder()
    last_obj: dict[str, Any] | None = None
    idx = 0
    length = len(text)

    while idx < length:
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(text, brace_pos)
            if isinstance(obj, dict):
                last_obj = obj
                idx = end_pos
                continue
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1

    if last_obj is None:
        raise DiagnosisParseError("No se encontró ningún objeto JSON válido en la salida del LLM.")
    return last_obj


class DiagnosisReport(BaseModel):
    """Informe estructurado de diagnóstico generado por llama.cpp con gramática GBNF."""

    model_config = ConfigDict(frozen=True)

    vmid: int = Field(ge=100)
    hostname: str = Field(min_length=1)
    severity: SeverityLevel
    confidence: ConfidenceLevel
    summary: str = Field(min_length=1)
    root_cause: str = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)

    @classmethod
    def from_llm_output(cls, raw_output: str) -> DiagnosisReport:
        cleaned = raw_output.strip()
        if not cleaned:
            raise DiagnosisParseError("La salida del LLM está vacía.")

        fence_match = _CODE_FENCE_RE.search(cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        payload = _extract_last_json_object(cleaned)
        try:
            return cls.model_validate(payload)
        except ValidationError as exc:
            raise DiagnosisParseError(
                f"El JSON del LLM no cumple el esquema DiagnosisReport: {exc}"
            ) from exc


class ChatResponse(BaseModel):
    """Respuesta en lenguaje natural estructurada para consultas de chat web o CLI."""

    model_config = ConfigDict(frozen=True)

    answer: str = Field(min_length=1, max_length=1500)
    confidence: ConfidenceLevel = "medium"

    @classmethod
    def from_llm_output(cls, raw_output: str) -> ChatResponse:
        cleaned = raw_output.strip()
        if not cleaned:
            raise DiagnosisParseError("La salida del LLM está vacía.")

        fence_match = _CODE_FENCE_RE.search(cleaned)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        payload = _extract_last_json_object(cleaned)
        try:
            return cls.model_validate(payload)
        except ValidationError as exc:
            raise DiagnosisParseError(
                f"El JSON del LLM no cumple el esquema ChatResponse: {exc}"
            ) from exc