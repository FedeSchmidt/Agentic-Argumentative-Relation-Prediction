from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


# ---------------------------------------------------------------------------
# Base: campos comunes a todos los workflows
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    """Estado base (``TypedDict``) compartido por todos los workflows."""

    # Identificación de la instancia.
    instance_id: str
    # Tema/issue sobre el que argumenta el texto.
    topic: str
    # Texto del argumento a evaluar.
    text: str

    workflow_history: List[str]


# ---------------------------------------------------------------------------
# Baseline: zero-shot puro
# ---------------------------------------------------------------------------
class BaselineAgentState(AgentState):
    """
    Estado del pipeline **baseline** (zero-shot puro):

    ``START -> predict_zero_shot_node (final_relation) -> END``
    """

    # Predicción final de la relación argumentativa.
    final_relation: str


# ---------------------------------------------------------------------------
# Full-autonomous: ciclo iterativo con dos LLMs
# ---------------------------------------------------------------------------
class AutonomousAgentState(AgentState):
    """
    Estado del pipeline **full-autonomous**: ciclo iterativo entre el LLM 1
    (decide entre tool y predicción) y el LLM 2 (valida), con reglas de
    terminación determinísticas.
    """

    # Salida de las skills de calidad argumentativa (tool ``evaluate_reasons``).
    # keys: "cogency", "reasonableness", "effectiveness" ->
    # valores: "High" / "Low" (según el formato de /src/skills).
    reasons: Optional[Dict[str, str]]

    # Instancias recuperadas de la memoria episódica (/data/memory).
    # Cada elemento es un dict con el esquema de MemoryInstance.to_dict().
    memory_context: Optional[List[Dict[str, Any]]]

    # Predicción preliminar emitida por el LLM 1 (para que el LLM 2 la valide).
    draft_relation: Optional[str]

    # Predicción final de la relación argumentativa (la escribe el LLM 2 al
    # aprobar la predicción). Valores: "attacks" | "supports" | "neutral".
    final_relation: str

    # Acción elegida por el LLM 1 ("CALL_TOOL: evaluate_reasons" o
    # "PREDICT: <label>"). La lee ``route_after_llm1`` del grafo.
    action: str

    # Contador del ciclo de re-evaluación. ``iteration == 1`` es la primera
    # decisión (con la tool disponible); ``iteration > 1`` son las
    # re-evaluaciones con feedback del crítico. Se incrementa solo al predecir.
    iteration: int

    # Historial de intentos de predicción del LLM 1. Cada entrada es un dict
    # con las claves ``prediction`` y ``critic_feedback`` (para el prompt
    # ``build_agent_llm1_prompt``).
    trajectory_history: List[Dict[str, str]]

    # Decisión del LLM 2 sobre la predicción: "APPROVE" / "REJECT".
    # La lee ``route_after_llm2`` del grafo.
    validation_result: str

    # Decisión del check de terminación: "TERMINATE" / "CONTINUE".
    # La lee ``route_after_termination_check`` del grafo.
    termination_decision: str


# Etiquetas válidas para la relación argumentativa final.
VALID_RELATIONS = ("attacks", "supports", "neutral")