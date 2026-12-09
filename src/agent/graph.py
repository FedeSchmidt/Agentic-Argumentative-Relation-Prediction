"""
graph.py

Constructores de los tres pipelines (settings) del agente evaluador de
relaciones argumentativas, basados en ``StateGraph`` de LangGraph.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict, Literal

from langgraph.graph import END, START, StateGraph

from .nodes import (
    check_termination_rules_node,
    compute_skills_node,
    llm1_generation_node,
    llm2_memory_validation_node,
    predict_zero_shot_node,
    retrieve_memory_node,
)

from .state import (
    AgentState, 
    BaselineAgentState,
    AutonomousAgentState,
)

# Alias de tipo para los nodos del grafo: reciben el estado y devuelven un
# subconjunto (partial update).
NodeFunc = Callable[[AgentState], Dict[str, Any]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _add_nodes(
    graph: StateGraph,
    nodes: Dict[str, NodeFunc],
) -> None:
    """Registra un conjunto de nodos en el grafo."""
    for name, fn in nodes.items():
        graph.add_node(name, fn)


# ---------------------------------------------------------------------------
# Routing: funciones de decisión (separan el flujo según el estado)
#
# Son las funciones que se pasan a ``add_conditional_edges``: reciben el estado
# y devuelven la **clave** que el ``path_map`` traduce al nodo siguiente.
#
# IMPORTANTE (LangGraph 1.x): ``add_conditional_edges`` usa la anotación del
# primer parámetro como *input schema* de la rama, y filtra el estado que se le
# pasa a esas claves. Por eso estas funciones están anotadas con
# ``AutonomousAgentState`` (el estado completo del pipeline que las usa): si se
# anotasen con el estado base ``AgentState``, las rutas recibirían solo
# ``instance_id``/``topic``/``text`` y nunca verían ``action``,
# ``validation_result`` ni ``termination_decision``, lo que rompe el ruteo
# (ver bucle infinito en el histórico).
# ---------------------------------------------------------------------------
def route_after_llm1(state: AutonomousAgentState) -> Literal["call_tool", "predict"]:
    """
    Punto de decisión 1: ¿el LLM 1 pidió la tool ``evaluate_reasons`` o ya
    emitió una predicción?

    Lee ``state["action"]`` (escrito por ``llm1_generation_node``):
    - Empezar con ``"CALL_TOOL"`` (p. ej. ``"CALL_TOOL: evaluate_reasons"``)
      -> devuelve ``"call_tool"``.
    - Cualquier otro caso (p. ej. ``"PREDICT: supports"``) -> ``"predict"``.
    """
    action = str(state.get("action", "") or "").strip().upper()
    output = "call_tool" if action.startswith("CALL_TOOL") else "predict"

    # print("==>", output)
    # output = "call_tool"

    return output


def route_after_llm2(state: AutonomousAgentState) -> Literal["approve", "reject"]:
    """
    Punto de decisión 2: ¿el LLM 2 aprobó o rechazó la predicción?

    Lee ``state["validation_result"]`` (escrito por
    ``llm2_memory_validation_node``):
    - ``"APPROVE"`` -> devuelve ``"approve"`` (fin de la ejecución).
    - Cualquier otro caso (``"REJECT"``) -> ``"reject"`` (volver al LLM 1
      para que re-evalúe con el feedback del crítico).
    """
    result = str(state.get("validation_result", "") or "").strip().upper()
    print(result)
    return "approve" if result.startswith("APPROVE") else "reject"


def route_after_termination_check(
    state: AutonomousAgentState,
) -> Literal["terminate", "continue"]:
    """
    Punto de decisión 3: reglas deterministas de terminación.

    Lee ``state["termination_decision"]`` (escrito por
    ``check_termination_rules_node``):
    - ``"TERMINATE"`` -> devuelve ``"terminate"`` (corte: postura mantenida,
      ciclo detectado, labels agotados o límite de iteraciones).
    - Cualquier otro caso (``"CONTINUE"``) -> ``"continue"`` (la predicción
      pasa al LLM 2 para su validación).
    """
    decision = str(state.get("termination_decision", "") or "").strip().upper()
    output = "terminate" if decision.startswith("TERMINATE") else "continue"
    print("CHECK_TERMINATION:", output)
    return output


# ---------------------------------------------------------------------------
# 1. Baseline: zero-shot
# ---------------------------------------------------------------------------
def build_baseline_pipeline(
    *,
    model_name: str,
    temperature: float,
    backend: str = "llm",
) -> Any:
    workflow = StateGraph(BaselineAgentState)

    _add_nodes(
        workflow,
        {
            "predict_zero_shot_node": partial(
                predict_zero_shot_node,
                output_key="final_relation",
                model_name=model_name,
                temperature=temperature,
                backend=backend,
            )
        },
    )

    workflow.add_edge(START, "predict_zero_shot_node")
    workflow.add_edge("predict_zero_shot_node", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# 5. Full-autonomous: ciclo iterativo con 2 LLMs y puntos de decisión
# ---------------------------------------------------------------------------
def build_full_autonomous_pipeline(
    *,
    model_name: str,
    temperature: float,
    backend: str = "llm",
    prompt_style:str = "definition",
    memory_filepath: str,
    filter_by_reasons: bool = False,
    limit_incorrect_memory_instances: int = 3,
    include_correct_memory_instances: bool = False,
    limit_correct_memory_instances: int = 3,
) -> Any:
    """
    Pipeline **full-autonomous**: ciclo iterativo con dos LLMs interactuando.
    """
    workflow = StateGraph(AutonomousAgentState)

    _add_nodes(
        workflow,
        {
            # LLM 1: decide si usa la tool o emite una predicción.
            "llm1_node": partial(
                llm1_generation_node,
                model_name=model_name,
                temperature=temperature,
                backend=backend,
            ),
            # Tool ``evaluate_reasons`` que se ofrece al LLM 1: es el nodo
            # ``compute_skills_node`` (cogency / reasonableness / effectiveness
            # -> ``reasons`` en el estado). El flujo vuelve al LLM 1 con el
            # resultado.
            "compute_skills_node": partial(
                compute_skills_node,
                model_name=model_name,
                temperature=temperature,
                backend=backend,
                prompt_style=prompt_style,
            ),
            # LLM 2: valida la predicción contra la memoria episódica.
            "llm2_validation_node": partial(
                llm2_memory_validation_node,
                model_name=model_name,
                temperature=temperature,
                backend=backend,
                prompt_style=prompt_style,
                memory_filepath=memory_filepath,
                filter_by_reasons=filter_by_reasons,
                memory_limit=limit_incorrect_memory_instances,
                include_correct_instances=include_correct_memory_instances,
                limit_correct_instances=limit_correct_memory_instances,
            ),
            # Nodo de sistema: reglas duras (postura, ciclos, exhaustividad,
            # límite de iteraciones).
            "termination_check_node": check_termination_rules_node,
        },
    )

    # El flujo comienza directamente en el LLM 1.
    workflow.add_edge(START, "llm1_node")

    # Punto de decisión 1: ¿el LLM 1 pidió la tool o ya predijo?
    workflow.add_conditional_edges(
        "llm1_node",
        route_after_llm1,
        {
            "call_tool": "compute_skills_node",
            # Las reglas de terminación se verifican cuando el LLM 1 predice,
            # antes de que el LLM 2 valide.
            "predict": "termination_check_node",
        },
    )

    # Si se llamó a la tool, el flujo vuelve al LLM 1 con el resultado.
    workflow.add_edge("compute_skills_node", "llm1_node")

    # Punto de decisión 2: reglas deterministas de terminación. Se evalúan
    # con la predicción del LLM 1 (antes de la validación del LLM 2); el LLM 2
    # solo confirma la predicción o devuelve el control al LLM 1.
    workflow.add_conditional_edges(
        "termination_check_node",
        route_after_termination_check,
        {
            "terminate": END,  # Corte: postura, ciclo o labels agotados.
            "continue": "llm2_validation_node",  # El LLM 2 valida la predicción.
        },
    )

    # Punto de decisión 3: ¿el LLM 2 aprobó o rechazó la predicción?
    workflow.add_conditional_edges(
        "llm2_validation_node",
        route_after_llm2,
        {
            "approve": END,  # Predicción confirmada -> fin de la ejecución.
            "reject": "llm1_node",  # Re-evaluación: el LLM 1 revisa con feedback.
        },
    )

    return workflow.compile()


# ---------------------------------------------------------------------------
# Registro de todos los pipelines (para introspecciรณn desde main.py)
# ---------------------------------------------------------------------------
PIPELINE_BUILDERS = {
    "baseline": build_baseline_pipeline,
    "full_autonomous": build_full_autonomous_pipeline,
}

    # "skills_only": build_skills_only_pipeline,
    # "fixed": build_fixed_pipeline,
    # "predict_and_refine": build_predict_and_refine_pipeline,