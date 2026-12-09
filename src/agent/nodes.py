"""
nodes.py

Implementación de los nodos (funciones puras) que componen los grafos del
agente evaluador de relaciones argumentativas.

Cada nodo es una función que recibe el estado completo (``AgentState``) y
devuelve un **subconjunto** del estado (patrón "partial update" de
LangGraph): solo las claves que el nodo modifica.

Nodos
-----
- ``predict_zero_shot_node``  : predicción directa de la relación sin contexto
  adicional (equivalente al pipeline actual de ``/src/predict_stance.py``).
- ``compute_skills_node``     : evalúa la calidad argumentativa del texto
  (cogency / reasonableness / effectiveness) usando ``/src/skills``.
- ``retrieve_memory_node``    : recupera ejemplos relevantes de la memoria
  episódica en ``/data/memory`` usando ``/src/memory_retriever.py``.
- ``predict_with_context_node``: emite la predicción final aprovechando
  ``reasons`` y ``memory_context``.
- ``llm1_generation_node``    : primer LLM del pipeline full-autonomous; decide
  entre llamar a la tool (implementada por ``compute_skills_node``) o predecir.
- ``check_termination_rules_node``: reglas de terminación del pipeline
  full-autonomous: postura mantenida o ciclo (``TERMINATE``) o ``CONTINUE``
  hacia la validación del LLM 2.
- ``llm2_memory_validation_node``: segundo LLM del pipeline full-autonomous;
  valida la predicción del LLM 1 (``draft_relation``) contra las reasons y la
  memoria; decide ``APPROVE`` / ``REJECT``.

LLM y API
---------
- ``get_llm_stance_prediction`` : realiza la predicción de la relación
  argumentativa mediante una llamada real a la API de OpenRouter, siguiendo
  la misma lógica que ``_call_llm`` de ``/src/predict_stance.py`` (pero
  implementada aquí, sin importarla).
"""

from __future__ import annotations

import json
import random
import re
from typing import Any, Dict

import numpy as np

from .prompts import (
    build_agent_llm1_prompt,
    build_agent_llm2_prompt,
    build_jev_agent_llm1_prompt,
    build_jev_agent_llm2_prompt,
    build_jev_stance_prompt,
    build_stance_prompt,
)
from .state import AgentState, AutonomousAgentState
from .utils import (
    _call_jev_decisions,
    _call_openrouter_api,
    _clean_label,
    _parse_stance_label,
    get_jev_stance_prediction,
    get_llm_stance_prediction,
    get_sbert_model,
)


# ---------------------------------------------------------------------------
# Integración con el código existente (imports opcionales)
# ---------------------------------------------------------------------------
# Cuando se implemente la lógica completa de skills/memoria, estos módulos se
# usarán como sigue:
#
from src.skills import (
    CogencySkill,
    EffectivenessSkill,
    JevCogencySkill,
    JevEffectivenessSkill,
    JevReasonablenessSkill,
    ReasonablenessSkill,
)
# from src.memory_retriever import MemoryRetriever


# ---------------------------------------------------------------------------
# Constantes de la memoria episódica (LLM 2)
# ---------------------------------------------------------------------------
# El pipeline full-autonomous no incluye a ``retrieve_memory_node``, así que el
# LLM 2 carga la memoria directamente desde el archivo jsonl. Se usa el mismo
# archivo que el resto de los flujos (``data/memory/aaev2/train_memory.jsonl``).
# _DEFAULT_LLM2_MEMORY_FILE = "data/memory/aaev2/train_memory.jsonl"

# Cantidad de instancias más similares que se inyectan en el prompt del LLM 2.
_DEFAULT_LLM2_MEMORY_LIMIT = 3

# El modelo SBERT de la similitud de tópicos vive en ``utils.py``
# (``get_sbert_model``, con cache a nivel de módulo para no recargarlo por
# instancia); ver su uso en ``_build_llm2_memory_instances``.


# ---------------------------------------------------------------------------
# Skills de calidad argumentativa (tool ``evaluate_descriptors``)
# ---------------------------------------------------------------------------
# Mapeo backend -> clases concretas de las skills (mismo patrón que
# ``make_skills_evaluator`` de ``src/fps_memory_builder.py``).
# El backend ``"llm"`` usa los modelos generativos de chat; ``"jev"`` usa el
# modelo no generativo de elección estructurada (JEV).
_SKILL_CLASSES_LLM = {
    "cogency": CogencySkill,
    "reasonableness": ReasonablenessSkill,
    "effectiveness": EffectivenessSkill,
}

_SKILL_CLASSES_JEV = {
    "cogency": JevCogencySkill,
    "reasonableness": JevReasonablenessSkill,
    "effectiveness": JevEffectivenessSkill,
}

_SKILL_CLASSES_BY_BACKEND = {
    "llm": _SKILL_CLASSES_LLM,
    "jev": _SKILL_CLASSES_JEV,
}


def retrieve_memory_node():
    return None


# ---------------------------------------------------------------------------
# Nodos
# ---------------------------------------------------------------------------
def predict_zero_shot_node(
    state: AgentState,
    *,
    output_key: str = "draft_relation",
    model_name: str,
    temperature: float,
    backend: str = "llm",
) -> Dict[str, Any]:
    """
    Nodo de predicción **zero-shot**: emite una predicción directa de la
    relación sin contexto adicional.

    Según ``backend`` usa el modelo generativo de chat (``"llm"``,
    ``build_stance_prompt`` + ``get_llm_stance_prediction``) o el modelo no
    generativo de elección estructurada (``"jev"``, ``build_jev_stance_prompt``
    + ``get_jev_stance_prediction``), replicando el ruteo del resto del agente.
    """
    print("-> RUNNING NODE: predict_zero_shot_node")

    if backend == "jev":
        # Backend no generativo (JEV): payload estructurado ``questions``.
        prompt = build_jev_stance_prompt(state["text"], state["topic"])

        label = get_jev_stance_prediction(
            text=state["text"],
            topic=state["topic"],
            prompt=prompt,
            model_name=model_name,
            temperature=temperature,
        )
    else:
        prompt = build_stance_prompt(state["text"], state["topic"])

        label = get_llm_stance_prediction(
            text=state["text"],
            topic=state["topic"],
            prompt=prompt,
            model_name=model_name,
            temperature=temperature,
        )

    return {output_key: label}


def compute_skills_node(
    state: AgentState,
    *,
    model_name: str,
    temperature: float,
    backend: str = "llm",
    prompt_style: str = "definition",
) -> Dict[str, Any]:
    
    print("-> RUNNING NODE: compute_skills_node")

    if backend not in _SKILL_CLASSES_BY_BACKEND:
        valid_backends = ", ".join(_SKILL_CLASSES_BY_BACKEND)
        raise ValueError(
            f"Unknown backend '{backend}'. Valid options: {valid_backends}"
        )

    skill_classes = _SKILL_CLASSES_BY_BACKEND[backend]

    skills = {
        name: skill_cls(
            model_name=model_name,
            temperature=temperature,
            prompt_style=prompt_style,
        )
        for name, skill_cls in skill_classes.items()
    }

    reasons: Dict[str, str] = {}
    for name, skill in skills.items():
        label = skill(state["text"], state.get("topic")).label
        # Solo se añade la razón si el label es válido (High o Low).
        if label in {"High", "Low"}:
            reasons[name] = label

    return {
        "reasons": reasons,
        "workflow_history": [
            *(state.get("workflow_history") or []),
            "compute reasons",
        ],
    }

def _parse_llm1_action(raw_output: str) -> tuple[str, str]:
    print("raw output: ", raw_output)
    raw_output = raw_output or ""

    # 1. Buscar el formato principal con ACTION:
    match_action = re.search(
        r"^\s*ACTION:\s*(.+?)\s*$",
        raw_output,
        re.IGNORECASE | re.MULTILINE,
    )
    if match_action:
        action_line = match_action.group(1).strip()
        if action_line.upper().startswith("CALL_TOOL"):
            return "CALL_TOOL: evaluate_descriptors", "Invalid"
        label = _parse_stance_label(action_line)
        return f"PREDICT: {label}", label

    # 2. Fallback: Buscar CALL_TOOL directamente
    if re.search(r"^\s*CALL_TOOL", raw_output, re.IGNORECASE | re.MULTILINE):
        return "CALL_TOOL: evaluate_descriptors", "Invalid"

    # 3. Fallback: Buscar PREDICTION: o PREDICT: directamente
    match_pred = re.search(
        r"^\s*PREDICT(?:ION)?:\s*(.+?)\s*$",
        raw_output,
        re.IGNORECASE | re.MULTILINE,
    )
    if match_pred:
        label = _parse_stance_label(match_pred.group(1).strip())
        return f"PREDICT: {label}", label

    # 4. Fallback final si la salida es completamente inválida
    return "PREDICT: Invalid", "Invalid"

def _parse_jev_llm1_action(
    data: dict,
    question_key: str = "relation",
) -> tuple[str, str]:
    """
    Parsea la respuesta del endpoint ``decisions`` de JEV para la decisión del
    agente (LLM 1, backend ``"jev"``) y devuelve la tupla ``(action, label)`` en
    el **mismo formato** que ``_parse_llm1_action``, para que el resto del nodo
    y el ruteo del grafo funcionen igual que con el backend ``"llm"``.

    JEV responde con ``answers.<question_key>.choice`` igual a una de las claves
    de ``criteria`` del payload producido por ``build_jev_agent_llm1_prompt``:

    - ``call_tool`` -> ``("CALL_TOOL: evaluate_descriptors", "Invalid")``
      (disponible solo cuando la tool aún no se ejecutó; JEV no puede elegirla
      si ``criteria`` no la expone).
    - ``supports`` / ``attacks`` / ``neutral`` -> ``("PREDICT: <label>", label)``
      (plural canónico, igual que en el backend ``"llm"``).

    Ante error de API (clave ``error``), choice vacío o inválido, se devuelve
    ``("PREDICT: Invalid", "Invalid")``, coherente con el fallback de
    ``_parse_llm1_action``.
    """
    if "error" in data:
        print(f"[WARN] JEV LLM1 call failed: {data['error']}")
        return "PREDICT: Invalid", "Invalid"

    answer = (data.get("answers") or {}).get(question_key) or {}
    choice = str(answer.get("choice") or "").strip().lower()

    if choice == "call_tool":
        return "CALL_TOOL: evaluate_descriptors", "Invalid"

    if choice in ("supports", "attacks", "neutral"):
        return f"PREDICT: {choice}", choice

    return "PREDICT: Invalid", "Invalid"

def llm1_generation_node(
    state: AgentState,
    *,
    model_name: str,
    temperature: float,
    backend: str = "llm",
) -> Dict[str, Any]:
    """
    Nodo de **generación del LLM 1**: primer LLM del pipeline full-autonomous.
    """
    print("-> RUNNING NODE: llm1_generation_node")

    iteration = state.get("iteration", 1)

    # Contexto: si ya se llamó a la tool (evaluate_descriptors / compute_skills),
    # las reasons cacheadas se inyectan como contexto adicional en el prompt.
    reasons = state.get("reasons")
    context = None
    if reasons:
        context = "Quality skills profile: " + ", ".join(
            f"{k}: {v}" for k, v in sorted(reasons.items())
        )

    trajectory_history = state.get("trajectory_history") or []
    workflow_history = state.get("workflow_history") or []

    if backend == "jev":
        # Backend no generativo (JEV): payload estructurado ``questions``.
        prompt = build_jev_agent_llm1_prompt(
            state["text"],
            state["topic"],
            iteration=iteration,
            context=context,
            trajectory_history=trajectory_history,
            workflow_history=workflow_history,
        )

        # ``state`` textual del argumento (+ topic) para JEV, igual que en
        # ``get_jev_stance_prediction``.
        jev_state = f"Argument:\n{state['text']}"
        if state.get("topic"):
            jev_state += f"\nTopic: {state['topic']}"

        # print(prompt)

        action, label = _parse_jev_llm1_action(
            _call_jev_decisions(
                state=jev_state,
                questions=prompt,
                model_name=model_name,
            )
        )
    else:
        prompt = build_agent_llm1_prompt(
            state["text"],
            state["topic"],
            iteration=iteration,
            context=context,
            trajectory_history=trajectory_history,
            workflow_history=workflow_history,
        )

        # print(prompt)

        action, label = _parse_llm1_action(
            _call_openrouter_api(prompt, model_name, temperature)
        )

    update: Dict[str, Any] = {"action": action}

    # Registro de la acción en el historial del workflow.
    update["workflow_history"] = [
        *(state.get("workflow_history") or []),
        action,
    ]

    if action.startswith("CALL_TOOL"):
        # La tool se evalúa en compute_skills_node; no se incrementa la
        # iteración (sigue siendo la misma decisión de predicción).
        return update

    # PREDICT: la predicción queda como draft para que el LLM 2 la valide.
    update["draft_relation"] = label
    update["iteration"] = iteration + 1
    update["trajectory_history"] = [
        *trajectory_history,
        {"prediction": label, "critic_feedback": ""},
    ]

    return update


def check_termination_rules_node(state: AutonomousAgentState) -> Dict[str, Any]:
    print("-> RUNNING NODE: check_termination_rules_node")

    current_prediction = state.get("draft_relation")
    history = state.get("trajectory_history") or []

    print(current_prediction, history)

    # Regla 1: repetición. La última entrada del historial es la predicción
    # actual (recién registrada por el LLM 1), así que se compara contra los
    # intentos previos (``history[:-1]``).
    if any(
        entry.get("prediction") == current_prediction
        for entry in history[:-1]
    ):
        termination_decision = "TERMINATE"
    else:
        # Regla 2: sin repetición -> el LLM 2 valida la predicción.
        termination_decision = "CONTINUE"

    update: Dict[str, Any] = {"termination_decision": termination_decision}

    # Registro de la decisión en el historial del workflow.
    update["workflow_history"] = [
        *(state.get("workflow_history") or []),
        termination_decision,
    ]

    if termination_decision == "TERMINATE":
        update["final_relation"] = current_prediction

    return update


def _parse_llm2_validation(raw_output: str) -> str:
    """
    Parsea la salida cruda del LLM 2 y devuelve su decisión: ``"APPROVE"`` o
    ``"REJECT"``.

    El prompt ``build_agent_llm2_prompt`` pide al modelo responder únicamente
    con una línea ``ACTION``:

    - ``ACTION: APPROVE`` -> devuelve ``"APPROVE"``.
    - ``ACTION: REJECT``  -> devuelve ``"REJECT"``.

    Si no se encuentra la línea ``ACTION`` (salida malformada, vacía o error de
    API), se devuelve ``"APPROVE"``: un fallo del validador no debe encerrar al
    pipeline en un bucle infinito de re-evaluaciones, así que se acepta la
    predicción del LLM 1 y el flujo termina (las reglas de terminación
    deterministas acotan cualquier iteración extra).
    """
    match = re.search(
        r"^\s*ACTION:\s*(.+?)\s*$",
        raw_output or "",
        re.IGNORECASE | re.MULTILINE,
    )
    if not match:
        return "APPROVE"

    decision = match.group(1).strip().upper()

    if decision.startswith("REJECT"):
        return "REJECT"

    return "APPROVE"


def _parse_jev_validation(
    data: dict,
    question_key: str = "validation",
) -> str:
    """
    Parsea la respuesta del endpoint ``decisions`` de JEV para el paso de
    validación del LLM 2 y devuelve su decisión: ``"APPROVE"`` o ``"REJECT"``.

    JEV responde con ``answers.<question_key>.choice`` igual a una de las claves
    de ``criteria`` del payload producido por ``build_jev_agent_llm2_prompt``
    (``approve`` / ``reject``). Se normaliza a mayúsculas (``APPROVE`` /
    ``REJECT``) para que el resto del pipeline lo consuma igual que en el
    backend ``"llm"`` (ver ``_parse_llm2_validation``).

    Al igual que ``_parse_llm2_validation``, ante error de API (clave ``error``),
    choice inválido o vacío, se devuelve ``"APPROVE"``: un fallo del validador
    no debe encerrar al pipeline en un bucle infinito de re-evaluaciones, así
    que se acepta la predicción del LLM 1 y el flujo termina.
    """
    if "error" in data:
        print(f"[WARN] JEV validation call failed: {data['error']}")
        return "APPROVE"

    answer = (data.get("answers") or {}).get(question_key) or {}
    choice = str(answer.get("choice") or "").strip().lower()

    if choice.startswith("reject"):
        return "REJECT"
    if choice.startswith("approve"):
        return "APPROVE"

    return "APPROVE"


def retrieve_memory_from_jsonl(
    filepath: str,
    draft_relation: str,
) -> list[Dict[str, Any]]:

    # Si la predicción a validar es inválida, no hay precedentes que recuperar.
    if str(draft_relation or "").strip().lower() == "invalid":
        return []

    # Normalización de etiquetas de relación: plural canónico (``supports`` /
    # ``attacks`` / ``neutral``), tolerando las variantes singulares.
    def _normalize_label(label: Any) -> str:
        normalized = str(label or "").strip().lower()
        return {"support": "supports", "attack": "attacks"}.get(normalized, normalized)

    retrieved_instances: list[Dict[str, Any]] = []

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    mem = json.loads(line)
                except json.JSONDecodeError:
                    # Línea corrupta: se ignora (igual que ``MemoryRetriever``).
                    continue

                # Se incluye la instancia solo si su predicted_relation es una
                # relación válida (attacks / supports / neutral, o variantes
                # singulares) y coincide con la predicción a validar.
                pred = _normalize_label(mem.get("predicted_relation"))
                draft = _normalize_label(draft_relation)

                if pred in {"attacks", "supports", "neutral"} and pred == draft:
                    retrieved_instances.append(mem)

    except FileNotFoundError:
        print(f"[WARN] Memory file not found at {filepath}")

    return retrieved_instances


def _build_llm2_memory_instances(
    current_instance: Dict[str, Any],
    loaded_memories: list[Dict[str, Any]],
    filter_by_reasons=False, 
    limit: int = 3,
    include_correct_instances=False,
    limit_correct_instances: int = 3,
) -> list[Dict[str, Any]]:
    """
    Selecciona instancias de ``loaded_memories`` separándolas por ``situation``:

    - Las instancias con ``situation != "correct"`` se ordenan por similitud
      coseno (SBERT) del campo ``topic`` contra el caso actual y se conservan
      las top ``limit`` de mayor similitud.
    - Si ``include_correct_instances`` es ``True``, se hace lo mismo con las
      instancias de ``situation == "correct"`` usando ``limit_correct_instances``;
      la similitud de este grupo solo se computa luego de verificar el flag.
    - Si ``filter_by_reasons`` es ``True``, se filtran primero las instancias
      cuyos valores de ``reasons`` no coinciden con los del caso actual (mismas
      claves y mismos valores, comparación case-insensitive); el ranking por
      tópico se aplica luego sobre los sobrevivientes de cada grupo.
    """

    # Modelo SBERT para comparar tópicos por similitud coseno (cache a nivel
    # de módulo en ``utils.get_sbert_model``: se carga una sola vez por proceso,
    # no por instancia).
    model = get_sbert_model()

    current_topic = str(current_instance.get("topic", "")).strip()
    current_embedding = np.asarray(
        model.encode([current_topic], convert_to_numpy=True),
        dtype=np.float32,
    )[0]

    def _rank_by_topic_similarity(
        instances: list[Dict[str, Any]],
    ) -> list[Dict[str, Any]]:
        """
        Devuelve ``instances`` ordenadas (descendente) por similitud coseno
        SBERT del campo ``topic`` contra la instancia actual.

        El encode se hace por lotes: una única llamada a ``model.encode`` para
        todos los tópicos del grupo.
        """
        if not instances:
            return []
        if not current_topic:
            # Sin tópico actual no hay similitud comparable: se conserva el
            # orden original (estable).
            return list(instances)

        topics = [str(inst.get("topic", "")).strip() for inst in instances]

        # Encode por lotes de todos los tópicos del grupo de una sola vez.
        embeddings = np.asarray(
            model.encode(topics, convert_to_numpy=True),
            dtype=np.float32,
        )

        # Normalizar los vectores para el coseno.
        memory_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        memory_normed = embeddings / np.where(memory_norms > 0.0, memory_norms, 1.0)

        current_norm = current_embedding / max(
            float(np.linalg.norm(current_embedding)), 1e-12
        )

        similarities = (memory_normed @ current_norm).astype(np.float64)

        # Los tópicos vacíos no aportan similitud: van al final del ranking.
        has_topic = np.asarray([bool(t) for t in topics], dtype=bool)
        similarities = np.where(has_topic, similarities, -1.0)

        # Orden descendente por similitud (estable: los empates mantienen el
        # orden original de ``loaded_memories``).
        order = np.argsort(-similarities, kind="stable")
        return [instances[int(i)] for i in order]

    correct_memories: list[Dict[str, Any]] = []
    non_correct_memories: list[Dict[str, Any]] = []

    for mem in loaded_memories:
        if mem.get("situation") == "correct":
            correct_memories.append(mem)
        else:
            non_correct_memories.append(mem)

    # Filtro opcional por perfil de reasons (antes del ranking por tópico):
    # se conservan solo las instancias cuyos valores de reasons coinciden con
    # los del caso actual (mismas claves y mismos valores, case-insensitive).
    # Si el caso actual no tiene reasons computadas, no hay perfil que
    # comparar y el filtro no descarta nada.
    if filter_by_reasons:
        current_reasons = current_instance.get("reasons") or {}
        if current_reasons:
            def _same_reasons(mem: Dict[str, Any]) -> bool:
                mem_reasons = mem.get("reasons") or {}
                if set(mem_reasons.keys()) != set(current_reasons.keys()):
                    return False
                return all(
                    str(mem_reasons[k]).strip().lower()
                    == str(current_reasons[k]).strip().lower()
                    for k in current_reasons
                )

            non_correct_memories = [
                mem for mem in non_correct_memories if _same_reasons(mem)
            ]
            correct_memories = [mem for mem in correct_memories if _same_reasons(mem)]

    # Similitud por lotes y selección de las top ``limit`` no-correct.
    selected: list[Dict[str, Any]] = _rank_by_topic_similarity(
        non_correct_memories
    )[:limit]

    # Las instancias "correct" se rankean solo luego de verificar el flag.
    if include_correct_instances:
        selected.extend(
            _rank_by_topic_similarity(correct_memories)[:limit_correct_instances]
        )

    return selected


def llm2_memory_validation_node(
    state: AgentState,
    *,
    model_name: str,
    temperature: float,
    backend: str = "llm",
    prompt_style:str = "definition",
    memory_filepath: str,
    memory_limit: int = 3,
    filter_by_reasons: bool = False,
    include_correct_instances: bool = False,
    limit_correct_instances: int = 3,
) -> Dict[str, Any]:
    """
    Nodo de **validación del LLM 2** del pipeline full-autonomous.
    """
    print("-> RUNNING NODE: llm2_memory_validation_node")

    current_prediction = state.get("draft_relation") or ""

    # Reasons de calidad argumentativa para el contexto de validación.
    # Si el LLM 1 no las calculó (no llamó a la tool ``evaluate_descriptors`` antes
    # de predecir), el LLM 2 las calcula con la misma lógica de la tool
    # (``compute_skills_node``) y las inyecta como contexto del prompt.
    reasons = state.get("reasons")
    if not reasons:
        reasons = compute_skills_node(
            state,
            model_name=model_name,
            temperature=temperature,
            backend=backend,
            prompt_style=prompt_style,
        )["reasons"]
        reasons_computed_here = True
    else:
        reasons_computed_here = False

    context = None
    if reasons:
        context = "Quality profile: " + ", ".join(
            f"{k}: {v}" for k, v in sorted(reasons.items())
        )

    loaded_memories = retrieve_memory_from_jsonl(
        memory_filepath, current_prediction
    )

    current_instance: Dict[str, Any] = {
        "text": state["text"],
        "topic": state.get("topic", ""),
        "reasons": reasons,
    }

    memory_instances = _build_llm2_memory_instances(
        current_instance,
        loaded_memories,
        filter_by_reasons=filter_by_reasons,
        limit=memory_limit,
        include_correct_instances=include_correct_instances,
        limit_correct_instances=limit_correct_instances,
    )

    if backend == "jev":
        # Backend no generativo (JEV): payload estructurado ``questions``.
        prompt = build_jev_agent_llm2_prompt(
            state["text"],
            state["topic"],
            current_prediction=current_prediction,
            context=context,
            memory_instances=memory_instances,
        )

        # ``state`` textual del argumento (+ topic) para JEV, igual que en
        # ``get_jev_stance_prediction``.
        jev_state = f"Argument:\n{state['text']}"
        if state.get("topic"):
            jev_state += f"\nTopic: {state['topic']}"

        # print(prompt)

        validation_result = _parse_jev_validation(
            _call_jev_decisions(
                state=jev_state,
                questions=prompt,
                model_name=model_name,
            )
        )
    else:
        prompt = build_agent_llm2_prompt(
            state["text"],
            state["topic"],
            current_prediction=current_prediction,
            context=context,
            memory_instances=memory_instances,
        )

        # print(prompt)

        validation_result = _parse_llm2_validation(
            _call_openrouter_api(prompt, model_name, temperature)
        )

    update: Dict[str, Any] = {"validation_result": validation_result}

    # Registro del resultado de validación en el historial del workflow.
    update["workflow_history"] = [
        *(state.get("workflow_history") or []),
        validation_result,
    ]

    if reasons_computed_here:
        # Las reasons calculadas por el LLM 2 quedan en el estado: una eventual
        # re-evaluación del LLM 1 las tendrá disponibles en su contexto.
        update["reasons"] = reasons

    if validation_result == "APPROVE":
        # La predicción del LLM 1 (ya normalizada por ``_parse_llm1_action``)
        # queda como predicción final del pipeline.
        update["final_relation"] = current_prediction
    else:
        # REJECT: el LLM 1 debe re-evaluar; se registra el rechazo como
        # feedback del crítico en la última entrada del historial.
        trajectory_history = state.get("trajectory_history") or []
        if trajectory_history:
            trajectory_history = [dict(entry) for entry in trajectory_history]
            trajectory_history[-1]["critic_feedback"] = "REJECTED"
            update["trajectory_history"] = trajectory_history

    return update