"""
prompts.py

Plantillas de prompts para el agente evaluador de relaciones argumentativas.

Este módulo centraliza la construcción de los prompts que se envían a los
modelos de lenguaje (LLM). Cada función devuelve el prompt completo como
``str``, listo para ser pasado a ``get_llm_stance_prediction``.
"""

from __future__ import annotations

from typing import Optional, List, Dict


# ---------------------------------------------------------------------------
# Construcción de prompts
# ---------------------------------------------------------------------------
def build_stance_prompt(
    text: str,
    topic: str,
    *,
    context: Optional[str] = None,
) -> str:
    """
    Construye el prompt de clasificación de la relación argumentativa.

    El modelo debe responder únicamente con uno de: supports, attacks,
    neutral. Si *context* se proporciona, se incluye como información
    adicional en el prompt.
    """
    prompt = (
        "You are an expert in argumentation theory and argument mining. "
        "Your task is to classify the argumentative relation of the given argument toward the given topic.\n\n"
        "The possible labels are:\n"
        "  - supports   : the argument is in favour of / supports the topic\n"
        "  - attacks    : the argument is against / attacks the topic\n"
        "  - neutral    : the argument neither supports nor attacks the topic\n\n"
    )

    if topic:
        prompt += f"Topic: {topic}\n"

    prompt += f"""Argument:
{text}"""

    if context:
        prompt += f"""\n\nAdditional context:\n{context}\n\n"""



    prompt += """Classify the stance of the argument as either supports, attacks, or neutral.
You must respond ONLY with exactly one of the labels (supports, attacks, or neutral) and nothing else.

Label: """

    return prompt


def build_jev_stance_prompt(
    text: str,
    topic: str,
    *,
    context: Optional[str] = None,
    question_key: str = "relation",
) -> dict:
    """
    Construye el payload ``questions`` para clasificar la relación argumentativa
    usando JEV (modelo **no generativo**).

    A diferencia de ``build_stance_prompt`` (que devuelve un prompt de texto
    libre para un LLM), JEV recibe un objeto estructurado ``questions`` con
    ``type``, ``instructions`` y ``criteria``, y responde con una elección y
    sus probabilidades. Por eso esta función devuelve un ``dict`` compatible
    con el payload ``questions`` de ``JevBaseQualitySkill``, manteniendo el
    enunciado de ``build_stance_prompt``.

    El argumento (*text*) y el *topic* se incluyen en ``instructions`` igual
    que en ``build_stance_prompt``; el texto final se adapta al formato de
    elección de JEV (elegir una de las opciones definidas en ``criteria``).
    """
    instructions = (
        "You are an expert in argumentation theory and argument mining. "
        "Your task is to classify the argumentative relation of the given argument toward the given topic.\n\n"
        "The possible labels are:\n"
        "  - supports   : the argument is in favour of / supports the topic\n"
        "  - attacks    : the argument is against / attacks the topic\n"
        "  - neutral    : the argument neither supports nor attacks the topic\n\n"
    )

    if topic:
        instructions += f"Topic: {topic}\n"

    instructions += f"""Argument:
{text}"""

    if context:
        instructions += f"""\n\nAdditional context:\n{context}\n\n"""

    instructions += """\nClassify the stance of the argument as either supports, attacks, or neutral.
Choose exactly one of the options below."""

    return {
        question_key: {
            "type": "choice",
            "instructions": instructions,
            "criteria": {
                "supports": "The argument is in favour of / supports the topic.",
                "attacks": "The argument is against / attacks the topic.",
                "neutral": "The argument neither supports nor attacks the topic.",
            },
        }
    }
    

################################

def build_agent_llm1_prompt(
    text: str,
    topic: str,
    iteration: int = 1,
    context: Optional[str] = None,
    trajectory_history: Optional[List[Dict[str, str]]] = None,
    workflow_history: Optional[List[str]] = None,
) -> str:
    """
    Construye el prompt de clasificación para el LLM 1 en el agente autónomo
    """
    prompt = (
        "You are an expert in argumentation theory and argument mining. "
        "Your task is to classify the argumentative relation of the given argument toward the given topic.\n\n"
        "The possible labels are:\n"
        "  - supports   : the argument is in favour of / supports the topic\n"
        "  - attacks    : the argument is against / attacks the topic\n"
        "  - neutral    : the argument neither supports nor attacks the topic\n\n"
    )

    # La tool ``evaluate_descriptors`` se da por usada en cuanto su registro aparece
    # en ``workflow_history``: o bien la acción ``CALL_TOOL: evaluate_descriptors``
    # (la escribe llm1_generation_node) o bien el paso ``compute reasons`` (lo
    # escribe compute_skills_node al ejecutarse como tool). Con eso se evita
    # ofrecerla de nuevo dentro de la misma iteración (bucle de CALL_TOOL).
    tools_computed = any(
        entry == "compute reasons" or str(entry).startswith("CALL_TOOL")
        for entry in (workflow_history or [])
    )
    tools_available = iteration == 1 and not tools_computed

    if tools_available:
        prompt += (
            "You have access to a tool to evaluate argument quality: `evaluate_descriptors`. "
            "This tool provides scores (High/Low) for cogency, reasonableness, and effectiveness. "
            "Decide if you need to use this tool before predicting.\n\n"
        )
    elif iteration > 1:
        prompt += (
            "You are in a re-evaluation step. Your previous prediction was checked against a case base "
            "of similar instances, and feedback based on those precedents is provided below. Consider "
            "this feedback carefully. You are not required to change your prediction: if you still believe "
            "your previous prediction is correct, you may repeat it.\n\n"
        )
    else:
        # Todavía no se predijo (iteration == 1) pero la tool ya se ejecutó:
        # las reasons están en el contexto y hay que ir directo a predecir.
        prompt += (
            "The tool `evaluate_descriptors` has already been executed for this argument; its results are "
            "in the context above. Proceed directly to prediction.\n\n"
        )

    if topic:
        prompt += f"Topic: {topic}\n"

    prompt += f"""Argument:
{text}"""

    # El contexto acá puede incluir las reasons cacheadas provenientes de las tools
    if context:
        prompt += f"""\n\nAdditional context:\n{context}"""

    if iteration > 1 and trajectory_history:
        prompt += "\n\n--- TRAJECTORY HISTORY ---\n"
        for i, entry in enumerate(trajectory_history, 1):
            prompt += f"Attempt {i}:\n"
            prompt += f" - Prediction: {entry['prediction']}\n"
            prompt += f" - Critic Feedback: {entry['critic_feedback']}\n"
        prompt += "--------------------------"

    if tools_available:
        action_instructions = (
            "Where <your action here> is either 'CALL_TOOL: evaluate_descriptors' or 'PREDICT: <label>'.\n"
        )
    else:
        action_instructions = (
            "Where <your action here> must be 'PREDICT: <label>'.\n"
        )

    prompt += (
        "\n\nClassify the stance of the argument as either supports, attacks, or neutral.\n"
        "Respond with exactly one line, in exactly this format (no explanation, no reasoning, no extra text):\n\n"
        "ACTION: <your action here>\n\n"
        f"{action_instructions}"
    )

    return prompt


def build_jev_agent_llm1_prompt(
    text: str,
    topic: str,
    iteration: int = 1,
    context: Optional[str] = None,
    trajectory_history: Optional[List[Dict[str, str]]] = None,
    workflow_history: Optional[List[str]] = None,
    question_key: str = "relation",
) -> dict:
    """
    Construye el payload ``questions`` para el paso del agente (LLM 1) usando
    JEV (modelo **no generativo**).

    Análogo de ``build_agent_llm1_prompt`` para JEV: en vez de devolver un
    prompt de texto libre (con el formato ``ACTION: ...``), devuelve un objeto
    estructurado ``questions`` con ``type``, ``instructions`` y ``criteria``,
    compatible con el payload de ``JevBaseQualitySkill`` (ver
    ``build_jev_stance_prompt``).

    La lógica de decisión es la misma que la de ``build_agent_llm1_prompt``:
    - Primera iteración y tool no ejecutada -> ``criteria`` incluye la opción
      de llamar a ``evaluate_descriptors``.
    - Iteraciones posteriores / tool ya ejecutada -> ``criteria`` solo con las
      etiquetas de predicción (supports / attacks / neutral).
    """
    instructions = (
        "You are an expert in argumentation theory and argument mining. "
        "Your task is to classify the argumentative relation of the given argument toward the given topic.\n\n"
        "The possible labels are:\n"
        "  - supports   : the argument is in favour of / supports the topic\n"
        "  - attacks    : the argument is against / attacks the topic\n"
        "  - neutral    : the argument neither supports nor attacks the topic\n\n"
    )

    # La tool ``evaluate_descriptors`` se da por usada en cuanto su registro
    # aparece en ``workflow_history``: o bien la acción ``CALL_TOOL:
    # evaluate_descriptors`` (la escribe llm1_generation_node) o bien el paso
    # ``compute reasons`` (lo escribe compute_skills_node al ejecutarse como
    # tool). Con eso se evita ofrecerla de nuevo dentro de la misma iteración.
    tools_computed = any(
        entry == "compute reasons" or str(entry).startswith("CALL_TOOL")
        for entry in (workflow_history or [])
    )
    tools_available = iteration == 1 and not tools_computed

    if tools_available:
        instructions += (
            "You have access to a tool to evaluate argument quality: `evaluate_descriptors`. "
            "This tool provides scores (High/Low) for cogency, reasonableness, and effectiveness. "
            "Decide if you need to use this tool before predicting.\n\n"
        )
    elif iteration > 1:
        instructions += (
            "You are in a re-evaluation step. Your previous prediction was checked against a case base "
            "of similar instances, and feedback based on those precedents is provided below. Consider "
            "this feedback carefully. You are not required to change your prediction: if you still believe "
            "your previous prediction is correct, you may repeat it.\n\n"
        )
    else:
        # Todavía no se predijo (iteration == 1) pero la tool ya se ejecutó:
        # las reasons están en el contexto y hay que ir directo a predecir.
        instructions += (
            "The tool `evaluate_descriptors` has already been executed for this argument; its results are "
            "in the context above. Proceed directly to prediction.\n\n"
        )

    if topic:
        instructions += f"Topic: {topic}\n"

    instructions += f"""Argument:
{text}"""

    # El contexto acá puede incluir las reasons cacheadas provenientes de las tools.
    if context:
        instructions += f"""\n\nAdditional context:\n{context}"""

    if iteration > 1 and trajectory_history:
        instructions += "\n\n--- TRAJECTORY HISTORY ---\n"
        for i, entry in enumerate(trajectory_history, 1):
            instructions += f"Attempt {i}:\n"
            instructions += f" - Prediction: {entry['prediction']}\n"
            instructions += f" - Critic Feedback: {entry['critic_feedback']}\n"
        instructions += "--------------------------"

    instructions += (
        "\n\nClassify the stance of the argument as either supports, attacks, or neutral. "
        "Choose exactly one of the options below."
    )

    if tools_available:
        criteria = {
            "call_tool": "Use the tool `evaluate_descriptors` to evaluate argument quality (cogency, reasonableness, effectiveness) before predicting.",
            "supports": "Predict that the argument supports the topic.",
            "attacks": "Predict that the argument attacks the topic.",
            "neutral": "Predict that the argument is neutral toward the topic.",
        }
    else:
        criteria = {
            "supports": "Predict that the argument supports the topic.",
            "attacks": "Predict that the argument attacks the topic.",
            "neutral": "Predict that the argument is neutral toward the topic.",
        }

    return {
        question_key: {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        }
    }


def build_agent_llm2_prompt(
    text: str,
    topic: str,
    current_prediction: str,
    context: Optional[str] = None,
    memory_instances: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Construye el prompt de validación para el LLM 2 en el agente autónomo.
    """
    prompt = (
        "You are an expert in argumentation theory and argument mining, acting as a critical validator. "
        "Your task is to evaluate a proposed argumentative relation classification (supports, attacks, or neutral) "
        "for a given argument and topic.\n\n"
        "The possible labels are:\n"
        "  - supports   : the argument is in favour of / supports the topic\n"
        "  - attacks    : the argument is against / attacks the topic\n"
        "  - neutral    : the argument neither supports nor attacks the topic\n\n"
    )

    if topic:
        prompt += f"Topic: {topic}\n"

    prompt += f"""Argument:
{text}\n\n"""

    if context:
        prompt += f"Additional context (Evaluated Quality Descriptors):\n{context}\n\n"

    if memory_instances:
        prompt += "Additional context (Historical Precedents):\n"
        prompt += "Review these past instances with their predictions and actual labels and consider them in your assessment:\n"
        for i, instance in enumerate(memory_instances, 1):
            prompt += f"\nInstance {i}:\n"
            prompt += f" - Topic: {instance.get('topic', 'N/A')}\n"
            prompt += f" - Argument: {instance.get('text', 'N/A')}\n"
            prompt += f" - Actual Label: {instance.get('true_relation', 'N/A')}\n"
            prompt += f" - Predicted Label: {instance.get('predicted_relation', 'N/A')}\n"
            prompt += f" - Situation: {instance.get('situation', 'N/A')}\n"
            # El campo de la memoria se llama ``reasons`` (schema de los jsonl);
            # en el prompt se expone con el nuevo término "descriptors".
            if 'reasons' in instance:
                 prompt += f" - Quality Descriptors: {instance['reasons']}\n"
        prompt += "\n"

    prompt += (
        "--- PROPOSED PREDICTION ---\n"
        f"Prediction: {current_prediction}\n"
        "---------------------------\n\n"
    )

    prompt += (
        "Evaluate if the proposed prediction is correct based on the argument, the topic, the context, and the historical precedents.\n"
        "You must respond ONLY with your decision, without any additional text or justification. "
        "Choose exactly one of:\n\n"
        "ACTION: APPROVE\n"
        "ACTION: REJECT\n"
    )

    return prompt

def build_jev_agent_llm2_prompt(
    text: str,
    topic: str,
    current_prediction: str,
    context: Optional[str] = None,
    memory_instances: Optional[List[Dict[str, str]]] = None,
    question_key: str = "validation",
) -> dict:
    """
    Construye el payload ``questions`` para el paso de validación del agente
    (LLM 2) usando JEV (modelo **no generativo**).

    Análogo de ``build_agent_llm2_prompt`` para JEV: en vez de devolver un
    prompt de texto libre (con el formato ``ACTION: APPROVE/REJECT``), devuelve
    un objeto estructurado ``questions`` con ``type``, ``instructions`` y
    ``criteria``, compatible con el payload de ``JevBaseQualitySkill`` (ver
    ``build_jev_stance_prompt``).

    El ``criteria`` expone las dos posibles decisiones de validación
    (``approve`` / ``reject``) que en la versión LLM se codifican como
    ``ACTION: APPROVE`` / ``ACTION: REJECT``. ``question_key`` por defecto es
    ``"validation"`` para distinguirla de la pregunta de relación.
    """
    instructions = (
        "You are an expert in argumentation theory and argument mining, acting as a critical validator. "
        "Your task is to evaluate a proposed argumentative relation classification (supports, attacks, or neutral) "
        "for a given argument and topic.\n\n"
        "The possible labels are:\n"
        "  - supports   : the argument is in favour of / supports the topic\n"
        "  - attacks    : the argument is against / attacks the topic\n"
        "  - neutral    : the argument neither supports nor attacks the topic\n\n"
    )

    if topic:
        instructions += f"Topic: {topic}\n"

    instructions += f"""Argument:
{text}"""

    if context:
        instructions += f"\n\nAdditional context (Evaluated Quality Descriptors):\n{context}"

    if memory_instances:
        instructions += "\n\nAdditional context (Historical Precedents):\n"
        instructions += "Review these past instances with their predictions and actual labels and consider them in your assessment:"
        for i, instance in enumerate(memory_instances, 1):
            instructions += f"\nInstance {i}:\n"
            instructions += f" - Topic: {instance.get('topic', 'N/A')}\n"
            instructions += f" - Argument: {instance.get('text', 'N/A')}\n"
            instructions += f" - Actual Label: {instance.get('true_relation', 'N/A')}\n"
            instructions += f" - Predicted Label: {instance.get('predicted_relation', 'N/A')}\n"
            instructions += f" - Situation: {instance.get('situation', 'N/A')}\n"
            # El campo de la memoria se llama ``reasons`` (schema de los jsonl);
            # en el prompt se expone con el nuevo término "descriptors".
            if 'reasons' in instance:
                instructions += f" - Quality Descriptors: {instance['reasons']}"
        instructions += "\n"

    instructions += (
        "\n\n--- PROPOSED PREDICTION ---\n"
        f"Prediction: {current_prediction}\n"
        "---------------------------"
    )

    instructions += (
        "\n\nEvaluate if the proposed prediction is correct based on the argument, the topic, "
        "the context, and the historical precedents. Choose exactly one of the options below."
    )

    return {
        question_key: {
            "type": "choice",
            "instructions": instructions,
            "criteria": {
                "approve": "The proposed prediction is correct and should be accepted.",
                "reject": "The proposed prediction is incorrect and should be rejected with feedback for re-evaluation.",
            },
        }
    }