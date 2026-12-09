"""
utils.py

Utilidades del agente evaluador de relaciones argumentativas.

Este módulo agrupa las funciones y constantes **auxiliares** (no son nodos de
LangGraph) que usan los nodos de ``nodes.py`` para interactuar con la API de
OpenRouter y normalizar las etiquetas de relación argumentativa.

Funciones
---------
- ``_call_openrouter_api``     : envía una solicitud de completado a OpenRouter
  con reintentos (rate-limit 429 y errores transitorios).
- ``get_llm_stance_prediction``: predice la relación argumentativa vía LLM y
  garantiza que devuelve estrictamente uno de los labels válidos.
- ``_parse_stance_label``      : normaliza la salida cruda del LLM a un label
  válido o ``'Invalid'``.
- ``_clean_label``             : normaliza una etiqueta a un valor válido o
  ``'Invalid'`` (uso auxiliar).
- ``_call_jev_decisions``      : envía una solicitud al endpoint "decisions" de
  nano-gpt (JEV) con reintentos (patrón no generativo).
- ``_parse_jev_relation_choice``: extrae y valida la elección de relación de la
  respuesta de JEV.
- ``get_jev_stance_prediction``: predice la relación argumentativa vía JEV y
  devuelve supports / attacks / neutral o 'Invalid'.
- ``get_sbert_model``          : devuelve el modelo SBERT (``all-MiniLM-L6-v2``)
  cargado **una sola vez** por proceso (lazy, con cache a nivel de módulo), para
  reutilizarlo en los rankings por similitud de tópico de ``nodes.py``.

Constantes
----------
Las constantes de la API (``_API_URL``, ``_MAX_RETRIES``, ``_REQUEST_TIMEOUT``)
se definen como **variables locales** dentro de cada función que llama a la API,
para que cada una use sus propios valores (``_call_openrouter_api`` usa el
endpoint de chat completions; la llamada a JEV usará su endpoint de decisions).
"""

from __future__ import annotations

import os
import random
import re
import time
from typing import Optional

import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from .state import VALID_RELATIONS

load_dotenv()


# ---------------------------------------------------------------------------
# Llamada a la API OpenRouter
# ---------------------------------------------------------------------------
def _call_openrouter_api(prompt: str, model_name: str, temperature: float) -> str:
    """
    Envía una única solicitud de completado a OpenRouter y devuelve el texto
    completo emitido por el modelo.

    La lógica de reintentos (rate-limit 429 y errores transitorios con
    exponential backoff + jitter) es idéntica a la de ``_call_llm`` en
    ``/src/predict_stance.py``.

    Parámetros
    ----------
    prompt : str
        Prompt (messages) a enviar al modelo.
    model_name : str
        Identificador del modelo en OpenRouter.
    temperature : float
        Temperatura de muestreo.

    Devuelve
    --------
    str
        El texto crudo devuelto por el modelo. En caso de error o si no hay
        API key, devuelve una cadena vacía (el llamador la tratará como
        salida malformada -> 'Invalid').
    """
    # Constantes locales del endpoint de chat completions de nano-gpt. Se
    # definen dentro de la función (no a nivel de módulo) para que cada llamador
    # use sus propios valores; la futura llamada a JEV usará su propio endpoint
    # de "decisions".
    _API_URL: str = "https://nano-gpt.com/api/v1/chat/completions"
    _MAX_RETRIES = 5
    _REQUEST_TIMEOUT = 30

    api_key = os.environ.get("NANOGPT_API_KEY")
    # api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("[WARN] OPENROUTER_API_KEY no configurada. No se pudo llamar a la API.")
        return ""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 1024,  # respuesta corta: supports / attacks / neutral
    }

    last_exception: Optional[Exception] = None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = requests.post(
                _API_URL,
                headers=headers,
                json=payload,
                timeout=_REQUEST_TIMEOUT,
            )

            if response.status_code == 429:
                # Rate limit — reintentar con exponential backoff + jitter
                wait = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait)
                continue

            response.raise_for_status()
            data = response.json()

            choices = data.get("choices", [])
            if choices:
                return choices[0].get("message", {}).get("content", "").strip()
            return ""

        except requests.exceptions.Timeout as exc:
            last_exception = exc
            wait = (2 ** attempt) + random.uniform(0, 1)
            time.sleep(wait)

        except requests.exceptions.RequestException as exc:
            last_exception = exc
            # Errores HTTP no rate-limit o problemas de conexión
            if attempt < _MAX_RETRIES:
                wait = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait)

    print(f"[WARN] Todas las llamadas a OpenRouter fallaron: {last_exception}")
    return ""


# ---------------------------------------------------------------------------
# Predicción de la relación argumentativa vía LLM (OpenRouter)
# ---------------------------------------------------------------------------
def get_llm_stance_prediction(
    text: str,
    topic: str,
    prompt: str,
    *,
    context: Optional[str] = None,
    model_name: str,
    temperature: float,
) -> str:
    """
    Predice la relación argumentativa (attacks / supports / neutral) de *text*
    (respecto de *topic*).

    Recibe los mismos parámetros que ``_simulate_llm_relation`` (text, topic y
    context opcional) más el ``prompt`` exacto que se enviará al modelo.

    La función limpia/parsea la respuesta del LLM y garantiza que devuelve
    **estrictamente** uno de los tres labels válidos:

    - ``'attack'``, ``'support'`` o ``'neutral'`` si el modelo emitió una
      etiqueta reconocible (búsqueda de palabra completa, case-insensitive).
    - ``'Invalid'`` en cualquier otro caso (salida malformada, error de API,
      ausencia de API key, etc.).

    Parámetros
    ----------
    text : str
        Texto del argumento.
    topic : str
        Tema/issue discutido.
    prompt : str
        Prompt completo que se enviará al modelo. Debe indicar que responda
        únicamente con uno de los labels válidos.
    context : str, opcional
        Contexto adicional (reasons y/o memoria). Si se provee y no está ya
        incluido en *prompt*, se inyecta en el prompt antes de enviarlo.
    model_name : str
        Modelo de OpenRouter a usar.
    temperature : float
        Temperatura de muestreo.

    Devuelve
    --------
    str
        Uno de: 'attacks', 'supports', 'neutral', 'Invalid'.
    """
    # Inyectar el contexto en el prompt si se ha indicado y no está ya presente.
    final_prompt = prompt
    if context and "Context:" not in prompt:
        final_prompt = f"{prompt}\n\nAdditional context:\n{context}\n"

    raw_output = _call_openrouter_api(final_prompt, model_name, temperature)

    return _parse_stance_label(raw_output)


def _parse_stance_label(raw_output: str) -> str:
    """
    Parsea la salida cruda del LLM y devuelve estrictamente uno de los tres
    labels válidos, o ``'Invalid'`` si la salida está malformada.

    La búsqueda es case-insensitive y por palabra completa, de modo que
    'SUPPORTS', 'support', '...support...', etc. se normalizan correctamente.
    """
    if not raw_output:
        return "Invalid"

    match = re.search(
        r"\b(supports?|attacks?|neutral)\b",
        raw_output,
        re.IGNORECASE,
    )
    if not match:
        return "Invalid"

    label = match.group(1).lower()

    # Normaliza la variante singular a la plural canónica ("support" -->
    # "supports", "attack" --> "attacks") como en
    # ``retrieve_memory_from_jsonl._normalize_label``; "neutral" ya es canónico.
    return {"support": "supports", "attack": "attacks"}.get(label, label)


def _clean_label(label: str) -> str:
    """
    Normaliza una etiqueta a uno de los valores válidos, o 'Invalid' si no se
    reconoce. Se mantiene para usos auxiliares (p.ej. validación previa).
    """
    label = (label or "").strip().lower()
    if label in VALID_RELATIONS:
        return label
    return "Invalid"


# ---------------------------------------------------------------------------
# Predicción de la relación argumentativa vía JEV (endpoint "decisions")
# ---------------------------------------------------------------------------
def _call_jev_decisions(state: str, questions: dict, model_name: str) -> dict:
    """
    Envía una única solicitud al endpoint **decisions** de nano-gpt (JEV) y
    devuelve la respuesta cruda como ``dict``.

    JEV es un modelo **no generativo**: recibe ``model`` + ``state`` +
    ``questions`` (y no un ``messages`` de chat como ``_call_openrouter_api``).
    La lógica de reintentos (rate-limit 429 y errores transitorios con
    exponential backoff + jitter) es idéntica a la de ``_call_openrouter_api``.

    Parámetros
    ----------
    state : str
        Texto con el argumento (y opcionalmente el topic) a evaluar.
    questions : dict
        Payload ``questions`` (producido por ``build_jev_stance_prompt``).
    model_name : str
        Identificador del modelo JEV (p. ej. ``typesafe/jev-1.13``).

    Devuelve
    --------
    dict
        El JSON crudo devuelto por la API, o ``{"error": ...}`` si falta la API
        key o todas las llamadas fallan (el llamador la tratará como error).
    """
    # Constantes locales (cada llamador usa sus propios valores de endpoint).
    _API_URL: str = "https://nano-gpt.com/api/v1/decisions"
    _MAX_RETRIES = 5
    _REQUEST_TIMEOUT = 30

    api_key = os.environ.get("NANOGPT_API_KEY")
    if not api_key:
        print("[WARN] NANOGPT_API_KEY no configurada. No se pudo llamar a la API de decisions.")
        return {"error": "API key not set (NANOGPT_API_KEY)"}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model_name,
        "state": state,
        "questions": questions,
    }

    last_exception: Optional[Exception] = None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = requests.post(
                _API_URL,
                headers=headers,
                json=payload,
                timeout=_REQUEST_TIMEOUT,
            )

            if response.status_code == 429:
                # Rate limit — reintentar con exponential backoff + jitter
                wait = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait)
                continue

            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as exc:
            last_exception = exc
            # Errores HTTP no rate-limit o problemas de conexión
            if attempt < _MAX_RETRIES:
                wait = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait)

    print(f"[WARN] Todas las llamadas a decisions fallaron: {last_exception}")
    return {"error": str(last_exception) if last_exception else "request failed"}


def _parse_jev_relation_choice(data: dict) -> str:
    """
    Parsea la respuesta del endpoint decisions de JEV y devuelve la relación
    predicha, o ``'Invalid'`` si hubo error o el choice no es válido.

    JEV responde con ``answers.<question_key>.choice`` igual a una de las
    claves de ``criteria`` (supports / attacks / neutral).
    """
    if "error" in data:
        print(f"[WARN] JEV call failed: {data['error']}")
        return "Invalid"

    answer = (data.get("answers") or {}).get("relation") or {}
    choice = str(answer.get("choice") or "").strip().lower()

    if choice in ("supports", "attacks", "neutral"):
        return choice

    return "Invalid"


def get_jev_stance_prediction(
    text: str,
    topic: str,
    prompt: dict,
    *,
    model_name: str,
    temperature: float,
) -> str:
    """
    Predice la relación argumentativa (supports / attacks / neutral) de *text*
    (respecto de *topic*) usando el modelo JEV (no generativo).

    Reciprocidad de ``get_llm_stance_prediction``: en vez de un prompt de texto
    libre + chat completions, JEV recibe un ``state`` (argumento + topic) y un
    ``questions`` estructurado (producido por ``build_jev_stance_prompt``) y
    responde con una elección y sus probabilidades.

    Parámetros
    ----------
    text : str
        Texto del argumento.
    topic : str
        Tema/issue discutido.
    prompt : dict
        Payload ``questions`` producido por ``build_jev_stance_prompt``.
    model_name : str
        Modelo JEV a usar (p. ej. ``typesafe/jev-1.13``).
    temperature : float
        Se acepta por compatibilidad de firma con ``get_llm_stance_prediction``;
        JEV es no generativo, así que no se usa.

    Devuelve
    --------
    str
        Uno de: 'supports', 'attacks', 'neutral' o 'Invalid'.
    """
    # JEV es no generativo: 'temperature' se acepta por compatibilidad de firma
    # con get_llm_stance_prediction pero no se usa.
    state = f"Argument:\n{text}"
    if topic:
        state += f"\nTopic: {topic}"

    data = _call_jev_decisions(state=state, questions=prompt, model_name=model_name)

    return _parse_jev_relation_choice(data)


# ---------------------------------------------------------------------------
# Modelo SBERT (embeddings de tópicos) con cache a nivel de módulo
# ---------------------------------------------------------------------------
# El ranking por similitud de tópico de ``_build_llm2_memory_instances`` (en
# ``nodes.py``) necesita embeddings SBERT de los tópicos. Se evita recargar el
# modelo desde disco por cada instancia: se instancia una sola vez (lazy, al
# primer uso) y se reutiliza en todo el proceso.
_DEFAULT_SBERT_MODEL = "all-MiniLM-L6-v2"

_sbert_model_cache: Optional[SentenceTransformer] = None


def get_sbert_model() -> SentenceTransformer:
    """
    Devuelve el modelo SBERT usado para comparar tópicos por similitud coseno.

    Se instancia una sola vez por proceso (lazy, en la primera llamada) y el
    resultado se cachea a nivel de módulo: instanciar ``SentenceTransformer``
    dentro de cada nodo recargaba tokenizer + pesos desde disco por instancia,
    un costo innecesario y repetido para un modelo estático.
    """
    global _sbert_model_cache
    if _sbert_model_cache is None:
        _sbert_model_cache = SentenceTransformer(_DEFAULT_SBERT_MODEL)
    return _sbert_model_cache