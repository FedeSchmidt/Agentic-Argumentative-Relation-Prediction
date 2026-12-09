"""
main.py

Script de ejecución del agente evaluador de relaciones argumentativas.

Lee un archivo CSV con instancias (una por fila), las procesa una a una a
través del workflow seleccionado y escribe los resultados en un CSV de salida.

Uso
---
    python -m src.agent.main data/stance/fs150t/fs150t_train_100_samples.csv
    python -m src.agent.main input.csv --workflow fixed
    python -m src.agent.main input.csv --output results/agent/predictions

Argumentos
----------
- ``input_csv`` (obligatorio): ruta al CSV de entrada. Debe contener las
  columnas ``id``, ``sentence1`` (texto del argumento) y ``sentence2``
  (tema/issue). Si las columnas no existen, se intenta con ``argument`` y
  ``cleaned_issue`` (convención de ``/src/predict_stance.py``).
- ``--output`` (opcional): directorio de salida. Por defecto
  ``results/agent/predictions``.
- ``--workflow`` (opcional): nombre del pipeline a usar. Por defecto
  ``baseline``. Valores válidos: los definidos en ``PIPELINE_BUILDERS``
  (baseline, fixed, skills_only, predict_and_refine, full_autonomous).
- ``--n`` (opcional): número de filas a procesar (solo las primeras *n*).
  Por defecto ``1``.

Salidas
-------
- Un CSV en el directorio de salida con las columnas originales más
  ``predicted_relation`` y ``workflow``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import re

# Asegurar que el directorio raíz del proyecto esté en sys.path para poder
# importar ``src.agent`` tanto con ``python -m`` como con ``python src/agent/main.py``.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.agent.graph import PIPELINE_BUILDERS
from src.agent.state import AgentState, AutonomousAgentState, BaselineAgentState

# Directorio de salida por defecto (relativo a la raíz del proyecto).
DEFAULT_OUTPUT_DIR = _ROOT / "results" / "agent" / "predictions"

# Parámetros que acepta cada builder de pipeline. Solo se consideran los
# workflows usados en los experimentos (baseline y full_autonomous): cada
# builder se invoca únicamente con los kwargs que declara en su firma.
_WORKFLOW_PARAMS: Dict[str, List[str]] = {
    "baseline": ["model_name", "temperature", "backend"],
    "full_autonomous": [
        "model_name",
        "temperature",
        "memory_filepath",
        "backend", 
        "prompt_style",
        "filter_by_reasons",
        "limit_incorrect_memory_instances",
        "include_correct_memory_instances",
        "limit_correct_memory_instances",
    ],
}


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _build_initial_state(
    instance_id: str,
    topic: str,
    text: str,
    workflow: str,
) -> AgentState:
    """
    Construye el estado inicial de una instancia para invocar el grafo,
    usando la clase de estado correspondiente al workflow seleccionado.

    Todas las claves opcionales se dejan vacías / None para que cada pipeline
    las complete durante la ejecución.
    """
    if workflow == "full_autonomous":
        return AutonomousAgentState(
            instance_id=instance_id,
            topic=topic,
            text=text,
            workflow_history=[],
            reasons=None,
            memory_context=None,
            draft_relation=None,
            final_relation="unset",
        )

    # workflow == "baseline"
    return BaselineAgentState(
        instance_id=instance_id,
        topic=topic,
        text=text,
        workflow_history=[],
        final_relation="unset",
    )


def _extract_fields(row: Dict[str, str]) -> Dict[str, str]:
    """
    Extrae los campos ``instance_id``, ``topic`` y ``text`` de una fila del CSV.

    Sigue la misma convención que ``/src/predict_stance.py``:
    - texto: columna ``sentence1`` o ``argument``.
    - tema  : columna ``sentence2`` o ``cleaned_issue``.
    - id    : columna ``id`` (si no existe, se genera un índice).
    """
    text = row.get("sentence1", row.get("argument", ""))
    topic = row.get("sentence2", row.get("cleaned_issue", ""))
    instance_id = row.get("id", row.get("instance_id", ""))

    return {
        "instance_id": instance_id,
        "topic": topic,
        "text": text,
    }

def _short_model_name(model_name: str) -> str:
    """Derive a short, filesystem-safe identifier from a full model name."""
    short = model_name.rsplit("/", 1)[-1]
    short = re.sub(r"[^\w.-]+", "-", short).strip(".-")
    return short or "model"

def _resolve_output_path(
    input_csv: str,
    output_dir: str,
    workflow: str,
    model_name: str,
) -> Path:
    """
    Resuelve la ruta del CSV de salida.

    Si *output_dir* es un directorio existente (o termina en '/'), se crea el
    archivo con el nombre ``<input_stem>_<workflow>_<timestamp>.csv`` dentro.
    En caso contrario, se interpreta como ruta completa de archivo.
    """
    out_path = Path(output_dir)

    if out_path.suffix == ".csv" or (out_path.exists() and out_path.is_file()):
        # Se interpreta como ruta completa de archivo.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return out_path

    # Se interpreta como directorio.
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(input_csv).stem  # e.g. "fs150t_train_100_samples"
    out_name = f"{stem}_{workflow}_{_short_model_name(model_name)}_{timestamp}.csv"
    return out_path / out_name


# ---------------------------------------------------------------------------
# Procesamiento del CSV
# ---------------------------------------------------------------------------
def process_csv(
    input_csv: str,
    memory_path: str,
    output_dir: str,
    workflow: str,
    model_name: str,
    temperature: float,
    backend: str = "llm",
    prompt_style: str = "definition",
    n: Optional[int] = None,
) -> str:
    """
    Lee *input_csv*, procesa las primeras *n* filas a través del workflow
    seleccionado y escribe los resultados en un CSV de salida.

    Devuelve la ruta del CSV generado.
    """
    # Validar que el archivo de memoria exista.
    if not Path(memory_path).is_file():
        raise FileNotFoundError(f"Archivo de memoria no encontrado: {memory_path}")

    # Validar el workflow solicitado.
    if workflow not in PIPELINE_BUILDERS:
        raise ValueError(
            f"Workflow desconocido: '{workflow}'. "
            f"Valores válidos: {list(PIPELINE_BUILDERS.keys())}"
        )

    # Compilar el grafo una sola vez (reutilizable para todas las filas).
    # Cada builder se invoca únicamente con los parámetros que declara (ver
    # ``_WORKFLOW_PARAMS``). Los workflows no listados ahí (fixed, skills_only,
    # predict_and_refine) no se usan en los experimentos.
    parametros_totales = {
        "model_name": model_name,
        "temperature": temperature,
        "backend": backend,
        "prompt_style": prompt_style,
        "memory_filepath": memory_path,
        "filter_by_reasons": False,
        "limit_incorrect_memory_instances": 3,
        "include_correct_memory_instances": False,
        "limit_correct_memory_instances": 3,
    }

    app = PIPELINE_BUILDERS[workflow](
        **{k: parametros_totales[k] for k in _WORKFLOW_PARAMS[workflow]}
    )

    # Resolver rutas.
    input_path = Path(input_csv)
    if not input_path.is_file():
        raise FileNotFoundError(f"CSV de entrada no encontrado: {input_path}")

    out_path = _resolve_output_path(input_csv, output_dir, workflow, model_name)

    # Leer el CSV de entrada.
    with open(input_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    # Limitar al número de filas solicitado (--n).
    if n is not None:
        rows = rows[:n]

    # Columnas a añadir.
    new_fieldnames = [*fieldnames, "predicted_relation", "workflow", "workflow_history"]

    # Procesar fila por fila y escribir incrementalmente.
    with open(out_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=new_fieldnames)
        writer.writeheader()

        for i, row in enumerate(rows):
            fields = _extract_fields(row)

            # Construir el estado inicial de la instancia.
            initial_state = _build_initial_state(
                instance_id=fields["instance_id"] or f"row_{i}",
                topic=fields["topic"],
                text=fields["text"],
                workflow=workflow,
            )

            # Invocar el grafo (una muestra a la vez).
            final_state: Optional[AgentState] = None
            try:
                final_state = app.invoke(initial_state)
                predicted = final_state["final_relation"]
            except Exception as exc:
                predicted = f"ERROR: {exc}"

            # 'workflow_history' puede no estar poblada en el estado final
            # (p. ej. en el pipeline baseline ningún nodo la escribe). En ese
            # caso se usa "-"; cuando sí está, se conserva tal cual (lista).
            if final_state is not None:
                workflow_history = final_state.get("workflow_history") or "-"
            else:
                workflow_history = "-"

            row["predicted_relation"] = predicted
            row["workflow"] = workflow
            row["workflow_history"] = workflow_history
            writer.writerow(row)

            # Progreso.
            if (i + 1) % 50 == 0 or (i + 1) == len(rows):
                print(
                    f"  [{i + 1}/{len(rows)}] instancias procesadas",
                    file=sys.stderr,
                )

    print(
        f"Procesamiento completo. {len(rows)} filas escritas en {out_path}",
        file=sys.stderr,
    )
    return str(out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Define y parsea los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "Procesa un CSV de instancias a través del agente evaluador de "
            "relaciones argumentativas (LangGraph)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "input_csv",
        type=str,
        help="Ruta al CSV de entrada (columnas: id, sentence1, sentence2).",
    )
    parser.add_argument(
        "--memory_path",
        type=str,
        required=True,
        help="Ruta a la memoria (obligatorio).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "Directorio de salida (o ruta completa a un archivo .csv). "
            f"Por defecto: {DEFAULT_OUTPUT_DIR}."
        ),
    )
    parser.add_argument(
        "--workflow",
        "-w",
        type=str,
        default="baseline",
        help=(
            "Pipeline a utilizar. Por defecto: 'baseline'. "
            f"Valores válidos: {list(PIPELINE_BUILDERS.keys())}."
        ),
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="google/gemma-4-31b-it",
        help="Modelo de OpenRouter a usar (p.ej. 'google/gemma-4-31b-it').",
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        default=0.0,
        help="Temperatura de muestreo del modelo (p.ej. 0.0).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="llm",
        choices=["llm", "jev"],
        help=(
            "Familia de modelos para las skills y (eventualmente) las "
            "predicciones del agente: 'llm' (generativo) o 'jev' "
            "(no generativo). Por defecto: 'llm'."
        ),
    )
    parser.add_argument(
        "--prompt-style",
        type=str,
        default="definition",
        choices=["definition", "questions"],
        help=(
            "Estilo de prompt para las skills de calidad argumentativa: "
            "'definition' o 'questions'. Por defecto: 'definition'."
        ),
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Número de filas a procesar (solo las primeras n). (opcional)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Punto de entrada principal."""
    args = parse_args(argv)

    print("=" * 70)
    # print("AGENTE EVALUADOR DE RELACIONES ARGUMENTATIVAS (LangGraph)")
    print(f"  - CSV de entrada : {args.input_csv}")
    print(f"  - Workflow       : {args.workflow}")
    print(f"  - Modelo         : {args.model}")
    print(f"  - Temperatura    : {args.temperature}")
    print(f"  - Backend        : {args.backend}")
    print(f"  - Prompt style   : {args.prompt_style}")
    print(f"  - N filas        : {args.max_samples}")
    print(f"  - Directorio out : {args.output}")
    print("=" * 70)

    try:
        out_path = process_csv(
            input_csv=args.input_csv,
            memory_path=args.memory_path,
            output_dir=args.output,
            workflow=args.workflow,
            model_name=args.model,
            temperature=args.temperature,
            backend=args.backend,
            prompt_style=args.prompt_style,
            n=args.max_samples,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\nResultados guardados en: {out_path}")


if __name__ == "__main__":
    main()