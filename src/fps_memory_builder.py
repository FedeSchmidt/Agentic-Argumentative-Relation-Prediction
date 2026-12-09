"""
fps_memory_builder.py

Constructs the agent's **episodic memory** for an argumentative-relation
evaluation agent (attack / support / neutral) using a **Farthest-Point
Sampling (FPS)** expansion strategy over text-embedding clusters.

The algorithm (see the LaTeX pseudocode) works as follows, per cluster ``C_i``:

  1. A seed instance ``x0`` is picked by minimising the distance to the
     *centroid* (a medoid by default).
  2. While there are unevaluated instances and the cluster memory is not
     full, the current instance ``xj`` is:
       - removed from the unevaluated set ``U_i``,
       - measured against the closest already-evaluated point
         (``d_min = +inf`` when ``E_i`` is empty, so ``x0`` is always novel),
       - flagged as *spatially novel* when ``d_min > epsilon``.
     Only novel instances are sent to the LLM and may be stored, subject to a
     signature **cover quota** ``Q``. Non-novel instances increment a patience
     counter which aborts the expansion once it reaches ``P``.
  3. The next candidate is chosen by FPS:
     ``argmax_{x in U_i} ( min_{y in E_i} d(x, y) )``.

The loop is intentionally **decoupled** from any concrete LLM, embedding
model or clustering library: all such capabilities are injected through small
protocol / callable abstractions (see the ``Protocol`` definitions), which
makes the module easy to unit-test and to integrate.

The module ships with a CSV-driven CLI (``python -m src.fps_memory_builder``)
that reads the instances to mine from a CSV and writes a JSONL memory file whose
line schema matches ``data/memory/aaev2/train_memory.jsonl``::

    {"instance_id", "topic", "text", "true_relation", "predicted_relation",
     "situation", "reasons": {"cogency", "reasonableness", "effectiveness"}}

The CLI uses **deterministic fallbacks** (character n-gram distance, a single
cluster, and a CSV-backed evaluator) so the whole pipeline runs without extra
dependencies; swap those for real embedding / clustering / LLM components to
scale up.

Module layout
-------------
- Data structures : ``ArgumentInstance``, ``Reasons``, ``Signature``,
                    ``QualityEvaluation``, ``MemoryInstance``.
- Abstractions    : ``Evaluator``.
- Core algorithm  : ``build_fps_memory`` and ``_expand_cluster``.
- I/O helpers     : ``write_memory_jsonl``, ``read_memory_jsonl``.
- CLI plumbing    : ``read_instances_csv``, fallbacks, ``parse_args``, ``main``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re

import numpy as np
from sklearn.cluster import HDBSCAN

from src.skills import (
    CogencySkill,
    EffectivenessSkill,
    JevCogencySkill,
    JevEffectivenessSkill,
    JevReasonablenessSkill,
    ReasonablenessSkill,
)
from src.skills.base import QualityEvaluation as SkillQualityEvaluation

from src.agent.prompts import build_stance_prompt, build_jev_stance_prompt
from src.agent.utils import get_llm_stance_prediction, get_jev_stance_prediction

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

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

# ---------------------------------------------------------------------------
# --- Data structures -------------------------------------------------------
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArgumentInstance:
    """
    A single training / evaluation instance.

    Frozen and hashable so instances can be safely placed in sets (``E_i``).
    The raw feature representation (e.g. text embeddings) is intentionally
    *not* stored here: the injected clustering / distance functions are
    responsible for producing or looking up whatever representation they need.

    Attributes
    ----------
    instance_id   : unique identifier (handy as a lookup key for DI functions).
    topic         : the topic/issue the argument belongs to.
    text          : the argumentative text to evaluate.
    true_relation : ground-truth label ("supports" / "attacks" / "neutral").
    """

    instance_id: str
    topic: str
    text: str
    true_relation: str


@dataclass(frozen=True)
class Reasons:
    """
    The three argumentative-quality reasons produced by the LLM evaluation.
    Only the resulting labels (High / Low / Error / unknown) are kept.
    """

    cogency: str
    reasonableness: str
    effectiveness: str

    @classmethod
    def from_dict(cls, mapping: dict) -> "Reasons":
        return cls(
            cogency=str(mapping.get("cogency", "unknown")),
            reasonableness=str(mapping.get("reasonableness", "unknown")),
            effectiveness=str(mapping.get("effectiveness", "unknown")),
        )

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)

@dataclass(frozen=True)
class Signature:
    """
    Immutable key identifying the *signature* of an evaluation:

        (true_relation, predicted_relation, cogency, reasonableness, effectiveness)

    ``frozen=True`` makes instances hashable and therefore usable directly as
    dictionary keys (``F_i[signature]``).
    """

    true_relation: str
    predicted_relation: str
    cogency: str
    reasonableness: str
    effectiveness: str

    @classmethod
    def from_dict(cls, mapping: dict) -> "Signature":
        return cls(
            true_relation=str(mapping["true_relation"]),
            predicted_relation=str(mapping["predicted_relation"]),
            cogency=str(mapping["cogency"]),
            reasonableness=str(mapping["reasonableness"]),
            effectiveness=str(mapping["effectiveness"]),
        )

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def make_signature(
    true_relation: str, predicted_relation: str, reasons: Reasons
) -> Signature:
    """Combine the true relation (from the instance) with the prediction."""
    return Signature(
        true_relation=true_relation,
        predicted_relation=predicted_relation,
        cogency=reasons.cogency,
        reasonableness=reasons.reasonableness,
        effectiveness=reasons.effectiveness,
    )


@dataclass(frozen=True)
class SkillsEvaluation:
    """
    Result of evaluating one instance with the three quality skills.

    Bundles the ``src.skills`` evaluations (each one a
    ``src.skills.base.QualityEvaluation``). The ``predicted_relation`` is a
    separate concern (stance prediction) and is not part of this record.
    """

    cogency: SkillQualityEvaluation
    reasonableness: SkillQualityEvaluation
    effectiveness: SkillQualityEvaluation

    def reasons(self) -> Reasons:
        """Project the three skill labels onto the memory ``Reasons`` record."""
        return Reasons(
            cogency=self.cogency.label,
            reasonableness=self.reasonableness.label,
            effectiveness=self.effectiveness.label,
        )


def _classify_situation(true_relation: str, predicted_relation: str) -> str:
    """
    Map a ``(true_relation, predicted_relation)`` pair to the ``situation``
    string used by the memory JSONL files under ``data/memory/aaev2``
    (e.g. ``"correct"`` or ``"attack_predicted_as_support"``).

    Mirrors ``memory_builder.classify_situation`` so that equal labels yield
    ``"correct"`` and the six error pairs use the singular wording of the
    existing memory files.
    """
    t = true_relation.strip().lower()
    p = predicted_relation.strip().lower()
    if t == p:
        return "correct"
    mapping = {
        ("supports", "neutral"): "support_predicted_as_neutral",
        ("attacks", "neutral"): "attack_predicted_as_neutral",
        ("neutral", "supports"): "neutral_predicted_as_support",
        ("neutral", "attacks"): "neutral_predicted_as_attack",
        ("supports", "attacks"): "support_predicted_as_attack",
        ("attacks", "supports"): "attack_predicted_as_support",
    }
    return mapping.get((t, p), f"unknown:{t}_vs_{p}")


@dataclass(frozen=True)
class MemoryInstance:
    """
    An evaluated + retained instance that actually forms the memory: the
    output unit that will later be serialized and / or retrieved.

    On the wire (``to_dict``) it is serialized as a *flat* record matching the
    memory files under ``data/memory/aaev2`` (a ``situation`` string derived
    from the true/predicted relation); the nested ``signature`` is kept in
    memory only and rebuilt on load.
    """

    instance_id: str
    topic: str
    text: str
    true_relation: str
    predicted_relation: str
    reasons: Reasons
    signature: Signature

    @classmethod
    def from_evaluation(
        cls,
        instance: ArgumentInstance,
        predicted_relation: str,
        reasons: Reasons,
    ) -> "MemoryInstance":
        return cls(
            instance_id=instance.instance_id,
            topic=instance.topic,
            text=instance.text,
            true_relation=instance.true_relation,
            predicted_relation=predicted_relation,
            reasons=reasons,
            signature=make_signature(
                instance.true_relation, predicted_relation, reasons
            ),
        )

    @classmethod
    def from_dict(cls, mapping: dict) -> "MemoryInstance":
        reasons = Reasons.from_dict(mapping.get("reasons", {}))
        true_relation = str(mapping.get("true_relation", ""))
        predicted_relation = str(mapping.get("predicted_relation", ""))

        signature_map = mapping.get("signature")
        if signature_map:
            signature = Signature.from_dict(signature_map)
        else:
            # Records in the data/memory/aaev2 format carry no nested
            # "signature" field; rebuild it from the flat fields.
            signature = Signature(
                true_relation=true_relation,
                predicted_relation=predicted_relation,
                cogency=reasons.cogency,
                reasonableness=reasons.reasonableness,
                effectiveness=reasons.effectiveness,
            )

        return cls(
            instance_id=str(mapping.get("instance_id", "")),
            topic=str(mapping.get("topic", "")),
            text=str(mapping.get("text", "")),
            true_relation=true_relation,
            predicted_relation=predicted_relation,
            reasons=reasons,
            signature=signature,
        )

    def to_dict(self) -> Dict[str, Any]:
        # Flat record: a "situation" string (not the nested "signature" dict),
        # matching the memory files under data/memory/aaev2.
        return {
            "instance_id": self.instance_id,
            "topic": self.topic,
            "text": self.text,
            "true_relation": self.true_relation,
            "predicted_relation": self.predicted_relation,
            "situation": _classify_situation(
                self.true_relation, self.predicted_relation
            ),
            "reasons": self.reasons.to_dict(),
        }
# ---------------------------------------------------------------------------
# Dependency-injection abstractions (Protocols)
# ---------------------------------------------------------------------------


class Evaluator(Protocol):
    """
    Evaluates one instance with the three quality skills.
    Returns a ``SkillsEvaluation`` (quality only, no predicted relation).
    """

    def __call__(self, instance: ArgumentInstance) -> SkillsEvaluation: ...




# ---------------------------------------------------------------------------
# Default behaviours / helpers
# ---------------------------------------------------------------------------


def embedding_distance(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Return the cosine distance (0-1) between two embedding vectors."""
    norm_a = np.linalg.norm(emb_a)
    norm_b = np.linalg.norm(emb_b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    cos_sim = float(np.dot(emb_a, emb_b)) / (norm_a * norm_b)
    return max(0.0, 1.0 - cos_sim)


def hdbscan_clusterer(
    dataset: Sequence[ArgumentInstance],
    embeddings: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: int = None
) -> Sequence[Sequence[ArgumentInstance]]:
    if not dataset:
        return []
        
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size, 
        min_samples=min_samples
    )
    
    # Asume que 'embeddings' está alineado 1:1 con 'dataset'
    labels = clusterer.fit_predict(embeddings)
    
    n_clusters = max(labels) + 1
    clusters: List[List[ArgumentInstance]] = [[] for _ in range(n_clusters)]
    
    for inst, label in zip(dataset, labels):
        if label != -1:
            clusters[label].append(inst)
            
    return [cluster for cluster in clusters if cluster]


def _medoid(
    cluster: Sequence[ArgumentInstance], distance
) -> ArgumentInstance:
    """Return the medoid of ``cluster`` (instance minimising pairwise-distance sum)."""
    if not cluster:
        raise ValueError("Cannot select a seed from an empty cluster.")
    return min(cluster, key=lambda x: sum(distance(x, y) for y in cluster))

def _fps_next(
    unevaluated: Sequence[ArgumentInstance],
    evaluated: Sequence[ArgumentInstance],
    distance,
) -> ArgumentInstance:
    """FPS step: pick the unevaluated instance farthest from *all* evaluated ones."""
    if not unevaluated:
        raise ValueError("FPS requires at least one unevaluated instance.")
    if not evaluated:
        # Only reachable if called before ``E_i`` is filled; return any to keep FPS well-defined.
        return unevaluated[0]
    return max(
        unevaluated,
        key=lambda x: min(distance(x, y) for y in evaluated),
    )
# ---------------------------------------------------------------------------
# Core expansion loop (one cluster) -- mirrors the inner While of the pseudocode
# ---------------------------------------------------------------------------


def _expand_cluster(
    cluster: Sequence[ArgumentInstance],
    cluster_embeddings, 
    *,
    distance,
    evaluator: Evaluator,
    relation_predictor: Callable[[ArgumentInstance], str],
    cover_quota: int,
    patience: int,
    distance_threshold: float,
    max_capacity: int,
) -> List[MemoryInstance]:
    """
    Run the FPS memory-expansion loop over a single cluster.

    Parameters (named after the LaTeX formulation):
        ``cover_quota``      (Q)    max copies per signature,
        ``patience``         (P)    consecutive non-novel steps tolerated,
        ``distance_threshold``(w)   novelty threshold for ``d_min``,
        ``max_capacity``     (Nmax) max memory items per cluster.
    """
    memory: List[MemoryInstance] = []
    signature_freq: Dict[Signature, int] = {}  # F_i
    evaluated: List[ArgumentInstance] = []  # E_i
    current_patience = 0
    unevaluated: List[ArgumentInstance] = list(cluster)  # U_i

    embeddings_by_id = {
        id(instance): embedding
        for instance, embedding in zip(cluster, cluster_embeddings)
    }

    def local_distance(a: ArgumentInstance, b: ArgumentInstance) -> float:
        return distance(embeddings_by_id[id(a)], embeddings_by_id[id(b)])

    # Initial seed x0: instance closest to the centroid of C_i.
    x_j: ArgumentInstance = _medoid(unevaluated, local_distance)

    while unevaluated and len(memory) < max_capacity:
        # U_i <- U_i \\ {x_j}   (identity-based removal keeps equal-but-distinct instances)
        unevaluated = [x for x in unevaluated if x is not x_j]

        # d_min <- min_{y in E_i} d(x_j, y), or +inf when E_i is empty
        # => x0 is always considered spatially novel.
        d_min = math.inf if not evaluated else min(local_distance(x_j, y) for y in evaluated)

        # E_i <- E_i ∪ {x_j}
        evaluated.append(x_j)

        # spatial_novelty <=> d_min > epsilon
        spatial_novelty = d_min > distance_threshold

        if spatial_novelty:
            evaluation: SkillsEvaluation = evaluator(x_j)
            reasons: Reasons = evaluation.reasons()
            predicted_relation: str = relation_predictor(x_j)
            signature: Signature = make_signature(
                x_j.true_relation, predicted_relation, reasons
            )

            # Cover quota: store only while the signature has room left.
            if signature_freq.get(signature, 0) < cover_quota:
                memory.append(
                    MemoryInstance.from_evaluation(
                        x_j,
                        predicted_relation=predicted_relation,
                        reasons=reasons,
                    )
                )
                signature_freq[signature] = signature_freq.get(signature, 0) + 1

            current_patience = 0
        else:
            current_patience += 1

        # Patience exhausted -> stop expanding C_i.
        if current_patience == patience:
            break

        # No more instances to evaluate.
        if not unevaluated:
            break

        # FPS: next candidate is the farthest point from the evaluated set.
        x_j = _fps_next(unevaluated, evaluated, local_distance)

    return memory
# ---------------------------------------------------------------------------
# Top-level builder + I/O helpers
# ---------------------------------------------------------------------------

def get_embeddings_for_cluster(cluster, ids, embeddings):
    id_to_index = {str(i): pos for pos, i in enumerate(ids)}
    return np.asarray([embeddings[id_to_index[instance.instance_id]] for instance in cluster])

def build_fps_memory(
    dataset: Sequence[ArgumentInstance],
    *,
    instances_ids: np.ndarray,
    embeddings: np.ndarray,
    evaluator: Evaluator,
    relation_predictor: Callable[[ArgumentInstance], str],
    cover_quota: int = 1,
    patience: int = 3,
    distance_threshold: float = 0.5,
    max_capacity: int = 100,
    backend: str = "llm",
) -> List[MemoryInstance]:
    if cover_quota < 1:
        raise ValueError("cover_quota must be >= 1")
    if patience < 0:
        raise ValueError("patience must be >= 0")
    if distance_threshold < 0:
        raise ValueError("distance_threshold must be >= 0")
    if max_capacity < 1:
        raise ValueError("max_capacity must be >= 1")

    clusters: Sequence[Sequence[ArgumentInstance]] = hdbscan_clusterer(dataset, embeddings)

    print("Number of clusters: ", len(clusters))

    memory: List[MemoryInstance] = []
    for cluster in clusters:

        cluster_embeddings = get_embeddings_for_cluster(cluster, instances_ids, embeddings)

        # print(len(cluster_embeddings))

        local_memory = _expand_cluster(
            cluster,
            cluster_embeddings,
            distance=embedding_distance,
            evaluator=evaluator,
            relation_predictor=relation_predictor,
            cover_quota=cover_quota,
            patience=patience,
            distance_threshold=distance_threshold,
            max_capacity=max_capacity,
        )

        print("Length local memory: ", len(local_memory))
        memory.extend(local_memory)

    return memory


def write_memory_jsonl(memory: Sequence[MemoryInstance], path: Path) -> None:
    """Serialize ``memory`` to a JSONL file (one flat JSON dict per line).

    Each line follows the ``data/memory/aaev2`` schema: a flat ``situation``
    string plus ``reasons`` instead of the internal nested ``signature``.
    """
    with open(path, "w", encoding="utf-8") as fout:
        for item in memory:
            fout.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")


def read_memory_jsonl(path: Path) -> List[MemoryInstance]:
    """Load a JSONL memory file produced by :func:`write_memory_jsonl`."""
    memories: List[MemoryInstance] = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                memories.append(MemoryInstance.from_dict(json.loads(line)))
    return memories


def load_embeddings(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load the ``(ids, embeddings)`` arrays from a ``.npz`` archive."""
    data = np.load(path)
    return data["ids"], data["embeddings"]
# ---------------------------------------------------------------------------
# CSV input + deterministic fallbacks
# ---------------------------------------------------------------------------
# The CLI wires the algorithm to a plain CSV for the instances and uses simple,
# dependency-free implementations of the injected abstractions so the whole
# pipeline is runnable out of the box. Swap them for real embedding /
# clustering / LLM components when available.


def _read_csv_rows(path: Path, *, max_samples: Optional[int] = None) -> List[Dict[str, str]]:
    """Read a CSV into normalized rows (headers lower-cased / stripped)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with open(path, newline="", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {path}")
        rows = [
            {k.strip().lower(): v for k, v in row.items() if k is not None}
            for row in reader
        ]

    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1 (or None).")
        rows = rows[:max_samples]
    return rows


def _pick_column(
    rows: Sequence[Mapping[str, str]], purpose: str, *aliases: str
) -> str:
    """Resolve the actual (normalized) header matching one of ``aliases``."""
    if not rows:
        raise ValueError(f"Cannot infer the '{purpose}' column: the CSV is empty.")
    for alias in aliases:
        if alias in rows[0]:
            return alias
    available = ", ".join(sorted(rows[0]))
    raise ValueError(
        f"Could not find a '{purpose}' column; tried {', '.join(aliases)}. "
        f"Available columns: {available}"
    )

def _instances_from_rows(rows: Sequence[Mapping[str, str]]) -> List[ArgumentInstance]:
    """Map normalized CSV rows to :class:`ArgumentInstance` objects."""
    id_col = _pick_column(rows, "instance id", "instance_id", "id")
    text_col = _pick_column(rows, "text", "sentence1", "text", "argument")
    topic_col = _pick_column(
        rows, "topic", "sentence2", "topic", "cleaned_issue", "cleaned_topic", "claim"
    )
    label_col = _pick_column(rows, "true relation", "label", "true_relation")

    return [
        ArgumentInstance(
            instance_id=str(row.get(id_col, "")).strip(),
            topic=str(row.get(topic_col, "")).strip(),
            text=str(row.get(text_col, "")).strip(),
            true_relation=str(row.get(label_col, "")).strip(),
        )
        for row in rows
    ]


def read_instances_csv(
    path: Path, *, max_samples: Optional[int] = None
) -> List[ArgumentInstance]:
    """
    Load the instances to mine from a CSV file.

    Column matching is case-insensitive among common aliases:

    - instance id : ``instance_id`` / ``id``
    - text        : ``sentence1`` / ``text`` / ``argument``
    - topic       : ``sentence2`` / ``topic`` / ``cleaned_issue`` / ``cleaned_topic`` / ``claim``
    - true label  : ``label`` / ``true_relation``

    ``max_samples`` limits the number of rows (useful for debugging).
    """
    return _instances_from_rows(_read_csv_rows(path, max_samples=max_samples))



def make_skills_evaluator(
    *,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    prompt_style: str = "definition",
    backend: str = "llm",
) -> Evaluator:
    """
    Build an ``Evaluator`` backed by the three quality skills.

    *backend* selects the model family: ``"llm"`` (generative chat model via
    `BaseQualitySkill` subclasses) or ``"jev"`` (non-generative structured-choice
    model via `JevBaseQualitySkill` subclasses).

    Each skill evaluates ``instance.text`` within ``instance.topic``; its
    ``label`` (High / Low / Error) becomes one of the memory ``Reasons``.
    The ``predicted_relation`` (stance prediction) is **not** handled here:
    it is injected separately through ``relation_predictor``.
    """
    if backend not in _SKILL_CLASSES_BY_BACKEND:
        valid_backends = ", ".join(_SKILL_CLASSES_BY_BACKEND)
        raise ValueError(f"Unknown backend '{backend}'. Valid options: {valid_backends}")
    skill_classes = _SKILL_CLASSES_BY_BACKEND[backend]

    cogency = skill_classes["cogency"](
        model_name=model_name, temperature=temperature, prompt_style=prompt_style
    )
    reasonableness = skill_classes["reasonableness"](
        model_name=model_name, temperature=temperature, prompt_style=prompt_style
    )
    effectiveness = skill_classes["effectiveness"](
        model_name=model_name, temperature=temperature, prompt_style=prompt_style
    )

    def evaluate(instance: ArgumentInstance) -> SkillsEvaluation:
        return SkillsEvaluation(
            cogency=cogency(instance.text, instance.topic),
            reasonableness=reasonableness(instance.text, instance.topic),
            effectiveness=effectiveness(instance.text, instance.topic),
        )

    return evaluate


def make_relation_predictor(
    rows: Sequence[Mapping[str, str]],
    *,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    backend: str = "llm",
) -> Callable[[ArgumentInstance], str]:
    """
    Build a ``predicted_relation`` provider.

    *backend* selects the model family: ``"llm"`` (generative chat model) or
    ``"jev"`` (non-generative structured-choice model).

    If the CSV row for the instance carries a ``predicted_label`` it is used;
    otherwise the relation is predicted zero-shot with the given model
    (mirroring the baseline ``predict_zero_shot_node``), instead of assuming
    the true relation.
    """
    if backend not in _SKILL_CLASSES_BY_BACKEND:
        valid_backends = ", ".join(_SKILL_CLASSES_BY_BACKEND)
        raise ValueError(f"Unknown backend '{backend}'. Valid options: {valid_backends}")
    by_id = {str(row.get("instance_id", row.get("id", ""))): row for row in rows}

    def predict(instance: ArgumentInstance) -> str:
        label = str(
            by_id.get(instance.instance_id, {}).get("predicted_label", "")
        ).strip()
        if label and label.lower() != "error":
            return label
        if backend == "jev":
            prompt = build_jev_stance_prompt(instance.text, instance.topic)
            return get_jev_stance_prediction(
                text=instance.text,
                topic=instance.topic,
                prompt=prompt,
                model_name=model_name,
                temperature=temperature,
            )
        prompt = build_stance_prompt(instance.text, instance.topic)
        return get_llm_stance_prediction(
            text=instance.text,
            topic=instance.topic,
            prompt=prompt,
            model_name=model_name,
            temperature=temperature,
        )

    return predict

def _short_model_name(model_name: str) -> str:
    """Derive a short, filesystem-safe identifier from a full model name."""
    short = model_name.rsplit("/", 1)[-1]
    short = re.sub(r"[^\w.-]+", "-", short).strip(".-")
    return short or "model"

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the agent's episodic memory (JSONL, data/memory/aaev2 schema) "
            "via Farthest-Point Sampling over text clusters."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "csv_path",
        type=str,
        help=(
            "CSV with the instances to mine. Recognized columns: "
            "id/instance_id, sentence1/text/argument, sentence2/topic, "
            "label/true_relation; optional: predicted_label, cogency, "
            "reasonableness, effectiveness."
        ),
    )
    parser.add_argument(
        "--embeddings-path",
        type=str,
        help="Path to the .npz file with the precomputed embeddings.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/memory",
        help="Directory that will hold the resulting JSONL memory file "
             "(created if missing). Default: data/memory.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="train_memory.jsonl",
        help="Output file name inside --output-dir. Default: train_memory.jsonl.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of CSV rows to process (useful for debugging). "
             "Default: None (all rows).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model used by the quality skills. Default: gpt-4o-mini.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM temperature for the quality skills. Default: 0.0.",
    )
    parser.add_argument(
        "--prompt-style",
        type=str,
        default="definition",
        choices=["definition", "questions"],
        help="Prompt style for the quality skills. Default: definition.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="llm",
        choices=["llm", "jev"],
        help="Model family: 'llm' (generative chat model) or 'jev' "
             "(non-generative structured-choice model). Default: llm.",
    )
    parser.add_argument(
        "--cover-quota",
        type=int,
        default=3,
        help="(Q) Max memory copies per signature. Default: 1.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="(P) Consecutive non-novel steps before abandoning a cluster. "
             "Default: 3.",
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.1,
        help="(epsilon) Spatial-novelty threshold on d_min. Default: 0.5.",
    )
    parser.add_argument(
        "--max-capacity",
        type=int,
        default=10000,
        help="(N_max) Maximum memory items per cluster. Default: 10000.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    csv_path = Path(args.csv_path)
    rows = _read_csv_rows(csv_path, max_samples=args.max_samples)
    print(
        f"[INFO] Loaded {len(rows)} rows from {csv_path}"
        + (f" (max_samples={args.max_samples})" if args.max_samples else "")
        + "."
    )

    instances = _instances_from_rows(rows) # instances from current dataset

    instances_ids, instances_embeddings = load_embeddings(args.embeddings_path)

    memory = build_fps_memory(
        instances,
        instances_ids=instances_ids, 
        embeddings=instances_embeddings,
        evaluator=make_skills_evaluator(
            model_name=args.model,
            temperature=args.temperature,
            prompt_style=args.prompt_style,
            backend=args.backend,
        ),
        relation_predictor=make_relation_predictor(
            rows,
            model_name=args.model,
            temperature=args.temperature,
            backend=args.backend,
        ),
        cover_quota=args.cover_quota,
        patience=args.patience,
        distance_threshold=args.distance_threshold,
        max_capacity=args.max_capacity,
        backend=args.backend,
    )

    print(len(memory))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Obtener el nombre corto del modelo
    model_short = _short_model_name(args.model)
    
    # 2. Separar el nombre base y la extensión del archivo de salida
    original_name = Path(args.output_name)
    base_name = original_name.stem    # Ej: "train_memory"
    ext = original_name.suffix        # Ej: ".jsonl"
    
    # 3. Construir el nuevo nombre con el modelo y el threshold
    new_output_name = f"{base_name}_{model_short}_th{args.distance_threshold}{ext}"
    
    # 4. Definir el out_path final
    out_path = out_dir / new_output_name

    write_memory_jsonl(memory, out_path)
    print(
        f"[INFO] Retained {len(memory)} memory instances; "
        f"wrote JSONL to {out_path}."
    )


if __name__ == "__main__":
    main()