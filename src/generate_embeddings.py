"""generate_embeddings.py

Standalone script that embeds a text column of a CSV file with a
sentence-transformers model and saves the vectors -- together with the
corresponding CSV ids -- to a NumPy ``.npz`` archive.

The texts are **not** stored in the output. Only two arrays are written
(``ids`` and ``embeddings``), and row ``i`` of the embeddings matrix always
matches ``ids[i]``.

Usage:
    python -m src.generate_embeddings data/stance/aaev2/essays_train.csv \
        --output data/embeddings/essays_train.npz \
        --id-column id --text-column sentence1 --batch-size 64
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

_DEFAULT_MODEL = "all-MiniLM-L6-v2"
_DEFAULT_BATCH_SIZE = 64


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Define and parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Embed a text column of a CSV with a sentence-transformers model and "
            "save (ids, embeddings) to a NumPy .npz archive."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("csv_path", type=str, help="Path to the input CSV file.")
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Path of the output .npz file (ids + embeddings matrix).",
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default="id",
        help="Name of the CSV column holding the instance ids. Default: 'id'.",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Name of the CSV column holding the text to embed. Default: 'text'.",
    )
    parser.add_argument(
        "--topic-column",
        type=str,
        default="topic",
        help="Name of the CSV column holding the text to embed. Default: 'topic'.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=_DEFAULT_MODEL,
        help=f"sentence-transformers model name. Default: {_DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=_DEFAULT_BATCH_SIZE,
        help=f"Number of texts encoded per batch. Default: {_DEFAULT_BATCH_SIZE}.",
    )
    return parser.parse_args(argv)


def _collect_batches(
    csv_path: Path,
    *,
    id_column: str,
    text_column: str,
    topic_column:str, 
    batch_size: int,
) -> List[Tuple[List[str], List[str]]]:
    """
    Validate the CSV and group its rows into ``(ids, texts)`` batches.

    Raises ``FileNotFoundError`` / ``ValueError`` *before* any model is
    initialised whenever the file is missing or a required column / cell
    value is invalid.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    batches: List[Tuple[List[str], List[str]]] = []
    batch_ids: List[str] = []
    batch_texts: List[str] = []

    with open(csv_path, newline="", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        columns = reader.fieldnames or []
        for col in [id_column, text_column, topic_column]:
            if col not in columns:
                raise ValueError(
                    f"CSV '{csv_path}' has no '{col}' column. "
                    f"Available columns: {sorted(columns)}"
                )

        for row_number, row in enumerate(reader, start=2):
            instance_id = row.get(id_column)
            text = row.get(text_column)
            topic = row.get(topic_column)

            if instance_id is None or str(instance_id).strip() == "":
                raise ValueError(
                    f"Row {row_number}: empty value in id column '{id_column}'."
                )
            if text is None or str(text).strip() == "":
                raise ValueError(
                    f"Row {row_number}: empty text in column '{text_column}'."
                )

            # Concatenación directa del topic y el texto
            topic_str = str(topic).strip() if topic else ""
            if topic_str:
                combined_text = f"{topic_str}. {text}"
            else:
                combined_text = text
            
            batch_ids.append(str(instance_id).strip())
            batch_texts.append(combined_text)
            if len(batch_texts) == batch_size:
                batches.append((batch_ids, batch_texts))
                batch_ids, batch_texts = [], []

    if batch_ids:
        batches.append((batch_ids, batch_texts))

    if not batches:
        raise ValueError(f"CSV '{csv_path}' contains no rows to embed.")
    return batches


def _resolve_device() -> str:
    """Return ``'cuda'`` when a GPU is available, otherwise ``'cpu'``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_model(model_name: str, device: str) -> SentenceTransformer:
    """Load a sentence-transformers model, surfacing a clear error on failure."""
    try:
        return SentenceTransformer(model_name, device=device)
    except Exception as exc:  # noqa: BLE001 - wrap for a clearer message
        raise RuntimeError(
            f"Failed to initialise sentence-transformers model "
            f"'{model_name}': {exc}"
        ) from exc


def embed_csv(
    csv_path: Path,
    output_path: Path,
    *,
    id_column: str,
    text_column: str,
    topic_column: str,
    model_name: str,
    batch_size: int,
) -> Tuple[int, int]:
    """
    Embed ``text_column`` of ``csv_path`` in batches and store the ids and the
    embeddings matrix in ``output_path`` as a ``.npz`` archive.

    Returns ``(num_instances, embedding_dimension)``.
    """
    batches = _collect_batches(
        csv_path,
        id_column=id_column,
        text_column=text_column,
        topic_column=topic_column,
        batch_size=batch_size,
    )

    device = _resolve_device()
    print(f"[INFO] Using device: {device}")
    model = _load_model(model_name, device)

    id_chunks: List[np.ndarray] = []
    embedding_chunks: List[np.ndarray] = []
    total = sum(len(batch_ids) for batch_ids, _ in batches)
    processed = 0
    for batch_ids, batch_texts in batches:
        vectors = model.encode(
            batch_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        id_chunks.append(np.asarray(batch_ids))
        embedding_chunks.append(vectors)
        processed += len(batch_ids)
        print(f"[INFO] Embedded {processed}/{total} instances ...")

    ids_array = np.concatenate(id_chunks)
    embeddings = np.vstack(embedding_chunks)

    if ids_array.shape[0] != embeddings.shape[0]:
        raise RuntimeError(
            "Internal error: ids and embeddings lengths do not match "
            f"({ids_array.shape[0]} != {embeddings.shape[0]})."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, ids=ids_array, embeddings=embeddings)

    return int(embeddings.shape[0]), int(embeddings.shape[1])


def load_embeddings(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load the ``(ids, embeddings)`` arrays from a ``.npz`` archive."""
    data = np.load(path)
    return data["ids"], data["embeddings"]


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    csv_path = Path(args.csv_path)
    output_path = Path(args.output)
    if output_path.suffix.lower() != ".npz":
        output_path = output_path.with_name(output_path.name + ".npz")

    count, dimension = embed_csv(
        csv_path,
        output_path,
        id_column=args.id_column,
        text_column=args.text_column,
        topic_column=args.topic_column,
        model_name=args.model,
        batch_size=args.batch_size,
    )
    print(
        f"[INFO] Saved {count} embeddings (dimension={dimension}) "
        f"to {output_path}."
    )


if __name__ == "__main__":
    main()