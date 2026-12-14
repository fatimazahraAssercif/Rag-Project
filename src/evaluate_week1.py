#!/usr/bin/env python3
"""Évalue la recherche vectorielle E5 sur les cinq tests de la semaine 1.

Le script charge l'index E5 sauvegardé, encode toutes les questions en une
seule fois, recherche les top-k passages et crée un tableau CSV directement
exploitable pour le livrable du projet.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from retrieval_common import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_DIR,
    DEFAULT_MODEL_CACHE,
    configure_model_cache,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "data" / "evaluation" / "week1_questions.jsonl"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluation" / "week1_test_results.csv"
EXCERPT_LENGTH = 420


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Évalue l'index E5 sur les questions annotées de la semaine 1."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device",
        default=None,
        help="Périphérique Sentence Transformers : cpu, mps ou cuda.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Fichier JSON introuvable : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Fichier JSONL introuvable : {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: JSON invalide : {exc}") from exc
    if not records:
        raise ValueError(f"Aucun enregistrement dans {path}")
    return records


def validate_questions(questions: list[dict[str, Any]]) -> None:
    required = {
        "test_id",
        "question",
        "expected_doc_ids",
        "expected_articles",
        "expected_chunk_ids",
        "answer_in_corpus",
    }
    seen_ids: set[str] = set()
    for position, question in enumerate(questions, start=1):
        missing = required - set(question)
        if missing:
            raise ValueError(
                f"Question {position}: champ(s) absent(s) : {', '.join(sorted(missing))}"
            )
        test_id = str(question["test_id"]).strip()
        if not test_id or test_id in seen_ids:
            raise ValueError(f"test_id vide ou dupliqué : {test_id!r}")
        seen_ids.add(test_id)
        if not str(question["question"]).strip():
            raise ValueError(f"{test_id}: question vide.")
        for field in ("expected_doc_ids", "expected_articles", "expected_chunk_ids"):
            if not isinstance(question[field], list):
                raise ValueError(f"{test_id}: {field} doit être une liste.")
        if not isinstance(question["answer_in_corpus"], bool):
            raise ValueError(f"{test_id}: answer_in_corpus doit être un booléen.")
        if question["answer_in_corpus"] and not question["expected_chunk_ids"]:
            raise ValueError(f"{test_id}: aucun chunk attendu pour une question répondable.")
        if not question["answer_in_corpus"] and question["expected_chunk_ids"]:
            raise ValueError(f"{test_id}: une question absente ne doit pas avoir de chunk attendu.")


def validate_index(
    manifest: dict[str, Any],
    metadata: dict[str, Any],
    catalog: list[dict[str, Any]],
    embeddings: Any,
) -> None:
    if not manifest.get("e5"):
        raise ValueError("L'index E5 n'est pas déclaré dans le manifeste.")
    if len(catalog) != int(manifest["document_count"]):
        raise ValueError("Nombre de chunks incohérent entre le manifeste et le catalogue.")
    catalog_ids = [str(chunk["chunk_id"]) for chunk in catalog]
    if metadata["chunk_ids"] != catalog_ids:
        raise ValueError("Ordre des chunks incohérent entre E5 et le catalogue.")
    if metadata["corpus_sha256"] != manifest["corpus_sha256"]:
        raise ValueError("Empreinte du corpus incohérente entre E5 et le manifeste.")
    expected_shape = (
        int(metadata["document_count"]),
        int(metadata["embedding_dimension"]),
    )
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Dimensions E5 incohérentes : {embeddings.shape}, attendu {expected_shape}."
        )

    source_path = Path(str(manifest.get("source_chunks") or ""))
    if not source_path.is_file() and DEFAULT_CHUNKS_PATH.is_file():
        source_path = DEFAULT_CHUNKS_PATH
    if source_path.is_file() and sha256_file(source_path) != manifest["corpus_sha256"]:
        raise ValueError(
            "chunks.jsonl a changé depuis l'indexation. Relancez src/03_build_indexes.py."
        )


def validate_gold_references(
    questions: list[dict[str, Any]], catalog: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    catalog_by_id = {str(chunk["chunk_id"]): chunk for chunk in catalog}
    for question in questions:
        test_id = str(question["test_id"])
        expected_docs = {str(value) for value in question["expected_doc_ids"]}
        expected_articles = {str(value) for value in question["expected_articles"]}
        for chunk_id in question["expected_chunk_ids"]:
            if chunk_id not in catalog_by_id:
                raise ValueError(f"{test_id}: chunk attendu introuvable : {chunk_id}")
            chunk = catalog_by_id[chunk_id]
            if expected_docs and str(chunk.get("doc_id")) not in expected_docs:
                raise ValueError(f"{test_id}: document incohérent pour {chunk_id}.")
            if expected_articles and str(chunk.get("article_number")) not in expected_articles:
                raise ValueError(f"{test_id}: article incohérent pour {chunk_id}.")
    return catalog_by_id


def load_model(model_name: str, cache_dir: Path, device: str | None, max_length: int):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Sentence Transformers n'est pas installé dans l'environnement actif."
        ) from exc

    configure_model_cache(cache_dir)
    model = SentenceTransformer(
        model_name,
        device=device,
        cache_folder=str(cache_dir.resolve()),
        local_files_only=True,
    )
    model.max_seq_length = max_length
    return model


def compact_text(text: str, maximum: int = EXCERPT_LENGTH) -> str:
    value = " ".join(text.split())
    return value if len(value) <= maximum else value[: maximum - 1].rstrip() + "…"


def page_reference(chunk: dict[str, Any]) -> str:
    start = chunk.get("page_start")
    end = chunk.get("page_end")
    if start is None:
        return "page non renseignée"
    if end is None or end == start:
        return f"page {start}"
    return f"pages {start}-{end}"


def chunk_reference(chunk: dict[str, Any]) -> str:
    article = (
        f"article {chunk['article_number']}"
        if chunk.get("article_number")
        else "texte introductif"
    )
    law = f"loi {chunk['law_number']}" if chunk.get("law_number") else "loi non renseignée"
    return (
        f"{chunk['chunk_id']} | {chunk['doc_id']} | {law} | "
        f"{article} | {page_reference(chunk)}"
    )


def write_csv_atomic(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k doit être supérieur ou égal à 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size doit être supérieur ou égal à 1.")

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy n'est pas installé dans l'environnement actif.") from exc

    questions = load_jsonl(args.questions.resolve())
    validate_questions(questions)

    index_dir = args.index_dir.resolve()
    manifest = load_json(index_dir / "index_manifest.json")
    e5_manifest = manifest.get("e5")
    if not e5_manifest:
        raise ValueError("Aucun index E5 disponible.")
    metadata = load_json(index_dir / e5_manifest["metadata_file"])
    catalog = load_jsonl(index_dir / "chunk_catalog.jsonl")
    embeddings_path = index_dir / metadata["embeddings_file"]
    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Embeddings introuvables : {embeddings_path}")
    embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)

    validate_index(manifest, metadata, catalog, embeddings)
    catalog_by_id = validate_gold_references(questions, catalog)

    print(f"Modèle : {metadata['model_name']}")
    print(f"Questions : {len(questions)} | top-k : {args.top_k}")
    model = load_model(
        metadata["model_name"],
        args.model_cache,
        args.device,
        int(metadata["max_sequence_length"]),
    )
    query_texts = [
        f"{metadata['query_prefix']}{str(question['question']).strip()}"
        for question in questions
    ]
    for question, query_text in zip(questions, query_texts, strict=True):
        token_count = len(
            model.tokenizer(
                query_text,
                add_special_tokens=True,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
        )
        if token_count > int(metadata["max_sequence_length"]):
            raise ValueError(
                f"{question['test_id']}: question trop longue ({token_count} tokens)."
            )

    query_embeddings = model.encode(
        query_texts,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32", copy=False)
    if not np.allclose(np.linalg.norm(query_embeddings, axis=1), 1.0, atol=1e-4):
        raise ValueError("Les embeddings des questions ne sont pas normalisés.")

    score_matrix = embeddings @ query_embeddings.T
    rows: list[dict[str, Any]] = []
    reciprocal_ranks: list[float] = []
    recalls: list[float] = []
    hits = 0
    answerable_count = 0

    base_fields = [
        "test_id",
        "question",
        "query_type",
        "legal_domain",
        "model_name",
        "mode",
        "top_k",
        "answer_in_corpus",
        "expected_doc_ids",
        "expected_articles",
        "expected_chunk_ids",
        "gold_justification",
        "expected_passages",
    ]
    rank_fields: list[str] = []
    for rank in range(1, args.top_k + 1):
        rank_fields.extend(
            [
                f"rank_{rank}_chunk_id",
                f"rank_{rank}_reference",
                f"rank_{rank}_score",
                f"rank_{rank}_excerpt",
            ]
        )
    metric_fields = [
        "retrieved_expected_chunk_ids",
        "first_relevant_rank",
        "best_expected_rank_full",
        "relevant_in_top_k",
        "recall_at_k",
        "reciprocal_rank",
        "observation",
    ]

    limit = min(args.top_k, len(catalog))
    for question_index, question in enumerate(questions):
        scores = score_matrix[:, question_index]
        all_ordered_indices = np.argsort(-scores, kind="stable")
        ordered_indices = all_ordered_indices[:limit]
        expected_ids = {str(value) for value in question["expected_chunk_ids"]}
        retrieved_ids = [str(catalog[int(index)]["chunk_id"]) for index in ordered_indices]
        retrieved_expected = [chunk_id for chunk_id in retrieved_ids if chunk_id in expected_ids]
        first_rank = next(
            (rank for rank, chunk_id in enumerate(retrieved_ids, start=1) if chunk_id in expected_ids),
            None,
        )
        best_expected_rank_full = next(
            (
                rank
                for rank, index_value in enumerate(all_ordered_indices, start=1)
                if str(catalog[int(index_value)]["chunk_id"]) in expected_ids
            ),
            None,
        )

        if question["answer_in_corpus"]:
            answerable_count += 1
            recall = len(retrieved_expected) / len(expected_ids)
            reciprocal_rank = 1.0 / first_rank if first_rank else 0.0
            recalls.append(recall)
            reciprocal_ranks.append(reciprocal_rank)
            if first_rank:
                hits += 1
                observation = f"Passage attendu retrouvé au rang {first_rank}."
            else:
                observation = (
                    f"Aucun passage attendu dans le top {args.top_k}; "
                    f"le meilleur passage attendu apparaît au rang "
                    f"{best_expected_rank_full}."
                )
            relevance_value = "oui" if first_rank else "non"
        else:
            recall = None
            reciprocal_rank = None
            relevance_value = "non applicable"
            observation = (
                "Question déclarée absente du corpus; les passages proposés ne constituent "
                "pas automatiquement une réponse valide."
            )

        expected_passages = " || ".join(
            f"{chunk_reference(catalog_by_id[chunk_id])} | "
            f"{compact_text(str(catalog_by_id[chunk_id]['text']))}"
            for chunk_id in question["expected_chunk_ids"]
        )
        row: dict[str, Any] = {
            "test_id": question["test_id"],
            "question": question["question"],
            "query_type": question.get("query_type", ""),
            "legal_domain": question.get("legal_domain", ""),
            "model_name": metadata["model_name"],
            "mode": "e5",
            "top_k": args.top_k,
            "answer_in_corpus": "oui" if question["answer_in_corpus"] else "non",
            "expected_doc_ids": "; ".join(map(str, question["expected_doc_ids"])),
            "expected_articles": "; ".join(map(str, question["expected_articles"])),
            "expected_chunk_ids": "; ".join(map(str, question["expected_chunk_ids"])),
            "gold_justification": question.get("gold_justification", ""),
            "expected_passages": expected_passages,
            "retrieved_expected_chunk_ids": "; ".join(retrieved_expected),
            "first_relevant_rank": first_rank or "",
            "best_expected_rank_full": best_expected_rank_full or "",
            "relevant_in_top_k": relevance_value,
            "recall_at_k": "" if recall is None else f"{recall:.4f}",
            "reciprocal_rank": "" if reciprocal_rank is None else f"{reciprocal_rank:.4f}",
            "observation": observation,
        }
        for rank, index_value in enumerate(ordered_indices, start=1):
            chunk = catalog[int(index_value)]
            row[f"rank_{rank}_chunk_id"] = chunk["chunk_id"]
            row[f"rank_{rank}_reference"] = chunk_reference(chunk)
            row[f"rank_{rank}_score"] = f"{float(scores[int(index_value)]):.6f}"
            row[f"rank_{rank}_excerpt"] = compact_text(str(chunk["text"]))
        rows.append(row)

    fieldnames = base_fields + rank_fields + metric_fields
    output_path = args.output.resolve()
    write_csv_atomic(output_path, rows, fieldnames)

    hit_rate = hits / answerable_count if answerable_count else 0.0
    mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
    mean_rr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
    print(f"Hit rate@{args.top_k} : {hit_rate:.3f} ({hits}/{answerable_count})")
    print(f"Recall@{args.top_k} moyen : {mean_recall:.3f}")
    print(f"MRR@{args.top_k} : {mean_rr:.3f}")
    print(f"Tableau créé : {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        raise SystemExit(1)
