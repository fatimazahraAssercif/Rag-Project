#!/usr/bin/env python3
"""Recherche BM25, E5 ou hybride dans le corpus juridique marocain."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from retrieval_common import (
    DEFAULT_INDEX_DIR,
    DEFAULT_MODEL_CACHE,
    configure_model_cache,
    legal_tokenize,
    normalize_legal_text,
    sha256_file,
)


RRF_K = 60
ARTICLE_REFERENCE_RE = re.compile(
    r"\barticles?\s+(?:n[°o]?\s*)?(\d+(?:-\d+)?(?:\s+(?:bis|ter|quater))?)\b"
)
LAW_REFERENCE_RE = re.compile(
    r"\b(?:loi|dahir|decret)\s+(?:n[°o]?\s*)?(\d{1,3}-\d{1,3})\b"
)


@dataclass
class RankedItem:
    document_index: int
    score: float
    rank: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interroge les index BM25 et E5 du corpus juridique."
    )
    parser.add_argument("query", nargs="?", help="Question juridique en langage naturel")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--mode", choices=("bm25", "e5", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--semantic-weight", type=float, default=0.8,
        help=(
            "Poids E5 dans la fusion RRF, entre 0 et 1 "
            "(défaut: 0.8, BM25 conserve un poids de 0.2)"
        ),
    )
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--keep-duplicates", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Fichier d'index introuvable : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_catalog(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Catalogue introuvable : {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_bm25(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Index BM25 introuvable : {path}")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def validate_alignment(
    index_name: str,
    chunk_ids: list[str],
    catalog: list[dict[str, Any]],
    corpus_sha256: str,
    expected_sha256: str,
) -> None:
    catalog_ids = [chunk["chunk_id"] for chunk in catalog]
    if chunk_ids != catalog_ids:
        raise ValueError(f"Ordre des chunks incohérent entre {index_name} et le catalogue.")
    if corpus_sha256 != expected_sha256:
        raise ValueError(
            f"Empreinte du corpus incohérente pour {index_name}. Reconstruisez les index."
        )


def search_bm25(index: dict[str, Any], query: str, limit: int) -> list[RankedItem]:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy n'est pas installé.") from exc

    scores = np.zeros(index["document_count"], dtype="float64")
    lengths = np.asarray(index["document_lengths"], dtype="float64")
    average_length = float(index["average_document_length"])
    k1 = float(index["k1"])
    b = float(index["b"])

    query_frequencies: dict[str, int] = {}
    for term in legal_tokenize(query):
        query_frequencies[term] = query_frequencies.get(term, 0) + 1

    for term, query_frequency in query_frequencies.items():
        term_data = index["terms"].get(term)
        if not term_data:
            continue
        inverse_document_frequency = float(term_data["idf"])
        for document_index, frequency in term_data["postings"]:
            denominator = frequency + k1 * (
                1.0 - b + b * lengths[document_index] / average_length
            )
            scores[document_index] += (
                query_frequency
                * inverse_document_frequency
                * frequency
                * (k1 + 1.0)
                / denominator
            )

    positive = np.flatnonzero(scores > 0)
    if positive.size == 0:
        return []
    ordered = positive[np.argsort(-scores[positive], kind="stable")][:limit]
    return [
        RankedItem(int(index_value), float(scores[index_value]), rank)
        for rank, index_value in enumerate(ordered, start=1)
    ]


def load_e5_model(model_name: str, cache_dir: Path, device: str | None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Sentence Transformers n'est pas installé.") from exc

    configure_model_cache(cache_dir)
    model = SentenceTransformer(
        model_name,
        device=device,
        cache_folder=str(cache_dir.resolve()),
        local_files_only=True,
    )
    model.max_seq_length = 512
    return model


def search_e5(
    metadata: dict[str, Any],
    embeddings_path: Path,
    query: str,
    limit: int,
    cache_dir: Path,
    device: str | None,
) -> list[RankedItem]:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy n'est pas installé.") from exc

    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Embeddings E5 introuvables : {embeddings_path}")
    embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
    if embeddings.shape != (
        metadata["document_count"], metadata["embedding_dimension"]
    ):
        raise ValueError("Dimensions des embeddings E5 incohérentes.")

    model = load_e5_model(metadata["model_name"], cache_dir, device)
    query_text = f"{metadata['query_prefix']}{query.strip()}"
    token_length = len(
        model.tokenizer(
            query_text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
    )
    if token_length > metadata["max_sequence_length"]:
        raise ValueError(
            f"Question trop longue pour E5 : {token_length} tokens "
            f"(maximum {metadata['max_sequence_length']})."
        )

    query_embedding = model.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].astype("float32", copy=False)
    scores = embeddings @ query_embedding
    limit = min(limit, len(scores))
    candidate_indices = np.argpartition(-scores, limit - 1)[:limit]
    ordered = candidate_indices[np.argsort(-scores[candidate_indices], kind="stable")]
    return [
        RankedItem(int(index_value), float(scores[index_value]), rank)
        for rank, index_value in enumerate(ordered, start=1)
    ]


def fuse_rrf(
    bm25_results: list[RankedItem],
    e5_results: list[RankedItem],
    semantic_weight: float,
) -> tuple[list[RankedItem], dict[int, RankedItem], dict[int, RankedItem]]:
    bm25_by_index = {item.document_index: item for item in bm25_results}
    e5_by_index = {item.document_index: item for item in e5_results}
    scores: dict[int, float] = {}
    for document_index in set(bm25_by_index) | set(e5_by_index):
        score = 0.0
        if document_index in bm25_by_index:
            score += (1.0 - semantic_weight) / (RRF_K + bm25_by_index[document_index].rank)
        if document_index in e5_by_index:
            score += semantic_weight / (RRF_K + e5_by_index[document_index].rank)
        scores[document_index] = score
    ordered = sorted(scores, key=lambda index: (-scores[index], index))
    fused = [
        RankedItem(document_index, scores[document_index], rank)
        for rank, document_index in enumerate(ordered, start=1)
    ]
    return fused, bm25_by_index, e5_by_index


def rerank_explicit_references(
    ranked: list[RankedItem],
    catalog: list[dict[str, Any]],
    query: str,
) -> list[RankedItem]:
    """Priorise une référence loi/article explicitement citée par l'utilisateur."""
    normalized_query = normalize_legal_text(query)
    requested_articles = {
        " ".join(match.group(1).split())
        for match in ARTICLE_REFERENCE_RE.finditer(normalized_query)
    }
    requested_laws = {
        match.group(1) for match in LAW_REFERENCE_RE.finditer(normalized_query)
    }
    if not requested_articles and not requested_laws:
        return ranked

    def priority(item: RankedItem) -> int:
        chunk = catalog[item.document_index]
        article_number = " ".join(
            normalize_legal_text(str(chunk.get("article_number") or "")).split()
        )
        law_number = normalize_legal_text(str(chunk.get("law_number") or ""))
        article_match = bool(requested_articles and article_number in requested_articles)
        law_match = bool(requested_laws and law_number in requested_laws)
        if requested_articles and requested_laws:
            return 3 if article_match and law_match else 2 if article_match else 1 if law_match else 0
        if requested_articles:
            return 2 if article_match else 0
        return 1 if law_match else 0

    ordered = sorted(ranked, key=lambda item: (-priority(item), item.rank))
    return [
        RankedItem(item.document_index, item.score, rank)
        for rank, item in enumerate(ordered, start=1)
    ]


def result_payload(
    ranked: list[RankedItem],
    catalog: list[dict[str, Any]],
    top_k: int,
    bm25_by_index: dict[int, RankedItem] | None = None,
    e5_by_index: dict[int, RankedItem] | None = None,
    keep_duplicates: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen_fingerprints: set[str] = set()
    for item in ranked:
        chunk = catalog[item.document_index]
        fingerprint = chunk["content_fingerprint"]
        if not keep_duplicates and fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(fingerprint)
        bm25_item = (bm25_by_index or {}).get(item.document_index)
        e5_item = (e5_by_index or {}).get(item.document_index)
        results.append(
            {
                "rank": len(results) + 1,
                "score": item.score,
                "bm25_rank": bm25_item.rank if bm25_item else None,
                "bm25_score": bm25_item.score if bm25_item else None,
                "e5_rank": e5_item.rank if e5_item else None,
                "e5_score": e5_item.score if e5_item else None,
                **chunk,
            }
        )
        if len(results) >= top_k:
            break
    return results


def print_results(query: str, mode: str, results: list[dict[str, Any]]) -> None:
    print(f"\nQuestion : {query}")
    print(f"Mode : {mode} — {len(results)} résultat(s)\n")
    for result in results:
        pages = (
            str(result["page_start"])
            if result["page_start"] == result["page_end"]
            else f"{result['page_start']}-{result['page_end']}"
        )
        article = (
            f"Article {result['article_number']}"
            if result.get("article_number")
            else "Texte introductif"
        )
        print(
            f"{result['rank']}. {result['chunk_id']} — {article} — "
            f"page(s) {pages}"
        )
        print(f"   {result['title']}")
        if result.get("section_path"):
            print("   " + " > ".join(result["section_path"]))
        score_parts = [f"score={result['score']:.6f}"]
        if result.get("bm25_rank"):
            score_parts.append(
                f"BM25 #{result['bm25_rank']} ({result['bm25_score']:.4f})"
            )
        if result.get("e5_rank"):
            score_parts.append(f"E5 #{result['e5_rank']} ({result['e5_score']:.4f})")
        print("   " + " | ".join(score_parts))
        snippet = " ".join(result["text"].split())
        print(f"   {snippet[:320]}{'…' if len(snippet) > 320 else ''}\n")


def main() -> int:
    args = parse_args()
    if args.top_k < 1 or args.candidate_k < args.top_k:
        raise ValueError("--top-k doit être positif et <= --candidate-k.")
    if not 0.0 <= args.semantic_weight <= 1.0:
        raise ValueError("--semantic-weight doit être compris entre 0 et 1.")

    query = args.query or input("Question juridique : ").strip()
    if not query:
        raise ValueError("La question est vide.")

    index_dir = args.index_dir.resolve()
    manifest = load_json(index_dir / "index_manifest.json")
    catalog = load_catalog(index_dir / "chunk_catalog.jsonl")
    if len(catalog) != manifest["document_count"]:
        raise ValueError("Nombre de chunks incohérent dans le catalogue.")

    bm25_results: list[RankedItem] = []
    e5_results: list[RankedItem] = []
    bm25_index: dict[str, Any] | None = None
    e5_metadata: dict[str, Any] | None = None

    if args.mode in ("bm25", "hybrid"):
        if not manifest.get("bm25"):
            raise ValueError("L'index BM25 n'est pas présent dans le manifest.")
        bm25_index = load_bm25(index_dir / manifest["bm25"]["index_file"])
        validate_alignment(
            "BM25",
            bm25_index["chunk_ids"],
            catalog,
            bm25_index["corpus_sha256"],
            manifest["corpus_sha256"],
        )
        bm25_results = search_bm25(bm25_index, query, args.candidate_k)

    if args.mode in ("e5", "hybrid"):
        if not manifest.get("e5"):
            raise ValueError("L'index E5 n'est pas présent dans le manifest.")
        e5_metadata = load_json(index_dir / manifest["e5"]["metadata_file"])
        validate_alignment(
            "E5",
            e5_metadata["chunk_ids"],
            catalog,
            e5_metadata["corpus_sha256"],
            manifest["corpus_sha256"],
        )
        e5_results = search_e5(
            e5_metadata,
            index_dir / e5_metadata["embeddings_file"],
            query,
            args.candidate_k,
            args.model_cache,
            args.device,
        )

    if args.mode == "bm25":
        ranked = bm25_results
        bm25_map = {item.document_index: item for item in bm25_results}
        e5_map: dict[int, RankedItem] = {}
    elif args.mode == "e5":
        ranked = e5_results
        bm25_map = {}
        e5_map = {item.document_index: item for item in e5_results}
    else:
        ranked, bm25_map, e5_map = fuse_rrf(
            bm25_results, e5_results, args.semantic_weight
        )
        ranked = rerank_explicit_references(ranked, catalog, query)

    results = result_payload(
        ranked,
        catalog,
        args.top_k,
        bm25_map,
        e5_map,
        args.keep_duplicates,
    )
    if args.as_json:
        print(json.dumps({"query": query, "mode": args.mode, "results": results}, ensure_ascii=False, indent=2))
    else:
        print_results(query, args.mode, results)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        raise SystemExit(1)
