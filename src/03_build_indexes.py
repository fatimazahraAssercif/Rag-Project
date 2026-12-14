#!/usr/bin/env python3
"""Construit les index BM25 et E5 du corpus juridique segmenté.

Sorties :
    data/indexes/bm25_index.json.gz
    data/indexes/e5_embeddings.npy
    data/indexes/e5_metadata.json
    data/indexes/chunk_catalog.jsonl
    data/indexes/index_manifest.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from retrieval_common import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_INDEX_DIR,
    DEFAULT_MODEL_CACHE,
    atomic_write_text,
    compact_chunk_metadata,
    configure_model_cache,
    legal_tokenize,
    load_chunks,
    sha256_file,
)


DEFAULT_E5_MODEL = "intfloat/multilingual-e5-small"
BM25_K1 = 1.5
BM25_B = 0.75
E5_MAX_TOKENS = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construit les index BM25 et E5 à partir de chunks.jsonl."
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--model", default=DEFAULT_E5_MODEL)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", default=None,
        help="Périphérique Sentence Transformers, par exemple cpu, mps ou cuda.",
    )
    parser.add_argument("--skip-bm25", action="store_true")
    parser.add_argument("--skip-e5", action="store_true")
    return parser.parse_args()


def build_bm25_index(chunks: list[dict[str, Any]], corpus_sha256: str) -> dict[str, Any]:
    print("Construction de l’index BM25...")
    postings: dict[str, list[list[int]]] = defaultdict(list)
    document_lengths: list[int] = []

    for document_index, chunk in enumerate(chunks):
        tokens = legal_tokenize(chunk["retrieval_text"])
        frequencies = Counter(tokens)
        document_lengths.append(sum(frequencies.values()))
        for term, frequency in frequencies.items():
            postings[term].append([document_index, frequency])

    document_count = len(chunks)
    average_length = sum(document_lengths) / document_count
    terms: dict[str, dict[str, Any]] = {}
    for term, term_postings in postings.items():
        document_frequency = len(term_postings)
        inverse_document_frequency = math.log(
            1.0
            + (document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )
        terms[term] = {
            "idf": round(inverse_document_frequency, 10),
            "postings": term_postings,
        }

    return {
        "schema_version": "1.0",
        "algorithm": "BM25Okapi",
        "k1": BM25_K1,
        "b": BM25_B,
        "tokenizer": {
            "name": "legal_fr_v1",
            "lowercase": True,
            "accent_folding": True,
            "legal_number_normalization": True,
            "stemming": False,
            "stopword_removal": False,
        },
        "text_field": "retrieval_text",
        "corpus_sha256": corpus_sha256,
        "document_count": document_count,
        "average_document_length": average_length,
        "document_lengths": document_lengths,
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "terms": terms,
    }


def write_gzip_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


def load_e5_model(model_name: str, cache_dir: Path, device: str | None):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Sentence Transformers n'est pas installé. Exécutez : "
            "python -m pip install numpy sentence-transformers"
        ) from exc

    configure_model_cache(cache_dir)
    print(f"Chargement du modèle E5 : {model_name}")
    model = SentenceTransformer(
        model_name,
        device=device,
        cache_folder=str(cache_dir.resolve()),
    )
    model.max_seq_length = E5_MAX_TOKENS
    return model


def validate_e5_lengths(model: Any, texts: list[str], chunk_ids: list[str]) -> tuple[int, list[str]]:
    maximum = 0
    too_long: list[str] = []
    tokenizer = model.tokenizer
    for chunk_id, text in zip(chunk_ids, texts, strict=True):
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        length = len(encoded["input_ids"])
        maximum = max(maximum, length)
        if length > E5_MAX_TOKENS:
            too_long.append(f"{chunk_id} ({length})")
    return maximum, too_long


def build_e5_index(
    chunks: list[dict[str, Any]],
    corpus_sha256: str,
    output_dir: Path,
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    device: str | None,
) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy n'est pas installé.") from exc

    model = load_e5_model(model_name, cache_dir, device)
    passage_texts = [f"passage: {chunk['retrieval_text']}" for chunk in chunks]
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    print("Vérification des longueurs avec le tokenizer E5...")
    maximum_length, too_long = validate_e5_lengths(model, passage_texts, chunk_ids)
    if too_long:
        preview = ", ".join(too_long[:10])
        raise ValueError(
            "Des chunks dépassent réellement la limite E5 de 512 tokens : "
            f"{preview}. Réduisez --max-tokens lors du chunking."
        )

    print(
        f"Calcul des embeddings E5 ({len(passage_texts)} passages, "
        f"batch_size={batch_size})..."
    )
    embeddings = model.encode(
        passage_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32", copy=False)

    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Les embeddings E5 ne sont pas correctement normalisés.")

    embeddings_path = output_dir / "e5_embeddings.npy"
    temporary = embeddings_path.with_suffix(".npy.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, embeddings, allow_pickle=False)
    temporary.replace(embeddings_path)

    return {
        "schema_version": "1.0",
        "algorithm": "dense_cosine_exact",
        "model_name": model_name,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "normalized_embeddings": True,
        "max_sequence_length": E5_MAX_TOKENS,
        "maximum_observed_tokens": maximum_length,
        "text_field": "retrieval_text",
        "corpus_sha256": corpus_sha256,
        "document_count": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "dtype": str(embeddings.dtype),
        "chunk_ids": chunk_ids,
        "embeddings_file": embeddings_path.name,
    }


def write_catalog(path: Path, chunks: list[dict[str, Any]]) -> None:
    lines = [
        json.dumps(compact_chunk_metadata(chunk), ensure_ascii=False, separators=(",", ":"))
        for chunk in chunks
    ]
    atomic_write_text(path, "\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    if args.skip_bm25 and args.skip_e5:
        raise ValueError("Les options --skip-bm25 et --skip-e5 ne peuvent pas être combinées.")
    if args.batch_size < 1:
        raise ValueError("--batch-size doit être supérieur ou égal à 1.")

    chunks_path = args.chunks.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(chunks_path)
    corpus_sha256 = sha256_file(chunks_path)
    print(f"Corpus : {len(chunks)} chunks ({corpus_sha256[:12]}...)")

    write_catalog(output_dir / "chunk_catalog.jsonl", chunks)
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_chunks": str(chunks_path),
        "corpus_sha256": corpus_sha256,
        "document_count": len(chunks),
        "bm25": None,
        "e5": None,
    }

    if not args.skip_bm25:
        bm25_index = build_bm25_index(chunks, corpus_sha256)
        bm25_path = output_dir / "bm25_index.json.gz"
        write_gzip_json(bm25_path, bm25_index)
        manifest["bm25"] = {
            "index_file": bm25_path.name,
            "k1": BM25_K1,
            "b": BM25_B,
            "term_count": len(bm25_index["terms"]),
        }
        print(f"BM25 créé : {bm25_path}")

    if not args.skip_e5:
        e5_metadata = build_e5_index(
            chunks,
            corpus_sha256,
            output_dir,
            args.model,
            args.model_cache,
            args.batch_size,
            args.device,
        )
        e5_metadata_path = output_dir / "e5_metadata.json"
        atomic_write_text(
            e5_metadata_path,
            json.dumps(e5_metadata, ensure_ascii=False, indent=2) + "\n",
        )
        manifest["e5"] = {
            "metadata_file": e5_metadata_path.name,
            "embeddings_file": e5_metadata["embeddings_file"],
            "model_name": e5_metadata["model_name"],
            "embedding_dimension": e5_metadata["embedding_dimension"],
        }
        print(f"E5 créé : {output_dir / e5_metadata['embeddings_file']}")

    atomic_write_text(
        output_dir / "index_manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    print(f"Manifest : {output_dir / 'index_manifest.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        raise SystemExit(1)
