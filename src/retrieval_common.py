"""Fonctions partagées par l'indexation et la recherche juridique."""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "indexes"
DEFAULT_MODEL_CACHE = PROJECT_ROOT / ".cache" / "huggingface"

LEGAL_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
WHITESPACE_RE = re.compile(r"\s+")
ARTICLE_HEADING_RE = re.compile(r"^article\s+\d+(?:[.\-]\d+|\s+(?:bis|ter|quater))?\s*", re.I)


def configure_model_cache(cache_dir: Path = DEFAULT_MODEL_CACHE) -> Path:
    """Place le cache Hugging Face dans le projet s'il n'est pas configuré."""
    cache_dir = cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return cache_dir


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de chunks introuvable : {path}")

    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: JSON invalide : {exc}") from exc
            for required in ("chunk_id", "doc_id", "text", "retrieval_text"):
                if required not in chunk:
                    raise ValueError(
                        f"{path}:{line_number}: champ obligatoire absent : {required}"
                    )
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"Aucun chunk dans {path}")
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Des chunk_id sont dupliqués dans chunks.jsonl.")
    return chunks


def fold_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def normalize_legal_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "'").replace("`", "'")
    for dash in "‐‑‒–—−":
        text = text.replace(dash, "-")
    # Les textes OCR utilisent indifféremment 78.1 et 78-1.
    text = re.sub(r"(?<=\d)\.(?=\d)", "-", text)
    return fold_accents(text)


def legal_tokenize(text: str) -> list[str]:
    """Tokenisation légère, déterministe et adaptée aux références juridiques."""
    normalized = normalize_legal_text(text)
    tokens: list[str] = []
    for token in LEGAL_TOKEN_RE.findall(normalized):
        if len(token) == 1 and not token.isdigit():
            continue
        tokens.append(token)
        # Rend « 15-95 » également accessible par « 15 95 », sans perdre la
        # référence complète utile aux requêtes de numéros de lois/articles.
        if "-" in token:
            parts = [part for part in token.split("-") if part]
            if len(parts) > 1 and all(part.isdigit() for part in parts):
                tokens.extend(parts)
    return tokens


def normalized_content_fingerprint(text: str) -> str:
    normalized = normalize_legal_text(text)
    normalized = ARTICLE_HEADING_RE.sub("", normalized, count=1)
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def compact_chunk_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": chunk["chunk_id"],
        "doc_id": chunk["doc_id"],
        "title": chunk.get("title"),
        "law_number": chunk.get("law_number"),
        "legal_domain": chunk.get("legal_domain"),
        "chunk_type": chunk.get("chunk_type"),
        "article_number": chunk.get("article_number"),
        "part_index": chunk.get("part_index"),
        "part_count": chunk.get("part_count"),
        "page_start": chunk.get("page_start"),
        "page_end": chunk.get("page_end"),
        "section_path": chunk.get("section_path") or [],
        "article_status": chunk.get("article_status"),
        "text": chunk["text"],
        "content_fingerprint": normalized_content_fingerprint(chunk["text"]),
    }


def batched(values: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), batch_size):
        yield values[start:start + batch_size]
