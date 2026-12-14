#!/usr/bin/env python3
"""Segmentation juridique structurée du corpus D01-D08.

Le script lit les textes nettoyés produits par ``01_extract_clean.py`` et
génère des passages adaptés à la recherche d'information juridique.

Stratégie :
    1. une frontière d'article reste toujours prioritaire ;
    2. les vrais articles sont distingués des références présentes dans les
       notes grâce à l'ordre juridique attendu de chaque document ;
    3. un article court reste entier ;
    4. un article long est découpé récursivement par paragraphes, phrases,
       puis groupes de mots en dernier recours ;
    5. les titres hiérarchiques et les pages PDF sont conservés en métadonnées.

Sorties :
    data/chunks/chunks.jsonl
    data/chunks/_chunk_recap.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "chunks"
EXPECTED_DOC_IDS = tuple(f"D{i:02d}" for i in range(1, 9))

# Les plages proviennent des documents vérifiés lors de l'extraction. Elles
# servent à ne pas confondre un article de la loi avec un article cité dans
# une note de bas de page ou dans un décret d'application reproduit en note.
@dataclass(frozen=True)
class DocumentConfig:
    first_article: int
    last_article: int
    excluded_pages: frozenset[int] = frozenset()
    keep_preamble: bool = True


DOCUMENT_CONFIGS: dict[str, DocumentConfig] = {
    "D01": DocumentConfig(1, 798, keep_preamble=False),
    "D02": DocumentConfig(1, 454),
    # Page 1 : titre, référence de promulgation et sommaire. Les références
    # documentaires utiles sont déjà présentes dans metadata.json.
    "D03": DocumentConfig(1, 131, frozenset({1}), keep_preamble=False),
    "D04": DocumentConfig(545, 794, keep_preamble=False),
    # Pages de couverture et tables des matières non indexables.
    "D05": DocumentConfig(1, 111, frozenset({1, 56})),
    "D06": DocumentConfig(1, 206, frozenset({1, 2, 77, 78})),
    "D07": DocumentConfig(1, 6),
    "D08": DocumentConfig(1, 27, frozenset({1})),
}

PAGE_MARKER_RE = re.compile(r"^\[\[PAGE\s+(\d+)\]\]$")
ARTICLE_PREFIX_RE = re.compile(r"^\s*Article\s+(.+?)\s*$", re.IGNORECASE)
PREMIER_RE = re.compile(r"^(?:premier|1\s*er)\b(?P<rest>.*)$", re.IGNORECASE)
NUMERIC_ARTICLE_RE = re.compile(
    r"^(?P<base>\d+)"
    r"(?:\s*(?P<separator>[.\-])\s*(?P<subdigits>\d+)"
    r"|\s*(?P<word>bis|ter|quater)(?P<word_note>\d+)?)?"
    r"(?P<rest>.*)$",
    re.IGNORECASE,
)
OCR_FINAL_ONE_RE = re.compile(
    r"^(?P<prefix>\d+)[lI](?P<rest>\s*(?::|\(|\[|$).*)$"
)
HEADING_RE = re.compile(
    r"^(?P<level>"
    r"LIVRE|Livre|PARTIE|Partie|TITRE|Titre|CHAPITRE|Chapitre|"
    r"SECTION|Section|SOUS[- ]SECTION|Sous[- ]section"
    r")\s+"
    r"(?P<number>(?i:premier|première|unique)|[IVXLCDM]+|\d+(?:er|re|e|ème)?)\b"
    r"(?P<rest>.*)$"
)
TOKEN_RE = re.compile(r"\w+(?:['’\-]\w+)*|[^\w\s]", re.UNICODE)
SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒ])"
)
MULTISPACE_RE = re.compile(r"[ \t]+")
STANDALONE_NUMERIC_ARTIFACT_RE = re.compile(r"^\d{6,}$")
ABROGATION_RE = re.compile(
    r"(?P<evidence>Les dispositions\s+(?:de\s+l['’]|des\s+)articles?\s+"
    r"(?P<references>[^.;]{1,220}?)\s+ont été abrogées[^.]{0,500}\.)",
    re.IGNORECASE,
)

HIERARCHY_ORDER = ("livre", "partie", "titre", "chapitre", "section", "sous_section")
LEVEL_MAP = {
    "livre": "livre",
    "partie": "partie",
    "titre": "titre",
    "chapitre": "chapitre",
    "section": "section",
    "sous-section": "sous_section",
    "sous section": "sous_section",
}


@dataclass
class LineRecord:
    index: int
    source_line: int
    page: int
    text: str


@dataclass
class ArticleCandidate:
    record_index: int
    source_line: int
    page: int
    raw_line: str
    base: int | None
    separator: str | None = None
    subdigits: str | None = None
    word_suffix: str | None = None
    attached_word_note: str | None = None
    trailing_content: str = ""
    is_premier: bool = False
    ocr_digit_normalized: bool = False


@dataclass
class AcceptedArticle:
    candidate: ArticleCandidate
    number: str
    is_inserted: bool
    normalized_from_note_glue: bool = False
    hierarchy: dict[str, str] = field(default_factory=dict)


@dataclass
class Heading:
    start_index: int
    end_index: int
    level: str
    text: str


@dataclass
class TextUnit:
    text: str
    page_start: int
    page_end: int
    token_count: int


@dataclass
class ChunkPart:
    text: str
    page_start: int
    page_end: int
    token_count: int
    overlap_token_count: int = 0


@dataclass
class DocumentResult:
    doc_id: str
    chunks: list[dict[str, Any]]
    main_articles: int
    inserted_articles: int
    split_articles: int
    preamble_chunks: int
    normalized_headings: int
    ignored_article_candidates: int
    numeric_artifacts_removed: int
    abrogated_empty_articles: int
    warnings: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segmente les TXT juridiques D01-D08 en chunks structurés."
    )
    parser.add_argument(
        "--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
        help=f"Dossier des TXT nettoyés (défaut: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
        help=f"Dossier contenant les metadata.json (défaut: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Dossier de sortie (défaut: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=250,
        help=(
            "Taille maximale estimée du texte d'un chunk "
            "(défaut: 250, calibré pour multilingual-e5)"
        ),
    )
    parser.add_argument(
        "--overlap-tokens", type=int, default=35,
        help="Chevauchement maximal entre parties d'un même article (défaut: 35)",
    )
    parser.add_argument(
        "--only", nargs="*", default=[], metavar="DOC_ID",
        help="Ne traite que les documents indiqués, par exemple D03 D05",
    )
    return parser.parse_args()


def normalize_inline(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return MULTISPACE_RE.sub(" ", text).strip()


def normalize_heading_text(text: str) -> str:
    """Nettoie seulement les bruits vérifiés dans les titres structurels."""
    text = normalize_inline(text)
    text = re.sub(r"(?<=[^\W\d_])\d{1,3}\b", "", text)
    text = re.sub(r"\bAPPLICAT1ON\b", "APPLICATION", text, flags=re.IGNORECASE)
    return text


def estimate_tokens(text: str) -> int:
    """Estimation conservatrice indépendante du futur modèle E5."""
    return len(TOKEN_RE.findall(text))


def read_records(
    path: Path, excluded_pages: frozenset[int]
) -> tuple[list[LineRecord], int]:
    if not path.is_file():
        raise FileNotFoundError(f"TXT nettoyé introuvable : {path}")

    records: list[LineRecord] = []
    numeric_artifacts_removed = 0
    current_page: int | None = None
    for source_line, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        marker = PAGE_MARKER_RE.fullmatch(raw_line.strip())
        if marker:
            current_page = int(marker.group(1))
            continue
        if current_page is None:
            raise ValueError(
                f"{path.name}:{source_line}: texte rencontré avant le premier marqueur [[PAGE n]]."
            )
        if current_page in excluded_pages:
            continue
        if STANDALONE_NUMERIC_ARTIFACT_RE.fullmatch(raw_line.strip()):
            numeric_artifacts_removed += 1
            continue
        records.append(
            LineRecord(
                index=len(records),
                source_line=source_line,
                page=current_page,
                text=raw_line.rstrip(),
            )
        )
    return records, numeric_artifacts_removed


def split_label_and_content(rest: str) -> str:
    rest = rest.strip()
    if rest.startswith(":"):
        rest = rest[1:].strip()
    return rest


def parse_article_candidate(record: LineRecord) -> ArticleCandidate | None:
    prefix = ARTICLE_PREFIX_RE.fullmatch(record.text)
    if not prefix:
        return None

    body = prefix.group(1).strip()
    premier = PREMIER_RE.fullmatch(body)
    if premier:
        return ArticleCandidate(
            record_index=record.index,
            source_line=record.source_line,
            page=record.page,
            raw_line=record.text.strip(),
            base=1,
            trailing_content=split_label_and_content(premier.group("rest")),
            is_premier=True,
        )

    # Anomalie OCR vérifiée dans D06 : « Article 3l » au lieu de
    # « Article 31 ». La correction reste limitée à la dernière position
    # d'un numéro d'article et ne touche pas au TXT source.
    ocr_final_one = OCR_FINAL_ONE_RE.fullmatch(body)
    if ocr_final_one:
        normalized_number = int(ocr_final_one.group("prefix") + "1")
        rest = ocr_final_one.group("rest") or ""
        return ArticleCandidate(
            record_index=record.index,
            source_line=record.source_line,
            page=record.page,
            raw_line=record.text.strip(),
            base=normalized_number,
            trailing_content=split_label_and_content(rest),
            ocr_digit_normalized=True,
        )

    numeric = NUMERIC_ARTICLE_RE.fullmatch(body)
    if not numeric:
        return None

    rest = numeric.group("rest") or ""
    # Une ligne telle que « Article 3 de la loi... » est une référence, pas
    # un en-tête. Les vrais en-têtes n'ont après le numéro que rien, deux-
    # points, ou un commentaire entre parenthèses/crochets.
    stripped_rest = rest.strip()
    if stripped_rest and not stripped_rest.startswith((":", "(", "[")):
        return None

    return ArticleCandidate(
        record_index=record.index,
        source_line=record.source_line,
        page=record.page,
        raw_line=record.text.strip(),
        base=int(numeric.group("base")),
        separator=numeric.group("separator"),
        subdigits=numeric.group("subdigits"),
        word_suffix=(numeric.group("word") or "").lower() or None,
        attached_word_note=numeric.group("word_note"),
        trailing_content=split_label_and_content(rest),
    )


def match_main_article(candidate: ArticleCandidate, expected: int) -> tuple[bool, bool]:
    if candidate.separator or candidate.word_suffix:
        return False, False
    if candidate.base != expected and candidate.is_premier:
        return False, False
    if candidate.is_premier:
        return expected == 1, False
    if candidate.base is None:
        return False, False

    raw = str(candidate.base)
    wanted = str(expected)
    if raw == wanted:
        return True, candidate.ocr_digit_normalized
    if raw.startswith(wanted):
        attached = raw[len(wanted):]
        if 1 <= len(attached) <= 3 and not attached.startswith("0"):
            return True, True
    return False, False


def match_inserted_article(
    candidate: ArticleCandidate,
    last_main: int | None,
    next_numeric_suffix: dict[tuple[int, str], int],
) -> tuple[str | None, bool]:
    if last_main is None or candidate.base != last_main:
        return None, False

    if candidate.word_suffix:
        label = f"{last_main} {candidate.word_suffix}"
        return label, bool(candidate.attached_word_note)

    if candidate.separator and candidate.subdigits:
        key = (last_main, candidate.separator)
        expected_suffix = next_numeric_suffix.get(key, 1)
        expected_text = str(expected_suffix)
        raw = candidate.subdigits
        if raw == expected_text:
            next_numeric_suffix[key] = expected_suffix + 1
            return f"{last_main}{candidate.separator}{expected_suffix}", False
        if raw.startswith(expected_text):
            attached = raw[len(expected_text):]
            if 1 <= len(attached) <= 3 and not attached.startswith("0"):
                next_numeric_suffix[key] = expected_suffix + 1
                return f"{last_main}{candidate.separator}{expected_suffix}", True
    return None, False


def select_true_articles(
    records: Sequence[LineRecord], config: DocumentConfig, doc_id: str
) -> tuple[list[AcceptedArticle], int]:
    candidates = [
        candidate
        for record in records
        if (candidate := parse_article_candidate(record)) is not None
    ]

    accepted: list[AcceptedArticle] = []
    expected = config.first_article
    last_main: int | None = None
    next_numeric_suffix: dict[tuple[int, str], int] = {}

    for candidate in candidates:
        is_main, normalized = match_main_article(candidate, expected)
        if is_main:
            accepted.append(
                AcceptedArticle(
                    candidate=candidate,
                    number=str(expected),
                    is_inserted=False,
                    normalized_from_note_glue=normalized,
                )
            )
            last_main = expected
            expected += 1
            continue

        inserted_label, inserted_normalized = match_inserted_article(
            candidate, last_main, next_numeric_suffix
        )
        if inserted_label:
            # Empêche un même article « bis » cité une seconde fois dans une
            # note d'être pris pour une nouvelle disposition.
            if not any(article.number == inserted_label for article in accepted):
                accepted.append(
                    AcceptedArticle(
                        candidate=candidate,
                        number=inserted_label,
                        is_inserted=True,
                        normalized_from_note_glue=inserted_normalized,
                    )
                )

    if expected <= config.last_article:
        missing = list(range(expected, config.last_article + 1))
        preview = ", ".join(str(number) for number in missing[:12])
        suffix = "..." if len(missing) > 12 else ""
        raise ValueError(
            f"{doc_id}: séquence principale incomplète; article(s) non détecté(s) : "
            f"{preview}{suffix}"
        )

    main_articles = [article for article in accepted if not article.is_inserted]
    expected_count = config.last_article - config.first_article + 1
    if len(main_articles) != expected_count:
        raise ValueError(
            f"{doc_id}: {len(main_articles)} articles principaux détectés, "
            f"{expected_count} attendus."
        )

    ignored = len(candidates) - len(accepted)
    return accepted, ignored


def canonical_level(raw_level: str) -> str:
    folded = raw_level.casefold().replace("‐", "-").replace("‑", "-")
    return LEVEL_MAP[folded]


def heading_needs_continuation(text: str) -> bool:
    normalized = normalize_inline(text).upper()
    return bool(
        re.search(
            r"(?:\bDE|\bDU|\bDES|\bDE LA|\bDE L['’]|\bET|\bAUX|\bAU|\bEN|\bLA|\bLE|\bLES)$",
            normalized,
        )
    )


def detect_headings(
    records: Sequence[LineRecord], accepted_positions: set[int]
) -> tuple[list[Heading], set[int]]:
    headings: list[Heading] = []
    consumed: set[int] = set()
    i = 0
    while i < len(records):
        record = records[i]
        if record.index in accepted_positions or "....." in record.text:
            i += 1
            continue
        match = HEADING_RE.fullmatch(record.text.strip())
        if not match:
            i += 1
            continue

        parts = [normalize_heading_text(record.text)]
        end = i
        # Les titres PDF sont parfois répartis sur deux ou trois lignes.
        j = i + 1
        nonempty_continuations = 0
        while j < len(records) and nonempty_continuations < 6:
            following = records[j]
            if not following.text.strip():
                next_nonempty = j + 1
                while next_nonempty < len(records) and not records[next_nonempty].text.strip():
                    next_nonempty += 1
                if next_nonempty < len(records):
                    continuation = records[next_nonempty]
                    starts_lowercase = bool(
                        re.match(r"^[a-zàâäçéèêëîïôöùûüÿœæ]", continuation.text.strip())
                    )
                    if heading_needs_continuation(" ".join(parts)) or starts_lowercase:
                        j = next_nonempty
                        continue
                break
            if following.index in accepted_positions:
                break
            if HEADING_RE.fullmatch(following.text.strip()):
                break
            if parse_article_candidate(following):
                break
            parts.append(normalize_heading_text(following.text))
            end = j
            nonempty_continuations += 1
            j += 1

        heading = Heading(
            start_index=record.index,
            end_index=records[end].index,
            level=canonical_level(match.group("level")),
            text=normalize_heading_text(" ".join(parts)),
        )
        headings.append(heading)
        consumed.update(range(heading.start_index, heading.end_index + 1))
        i = end + 1
    return headings, consumed


def assign_hierarchies(articles: list[AcceptedArticle], headings: Sequence[Heading]) -> None:
    hierarchy: dict[str, str] = {}
    heading_index = 0
    for article in articles:
        position = article.candidate.record_index
        while heading_index < len(headings) and headings[heading_index].start_index < position:
            heading = headings[heading_index]
            level = heading.level
            hierarchy[level] = heading.text
            level_position = HIERARCHY_ORDER.index(level)
            for lower_level in HIERARCHY_ORDER[level_position + 1:]:
                hierarchy.pop(lower_level, None)
            heading_index += 1
        article.hierarchy = dict(hierarchy)


def records_to_units(records: Sequence[LineRecord]) -> list[TextUnit]:
    paragraphs: list[TextUnit] = []
    current_lines: list[str] = []
    current_pages: list[int] = []

    def flush() -> None:
        if not current_lines:
            return
        text = normalize_inline(" ".join(line for line in current_lines if line.strip()))
        if text:
            paragraphs.append(
                TextUnit(
                    text=text,
                    page_start=min(current_pages),
                    page_end=max(current_pages),
                    token_count=estimate_tokens(text),
                )
            )
        current_lines.clear()
        current_pages.clear()

    for record in records:
        if not record.text.strip():
            flush()
            continue
        current_lines.append(record.text.strip())
        current_pages.append(record.page)
    flush()
    return paragraphs


def expand_article_references(raw_references: str) -> set[str]:
    references: set[str] = set()
    consumed_spans: list[tuple[int, int]] = []
    for match in re.finditer(r"(\d+)\s+(?:à|au)\s+(\d+)", raw_references):
        start, end = int(match.group(1)), int(match.group(2))
        if start <= end and end - start <= 100:
            references.update(str(number) for number in range(start, end + 1))
            consumed_spans.append(match.span())

    remainder = raw_references
    for start, end in reversed(consumed_spans):
        remainder = remainder[:start] + " " + remainder[end:]
    references.update(re.findall(r"\b\d+\b", remainder))
    return references


def extract_abrogation_evidence(records: Sequence[LineRecord]) -> dict[str, TextUnit]:
    evidence_by_article: dict[str, TextUnit] = {}
    for unit in records_to_units(records):
        for match in ABROGATION_RE.finditer(unit.text):
            evidence_tail = unit.text[match.start("evidence"):]
            next_note = re.search(
                r"\s+\d{1,3}\s*-\s*(?=[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŒ])",
                evidence_tail,
            )
            if next_note:
                evidence_tail = evidence_tail[:next_note.start()]
            evidence = normalize_inline(evidence_tail)
            for article_number in expand_article_references(match.group("references")):
                evidence_by_article.setdefault(
                    article_number,
                    TextUnit(
                        text=evidence,
                        page_start=unit.page_start,
                        page_end=unit.page_end,
                        token_count=estimate_tokens(evidence),
                    ),
                )
    return evidence_by_article


def split_text_by_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    pieces: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and estimate_tokens(candidate) > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def recursively_split_unit(unit: TextUnit, max_tokens: int) -> list[TextUnit]:
    if unit.token_count <= max_tokens:
        return [unit]

    sentences = [part.strip() for part in SENTENCE_BOUNDARY_RE.split(unit.text) if part.strip()]
    if len(sentences) == 1:
        sentences = split_text_by_words(unit.text, max_tokens)

    result: list[TextUnit] = []
    current: list[str] = []
    for sentence in sentences:
        if estimate_tokens(sentence) > max_tokens:
            if current:
                text = " ".join(current)
                result.append(TextUnit(text, unit.page_start, unit.page_end, estimate_tokens(text)))
                current = []
            for piece in split_text_by_words(sentence, max_tokens):
                result.append(
                    TextUnit(piece, unit.page_start, unit.page_end, estimate_tokens(piece))
                )
            continue

        candidate = " ".join([*current, sentence])
        if current and estimate_tokens(candidate) > max_tokens:
            text = " ".join(current)
            result.append(TextUnit(text, unit.page_start, unit.page_end, estimate_tokens(text)))
            current = [sentence]
        else:
            current.append(sentence)
    if current:
        text = " ".join(current)
        result.append(TextUnit(text, unit.page_start, unit.page_end, estimate_tokens(text)))
    return result


def pack_units(
    units: Sequence[TextUnit], max_tokens: int, overlap_tokens: int
) -> list[ChunkPart]:
    atomic_units: list[TextUnit] = []
    for unit in units:
        atomic_units.extend(recursively_split_unit(unit, max_tokens))

    if not atomic_units:
        return []

    packed: list[tuple[list[TextUnit], int]] = []
    current: list[TextUnit] = []
    current_count = 0
    current_overlap = 0

    for unit in atomic_units:
        if current and current_count + unit.token_count > max_tokens:
            packed.append((list(current), current_overlap))

            overlap: list[TextUnit] = []
            overlap_count = 0
            for previous in reversed(current):
                if overlap_count + previous.token_count > overlap_tokens:
                    break
                overlap.insert(0, previous)
                overlap_count += previous.token_count
            while overlap and overlap_count + unit.token_count > max_tokens:
                removed = overlap.pop(0)
                overlap_count -= removed.token_count

            current = overlap
            current_count = overlap_count
            current_overlap = overlap_count

        current.append(unit)
        current_count += unit.token_count

    if current:
        packed.append((list(current), current_overlap))

    parts: list[ChunkPart] = []
    for packed_units, overlap_count in packed:
        text = "\n\n".join(unit.text for unit in packed_units)
        parts.append(
            ChunkPart(
                text=text,
                page_start=min(unit.page_start for unit in packed_units),
                page_end=max(unit.page_end for unit in packed_units),
                token_count=estimate_tokens(text),
                overlap_token_count=overlap_count,
            )
        )
    return parts


def find_metadata(raw_dir: Path, doc_id: str) -> dict[str, Any]:
    candidates: list[Path] = []
    for path in raw_dir.rglob("metadata.json"):
        if path.parent.name.upper().startswith(f"{doc_id}_"):
            candidates.append(path)
    if len(candidates) != 1:
        found = ", ".join(str(path) for path in candidates) or "aucun"
        raise FileNotFoundError(
            f"{doc_id}: un seul metadata.json attendu; trouvé(s) : {found}"
        )
    metadata = json.loads(candidates[0].read_text(encoding="utf-8"))
    if metadata.get("document_id") != doc_id:
        raise ValueError(f"{candidates[0]}: document_id incohérent.")
    return metadata


def effective_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    target = metadata.get("target_text")
    if isinstance(target, dict):
        return {
            "title": target.get("title") or metadata.get("title"),
            "document_type": target.get("document_type") or metadata.get("document_type"),
            "law_number": target.get("law_number") or metadata.get("law_number"),
            "source_title": metadata.get("title"),
            "source_law_number": metadata.get("law_number"),
        }
    return {
        "title": metadata.get("title"),
        "document_type": metadata.get("document_type"),
        "law_number": metadata.get("law_number"),
        "source_title": metadata.get("title"),
        "source_law_number": metadata.get("law_number"),
    }


def article_id_fragment(article_number: str) -> str:
    match = re.match(r"^(\d+)(.*)$", article_number)
    if not match:
        return re.sub(r"\W+", "_", article_number.upper()).strip("_")
    base = f"{int(match.group(1)):04d}"
    suffix = re.sub(r"[^A-Z0-9]+", "_", match.group(2).upper()).strip("_")
    return f"{base}_{suffix}" if suffix else base


def section_path(hierarchy: dict[str, str]) -> list[str]:
    return [hierarchy[level] for level in HIERARCHY_ORDER if level in hierarchy]


def build_retrieval_text(
    title: str | None,
    law_number: str | None,
    path: Sequence[str],
    article_heading: str | None,
    body: str,
) -> str:
    context: list[str] = []
    if title:
        context.append(title)
    elif law_number:
        context.append(f"Loi n° {law_number}")
    context.extend(path)
    if article_heading:
        context.append(article_heading)
    if body:
        context.append(body)
    return "\n".join(context)


def make_common_fields(
    doc_id: str, metadata: dict[str, Any], effective: dict[str, Any]
) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": effective["title"],
        "document_type": effective["document_type"],
        "law_number": effective["law_number"],
        "jurisdiction": metadata.get("jurisdiction"),
        "language": metadata.get("language"),
        "legal_domain": metadata.get("legal_domain"),
        "source_title": effective["source_title"],
        "source_law_number": effective["source_law_number"],
        "source_txt": f"data/processed/{doc_id}.txt",
    }


def chunk_preamble(
    doc_id: str,
    records: Sequence[LineRecord],
    first_article_position: int,
    consumed_heading_indices: set[int],
    common: dict[str, Any],
    max_tokens: int,
    overlap_tokens: int,
) -> list[dict[str, Any]]:
    preamble_records = [
        record
        for record in records
        if record.index < first_article_position
        and record.index not in consumed_heading_indices
    ]
    units = records_to_units(preamble_records)
    if sum(len(unit.text) for unit in units) < 80:
        return []
    parts = pack_units(units, max_tokens, overlap_tokens)
    chunks: list[dict[str, Any]] = []
    for part_number, part in enumerate(parts, start=1):
        text = part.text
        retrieval_text = build_retrieval_text(
            common["title"], common["law_number"], [], "Texte introductif", text
        )
        chunks.append(
            {
                "chunk_id": f"{doc_id}_PREAMBLE_{part_number:02d}",
                **common,
                "chunk_type": "preamble",
                "article_number": None,
                "article_heading": None,
                "source_article_heading": None,
                "article_status": None,
                "status_evidence": None,
                "part_index": part_number,
                "part_count": len(parts),
                "is_split": len(parts) > 1,
                "page_start": part.page_start,
                "page_end": part.page_end,
                "hierarchy": {},
                "section_path": [],
                "text": text,
                "retrieval_text": retrieval_text,
                "character_count": len(text),
                "token_count_estimate": estimate_tokens(retrieval_text),
                "body_token_count_estimate": part.token_count,
                "overlap_token_count": part.overlap_token_count,
            }
        )
    return chunks


def process_document(
    doc_id: str,
    input_dir: Path,
    raw_dir: Path,
    max_tokens: int,
    overlap_tokens: int,
) -> DocumentResult:
    config = DOCUMENT_CONFIGS[doc_id]
    path = input_dir / f"{doc_id}.txt"
    records, numeric_artifacts_removed = read_records(path, config.excluded_pages)
    metadata = find_metadata(raw_dir, doc_id)
    effective = effective_metadata(metadata)
    common = make_common_fields(doc_id, metadata, effective)

    articles, ignored_candidates = select_true_articles(records, config, doc_id)
    accepted_positions = {article.candidate.record_index for article in articles}
    headings, heading_indices = detect_headings(records, accepted_positions)
    assign_hierarchies(articles, headings)
    abrogation_evidence = extract_abrogation_evidence(records)

    chunks: list[dict[str, Any]] = []
    if config.keep_preamble:
        chunks.extend(
            chunk_preamble(
                doc_id,
                records,
                articles[0].candidate.record_index,
                heading_indices,
                common,
                max_tokens,
                overlap_tokens,
            )
        )

    split_articles = 0
    normalized_headings = 0
    abrogated_empty_articles = 0
    for article_index, article in enumerate(articles):
        start = article.candidate.record_index + 1
        end = (
            articles[article_index + 1].candidate.record_index
            if article_index + 1 < len(articles)
            else len(records)
        )
        body_records = [
            record
            for record in records[start:end]
            if record.index not in heading_indices
        ]

        if article.candidate.trailing_content:
            body_records.insert(
                0,
                LineRecord(
                    index=-1,
                    source_line=article.candidate.source_line,
                    page=article.candidate.page,
                    text=article.candidate.trailing_content,
                ),
            )

        units = records_to_units(body_records)
        article_status: str | None = None
        status_evidence: str | None = None
        if not units and article.number in abrogation_evidence:
            evidence_unit = abrogation_evidence[article.number]
            units = [evidence_unit]
            article_status = "abrogated"
            status_evidence = evidence_unit.text
            abrogated_empty_articles += 1
        parts = pack_units(units, max_tokens, overlap_tokens)
        if not parts:
            parts = [
                ChunkPart(
                    text="",
                    page_start=article.candidate.page,
                    page_end=article.candidate.page,
                    token_count=0,
                )
            ]
        if len(parts) > 1:
            split_articles += 1
        if article.normalized_from_note_glue:
            normalized_headings += 1

        normalized_heading = f"Article {article.number}"
        path_items = section_path(article.hierarchy)
        id_fragment = article_id_fragment(article.number)
        for part_number, part in enumerate(parts, start=1):
            chunk_id = f"{doc_id}_ART_{id_fragment}"
            if len(parts) > 1:
                chunk_id += f"_P{part_number:02d}"
            text = normalized_heading
            if part.text:
                text += f"\n{part.text}"
            retrieval_text = build_retrieval_text(
                common["title"],
                common["law_number"],
                path_items,
                normalized_heading,
                part.text,
            )
            page_start = min(article.candidate.page, part.page_start) if part_number == 1 else part.page_start
            page_end = max(article.candidate.page, part.page_end) if part_number == 1 else part.page_end
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    **common,
                    "chunk_type": "article",
                    "article_number": article.number,
                    "article_heading": normalized_heading,
                    "source_article_heading": article.candidate.raw_line,
                    "is_inserted_article": article.is_inserted,
                    "heading_note_number_removed": article.normalized_from_note_glue,
                    "article_status": article_status,
                    "status_evidence": status_evidence,
                    "part_index": part_number,
                    "part_count": len(parts),
                    "is_split": len(parts) > 1,
                    "page_start": page_start,
                    "page_end": page_end,
                    "hierarchy": article.hierarchy,
                    "section_path": path_items,
                    "text": text,
                    "retrieval_text": retrieval_text,
                    "character_count": len(text),
                    "token_count_estimate": estimate_tokens(retrieval_text),
                    "body_token_count_estimate": part.token_count,
                    "overlap_token_count": part.overlap_token_count,
                }
            )

    warnings: list[str] = []
    if config.excluded_pages:
        pages = ", ".join(str(page) for page in sorted(config.excluded_pages))
        warnings.append(f"Pages non indexables exclues : {pages}.")
    if normalized_headings:
        warnings.append(
            f"{normalized_headings} en-tête(s) avec appel de note collé normalisé(s)."
        )
    if ignored_candidates:
        warnings.append(
            f"{ignored_candidates} faux en-tête(s) 'Article' de notes/références ignoré(s)."
        )
    if numeric_artifacts_removed:
        warnings.append(
            f"{numeric_artifacts_removed} artefact(s) numérique(s) isolé(s) exclu(s)."
        )
    if abrogated_empty_articles:
        warnings.append(
            f"{abrogated_empty_articles} article(s) vide(s) identifié(s) comme abrogé(s) "
            "et enrichi(s) par leur note source."
        )

    return DocumentResult(
        doc_id=doc_id,
        chunks=chunks,
        main_articles=config.last_article - config.first_article + 1,
        inserted_articles=sum(article.is_inserted for article in articles),
        split_articles=split_articles,
        preamble_chunks=sum(chunk["chunk_type"] == "preamble" for chunk in chunks),
        normalized_headings=normalized_headings,
        ignored_article_candidates=ignored_candidates,
        numeric_artifacts_removed=numeric_artifacts_removed,
        abrogated_empty_articles=abrogated_empty_articles,
        warnings=warnings,
    )


def validate_chunks(results: Sequence[DocumentResult], max_tokens: int) -> None:
    all_chunks = [chunk for result in results for chunk in result.chunks]
    ids = [chunk["chunk_id"] for chunk in all_chunks]
    duplicates = sorted({chunk_id for chunk_id in ids if ids.count(chunk_id) > 1})
    if duplicates:
        raise ValueError(f"chunk_id dupliqués : {', '.join(duplicates[:10])}")

    for chunk in all_chunks:
        if not chunk["text"].strip():
            raise ValueError(f"Chunk vide : {chunk['chunk_id']}")
        if chunk["page_start"] > chunk["page_end"]:
            raise ValueError(f"Pages inversées : {chunk['chunk_id']}")
        if chunk["body_token_count_estimate"] > max_tokens:
            raise ValueError(
                f"{chunk['chunk_id']}: corps supérieur à {max_tokens} tokens estimés."
            )


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, results: Sequence[DocumentResult]) -> None:
    lines = [
        json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))
        for result in results
        for chunk in result.chunks
    ]
    atomic_write_text(path, "\n".join(lines) + "\n")


def write_recap(path: Path, results: Sequence[DocumentResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields = [
        "doc_id",
        "main_articles",
        "inserted_articles",
        "chunks",
        "split_articles",
        "preamble_chunks",
        "min_body_tokens",
        "avg_body_tokens",
        "max_body_tokens",
        "normalized_article_headings",
        "ignored_article_candidates",
        "numeric_artifacts_removed",
        "abrogated_empty_articles",
        "warnings",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            sizes = [chunk["body_token_count_estimate"] for chunk in result.chunks]
            writer.writerow(
                {
                    "doc_id": result.doc_id,
                    "main_articles": result.main_articles,
                    "inserted_articles": result.inserted_articles,
                    "chunks": len(result.chunks),
                    "split_articles": result.split_articles,
                    "preamble_chunks": result.preamble_chunks,
                    "min_body_tokens": min(sizes),
                    "avg_body_tokens": round(mean(sizes), 1),
                    "max_body_tokens": max(sizes),
                    "normalized_article_headings": result.normalized_headings,
                    "ignored_article_candidates": result.ignored_article_candidates,
                    "numeric_artifacts_removed": result.numeric_artifacts_removed,
                    "abrogated_empty_articles": result.abrogated_empty_articles,
                    "warnings": " | ".join(result.warnings),
                }
            )
    temporary.replace(path)


def print_summary(results: Sequence[DocumentResult]) -> None:
    print("\nRÉCAPITULATIF DE LA SEGMENTATION")
    print("-" * 92)
    print(
        f"{'Doc':<5} {'Articles':>9} {'Insérés':>8} {'Chunks':>8} "
        f"{'Découpés':>10} {'Préamb.':>8} {'Max tok.':>9}"
    )
    print("-" * 92)
    for result in results:
        maximum = max(chunk["body_token_count_estimate"] for chunk in result.chunks)
        print(
            f"{result.doc_id:<5} {result.main_articles:>9} "
            f"{result.inserted_articles:>8} {len(result.chunks):>8} "
            f"{result.split_articles:>10} {result.preamble_chunks:>8} {maximum:>9}"
        )
    print("-" * 92)
    print(f"Total chunks : {sum(len(result.chunks) for result in results)}")


def selected_doc_ids(raw_values: Iterable[str]) -> list[str]:
    values = [value.strip().upper() for value in raw_values if value.strip()]
    if not values:
        return list(EXPECTED_DOC_IDS)
    invalid = sorted(set(values) - set(EXPECTED_DOC_IDS))
    if invalid:
        raise ValueError(f"doc_id invalide(s) : {', '.join(invalid)}")
    return [doc_id for doc_id in EXPECTED_DOC_IDS if doc_id in values]


def main() -> int:
    args = parse_args()
    if args.max_tokens < 100:
        raise ValueError("--max-tokens doit être supérieur ou égal à 100.")
    if args.overlap_tokens < 0 or args.overlap_tokens >= args.max_tokens:
        raise ValueError("--overlap-tokens doit être positif et inférieur à --max-tokens.")

    doc_ids = selected_doc_ids(args.only)
    results: list[DocumentResult] = []
    for doc_id in doc_ids:
        print(f"Traitement de {doc_id}...")
        results.append(
            process_document(
                doc_id,
                args.input_dir.resolve(),
                args.raw_dir.resolve(),
                args.max_tokens,
                args.overlap_tokens,
            )
        )

    validate_chunks(results, args.max_tokens)
    output_dir = args.output_dir.resolve()
    write_jsonl(output_dir / "chunks.jsonl", results)
    write_recap(output_dir / "_chunk_recap.csv", results)
    print_summary(results)
    print(f"\nFichiers créés :\n- {output_dir / 'chunks.jsonl'}\n- {output_dir / '_chunk_recap.csv'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        raise SystemExit(1)
