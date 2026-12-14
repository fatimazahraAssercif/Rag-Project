#!/usr/bin/env python3
"""Extraction et nettoyage du corpus juridique D01-D08.

Le script lit ``data/metadata/documents.csv``, retrouve le PDF associé à
chaque ``doc_id``, extrait le texte page par page avec PyMuPDF et utilise
Tesseract en français lorsque la page ne contient pas de couche texte
exploitable.

Sorties :
    data/processed/D01.txt ... D08.txt
    data/processed/_recap.csv
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import pymupdf as fitz
except ImportError:  # L'erreur détaillée est produite dans main().
    fitz = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data" / "metadata" / "documents.csv"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
EXPECTED_DOC_IDS = tuple(f"D{i:02d}" for i in range(1, 9))

LAW_49_RE = re.compile(r"\b49\s*[-‐‑‒–—]\s*15\b", re.IGNORECASE)
LAW_59_RE = re.compile(r"\b59\s*[-‐‑‒–—]\s*13\b", re.IGNORECASE)
ARTICLE_RE = re.compile(r"\bArticle\b", re.IGNORECASE)
LOWERCASE_LETTER = r"a-zàâäçéèêëîïôöùûüÿœæ"
HYPHENATED_LINE_BREAK_RE = re.compile(
    rf"(?<=[^\W\d_])[ \t]*[-\u00ad][ \t]*\n[ \t]*(?=[{LOWERCASE_LETTER}])"
)
ATTACHED_NOTE_NUMBER_RE = re.compile(
    r"(?<=[^\W\d_])\d{1,3}(?=(?:\s|[.,;:!?\)\]])|$)"
)
SUPERSCRIPT_NUMBER_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
LEXICAL_HYPHEN_RESTORATIONS = {
    "cidessus": "ci-dessus",
    "cidessous": "ci-dessous",
    "ciaprès": "ci-après",
    "procèsverbal": "procès-verbal",
    "procèsverbaux": "procès-verbaux",
    "viceprésident": "vice-président",
    "nonpaiement": "non-paiement",
    "nonrespect": "non-respect",
    "nonrésidents": "non-résidents",
    "nonconclusion": "non-conclusion",
}


@dataclass
class PageText:
    number: int
    text: str
    used_ocr: bool = False


@dataclass
class RecapRow:
    doc_id: str
    pages_kept: int
    characters: int
    article_occurrences: int
    warnings: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrait et nettoie les PDF juridiques D01-D08."
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"CSV contenant la colonne doc_id (défaut: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Racine des PDF bruts (défaut: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Dossier de sortie (défaut: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--ocr-lang",
        default="fra",
        help="Langue Tesseract utilisée pour l'OCR (défaut: fra)",
    )
    parser.add_argument(
        "--ocr-dpi",
        type=int,
        default=300,
        help="Résolution de rendu avant OCR (défaut: 300)",
    )
    parser.add_argument(
        "--force-ocr",
        nargs="*",
        default=[],
        metavar="DOC_ID",
        help="Force l'OCR pour les documents indiqués, par ex. D04 D07",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        metavar="DOC_ID",
        help="Ne traite que les identifiants indiqués (utile pour un test)",
    )
    return parser.parse_args()


def require_pymupdf() -> None:
    if fitz is None:
        raise RuntimeError(
            "PyMuPDF n'est pas installé. Exécutez : "
            "python3 -m pip install PyMuPDF Pillow pytesseract"
        )


def load_doc_ids(csv_path: Path) -> list[str]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV introuvable : {csv_path}\n"
            "Créez ou replacez data/metadata/documents.csv avant le lancement."
        )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Le CSV est vide ou sans en-tête : {csv_path}")

        field_map = {name.strip().casefold(): name for name in reader.fieldnames}
        if "doc_id" not in field_map:
            raise ValueError(
                f"La colonne 'doc_id' est absente de {csv_path}. "
                f"Colonnes trouvées : {reader.fieldnames}"
            )

        actual_field = field_map["doc_id"]
        doc_ids = [
            (row.get(actual_field) or "").strip().upper()
            for row in reader
            if (row.get(actual_field) or "").strip()
        ]

    duplicates = sorted({doc_id for doc_id in doc_ids if doc_ids.count(doc_id) > 1})
    if duplicates:
        raise ValueError(f"doc_id dupliqués dans le CSV : {', '.join(duplicates)}")

    expected = set(EXPECTED_DOC_IDS)
    actual = set(doc_ids)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"manquants : {', '.join(missing)}")
        if unexpected:
            details.append(f"inattendus : {', '.join(unexpected)}")
        raise ValueError("Le CSV doit contenir exactement D01 à D08 (" + "; ".join(details) + ").")

    return list(EXPECTED_DOC_IDS)


def discover_pdf(raw_dir: Path, doc_id: str) -> Path:
    matching_dirs = sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_dir() and path.name.upper().startswith(f"{doc_id}_")
    )
    candidates: list[Path] = []
    for directory in matching_dirs:
        candidates.extend(sorted(directory.glob("*.pdf")))

    unique_candidates = sorted(set(path.resolve() for path in candidates))
    if len(unique_candidates) != 1:
        formatted = ", ".join(str(path) for path in unique_candidates) or "aucun"
        raise FileNotFoundError(
            f"{doc_id}: un seul PDF était attendu dans un dossier {doc_id}_*; "
            f"trouvé(s) : {formatted}"
        )
    return unique_candidates[0]


def load_adjacent_metadata(pdf_path: Path) -> dict[str, Any] | None:
    metadata_path = pdf_path.with_name("metadata.json")
    if not metadata_path.is_file():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Métadonnées JSON invalides : {metadata_path}: {exc}") from exc


def metadata_matches_pdf(
    metadata: dict[str, Any] | None, pdf_path: Path, page_count: int
) -> bool:
    if not metadata:
        return False
    pdf_info = metadata.get("pdf")
    if not isinstance(pdf_info, dict):
        return False
    return (
        pdf_info.get("page_count") == page_count
        and pdf_info.get("file_size_bytes") == pdf_path.stat().st_size
    )


def read_range(value: Any, page_count: int) -> range | None:
    if not isinstance(value, dict):
        return None
    start, end = value.get("start"), value.get("end")
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if start < 1 or end < start or end > page_count:
        return None
    return range(start, end + 1)


def initial_page_numbers(
    doc_id: str,
    page_count: int,
    metadata: dict[str, Any] | None,
    metadata_is_current: bool,
) -> list[int]:
    pages = list(range(1, page_count + 1))

    if doc_id == "D02":
        # Le sommaire vérifié occupe les pages PDF 2 à 4.
        return [number for number in pages if number not in {2, 3, 4}]

    if doc_id in {"D04", "D07"} and metadata_is_current and metadata:
        target = metadata.get("target_text")
        if isinstance(target, dict):
            target_range = read_range(target.get("pdf_page_range"), page_count)
            if target_range is not None:
                return list(target_range)

    return pages


def has_usable_text(text: str) -> bool:
    return sum(character.isalpha() for character in text) >= 30


_OCR_LANGUAGES: set[str] | None = None


def ocr_page(page: Any, language: str, dpi: int) -> str:
    global _OCR_LANGUAGES

    try:
        from PIL import Image, ImageOps
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "Une page nécessite l'OCR, mais Pillow/pytesseract manque. "
            "Exécutez : python3 -m pip install Pillow pytesseract"
        ) from exc

    if _OCR_LANGUAGES is None:
        try:
            _OCR_LANGUAGES = set(pytesseract.get_languages(config=""))
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError(
                "Tesseract est introuvable. Installez tesseract-ocr et "
                "tesseract-ocr-fra (Ubuntu/Debian), ou tesseract et "
                "tesseract-lang (macOS/Homebrew)."
            ) from exc

    if language not in _OCR_LANGUAGES:
        raise RuntimeError(
            f"La langue Tesseract '{language}' n'est pas installée. "
            f"Langues disponibles : {', '.join(sorted(_OCR_LANGUAGES))}"
        )

    scale = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    image = Image.open(BytesIO(pixmap.tobytes("png")))
    image = ImageOps.autocontrast(ImageOps.grayscale(image))
    return pytesseract.image_to_string(image, lang=language, config="--psm 3")


def extract_pages(
    pdf_path: Path,
    page_numbers: Sequence[int],
    doc_id: str,
    force_ocr: bool,
    ocr_language: str,
    ocr_dpi: int,
) -> list[PageText]:
    pages: list[PageText] = []
    with fitz.open(pdf_path) as document:
        for page_number in page_numbers:
            page = document.load_page(page_number - 1)
            extracted = page.get_text("text", sort=True)
            use_ocr = force_ocr or not has_usable_text(extracted)
            # Les deux pages du BO de D07 sont en double colonne et de faible
            # résolution. 400 DPI réduit nettement les confusions OCR observées.
            effective_dpi = max(ocr_dpi, 400) if doc_id == "D07" else ocr_dpi
            text = (
                ocr_page(page, ocr_language, effective_dpi)
                if use_ocr
                else extracted
            )
            pages.append(PageText(page_number, text, use_ocr))
    return pages


def crop_from_first_anchor(
    pages: list[PageText], patterns: Iterable[re.Pattern[str]], label: str
) -> list[PageText]:
    for page_index, page in enumerate(pages):
        matches = [match for pattern in patterns if (match := pattern.search(page.text))]
        if not matches:
            continue
        first_match = min(matches, key=lambda match: match.start())
        cropped = PageText(page.number, page.text[first_match.start() :], page.used_ocr)
        return [cropped, *pages[page_index + 1 :]]
    raise ValueError(f"Ancre introuvable pour {label}; extraction arrêtée par sécurité.")


def search_form(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    return "".join(character for character in normalized if not unicodedata.combining(character))


def locate_d07_pages(pages: list[PageText], warnings: list[str]) -> list[PageText]:
    candidates: list[tuple[int, int]] = []
    for index, page in enumerate(pages):
        if not LAW_49_RE.search(page.text):
            continue
        normalized = search_form(page.text)
        score = 10
        score += 40 if "1506" in normalized else 0
        score += 25 if "delai" in normalized and "paiement" in normalized else 0
        score += 15 if "modifiant" in normalized else 0
        score += 10 if "article premier" in normalized else 0
        candidates.append((score, index))

    if not candidates:
        raise ValueError(
            "D07: aucune page contenant la loi n° 49-15 n'a été trouvée après OCR."
        )

    _, start_index = max(candidates, key=lambda item: item[0])
    end_index = start_index
    for index in range(start_index, min(start_index + 4, len(pages))):
        normalized = search_form(pages[index].text)
        if "1507" in normalized or re.search(r"\barticle\s+6\b", normalized):
            end_index = index
            break

    if end_index == start_index and start_index + 1 < len(pages):
        end_index = start_index + 1

    selected = pages[start_index : end_index + 1]
    if len(selected) != 2:
        warnings.append(
            f"D07: {len(selected)} page(s) sélectionnée(s), alors que les pages BO "
            "1506-1507 devraient normalement correspondre à deux pages PDF."
        )
    return selected


def trim_next_law_from_d07(pages: list[PageText], warnings: list[str]) -> None:
    if not pages:
        return
    last_page = pages[-1]
    article_6 = re.search(r"\bArticle\s+6\b", last_page.text, re.IGNORECASE)
    next_law = LAW_59_RE.search(last_page.text)
    if not next_law:
        return
    if article_6 and next_law.start() > article_6.start():
        line_start = last_page.text.rfind("\n", 0, next_law.start()) + 1
        # Remonter au début du bloc « Dahir » lorsqu'il se trouve juste avant.
        nearby_start = max(0, line_start - 400)
        nearby = last_page.text[nearby_start:line_start]
        dahir_matches = list(re.finditer(r"(?im)^\s*Dahir\b", nearby))
        if dahir_matches:
            line_start = nearby_start + dahir_matches[-1].start()
        last_page.text = last_page.text[:line_start]
    else:
        warnings.append(
            "D07: le début de la loi n° 59-13 a été détecté, mais l'ordre OCR "
            "des colonnes ne permet pas de le retirer sans risque de perte."
        )


def apply_document_selection(
    doc_id: str,
    pages: list[PageText],
    metadata_is_current: bool,
    warnings: list[str],
) -> list[PageText]:
    if doc_id == "D01":
        selected = crop_from_first_anchor(
            pages,
            [
                re.compile(r"(?im)^\s*LIVRE\s+PREMIER\s*:"),
                re.compile(r"(?im)^\s*Article\s+(?:premier|1)\b"),
            ],
            "D01 (Livre premier ou article 1)",
        )
        # Le Code se termine page 259. La table des matières commence sur une
        # nouvelle page et dupliquerait les intitulés dans l'index RAG.
        for index, page in enumerate(selected):
            if re.search(r"(?im)^\s*TABLE\s+DES\s+MATI[ÈE]RES\s*$", page.text):
                return selected[:index]
        raise ValueError(
            "D01: début de la table des matières introuvable; extraction "
            "arrêtée pour éviter de l'indexer comme du texte juridique."
        )

    if doc_id == "D04":
        if metadata_is_current:
            return crop_from_first_anchor(
                pages,
                [
                    re.compile(r"(?im)^\s*Livre\s+V\b"),
                    re.compile(r"(?im)^\s*Article\s+545\b"),
                ],
                "D04 (Livre V ou article 545)",
            )
        return crop_from_first_anchor(
            pages,
            [
                re.compile(
                    r"(?i)\bLoi\s+n\s*[°ºo]?\s*73\s*[-‐‑‒–—]\s*17\b"
                )
            ],
            "D04 (Loi n° 73-17)",
        )

    if doc_id == "D07":
        if metadata_is_current:
            if not any(LAW_49_RE.search(page.text) for page in pages):
                raise ValueError(
                    "D07: la plage indiquée par les métadonnées ne contient pas "
                    "de mention reconnaissable de la loi n° 49-15."
                )
            selected = pages
        else:
            selected = locate_d07_pages(pages, warnings)
        trim_next_law_from_d07(selected, warnings)
        return selected

    return pages


def compact_letters(text: str) -> str:
    return "".join(character for character in search_form(text) if character.isalpha())


def is_d05_header_line(line: str) -> bool:
    compact = compact_letters(line)
    if len(compact) < 7:
        return False
    canonical = (
        "royaumedumaroc",
        "ministeredelajusticeetdeslibertes",
        "directiondelalegislation",
        "directiondelegislation",
    )
    for expected in canonical:
        if expected in compact or compact in expected:
            return True
        if difflib.SequenceMatcher(None, compact, expected).ratio() >= 0.67:
            return True
    return False


def remove_d05_header(text: str) -> tuple[str, int]:
    lines = text.splitlines()
    non_empty_seen = 0
    removed = 0
    kept: list[str] = []
    for line in lines:
        if line.strip():
            non_empty_seen += 1
        if non_empty_seen <= 12 and line.strip() and is_d05_header_line(line):
            removed += 1
            continue
        kept.append(line)
    return "\n".join(kept), removed


def remove_attached_note_numbers(text: str) -> tuple[str, int]:
    text, superscript_count = SUPERSCRIPT_NUMBER_RE.subn("", text)
    text, attached_count = ATTACHED_NOTE_NUMBER_RE.subn("", text)
    return text, superscript_count + attached_count


def clean_d04_title_note(text: str) -> str:
    """Retire uniquement l'appel de note 75 collé au titre du livre V."""
    return re.sub(
        r"(?i)(DE\s+L[’']ENTREPRISE)\s*75\b",
        r"\1",
        text,
        count=1,
    )


def clean_d01_artifacts(text: str) -> str:
    """Retire deux artefacts vérifiés dans le texte source de D01."""
    text = re.sub(r"(?m)^\s*516071907\s*$", "", text)
    return re.sub(r"(?m)^\s*II est statué\b", "Il est statué", text)


def clean_d07_ocr_artifacts(text: str) -> str:
    """Corrige les lectures OCR vérifiées visuellement sur les pages 1506-1507."""
    # Préserver les composés dont le trait d'union tombe en fin de ligne.
    text = re.sub(r"(?i)\bnon-\s*\n\s*respect\b", "non-respect", text)

    exact_replacements = {
        "Mohammed V1": "Mohammed VI",
        "Bulletin oficiel": "Bulletin officiel",
        "relatives au délais": "relatives aux délais",
        "1437 [25 août 2016)": "1437 (25 août 2016)",
        "ABDEL-[LAH BENKIRAN": "ABDEL-ILAH BENKIRAN",
        "78-1,78-2et": "78-1, 78-2 et",
        "duchapitre": "du chapitre",
        "dahir n° i-96-83": "dahir n° 1-96-83",
        "rabii [ 1417": "rabii I 1417",
        "(1: août 1996)": "(1er août 1996)",
        "(le août 1996)": "(1er août 1996)",
        "FXÉ": "fixé",
        "FIXÉ": "fixé",
        "d'exécution de ta": "d'exécution de la",
        "Î‘\"et 2f\"": "1er et 2ème",
        "1‘ alinéa": "1er alinéa",
        "|‘ alinéa": "1er alinéa",
        "ser vice": "service",
        "< se e prescrit": "se prescrit",
        "se e prescrit": "se prescrit",
        "78-$": "78-5",
        "78-5.-": "78-5. -",
        "2°\" alinéa": "2ème alinéa",
        "[Il est institué": "Il est institué",
        "Bulletin officiel .Les": "Bulletin officiel. Les",
        "Bulletin officiel .Lés": "Bulletin officiel. Les",
        "titre EV": "titre IV",
        "chapitre HI": "chapitre III",
        "partir du !‘ janvier": "partir du 1er janvier",
        "partir du I‘ janvier": "partir du 1er janvier",
    }
    for source, replacement in exact_replacements.items():
        text = text.replace(source, replacement)

    text = re.sub(
        r"(?i)\bLesdispositions\s*des\b", "Les dispositions des", text
    )
    text = re.sub(r'\b1["”]\s+et\s+2ème\b', "1er et 2ème", text)
    text = re.sub(r'\b2[°º]["”°]*\s+alinéa\b', "2ème alinéa", text)
    text = re.sub(r"(?m)^\s*\.\s+(Sous réserve\b)", r"\1", text)
    text = re.sub(r"(?m)^(\s*«)(?=\S)", r"\1 ", text)
    text = re.sub(r"\bci-dessus\s+,", "ci-dessus,", text)
    text = re.sub(r"\bd'effectuer des\s+\.", "d'effectuer des", text)

    # Les en-têtes du BO sont remplacés par les marqueurs [[PAGE n]].
    text = re.sub(
        r"(?m)^\s*(?:1506\s+BULLETIN OFFICIEL|BULLETIN OFFICIEL\s+1507|"
        r"N°\s*6506\s*[—-]\s*4\s+moharrem\s+1438\s*\(6-10-2016\))\s*$",
        "",
        text,
    )

    # Bruits isolés créés par les ornements et le bord inférieur du scan.
    text = re.sub(
        r"(?m)^\s*(?:RE TT em|\*X _\*|k \*|ES|EN a tin)\s*$", "", text
    )
    return text


def remove_printed_page_number(text: str, page_number: int) -> str:
    """Retire le folio imprimé s'il se trouve en bord de page."""
    lines = text.splitlines()
    non_empty = [index for index, line in enumerate(lines) if line.strip()]
    edge_indexes = set(non_empty[:2] + non_empty[-2:])
    folio = re.compile(rf"^\s*-?\s*{page_number}\s*-?\s*$")
    return "\n".join(
        line
        for index, line in enumerate(lines)
        if not (index in edge_indexes and folio.fullmatch(line))
    ).strip()


def clean_page_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = HYPHENATED_LINE_BREAK_RE.sub("", text)

    cleaned_lines: list[str] = []
    previous_was_empty = False
    for raw_line in text.splitlines():
        line = re.sub(r"[\t \u00a0]+", " ", raw_line).strip()
        if not line:
            if cleaned_lines and not previous_was_empty:
                cleaned_lines.append("")
            previous_was_empty = True
            continue
        cleaned_lines.append(line)
        previous_was_empty = False

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()
    cleaned = "\n".join(cleaned_lines)
    for joined, hyphenated in LEXICAL_HYPHEN_RESTORATIONS.items():
        cleaned = re.sub(rf"\b{joined}\b", hyphenated, cleaned, flags=re.IGNORECASE)
    return cleaned


def clean_selected_pages(
    doc_id: str, pages: list[PageText], warnings: list[str]
) -> list[PageText]:
    cleaned_pages: list[PageText] = []
    d05_headers_removed = 0

    for page in pages:
        text = page.text
        if doc_id == "D01":
            text = clean_d01_artifacts(text)
        if doc_id == "D04":
            text = clean_d04_title_note(text)
        if doc_id == "D05":
            text, removed = remove_d05_header(text)
            d05_headers_removed += removed
        if doc_id in {"D06", "D08"}:
            text, _ = remove_attached_note_numbers(text)
        if doc_id == "D07":
            text = clean_d07_ocr_artifacts(text)

        text = clean_page_text(text)
        text = remove_printed_page_number(text, page.number)
        cleaned_pages.append(PageText(page.number, text, page.used_ocr))

    if doc_id == "D05" and d05_headers_removed == 0:
        warnings.append("D05: aucun en-tête répétitif n'a été reconnu et supprimé.")

    empty_pages = [page.number for page in cleaned_pages if not page.text]
    if doc_id == "D06" and 2 in empty_pages:
        warnings.append("D06: page PDF 2 sans texte, conforme au document source.")
        empty_pages.remove(2)
    if doc_id == "D01" and 265 in empty_pages:
        warnings.append("D01: page PDF 265 blanche, conforme au document source.")
        empty_pages.remove(265)
    if empty_pages:
        warnings.append(
            "Page(s) conservée(s) sans texte : " + ", ".join(map(str, empty_pages))
        )

    return cleaned_pages


def validate_document_output(doc_id: str, pages: Sequence[PageText], text: str) -> None:
    if not pages:
        raise ValueError(f"{doc_id}: aucune page conservée après nettoyage.")

    if doc_id == "D01":
        if pages[0].number != 5 or not re.match(
            r"(?i)^LIVRE\s+PREMIER\s*:", pages[0].text
        ):
            raise ValueError("D01: le texte ne commence pas au Livre premier, page 5.")
        if re.search(r"(?im)^\s*TABLE\s+DES\s+MATI[ÈE]RES\s*$", text):
            raise ValueError("D01: la table des matières finale est encore présente.")

    if doc_id == "D04":
        if "ENTREPRISE75" in text:
            raise ValueError("D04: l'appel de note 75 est encore collé au titre.")
        if not re.search(r"(?im)^Article\s+545\b", text) or not re.search(
            r"(?im)^Article\s+794\b", text
        ):
            raise ValueError("D04: la plage vérifiée des articles 545 à 794 est incomplète.")

    if doc_id == "D07":
        required = (LAW_49_RE.search(text), re.search(r"(?im)^Article\s+6\b", text))
        if not all(required):
            raise ValueError("D07: la loi 49-15 ou son article 6 manque après nettoyage.")
        if LAW_59_RE.search(text):
            raise ValueError("D07: le texte suivant, loi 59-13, n'a pas été retiré.")
        suspicious = (
            "Lesdispositions",
            "duchapitre",
            "FXÉ",
            "titre EV",
            "chapitre HI",
            "nonrespect",
            "ser vice",
            "|‘",
            "!‘",
            "I‘ janvier",
            '2°"',
            "78-$",
            "FIXÉ",
            "EN a tin",
        )
        remaining = [token for token in suspicious if token in text]
        if remaining:
            raise ValueError(
                "D07: résidus OCR vérifiés encore présents : " + ", ".join(remaining)
            )


def assemble_document(pages: Sequence[PageText]) -> str:
    sections = []
    for page in pages:
        marker = f"[[PAGE {page.number}]]"
        sections.append(marker if not page.text else f"{marker}\n{page.text}")
    return "\n\n".join(sections).rstrip() + "\n"


def preview(doc_id: str, text: str) -> None:
    lines = text.splitlines()
    print(f"\n{'=' * 24} APERÇU {doc_id} {'=' * 24}")
    print("--- 30 premières lignes ---")
    for line in lines[:30]:
        print(line)
    print("--- 10 dernières lignes ---")
    for line in lines[-10:]:
        print(line)
    print(f"{'=' * 64}\n")


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def process_document(
    doc_id: str,
    pdf_path: Path,
    output_dir: Path,
    force_ocr: bool,
    ocr_language: str,
    ocr_dpi: int,
) -> RecapRow:
    warnings: list[str] = []
    metadata = load_adjacent_metadata(pdf_path)

    with fitz.open(pdf_path) as document:
        page_count = document.page_count

    metadata_is_current = metadata_matches_pdf(metadata, pdf_path, page_count)
    if metadata is None:
        warnings.append("metadata.json adjacent absent; toutes les pages ont été inspectées.")
    elif not metadata_is_current:
        warnings.append(
            "metadata.json ne correspond pas au PDF courant; ses plages de pages ont été ignorées."
        )

    page_numbers = initial_page_numbers(
        doc_id, page_count, metadata, metadata_is_current
    )
    pages = extract_pages(
        pdf_path,
        page_numbers,
        doc_id,
        force_ocr,
        ocr_language,
        ocr_dpi,
    )
    pages = apply_document_selection(doc_id, pages, metadata_is_current, warnings)
    pages = clean_selected_pages(doc_id, pages, warnings)
    final_text = assemble_document(pages)
    validate_document_output(doc_id, pages, final_text)

    article_occurrences = len(ARTICLE_RE.findall(final_text))
    if article_occurrences == 0:
        warnings.append("Aucune occurrence du mot 'Article' détectée.")

    # Exigence du projet : l'aperçu précède toujours l'écriture du fichier final.
    preview(doc_id, final_text)
    output_path = output_dir / f"{doc_id}.txt"
    atomic_write_text(output_path, final_text)

    ocr_pages = sum(page.used_ocr for page in pages)
    print(
        f"Écrit : {output_path} | pages={len(pages)} | OCR={ocr_pages} | "
        f"caractères={len(final_text)} | Article={article_occurrences}"
    )

    return RecapRow(
        doc_id=doc_id,
        pages_kept=len(pages),
        characters=len(final_text),
        article_occurrences=article_occurrences,
        warnings=warnings,
    )


def write_recap(path: Path, rows: Sequence[RecapRow]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "doc_id",
                "pages_kept",
                "characters",
                "article_occurrences",
                "warnings",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "doc_id": row.doc_id,
                    "pages_kept": row.pages_kept,
                    "characters": row.characters,
                    "article_occurrences": row.article_occurrences,
                    "warnings": " | ".join(row.warnings),
                }
            )
    temporary.replace(path)


def print_recap(rows: Sequence[RecapRow]) -> None:
    headers = ("doc_id", "pages", "caractères", "Article", "avertissements")
    table_rows = [
        (
            row.doc_id,
            str(row.pages_kept),
            str(row.characters),
            str(row.article_occurrences),
            " | ".join(row.warnings) or "-",
        )
        for row in rows
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in table_rows))
        for index in range(len(headers))
    ]

    def format_row(values: Sequence[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    print("\nTABLEAU RÉCAPITULATIF")
    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in table_rows:
        print(format_row(row))


def main() -> int:
    args = parse_args()
    try:
        require_pymupdf()
        doc_ids = load_doc_ids(args.metadata_csv.resolve())

        requested = {doc_id.upper() for doc_id in args.only}
        unknown_requested = sorted(requested - set(EXPECTED_DOC_IDS))
        if unknown_requested:
            raise ValueError(
                "Identifiants inconnus dans --only : " + ", ".join(unknown_requested)
            )
        if requested:
            doc_ids = [doc_id for doc_id in doc_ids if doc_id in requested]

        force_ocr_ids = {doc_id.upper() for doc_id in args.force_ocr}
        unknown_forced = sorted(force_ocr_ids - set(EXPECTED_DOC_IDS))
        if unknown_forced:
            raise ValueError(
                "Identifiants inconnus dans --force-ocr : "
                + ", ".join(unknown_forced)
            )

        raw_dir = args.raw_dir.resolve()
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        rows: list[RecapRow] = []
        for doc_id in doc_ids:
            pdf_path = discover_pdf(raw_dir, doc_id)
            print(f"\nTraitement {doc_id} : {pdf_path}")
            rows.append(
                process_document(
                    doc_id=doc_id,
                    pdf_path=pdf_path,
                    output_dir=output_dir,
                    force_ocr=doc_id in force_ocr_ids,
                    ocr_language=args.ocr_lang,
                    ocr_dpi=args.ocr_dpi,
                )
            )

        recap_path = output_dir / "_recap.csv"
        write_recap(recap_path, rows)
        print_recap(rows)
        print(f"\nRécapitulatif écrit : {recap_path}")
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
