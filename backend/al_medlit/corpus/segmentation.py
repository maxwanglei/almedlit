"""Deterministic document structure and sentence segmentation.

Stored offsets are Python string offsets: zero-based Unicode code-point indices
with an inclusive start and exclusive end.  The implementation deliberately
does not depend on an external NLP model so a structure can be reproduced on a
worker, in a migration backfill, or in an offline test environment.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus.schemas import TableSectionLocator

SEGMENTER_NAME = "builtin"
SEGMENTER_VERSION = "1.0.0"
MAX_SECTION_KIND_LENGTH = 40

_BLANK_LINES = re.compile(r"(?:\r?\n[ \t]*){2,}")
_CLOSING_PUNCTUATION = frozenset('"\'\u2019\u201d)]}')
_NON_TERMINAL_ABBREVIATIONS = frozenset(
    {
        "al.",
        "approx.",
        "dr.",
        "e.g.",
        "fig.",
        "i.e.",
        "mr.",
        "mrs.",
        "ms.",
        "no.",
        "prof.",
        "ref.",
        "st.",
        "vs.",
    }
)
_INITIALISM = re.compile(r"(?:[A-Za-z]\.){2,}$")
_SINGLE_INITIAL = re.compile(r"(?:^|\s)[A-Z]\.$")


@dataclass(frozen=True, slots=True)
class SegmentedSentence:
    ordinal: int
    paragraph_ordinal: int
    start_offset: int
    end_offset: int
    text_hash: str


@dataclass(frozen=True, slots=True)
class SegmentedParagraph:
    ordinal: int
    section_ordinal: int
    start_offset: int
    end_offset: int
    locator: dict[str, Any]
    sentences: tuple[SegmentedSentence, ...]


@dataclass(frozen=True, slots=True)
class SegmentedSection:
    ordinal: int
    title: str | None
    path: tuple[str, ...]
    kind: str
    start_offset: int
    end_offset: int
    locator: dict[str, Any]
    paragraphs: tuple[SegmentedParagraph, ...]


@dataclass(frozen=True, slots=True)
class SegmentedDocument:
    sections: tuple[SegmentedSection, ...]
    paragraph_count: int
    sentence_count: int


def validate_clean_text(value: str, field_name: str = "text") -> str:
    """Reject NUL bytes and lone UTF-16 surrogates with a 422 ValidationError."""
    if "\x00" in value:
        raise ValidationError(f"{field_name} must not contain NUL bytes")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValidationError(
            f"{field_name} must not contain lone UTF-16 surrogates"
        ) from exc
    return value


def _validate_section_kind(value: str) -> str:
    validate_clean_text(value, "section_kind")
    if len(value) > MAX_SECTION_KIND_LENGTH:
        raise ValidationError(
            f"section_kind must be at most {MAX_SECTION_KIND_LENGTH} characters"
        )
    return value


def text_sha256(text: str) -> str:
    validate_clean_text(text, "text")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Split on blank lines while retaining offsets into the original text."""
    if not text:
        return []

    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BLANK_LINES.finditer(text):
        trimmed = _trim_span(text, start, match.start())
        if trimmed[0] < trimmed[1]:
            spans.append(trimmed)
        start = match.end()
    trimmed = _trim_span(text, start, len(text))
    if trimmed[0] < trimmed[1]:
        spans.append(trimmed)
    return spans


def _period_continues_sentence(text: str, index: int, paragraph_start: int) -> bool:
    if index > paragraph_start and index + 1 < len(text):
        if text[index - 1].isdigit() and text[index + 1].isdigit():
            return True

    token_start = index
    while token_start > paragraph_start and not text[token_start - 1].isspace():
        token_start -= 1
    token = text[token_start : index + 1].lower().strip('"\'([{')
    if token in _NON_TERMINAL_ABBREVIATIONS:
        return True

    original_token = text[token_start : index + 1].strip('"\'([{')
    return bool(
        _INITIALISM.search(original_token) or _SINGLE_INITIAL.search(original_token)
    )


def _sentence_spans_in_range(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    sentence_start = start
    index = start

    while index < end:
        character = text[index]
        if character not in ".!?":
            index += 1
            continue

        punctuation_end = index + 1
        while punctuation_end < end and text[punctuation_end] in ".!?":
            punctuation_end += 1
        while (
            punctuation_end < end
            and text[punctuation_end] in _CLOSING_PUNCTUATION
        ):
            punctuation_end += 1

        followed_by_boundary = punctuation_end == end or text[punctuation_end].isspace()
        if not followed_by_boundary:
            index = punctuation_end
            continue
        if character == "." and _period_continues_sentence(text, index, start):
            index = punctuation_end
            continue

        sentence_end = punctuation_end
        candidate = _trim_span(text, sentence_start, sentence_end)
        if candidate[0] < candidate[1]:
            spans.append(candidate)
        sentence_start = punctuation_end
        while sentence_start < end and text[sentence_start].isspace():
            sentence_start += 1
        index = sentence_start

    candidate = _trim_span(text, sentence_start, end)
    if candidate[0] < candidate[1]:
        spans.append(candidate)
    return spans


def segment_sentences(text: str) -> list[tuple[int, int]]:
    """Return sentence spans, respecting blank-line paragraph boundaries."""
    spans: list[tuple[int, int]] = []
    for start, end in paragraph_spans(text):
        spans.extend(_sentence_spans_in_range(text, start, end))
    return spans


def _valid_jats_blocks(
    text: str,
    source_metadata: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not source_metadata or source_metadata.get("format") != "jats-v1":
        return []
    raw_blocks = source_metadata.get("blocks")
    if not isinstance(raw_blocks, list):
        return []

    blocks: list[dict[str, Any]] = []
    previous_end = -1
    for raw in raw_blocks:
        if not isinstance(raw, dict):
            return []
        start = raw.get("start_offset")
        end = raw.get("end_offset")
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or start >= end
            or end > len(text)
            or start < previous_end
        ):
            return []
        section_path = raw.get("section_path", [])
        if not isinstance(section_path, list) or not all(
            isinstance(part, str) for part in section_path
        ):
            return []
        section_title = raw.get("section_title")
        if section_title is not None and not isinstance(section_title, str):
            return []
        section_kind = raw.get("section_kind")
        if section_kind is not None:
            if not isinstance(section_kind, str):
                return []
            _validate_section_kind(section_kind)
        trimmed_start, trimmed_end = _trim_span(text, start, end)
        if trimmed_start >= trimmed_end:
            return []
        sentence_spans = _sentence_spans_in_range(text, start, end)
        if not sentence_spans:
            return []
        expected_hash = raw.get("text_hash")
        if expected_hash is not None and (
            not isinstance(expected_hash, str)
            or expected_hash != text_sha256(text[start:end])
        ):
            return []
        blocks.append({**raw, "_sentence_spans": sentence_spans})
        previous_end = end
    return blocks


def _plain_paragraph_specs(text: str) -> list[dict[str, Any]]:
    return [
        {
            "start_offset": start,
            "end_offset": end,
            "section_path": [],
            "section_title": None,
            "section_kind": "unknown",
            "locator": {"format": "plain", "paragraph": ordinal},
        }
        for ordinal, (start, end) in enumerate(paragraph_spans(text))
    ]


def _has_valid_table_section_locator(locator: dict[str, Any]) -> bool:
    try:
        TableSectionLocator.model_validate(locator)
    except PydanticValidationError:
        return False
    return True


def _valid_table_sections(
    text: str,
    source_metadata: dict[str, Any] | None,
    *,
    start_ordinal: int,
) -> list[SegmentedSection]:
    if not isinstance(source_metadata, dict):
        return []
    raw_tables = source_metadata.get("tables")
    if not isinstance(raw_tables, list):
        return []

    table_sections: list[SegmentedSection] = []
    for raw_table in raw_tables:
        if not isinstance(raw_table, dict):
            continue
        table_id = raw_table.get("table_id")
        if not isinstance(table_id, str) or not table_id.strip():
            continue
        headers = raw_table.get("headers", [])
        rows = raw_table.get("rows", [])
        if not isinstance(headers, list) or not isinstance(rows, list):
            continue
        if any(not isinstance(row, list | dict) for row in rows):
            continue
        start = raw_table.get("start_offset", 0)
        end = raw_table.get("end_offset", start)
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or end < start
            or end > len(text)
        ):
            continue
        raw_title = raw_table.get("title")
        title = str(raw_title).strip() if isinstance(raw_title, str) and raw_title.strip() else None
        raw_path = raw_table.get("path")
        if isinstance(raw_path, list) and all(isinstance(part, str) for part in raw_path):
            path = tuple(part.strip() for part in raw_path if part.strip())
        else:
            path = (title,) if title else ()

        base_locator = (
            dict(raw_table["locator"]) if isinstance(raw_table.get("locator"), dict) else {}
        )
        locator: dict[str, Any] = {
            **base_locator,
            "table_id": table_id.strip(),
            "headers": list(headers),
            "rows": list(rows),
        }
        for optional_key in ("caption", "footnotes", "column_roles"):
            if optional_key in raw_table and optional_key not in locator:
                locator[optional_key] = raw_table[optional_key]
        if not _has_valid_table_section_locator(locator):
            continue

        table_sections.append(
            SegmentedSection(
                ordinal=start_ordinal + len(table_sections),
                title=title,
                path=path,
                kind="table",
                start_offset=start,
                end_offset=end,
                locator=locator,
                paragraphs=(),
            )
        )
    return table_sections


def segment_document(
    text: str,
    *,
    source_metadata: dict[str, Any] | None = None,
) -> SegmentedDocument:
    """Create deterministic section/paragraph/sentence plans for ``text``.

    Valid ``jats-v1`` source metadata preserves imported section paths and
    locators. Invalid or absent metadata safely falls back to one unknown
    section, rather than inventing section headings from prose.
    """
    validate_clean_text(text, "text")
    paragraph_specs = _valid_jats_blocks(text, source_metadata)
    is_jats = bool(paragraph_specs)
    if not paragraph_specs:
        paragraph_specs = _plain_paragraph_specs(text)

    grouped_specs: list[list[dict[str, Any]]] = []
    for spec in paragraph_specs:
        raw_path = spec.get("section_path", [])
        path = tuple(str(item) for item in raw_path if str(item).strip())
        spec = {**spec, "_normalized_path": path}
        if not grouped_specs:
            grouped_specs.append([spec])
            continue
        previous = grouped_specs[-1][-1]
        prev_kind = previous.get("section_kind", "jats" if is_jats else "unknown")
        curr_kind = spec.get("section_kind", "jats" if is_jats else "unknown")
        prev_table_id = (
            previous.get("locator", {}).get("table_id")
            if isinstance(previous.get("locator"), dict)
            else None
        )
        curr_table_id = (
            spec.get("locator", {}).get("table_id")
            if isinstance(spec.get("locator"), dict)
            else None
        )
        if (
            previous["_normalized_path"] == path
            and prev_kind == curr_kind
            and (curr_kind != "table" or prev_table_id == curr_table_id)
        ):
            grouped_specs[-1].append(spec)
        else:
            grouped_specs.append([spec])

    # Empty documents still have a stable unknown section, which makes the API
    # shape predictable without fabricating any paragraph or sentence offsets.
    if not grouped_specs:
        empty_sections = [
            SegmentedSection(
                ordinal=0,
                title=None,
                path=(),
                kind="unknown",
                start_offset=0,
                end_offset=0,
                locator={"format": "plain"},
                paragraphs=(),
            )
        ]
        empty_sections.extend(
            _valid_table_sections(text, source_metadata, start_ordinal=len(empty_sections))
        )
        return SegmentedDocument(
            sections=tuple(empty_sections),
            paragraph_count=0,
            sentence_count=0,
        )

    section_results: list[SegmentedSection] = []
    paragraph_ordinal = 0
    sentence_ordinal = 0
    for section_ordinal, specs in enumerate(grouped_specs):
        paragraphs: list[SegmentedParagraph] = []
        for within_section_ordinal, spec in enumerate(specs):
            start = int(spec["start_offset"])
            end = int(spec["end_offset"])
            sentence_spans = spec.get("_sentence_spans")
            if sentence_spans is None:
                sentence_spans = _sentence_spans_in_range(text, start, end)
            sentences: list[SegmentedSentence] = []
            for within_paragraph_ordinal, (sentence_start, sentence_end) in enumerate(
                sentence_spans
            ):
                sentences.append(
                    SegmentedSentence(
                        ordinal=sentence_ordinal,
                        paragraph_ordinal=within_paragraph_ordinal,
                        start_offset=sentence_start,
                        end_offset=sentence_end,
                        text_hash=hashlib.sha256(
                            text[sentence_start:sentence_end].encode("utf-8")
                        ).hexdigest(),
                    )
                )
                sentence_ordinal += 1

            locator = spec.get("locator")
            paragraphs.append(
                SegmentedParagraph(
                    ordinal=paragraph_ordinal,
                    section_ordinal=within_section_ordinal,
                    start_offset=start,
                    end_offset=end,
                    locator=dict(locator) if isinstance(locator, dict) else {},
                    sentences=tuple(sentences),
                )
            )
            paragraph_ordinal += 1

        first = specs[0]
        path = first["_normalized_path"]
        raw_title = first.get("section_title")
        title = str(raw_title).strip() if raw_title else (path[-1] if path else None)
        first_locator = first.get("locator")
        resolved_kind = _validate_section_kind(
            str(first.get("section_kind") or ("jats" if is_jats else "unknown"))
        )
        base_section_locator: dict[str, Any] = {
            "format": "jats" if is_jats else "plain",
            "first_block": dict(first_locator) if isinstance(first_locator, dict) else {},
        }
        candidate_locator = dict(base_section_locator)
        if isinstance(first.get("section_locator"), dict):
            candidate_locator.update(first["section_locator"])
        elif resolved_kind == "table" and isinstance(first_locator, dict):
            for table_key in ("table_id", "headers", "rows", "caption", "footnotes"):
                if table_key in first_locator:
                    candidate_locator[table_key] = first_locator[table_key]
        if resolved_kind == "table" and not _has_valid_table_section_locator(candidate_locator):
            resolved_kind = "jats" if is_jats else "unknown"
            section_locator = base_section_locator
        else:
            section_locator = candidate_locator
        section_results.append(
            SegmentedSection(
                ordinal=section_ordinal,
                title=title or None,
                path=path,
                kind=resolved_kind,
                start_offset=paragraphs[0].start_offset,
                end_offset=paragraphs[-1].end_offset,
                locator=section_locator,
                paragraphs=tuple(paragraphs),
            )
        )

    section_results.extend(
        _valid_table_sections(text, source_metadata, start_ordinal=len(section_results))
    )

    return SegmentedDocument(
        sections=tuple(section_results),
        paragraph_count=paragraph_ordinal,
        sentence_count=sentence_ordinal,
    )
