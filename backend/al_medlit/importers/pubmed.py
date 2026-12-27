"""NCBI E-utilities client and PubMed/PMC XML parsing for the importer.

Network access is isolated behind an injectable ``httpx.Client`` so the parsing
and orchestration logic can be unit-tested with ``httpx.MockTransport`` and no
live NCBI calls.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC
from email.utils import parsedate_to_datetime
from itertools import batched
from xml.etree import ElementTree as ET

import httpx
from defusedxml.common import DefusedXmlException
from defusedxml.ElementTree import fromstring as _safe_fromstring

from al_medlit.core.config import settings
from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus.schemas import MAX_DOCUMENT_TITLE_LENGTH

MAX_PMID_LENGTH = 64
MAX_PMIDS_PER_REQUEST = 1000
_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(\d{4})\b")


def is_valid_pmid_token(token: str) -> bool:
    """Return True when a normalized token is a bounded ASCII-digit PMID."""
    return bool(token) and len(token) <= MAX_PMID_LENGTH and token.isascii() and token.isdigit()


def normalize_pmid_token(raw: str) -> str | None:
    """Normalize a single PMID input token or return None when invalid or oversized."""
    token = raw.strip().removeprefix("PMID:").removeprefix("pmid:").strip()
    return token if is_valid_pmid_token(token) else None


class ImporterFetchError(Exception):
    """Raised when an NCBI request or upstream response cannot be used."""


@dataclass
class PubMedMeta:
    pmid: str
    title: str = ""
    journal: str = ""
    year: str = ""
    abstract: str = ""


@dataclass(frozen=True, slots=True)
class JATSBody:
    """Canonical full text plus locators used by document segmentation."""

    text: str
    structure_source: dict


_JATS_BLOCK_TAGS = {"p", "title", "th", "td", "caption"}
_TEXT_BLOCK_TAGS = _JATS_BLOCK_TAGS | {
    "boxed-text", "break", "caption", "def", "def-item", "def-list",
    "disp-formula", "disp-formula-group", "disp-quote", "fig", "fig-group",
    "list", "list-item", "sec", "table", "table-wrap", "tbody", "td",
    "tfoot", "th", "thead", "tr", "verse-group", "verse-line",
}


def _text_parts(element: ET.Element) -> Iterator[str | ET.Element]:
    """Keep inline text adjacent, but separate blocks and expose nested blocks."""
    if element.text:
        yield element.text
    for child in element:
        tag = _local_tag(child)
        if tag in _TEXT_BLOCK_TAGS:
            yield " "
        if tag in _JATS_BLOCK_TAGS:
            yield child
        else:
            yield from _text_parts(child)
        if tag in _TEXT_BLOCK_TAGS:
            yield " "
        if child.tail:
            yield child.tail


def _text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    text = "".join(
        part if isinstance(part, str) else _text(part)
        for part in _text_parts(element)
    )
    return " ".join(text.split())


def _jats_blocks(element: ET.Element) -> Iterator[tuple[ET.Element, str]]:
    """Emit leaf blocks and surrounding prose without repeating descendant text."""
    if _local_tag(element) not in _JATS_BLOCK_TAGS:
        for child in element:
            yield from _jats_blocks(child)
        return

    parts: list[str] = []
    for part in _text_parts(element):
        if isinstance(part, str):
            parts.append(part)
            continue
        text = " ".join("".join(parts).split())
        if text:
            yield element, text
        parts.clear()
        yield from _jats_blocks(part)
    text = " ".join("".join(parts).split())
    if text:
        yield element, text


def _parse_abstract(article: ET.Element) -> str:
    parts: list[str] = []
    for node in article.findall("./Abstract/AbstractText"):
        text = _text(node)
        if not text:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return "\n\n".join(parts)


def _extract_pub_year(pub_date: ET.Element | None) -> str:
    if pub_date is None:
        return ""
    year = _text(pub_date.find("./Year"))
    if year:
        return year
    medline_date = _text(pub_date.find("./MedlineDate"))
    if medline_date:
        match = _FOUR_DIGIT_YEAR_RE.search(medline_date)
        if match:
            return match.group(1)
    return ""


def parse_pubmed_xml(xml: str) -> dict[str, PubMedMeta]:
    """Parse an efetch ``db=pubmed`` PubmedArticleSet into PMID -> metadata."""
    root = _safe_fromstring(xml)
    out: dict[str, PubMedMeta] = {}
    for citation in root.findall(".//MedlineCitation"):
        pmid = _text(citation.find("./PMID"))
        if not is_valid_pmid_token(pmid):
            continue
        article = citation.find("./Article")
        if article is None:
            out[pmid] = PubMedMeta(pmid=pmid)
            continue
        out[pmid] = PubMedMeta(
            pmid=pmid,
            title=_text(article.find("./ArticleTitle"))[:MAX_DOCUMENT_TITLE_LENGTH],
            journal=_text(article.find("./Journal/Title")),
            year=_extract_pub_year(article.find("./Journal/JournalIssue/PubDate")),
            abstract=_parse_abstract(article),
        )
    for book_doc in root.findall(".//BookDocument"):
        pmid = _text(book_doc.find("./PMID"))
        if not is_valid_pmid_token(pmid) or pmid in out:
            continue
        book = book_doc.find("./Book")
        article_title = _text(book_doc.find("./ArticleTitle"))
        book_title = _text(book.find("./BookTitle")) if book is not None else ""
        publisher = (
            _text(book.find("./Publisher/PublisherName"))
            if book is not None
            else ""
        )
        year = _extract_pub_year(
            book.find("./PubDate") if book is not None else None
        ) or _extract_pub_year(book_doc.find("./ContributionDate"))
        out[pmid] = PubMedMeta(
            pmid=pmid,
            title=(article_title or book_title)[:MAX_DOCUMENT_TITLE_LENGTH],
            journal=book_title or publisher,
            year=year,
            abstract=_parse_abstract(book_doc),
        )
    return out


def _normalize_pmcid(raw: str) -> str:
    digits = "".join(ch for ch in raw if ch.isdigit())
    if not digits or len(digits) > MAX_PMID_LENGTH - 3:
        return ""
    return f"PMC{digits}"


PMC_ID_TYPES = {"pmc", "pmcid", "pmcaid", "pmcaiid"}


def _article_pmcid(article: ET.Element) -> str:
    for node in article.findall(".//article-id"):
        if node.get("pub-id-type") not in PMC_ID_TYPES:
            continue
        pmcid = _normalize_pmcid(_text(node))
        if pmcid:
            return pmcid
    return ""


def _local_tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _element_locator(
    element: ET.Element,
    body: ET.Element,
    parents: dict[ET.Element, ET.Element],
    sibling_indices: dict[ET.Element, int] | None = None,
) -> str:
    parts: list[str] = []
    current = element
    while current is not body:
        tag = _local_tag(current)
        if sibling_indices is not None and current in sibling_indices:
            index = sibling_indices[current]
        else:
            parent = parents[current]
            siblings = [child for child in parent if _local_tag(child) == tag]
            index = siblings.index(current) + 1
        parts.append(f"{tag}[{index}]")
        current = parents[current]
    return "/body/" + "/".join(reversed(parts))


def _section_path(
    element: ET.Element,
    body: ET.Element,
    parents: dict[ET.Element, ET.Element],
    section_title_cache: dict[ET.Element, str] | None = None,
) -> list[str]:
    sections: list[ET.Element] = []
    current = parents.get(element)
    while current is not None and current is not body:
        if _local_tag(current) == "sec":
            sections.append(current)
        current = parents.get(current)

    path: list[str] = []
    for section in reversed(sections):
        if section_title_cache is not None and section in section_title_cache:
            title_text = section_title_cache[section]
        else:
            title = next(
                (child for child in section if _local_tag(child) == "title"),
                None,
            )
            title_text = _text(title)
            if section_title_cache is not None:
                section_title_cache[section] = title_text
        if title_text:
            path.append(title_text)
    return path


def _jats_block_kind(tag: str) -> str:
    if tag == "title":
        return "section_title"
    if tag in {"th", "td"}:
        return "table_cell"
    if tag == "caption":
        return "caption"
    return "paragraph"


def extract_jats_body(article: ET.Element) -> JATSBody | None:
    """Extract canonical text and deterministic JATS block locators."""
    body = article.find("./body")
    if body is None:
        return None

    parents: dict[ET.Element, ET.Element] = {}
    sibling_indices: dict[ET.Element, int] = {}
    for parent in body.iter():
        tag_counts: dict[str, int] = {}
        for child in parent:
            parents[child] = parent
            child_tag = _local_tag(child)
            count = tag_counts.get(child_tag, 0) + 1
            tag_counts[child_tag] = count
            sibling_indices[child] = count

    section_title_cache: dict[ET.Element, str] = {}
    raw_blocks: list[dict] = []
    block_texts: list[str] = []
    for node, text in _jats_blocks(body):
        tag = _local_tag(node)
        section_path = _section_path(node, body, parents, section_title_cache)
        block_texts.append(text)
        raw_blocks.append(
            {
                "section_path": section_path,
                "section_title": section_path[-1] if section_path else None,
                "section_kind": "jats",
                "locator": {
                    "jats_path": _element_locator(node, body, parents, sibling_indices),
                    "block_kind": _jats_block_kind(tag),
                },
            }
        )

    if not block_texts:
        return None

    canonical_text = "\n\n".join(block_texts)
    blocks: list[dict] = []
    offset = 0
    for index, (text, raw) in enumerate(zip(block_texts, raw_blocks, strict=True)):
        start = offset
        end = start + len(text)
        blocks.append(
            {
                **raw,
                "start_offset": start,
                "end_offset": end,
                "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
        offset = end + (2 if index < len(block_texts) - 1 else 0)

    return JATSBody(
        text=canonical_text,
        structure_source={"format": "jats-v1", "blocks": blocks},
    )


def extract_jats_body_text(article: ET.Element) -> str | None:
    """Extract plain text from a JATS article ``<body>``.

    Section titles and paragraph text are concatenated; tables and figures are
    reduced to their captions. Returns ``None`` when the article has no body.
    """
    extracted = extract_jats_body(article)
    return extracted.text if extracted is not None else None


def parse_pmc_xml_documents(xml: str) -> dict[str, JATSBody]:
    """Parse PMC XML into canonical text documents with JATS locators."""
    root = _safe_fromstring(xml)
    out: dict[str, JATSBody] = {}
    for article in root.findall(".//article"):
        pmcid = _article_pmcid(article)
        if not pmcid:
            continue
        body = extract_jats_body(article)
        if body is not None:
            out[pmcid] = body
    return out


def parse_pmc_xml(xml: str) -> dict[str, str]:
    """Parse an efetch ``db=pmc`` article set into PMCID -> body text.

    Only articles that expose a retrievable ``<body>`` (the open-access
    full-text signal) appear in the result.
    """
    return {pmcid: body.text for pmcid, body in parse_pmc_xml_documents(xml).items()}


def parse_idconv_json(data: object) -> dict[str, str]:
    """Map PMID -> PMCID from a PMC ID Converter response, skipping records
    that have no PMCID (errors or PubMed-only articles)."""
    if not isinstance(data, dict):
        raise ValueError("PMC ID Converter response must be a JSON object")
    records = data.get("records", [])
    if not isinstance(records, list):
        raise ValueError("PMC ID Converter records must be a JSON array")
    out: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("PMC ID Converter records must be JSON objects")
        pmid = record.get("pmid")
        pmcid = record.get("pmcid")
        if pmid and pmcid:
            if not isinstance(pmid, str) or not is_valid_pmid_token(pmid):
                raise ValueError("PMC ID Converter PMID must contain bounded ASCII digits")
            if (
                not isinstance(pmcid, str)
                or len(pmcid) > MAX_PMID_LENGTH
                or not pmcid.startswith("PMC")
                or not pmcid[3:].isascii()
                or not pmcid[3:].isdigit()
            ):
                raise ValueError("PMC ID Converter PMCID must be a bounded PMC accession")
            out[pmid] = pmcid
    return out


# --- HTTP layer (NCBI E-utilities) ------------------------------------------

# The converter rejects more than 200 IDs; keep EFetch GET URLs bounded too.
# https://pmc.ncbi.nlm.nih.gov/tools/id-converter-api/
NCBI_BATCH_SIZE = 200
NCBI_REQUEST_INTERVAL = 1 / 3
NCBI_MAX_ATTEMPTS = 3
NCBI_MAX_RETRY_DELAY = 30.0
MAX_NCBI_RESPONSE_BYTES = 50 * 1024 * 1024
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class _NCBIRequestGate:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._next_request_at = 0.0

    @contextmanager
    def request(self) -> Iterator[None]:
        with self._lock:
            delay = self._next_request_at - time.monotonic()
            if delay > NCBI_MAX_RETRY_DELAY:
                raise ImporterFetchError(
                    "NCBI asked us to wait before sending more requests. Please try again later."
                )
            if delay > 0:
                time.sleep(delay)
            self._next_request_at = time.monotonic() + NCBI_REQUEST_INTERVAL
        yield

    def defer(self, delay: float) -> None:
        with self._lock:
            self._next_request_at = max(self._next_request_at, time.monotonic() + delay)


# E-utilities allow 3 requests/s without a key. The converter documents no
# higher allowance, so all NCBI calls and retries share this process-local gate.
_request_gate = _NCBIRequestGate()


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    fallback = float(2 ** attempt)
    value = response.headers.get("Retry-After")
    if value is None:
        return fallback
    try:
        delay = float(value)
        if not math.isfinite(delay) or delay < 0:
            return fallback
    except ValueError:
        try:
            deadline = parsedate_to_datetime(value)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=UTC)
            delay = max(0.0, deadline.timestamp() - time.time())
        except (OverflowError, TypeError, ValueError):
            return fallback
    return delay


def _auth_params() -> dict[str, str]:
    params = {"tool": settings.ncbi_tool}
    if settings.ncbi_email:
        params["email"] = settings.ncbi_email
    if settings.ncbi_api_key:
        params["api_key"] = settings.ncbi_api_key
    return params


def _get(client: httpx.Client, url: str, params: dict[str, str]) -> httpx.Response:
    for attempt in range(NCBI_MAX_ATTEMPTS):
        with _request_gate.request():
            try:
                with client.stream(
                    "GET", url, params=params, timeout=settings.ncbi_request_timeout
                ) as response:
                    response.raise_for_status()
                    content_length = response.headers.get("Content-Length")
                    if content_length is not None:
                        try:
                            if int(content_length) > MAX_NCBI_RESPONSE_BYTES:
                                raise ImporterFetchError(
                                    "NCBI response exceeded maximum size limit"
                                )
                        except ValueError:
                            pass
                    chunks: list[bytes] = []
                    total_bytes = 0
                    for chunk in response.iter_bytes():
                        total_bytes += len(chunk)
                        if total_bytes > MAX_NCBI_RESPONSE_BYTES:
                            raise ImporterFetchError(
                                "NCBI response exceeded maximum size limit"
                            )
                        chunks.append(chunk)
                    forwarded_headers = [
                        (k, v)
                        for k, v in response.headers.multi_items()
                        if k.lower()
                        not in {"content-encoding", "transfer-encoding", "content-length"}
                    ]
                    return httpx.Response(
                        status_code=response.status_code,
                        headers=forwarded_headers,
                        content=b"".join(chunks),
                        request=response.request,
                    )
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in _RETRYABLE_STATUSES:
                    delay = _retry_delay(exc.response, attempt)
                    _request_gate.defer(delay)
                    if attempt < NCBI_MAX_ATTEMPTS - 1 and delay <= NCBI_MAX_RETRY_DELAY:
                        continue
                # HTTPX's exception includes the full URL and possibly API keys.
                if status == 429:
                    message = "NCBI is receiving too many requests. Wait a moment and try again."
                elif status >= 500:
                    message = f"NCBI is temporarily unavailable (HTTP {status}). Please try again."
                else:
                    message = (
                        f"NCBI rejected the article request (HTTP {status}). Please try again."
                    )
                raise ImporterFetchError(message) from exc
            except httpx.TransportError as exc:
                if attempt < NCBI_MAX_ATTEMPTS - 1:
                    _request_gate.defer(float(2 ** attempt))
                    continue
                if isinstance(exc, httpx.TimeoutException):
                    message = "NCBI took too long to respond. Please try again."
                else:
                    message = "Could not connect to NCBI. Please try again."
                raise ImporterFetchError(message) from exc
            except httpx.HTTPError as exc:
                raise ImporterFetchError("Could not connect to NCBI. Please try again.") from exc
    raise AssertionError("NCBI retry loop exhausted without a result")


def enforce_ncbi_batch_cap(ids: list[str], *, label: str = "PMIDs") -> None:
    if len(ids) > MAX_PMIDS_PER_REQUEST:
        raise ValidationError(
            f"At most {MAX_PMIDS_PER_REQUEST} {label} may be requested per import"
        )


def fetch_pubmed_metadata(
    client: httpx.Client, pmids: list[str]
) -> dict[str, PubMedMeta]:
    """Batched efetch ``db=pubmed`` -> PMID -> metadata."""
    enforce_ncbi_batch_cap(pmids, label="PMIDs")
    metadata: dict[str, PubMedMeta] = {}
    for batch in batched(pmids, NCBI_BATCH_SIZE):
        params = {
            **_auth_params(), "db": "pubmed", "retmode": "xml",
            "id": ",".join(batch), "retmax": str(len(batch)),
        }
        response = _get(client, f"{settings.ncbi_eutils_base}/efetch.fcgi", params)
        try:
            metadata.update(parse_pubmed_xml(response.text))
        except (ET.ParseError, DefusedXmlException) as exc:
            raise ImporterFetchError("NCBI PubMed returned malformed XML") from exc
    return metadata


def resolve_pmcids(client: httpx.Client, pmids: list[str]) -> dict[str, str]:
    """Batched PMC ID Converter -> PMID -> PMCID (only those with a PMCID)."""
    enforce_ncbi_batch_cap(pmids, label="PMIDs")
    pmcids: dict[str, str] = {}
    for batch in batched(pmids, NCBI_BATCH_SIZE):
        params = {
            **_auth_params(), "format": "json", "idtype": "pmid", "ids": ",".join(batch),
        }
        response = _get(client, settings.ncbi_idconv_base, params)
        try:
            pmcids.update(parse_idconv_json(response.json()))
        except (TypeError, ValueError) as exc:
            # A proxy or an overloaded upstream can return a successful HTTP status
            # with an HTML error page or an unexpected JSON shape. Treat that as an
            # upstream failure without copying its potentially sensitive body into
            # our API response.
            raise ImporterFetchError(
                "NCBI PMC ID Converter returned malformed JSON"
            ) from exc
    return pmcids


def fetch_pmc_fulltext(client: httpx.Client, pmcids: list[str]) -> dict[str, str]:
    """Batched efetch ``db=pmc`` -> PMCID -> body text (open-access only)."""
    return {pmcid: body.text for pmcid, body in fetch_pmc_documents(client, pmcids).items()}


def fetch_pmc_documents(
    client: httpx.Client,
    pmcids: list[str],
) -> dict[str, JATSBody]:
    """Batched PMC fetch retaining canonical JATS section/paragraph locators."""
    enforce_ncbi_batch_cap(pmcids, label="PMCIDs")
    documents: dict[str, JATSBody] = {}
    for batch in batched(pmcids, NCBI_BATCH_SIZE):
        ids = ",".join(pmcid.removeprefix("PMC") for pmcid in batch)
        params = {
            **_auth_params(), "db": "pmc", "retmode": "xml",
            "id": ids, "retmax": str(len(batch)),
        }
        response = _get(client, f"{settings.ncbi_eutils_base}/efetch.fcgi", params)
        try:
            documents.update(parse_pmc_xml_documents(response.text))
        except (ET.ParseError, DefusedXmlException) as exc:
            raise ImporterFetchError("NCBI PMC returned malformed XML") from exc
    return documents
