"""Orchestration for the PubMed/PMC importer: preview and import.

Preview classifies PMIDs without writes; import persists the user's selection.
Previously imported papers can be reused without fetching them again.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from al_medlit.auth.models import User
from al_medlit.auth.tenancy import assert_project_member, lock_project_member_for_mutation
from al_medlit.core.database import begin_savepoint
from al_medlit.core.exceptions import ConflictError, UnauthorizedError, ValidationError
from al_medlit.corpus import service as corpus_service
from al_medlit.corpus.models import Document
from al_medlit.corpus.schemas import MAX_DOCUMENT_TITLE_LENGTH, DocumentCreate
from al_medlit.importers import pubmed
from al_medlit.importers.pubmed import JATSBody, PubMedMeta
from al_medlit.importers.schemas import (
    ImportOutcome,
    ImportPreviewItem,
    ImportResponse,
)
from al_medlit.project import service as project_service


def normalize_pmids(pmids: list[str]) -> list[str]:
    """Strip whitespace and ``PMID:`` prefixes, keep bounded digit-only tokens, dedupe."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in pmids:
        token = pubmed.normalize_pmid_token(raw)
        if token is not None and token not in seen:
            seen.add(token)
            out.append(token)
    return out


def _gather(
    client: httpx.Client, pmids: list[str]
) -> tuple[dict[str, PubMedMeta], dict[str, str], dict[str, JATSBody]]:
    """Fetch metadata, PMID->PMCID, and PMCID->body text for the PMIDs."""
    metadata = pubmed.fetch_pubmed_metadata(client, pmids)
    pmcids = pubmed.resolve_pmcids(client, pmids)
    fulltext = pubmed.fetch_pmc_documents(client, list(pmcids.values()))
    return metadata, pmcids, fulltext


@dataclass(frozen=True)
class ImportActor:
    user_id: int
    session_version: int


@dataclass(frozen=True)
class ProjectPaper:
    id: int
    title: str
    source: str | None
    journal: str
    year: str
    pmcid: str | None


@dataclass(frozen=True)
class FetchedImport:
    pmids: list[str]
    metadata: dict[str, PubMedMeta]
    pmcids: dict[str, str]
    fulltext: dict[str, JATSBody]


_PMID_QUERY_BATCH_SIZE = 500


def project_documents_by_pmid(
    db: Session, project_id: int, pmids: list[str],
) -> dict[str, ProjectPaper]:
    if not pmids:
        return {}
    unique_pmids = list(dict.fromkeys(pmids))
    existing: dict[str, ProjectPaper] = {}
    for offset in range(0, len(unique_pmids), _PMID_QUERY_BATCH_SIZE):
        batch = unique_pmids[offset : offset + _PMID_QUERY_BATCH_SIZE]
        rows = db.execute(
            select(
                Document.external_id,
                Document.id,
                Document.title,
                Document.source,
                Document.metadata_["journal"].as_string(),
                Document.metadata_["year"].as_string(),
                Document.metadata_["pmcid"].as_string(),
            )
            .where(Document.project_id == project_id, Document.external_id.in_(batch))
            .order_by(Document.id)
        )
        for pmid, document_id, title, source, journal, year, pmcid in rows:
            existing[pmid] = ProjectPaper(
                id=document_id, title=title or "", source=source,
                journal=str(journal or ""), year=str(year or ""), pmcid=pmcid,
            )
    return existing


def fetch_import(
    client: httpx.Client, pmids: list[str], *, existing: dict[str, ProjectPaper],
) -> FetchedImport:
    pubmed.enforce_ncbi_batch_cap(pmids, label="PMIDs")
    normalized = normalize_pmids(pmids)
    missing = [pmid for pmid in normalized if pmid not in existing]
    metadata, pmcids, fulltext = _gather(client, missing) if missing else ({}, {}, {})
    return FetchedImport(normalized, metadata, pmcids, fulltext)


def revalidate_import_actor(db: Session, project_id: int, actor: ImportActor) -> User:
    user = db.query(User).filter(User.id == actor.user_id).populate_existing().first()
    if user is None or not user.is_active or user.session_version != actor.session_version:
        raise UnauthorizedError("Invalid or expired token")
    assert_project_member(db, user, project_id, min_role="manager")
    return user


def _lock_import(db: Session, project_id: int) -> None:
    # This namespace serializes import deduplication without locking annotation policy.
    if db.get_bind().dialect.name == "postgresql":
        db.execute(
            text("SELECT pg_advisory_xact_lock(:namespace, :project_id)"),
            {"namespace": 0x414C494D, "project_id": project_id},
        )


def preview_import(
    client: httpx.Client, pmids: list[str], *, existing: dict[str, ProjectPaper] | None = None,
) -> list[ImportPreviewItem]:
    pubmed.enforce_ncbi_batch_cap(pmids, label="PMIDs")
    normalized = normalize_pmids(pmids)
    existing = existing or {}
    missing = [pmid for pmid in normalized if pmid not in existing]
    metadata, pmcids, fulltext = _gather(client, missing) if missing else ({}, {}, {})

    items: list[ImportPreviewItem] = []
    for pmid in normalized:
        if pmid in existing:
            document = existing[pmid]
            full_text = document.source == "pmc"
            items.append(ImportPreviewItem(
                pmid=pmid, title=document.title or "",
                status="full_text" if full_text else "abstract_only",
                has_full_text=full_text, has_abstract=not full_text,
                journal=document.journal,
                year=document.year,
                pmcid=document.pmcid,
            ))
            continue
        meta = metadata.get(pmid)
        if meta is None:
            items.append(ImportPreviewItem(pmid=pmid, status="not_found"))
            continue
        pmcid = pmcids.get(pmid)
        has_full_text = bool(pmcid and pmcid in fulltext)
        has_abstract = bool(meta.abstract)
        status = "full_text" if has_full_text else "abstract_only" if has_abstract else "error"
        items.append(
            ImportPreviewItem(
                pmid=pmid,
                title=meta.title,
                journal=meta.journal,
                year=meta.year,
                pmcid=pmcid,
                status=status,
                has_full_text=has_full_text,
                has_abstract=has_abstract,
            )
        )
    return items


def run_import(
    db: Session,
    project_id: int,
    fetched: FetchedImport,
    include_abstract_only: bool,
    *,
    actor: ImportActor,
) -> ImportResponse:
    """Persist fetched papers and personal assignments in the caller's transaction."""
    pubmed.enforce_ncbi_batch_cap(fetched.pmids, label="PMIDs")
    user = revalidate_import_actor(db, project_id, actor)
    lock_project_member_for_mutation(db, user, project_id, min_role="manager")
    if user.session_version != actor.session_version:
        raise UnauthorizedError("Invalid or expired token")
    _lock_import(db, project_id)
    existing = project_documents_by_pmid(db, project_id, fetched.pmids)
    normalized = fetched.pmids
    metadata, pmcids, fulltext = fetched.metadata, fetched.pmcids, fetched.fulltext

    response = ImportResponse()
    for pmid in normalized:
        if pmid in existing:
            _append_duplicate_skip(response, pmid=pmid, document=existing[pmid])
            continue
        meta = metadata.get(pmid)
        if meta is None:
            response.skipped.append(
                ImportOutcome(pmid=pmid, status="not_found", reason="No PubMed record")
            )
            continue

        bounded_title = meta.title[:MAX_DOCUMENT_TITLE_LENGTH]
        pmcid = pmcids.get(pmid)
        body = fulltext.get(pmcid) if pmcid else None

        if body:
            _import_single_document(
                db,
                response,
                project_id=project_id,
                pmid=pmid,
                outcome_status="full_text",
                title=bounded_title,
                text=body.text,
                source="pmc",
                metadata={
                    "has_full_text": True,
                    "pmcid": pmcid,
                    "journal": meta.journal,
                    "year": meta.year,
                },
                structure_source_metadata=body.structure_source,
            )
            continue

        if meta.abstract and include_abstract_only:
            _import_single_document(
                db,
                response,
                project_id=project_id,
                pmid=pmid,
                outcome_status="abstract_only",
                title=bounded_title,
                text=meta.abstract,
                source="pubmed_abstract",
                metadata={
                    "has_full_text": False,
                    "journal": meta.journal,
                    "year": meta.year,
                },
            )
            continue

        reason = (
            "Abstract-only, not selected for import"
            if meta.abstract
            else "No full text or abstract available"
        )
        response.skipped.append(
            ImportOutcome(
                pmid=pmid,
                status="abstract_only" if meta.abstract else "error",
                title=bounded_title,
                reason=reason,
            )
        )

    project_service.ensure_personal_project_self_assignments(
        db,
        project_id,
        user,
        document_ids=[
            item.document_id for item in response.created if item.document_id is not None
        ],
        assigned_by_user=user,
        commit=False,
    )
    return response


def _append_duplicate_skip(
    response: ImportResponse,
    *,
    pmid: str,
    document: Document | None,
    fallback_status: str = "abstract_only",
    fallback_title: str = "",
) -> None:
    if document is not None:
        status = "full_text" if document.source == "pmc" else "abstract_only"
        title = document.title or ""
        document_id = document.id
    else:
        status = fallback_status
        title = fallback_title
        document_id = None
    response.skipped.append(
        ImportOutcome(
            pmid=pmid,
            status=status,
            title=title,
            document_id=document_id,
            reason="Duplicate: already in this project; available to reuse",
        )
    )


def _validation_error_reason(exc: PydanticValidationError | ValidationError) -> str:
    if isinstance(exc, PydanticValidationError):
        errors = exc.errors()
        if errors:
            parts: list[str] = []
            for err in errors:
                loc = ".".join(str(part) for part in err.get("loc", ()))
                msg = str(err.get("msg", "")).strip()
                if loc and msg:
                    parts.append(f"{loc}: {msg}")
                elif msg:
                    parts.append(msg)
            if parts:
                return "; ".join(parts)
    message = str(exc).strip()
    return message or "Document validation failed"


def _import_single_document(
    db: Session,
    response: ImportResponse,
    *,
    project_id: int,
    pmid: str,
    outcome_status: str,
    title: str,
    text: str,
    source: str,
    metadata: dict,
    structure_source_metadata: dict | None = None,
) -> None:
    try:
        with begin_savepoint(db):
            doc = _create_document(
                db,
                project_id,
                pmid,
                title=title,
                text=text,
                source=source,
                metadata=metadata,
                structure_source_metadata=structure_source_metadata,
            )
    except (ConflictError, IntegrityError):
        winner = project_documents_by_pmid(db, project_id, [pmid]).get(pmid)
        _append_duplicate_skip(
            response,
            pmid=pmid,
            document=winner,
            fallback_status=outcome_status,
            fallback_title=title,
        )
        return
    except (PydanticValidationError, ValidationError) as exc:
        response.skipped.append(
            ImportOutcome(
                pmid=pmid,
                status="error",
                title=title,
                reason=_validation_error_reason(exc),
            )
        )
        return
    response.created.append(
        ImportOutcome(
            pmid=pmid,
            status=outcome_status,
            title=title,
            document_id=doc.id,
        )
    )


def _create_document(
    db: Session,
    project_id: int,
    pmid: str,
    *,
    title: str,
    text: str,
    source: str,
    metadata: dict,
    structure_source_metadata: dict | None = None,
) -> Document:
    bounded_title = title[:MAX_DOCUMENT_TITLE_LENGTH] if title else None
    return corpus_service.create_document(
        db,
        DocumentCreate(
            project_id=project_id,
            external_id=pmid,
            title=bounded_title,
            text=text,
            source=source,
            metadata_=metadata,
        ),
        structure_source_metadata=structure_source_metadata,
        commit=False,
    )
