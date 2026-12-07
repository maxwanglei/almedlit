from typing import Annotated, Literal

from pydantic import BaseModel, Field

from al_medlit.importers.pubmed import MAX_PMID_LENGTH

MAX_PMIDS_PER_REQUEST = 1000
BoundedPmidStr = Annotated[str, Field(max_length=MAX_PMID_LENGTH)]

ImportStatus = Literal["full_text", "abstract_only", "not_found", "error"]


class ImportPreviewRequest(BaseModel):
    pmids: list[BoundedPmidStr] = Field(default_factory=list, max_length=MAX_PMIDS_PER_REQUEST)


class ImportPreviewItem(BaseModel):
    pmid: str
    title: str = ""
    journal: str = ""
    year: str = ""
    pmcid: str | None = None
    status: ImportStatus
    has_full_text: bool = False
    has_abstract: bool = False


class ImportPreviewResponse(BaseModel):
    items: list[ImportPreviewItem] = Field(default_factory=list)


class ImportRequest(BaseModel):
    pmids: list[BoundedPmidStr] = Field(default_factory=list, max_length=MAX_PMIDS_PER_REQUEST)
    include_abstract_only: bool = False


class ImportOutcome(BaseModel):
    pmid: str
    status: ImportStatus
    title: str = ""
    document_id: int | None = None
    reason: str | None = None


class ImportResponse(BaseModel):
    created: list[ImportOutcome] = Field(default_factory=list)
    skipped: list[ImportOutcome] = Field(default_factory=list)
