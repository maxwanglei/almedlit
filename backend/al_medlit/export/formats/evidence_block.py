from collections import defaultdict
from collections.abc import Iterable, Sequence

from sqlalchemy.orm import Session, joinedload

from al_medlit.core.exceptions import ValidationError
from al_medlit.corpus.models import Document, DocumentSentence
from al_medlit.evidence.models import EvidenceTargetVersion
from al_medlit.export.registry import ExportContext
from al_medlit.training.windowing import (
    EvidenceBlockWindowBuilder,
    GoldBlockRange,
    ReviewedInterval,
    TargetCondition,
    WindowBuilderConfig,
    WindowBuildError,
    WindowSentenceInput,
)

_SQL_IN_BATCH_SIZE = 500


def _chunked(values: Iterable[int], size: int = _SQL_IN_BATCH_SIZE) -> Iterable[list[int]]:
    batch: list[int] = []
    for value in values:
        batch.append(value)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _load_by_ids(
    db: Session,
    model,
    ids: Iterable[int],
    *,
    options: Sequence = (),
) -> dict[int, object]:
    unique_ids = sorted(set(ids))
    if not unique_ids:
        return {}
    loaded: dict[int, object] = {}
    for batch in _chunked(unique_ids):
        query = db.query(model).filter(model.id.in_(batch))
        if options:
            query = query.options(*options)
        for row in query.all():
            loaded[row.id] = row
    return loaded


def _load_sentences_by_structure_version(
    db: Session,
    structure_version_ids: Iterable[int],
) -> dict[int, list[DocumentSentence]]:
    unique_ids = sorted(set(structure_version_ids))
    if not unique_ids:
        return {}
    grouped: dict[int, list[DocumentSentence]] = defaultdict(list)
    for batch in _chunked(unique_ids):
        rows = (
            db.query(DocumentSentence)
            .filter(DocumentSentence.structure_version_id.in_(batch))
            .options(
                joinedload(DocumentSentence.paragraph),
                joinedload(DocumentSentence.section),
            )
            .order_by(DocumentSentence.structure_version_id, DocumentSentence.ordinal)
            .all()
        )
        for row in rows:
            grouped[row.structure_version_id].append(row)
    return grouped


def _coerce_int_option(options: dict, key: str, default: int) -> int:
    raw = options.get(key, default)
    if isinstance(raw, bool):
        raise ValidationError("Invalid training window options")
    return int(raw)


class EvidenceBlocksJSONLFormat:
    key = "evidence-blocks-v1"
    content_type = "application/x-ndjson"
    extension = "jsonl"

    def iter_rows(self, context: ExportContext):
        annotation_set = context.annotation_set
        if annotation_set is None:
            raise ValidationError("evidence-blocks-v1 requires an annotation set")
        splits = {
            document.document_id: document.split
            for document in annotation_set.corpus_snapshot.documents
        }
        documents_by_id = _load_by_ids(
            context.db,
            Document,
            (item.document_id for item in annotation_set.items),
        )
        target_versions_by_id = _load_by_ids(
            context.db,
            EvidenceTargetVersion,
            (item.target_version_id for item in annotation_set.items),
            options=(joinedload(EvidenceTargetVersion.target),),
        )
        for item in annotation_set.items:
            document = documents_by_id.get(item.document_id)
            target_version = target_versions_by_id.get(item.target_version_id)
            if (
                document is None
                or target_version is None
                or target_version.target is None
                or item.document_id not in splits
            ):
                continue
            target = target_version.target
            yield {
                "schema_version": "evidence-blocks-v1",
                "document_id": item.document_id,
                "split": splits[item.document_id],
                "source_document_id": document.external_id,
                "target": {
                    "id": target_version.id,
                    "key": target.key,
                    "name": target.name,
                    "text": target_version.text,
                },
                "block": {
                    "start_sentence_ordinal": item.start_sentence_ordinal,
                    "end_sentence_ordinal": item.end_sentence_ordinal,
                    "text": item.block_text,
                    "section_paths": item.section_paths,
                    "char_start": item.start_char,
                    "char_end": item.end_char,
                    "labels": item.labels,
                },
                "provenance": {
                    "structure_version_id": item.structure_version_id,
                    "annotation_id": item.source_annotation_id,
                    "annotation_set_id": annotation_set.id,
                    "corpus_snapshot_id": annotation_set.corpus_snapshot_id,
                    "guideline_version_id": item.guideline_version_id,
                    "source": item.source,
                },
            }


class TrainingWindowsJSONLFormat:
    key = "training-windows-v1"
    content_type = "application/x-ndjson"
    extension = "jsonl"

    def iter_rows(self, context: ExportContext):
        annotation_set = context.annotation_set
        if annotation_set is None:
            raise ValidationError("training-windows-v1 requires an annotation set")
        options = context.options
        try:
            config = WindowBuilderConfig(
                max_tokens=_coerce_int_option(options, "max_tokens", 4096),
                overlap_tokens=_coerce_int_option(options, "overlap_tokens", 512),
                reserved_special_tokens=_coerce_int_option(
                    options, "reserved_special_tokens", 4
                ),
                target_conditioning=bool(options.get("target_conditioning", True)),
            )
        except (ValueError, TypeError, OverflowError, WindowBuildError) as exc:
            raise ValidationError(f"Invalid training window options: {exc}") from exc
        # Export-time counts are deterministic estimates. The trainer invokes the
        # same builder with its exact pinned tokenizer before launching a job.
        builder = EvidenceBlockWindowBuilder(_whitespace_token_count, config)
        blocks_by_scope = defaultdict(list)
        for item in annotation_set.items:
            blocks_by_scope[(item.document_id, item.target_version_id)].append(item)
        reviews_by_scope = defaultdict(list)
        reviewed_doc_ids: set[int] = set()
        for region in annotation_set.reviewed_regions:
            reviews_by_scope[(region.document_id, region.target_version_id)].append(region)
            reviewed_doc_ids.add(region.document_id)

        reviewed_snapshot_docs = [
            snapshot_document
            for snapshot_document in annotation_set.corpus_snapshot.documents
            if snapshot_document.document_id in reviewed_doc_ids
        ]
        if not reviewed_snapshot_docs:
            return

        documents_by_id = _load_by_ids(
            context.db,
            Document,
            (snapshot_document.document_id for snapshot_document in reviewed_snapshot_docs),
        )
        sentences_by_sv = _load_sentences_by_structure_version(
            context.db,
            (
                snapshot_document.structure_version_id
                for snapshot_document in reviewed_snapshot_docs
            ),
        )
        target_versions_by_id = _load_by_ids(
            context.db,
            EvidenceTargetVersion,
            annotation_set.target_version_ids,
            options=(joinedload(EvidenceTargetVersion.target),),
        )

        for snapshot_document in reviewed_snapshot_docs:
            document = documents_by_id.get(snapshot_document.document_id)
            if document is None:
                continue
            sentences = sentences_by_sv.get(snapshot_document.structure_version_id, [])
            sentence_inputs = [
                WindowSentenceInput(
                    id=sentence.id,
                    ordinal=sentence.ordinal,
                    paragraph_ordinal=(
                        sentence.paragraph.ordinal if sentence.paragraph is not None else 0
                    ),
                    section_path=(
                        tuple(sentence.section.path or [])
                        if sentence.section is not None
                        else ()
                    ),
                    text=document.text[sentence.start_offset : sentence.end_offset],
                    start_char=sentence.start_offset,
                    end_char=sentence.end_offset,
                )
                for sentence in sentences
            ]
            for target_version_id in annotation_set.target_version_ids:
                reviewed_regions = reviews_by_scope[(document.id, target_version_id)]
                if not reviewed_regions:
                    # A corpus snapshot may contain documents that were never
                    # assigned for every target. Do not emit all-IGNORE training
                    # windows for those unreviewed scopes.
                    continue
                target_version = target_versions_by_id.get(target_version_id)
                if (
                    target_version is None
                    or target_version.target is None
                    or target_version.target.project_id != context.project_id
                ):
                    continue
                result = builder.build(
                    document_id=document.id,
                    structure_version_id=snapshot_document.structure_version_id,
                    target=TargetCondition(
                        id=target_version.id,
                        key=target_version.target.key,
                        name=target_version.target.name,
                        text=target_version.text,
                    ),
                    sentences=sentence_inputs,
                    gold_blocks=[
                        GoldBlockRange(
                            id=item.id,
                            start_ordinal=item.start_sentence_ordinal,
                            end_ordinal=item.end_sentence_ordinal,
                        )
                        for item in blocks_by_scope[(document.id, target_version_id)]
                    ],
                    reviewed_intervals=[
                        ReviewedInterval(
                            start_ordinal=region.start_sentence_ordinal,
                            end_ordinal=region.end_sentence_ordinal,
                        )
                        for region in reviewed_regions
                    ],
                )
                for window in result.windows:
                    if all(sentence.label == "IGNORE" for sentence in window.sentences):
                        continue
                    yield {
                        "schema_version": "training-windows-v1",
                        "document_id": document.id,
                        "structure_version_id": snapshot_document.structure_version_id,
                        "target": {
                            "id": target_version.id,
                            "key": target_version.target.key,
                            "name": target_version.target.name,
                            "text": target_version.text,
                        },
                        "split": snapshot_document.split,
                        "window": {
                            "id": window.id,
                            "start_sentence_ordinal": window.start_sentence_ordinal,
                            "end_sentence_ordinal": window.end_sentence_ordinal,
                            "token_count_estimate": window.token_count,
                        },
                        "sentences": [
                            {
                                "id": sentence.id,
                                "ordinal": sentence.ordinal,
                                "paragraph_ordinal": sentence.paragraph_ordinal,
                                "section_path": list(sentence.section_path),
                                "text": sentence.text,
                                "label": sentence.label,
                                "reviewed": sentence.reviewed,
                            }
                            for sentence in window.sentences
                        ],
                        "provenance": {
                            "corpus_snapshot_id": annotation_set.corpus_snapshot_id,
                            "annotation_set_id": annotation_set.id,
                            "guideline_version_ids": annotation_set.guideline_version_ids,
                            "window_builder": "evidence-block-window-builder-v1",
                            "token_counting": "whitespace-estimate-v1",
                        },
                    }


def _whitespace_token_count(text: str) -> int:
    return max(1, len(text.split()))
