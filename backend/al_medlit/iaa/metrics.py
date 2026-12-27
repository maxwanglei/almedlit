"""Pure inter-annotator agreement metric functions.

Each function operates on plain Python structures so it can be unit-tested
without a database or web framework. An "item" is a dict mapping each annotator
who rated that item's document to the category (label) they assigned; absence of
a span for a rater who reviewed the document is represented by the sentinel
category produced in alignment.py.
"""

import itertools
from collections.abc import Mapping

from al_medlit.iaa import alignment


def percent_agreement(items, annotators):
    """Average pairwise observed agreement across items where both raters are present."""
    pairs = list(itertools.combinations(annotators, 2))
    if not items or not pairs:
        return None

    total = 0
    agree = 0
    for row in items:
        for first, second in pairs:
            if first not in row or second not in row:
                continue
            total += 1
            if row[first] == row[second]:
                agree += 1
    return agree / total if total else None


def cohens_kappa(items, annotator_a, annotator_b):
    """Cohen's kappa between two annotators over items both rated."""
    shared_rows = [
        row for row in items if annotator_a in row and annotator_b in row
    ]
    count = len(shared_rows)
    if count == 0:
        return None

    labels_a = [row[annotator_a] for row in shared_rows]
    labels_b = [row[annotator_b] for row in shared_rows]
    categories = set(labels_a) | set(labels_b)
    observed = sum(1 for x, y in zip(labels_a, labels_b, strict=True) if x == y) / count
    expected = 0.0
    for category in categories:
        prop_a = labels_a.count(category) / count
        prop_b = labels_b.count(category) / count
        expected += prop_a * prop_b

    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def fleiss_kappa(items, annotators):
    """Fleiss' kappa over items rated by two or more annotators.

    Each item uses the subset of ``annotators`` present in its row (``n_i >= 2``).
    When every item has the same rater set, this reduces identically to standard
    fixed-rater Fleiss' kappa.
    """
    if not items or len(annotators) < 2:
        return None

    category_totals: dict[str, int] = {}
    agreement_per_item: list[float] = []
    total_ratings = 0

    for row in items:
        present = [annotator for annotator in annotators if annotator in row]
        n_i = len(present)
        if n_i < 2:
            continue

        counts: dict[str, int] = {}
        for annotator in present:
            label = row[annotator]
            counts[label] = counts.get(label, 0) + 1
            category_totals[label] = category_totals.get(label, 0) + 1
        total_ratings += n_i
        sum_squares = sum(value * value for value in counts.values())
        agreement_per_item.append((sum_squares - n_i) / (n_i * (n_i - 1)))

    if not agreement_per_item or total_ratings == 0:
        return None

    mean_agreement = sum(agreement_per_item) / len(agreement_per_item)
    expected = sum(
        (category_totals[category] / total_ratings) ** 2
        for category in sorted(category_totals)
    )
    if expected >= 1.0:
        return 1.0 if mean_agreement >= 1.0 else 0.0
    return (mean_agreement - expected) / (1 - expected)


def pairwise_span_f1(
    spans_by_annotator,
    annotators,
    rated_documents: Mapping[str, set[int]] | None = None,
):
    """Average label-agnostic exact-match F1 over all annotator pairs.

    ``spans_by_annotator`` maps annotator id to a set of aligned item keys.
    When ``rated_documents`` is provided, each pair is compared only over
    documents both annotators rated, and pairs with no shared documents are
    skipped.
    """
    pairs = list(itertools.combinations(annotators, 2))
    if not pairs:
        return None

    scores = []
    for first, second in pairs:
        spans_first = spans_by_annotator.get(first, set())
        spans_second = spans_by_annotator.get(second, set())
        if rated_documents is not None:
            shared_docs = set(rated_documents.get(first, ())) & set(
                rated_documents.get(second, ())
            )
            if not shared_docs:
                continue
            spans_first = {
                key
                for key in spans_first
                if alignment.item_document_id(key) in shared_docs
            }
            spans_second = {
                key
                for key in spans_second
                if alignment.item_document_id(key) in shared_docs
            }
        denom = len(spans_first) + len(spans_second)
        if denom == 0:
            scores.append(1.0)
            continue
        matched = len(spans_first & spans_second)
        scores.append(2 * matched / denom)
    return sum(scores) / len(scores) if scores else None
