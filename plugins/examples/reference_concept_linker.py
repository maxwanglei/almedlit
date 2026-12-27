"""Reference external acquisition plugin for `concept_linking` margin scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from al_medlit.core.exceptions import ValidationError
from al_medlit.workflow import models
from al_medlit.workflow.acquisition.contracts import PluginDescriptor, UtilityContext
from al_medlit.workflow.acquisition.registries import AcquisitionRegistryBundle


def _extract_ranked_candidates(candidate: models.FeedbackCandidate) -> list[dict[str, Any]] | None:
    if not isinstance(candidate.explanation, dict) or "candidates" not in candidate.explanation:
        return None
    raw_list = candidate.explanation["candidates"]
    if not isinstance(raw_list, list):
        raise ValidationError("explanation.candidates must be a list of candidate objects")
    parsed: list[dict[str, Any]] = []
    for entry in raw_list:
        if not isinstance(entry, dict):
            raise ValidationError("Each entry in explanation.candidates must be an object")
        cid, raw_score = entry.get("concept_id"), entry.get("score")
        if not isinstance(cid, str) or not cid.strip():
            raise ValidationError("Candidate concept_id must be a non-empty string")
        if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
            raise ValidationError("Candidate score must be a finite number")
        if not math.isfinite(float(raw_score)):
            raise ValidationError("Candidate score must be a finite number")
        parsed.append({**entry, "concept_id": cid, "score": float(raw_score)})
    return sorted(parsed, key=lambda item: float(item["score"]), reverse=True)


@dataclass(frozen=True)
class ReferenceConceptMarginUtility:
    key: str = "reference_concept_margin"
    descriptor: PluginDescriptor = field(
        default_factory=lambda: PluginDescriptor(
            key="reference_concept_margin",
            kind="utility",
            label="Reference Concept Margin",
            description="Scores concept_linking items by 1.0 - (top1_score - top2_score).",
            compatible_task_kinds=("concept_linking",),
        )
    )

    def score(
        self, context: UtilityContext
    ) -> list[tuple[models.DatasetItem, float, dict[str, Any]]]:
        by_item = {
            c.dataset_item_id: ranked
            for c in reversed(context.candidates)
            if (ranked := _extract_ranked_candidates(c)) is not None
        }
        results: list[tuple[models.DatasetItem, float, dict[str, Any]]] = []
        for item in context.eligible_items:
            if item.id not in by_item:
                raise ValidationError(f"Item {item.id} lacks explanation.candidates for {self.key}")
            ranked = by_item[item.id]
            top1 = float(ranked[0]["score"]) if len(ranked) >= 1 else 0.0
            top2 = float(ranked[1]["score"]) if len(ranked) >= 2 else 0.0
            results.append((item, 1.0 - (top1 - top2), {
                "strategy": self.key,
                "top1_concept_id": ranked[0]["concept_id"] if ranked else None,
                "top1_source_tier": ranked[0].get("source_tier") if ranked else None,
                "top1_score": top1,
                "top2_score": top2,
            }))
        return results


def register_plugin(registries: AcquisitionRegistryBundle) -> None:
    """Entry-point registrar for `al_medlit.acquisition_plugins`."""
    registries.acquisition_utilities.register(ReferenceConceptMarginUtility())
