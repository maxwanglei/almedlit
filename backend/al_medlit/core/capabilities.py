from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Capability:
    key: str
    label: str
    depends_on: tuple[str, ...] = ()
    requires_profile: str = "any"
    requires_team: bool = False


CAPABILITIES: dict[str, Capability] = {
    c.key: c
    for c in [
        Capability("annotation", "Annotation"),
        Capability(
            "multi_annotator_iaa",
            "Multi-annotator IAA",
            depends_on=("annotation",),
            requires_team=True,
        ),
        Capability(
            "training",
            "Model training",
            depends_on=("lineage",),
        ),
        Capability(
            "inference",
            "Inference",
            depends_on=("training", "lineage"),
        ),
        Capability(
            "active_learning",
            "Active learning",
            depends_on=("annotation", "lineage"),
        ),
        Capability(
            "co_learning",
            "Co-learning",
            depends_on=("annotation", "lineage"),
        ),
        Capability("lineage", "Lineage"),
        Capability("export", "Export", depends_on=("annotation",)),
        Capability(
            "hpc_training",
            "HPC training",
            depends_on=("training",),
            requires_profile="lab",
        ),
        Capability(
            "llm_serving",
            "LLM serving",
            depends_on=("inference",),
            requires_profile="lab",
        ),
    ]
}

PRESETS: dict[str, set[str]] = {
    "annotate": {"annotation"},
    "train": {"training"},
    "annotate_train": {"annotation", "export", "training", "inference"},
    "annotate_train_al": {
        "annotation",
        "export",
        "training",
        "inference",
        "active_learning",
    },
    "full": set(CAPABILITIES),
}


def normalize_deployment_profile(profile: str | None) -> str:
    """Return a canonical lowercase deployment profile identifier."""
    return (profile or "").strip().lower()


def validate_capability_selection(
    preset: str,
    overrides: Iterable[str] | None = None,
) -> list[str]:
    """Validate preset and overrides, rejecting overrides on non-custom presets."""
    valid_presets = set(PRESETS) | {"custom"}
    if preset not in valid_presets:
        raise ValueError(f"Unknown preset '{preset}'")
    deduped = list(dict.fromkeys(overrides or ()))
    unknown = set(deduped) - set(CAPABILITIES)
    if unknown:
        raise ValueError(f"Unknown capability keys: {sorted(unknown)}")
    if preset != "custom" and deduped:
        raise ValueError("Capability overrides are supported only with the 'custom' preset")
    return deduped if preset == "custom" else []


def preset_keys(preset: str, overrides: list[str] | None = None) -> set[str]:
    if preset == "custom":
        keys = set(overrides or [])
        unknown = keys - set(CAPABILITIES)
        if unknown:
            raise ValueError(f"Unknown capability '{sorted(unknown)[0]}'")
        return keys
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'")
    return set(PRESETS[preset])


def close_dependencies(keys: set[str]) -> set[str]:
    """Add all transitive dependencies for the selected project modules."""
    result = set(keys)
    changed = True
    while changed:
        changed = False
        for key in list(result):
            if key not in CAPABILITIES:
                raise ValueError(f"Unknown capability '{key}'")
            for dep in CAPABILITIES[key].depends_on:
                if dep not in result:
                    result.add(dep)
                    changed = True
    return result


def _profile_satisfies(required: str, profile: str) -> bool:
    if required == "any":
        return True
    return normalize_deployment_profile(profile) == required


def filter_by_environment(
    keys: set[str],
    *,
    profile: str,
    workspace_kind: str,
) -> set[str]:
    normalized_profile = normalize_deployment_profile(profile)
    out = set()
    for key in keys:
        capability = CAPABILITIES[key]
        if not _profile_satisfies(capability.requires_profile, normalized_profile):
            continue
        if capability.requires_team and workspace_kind != "team":
            continue
        out.add(key)
    return out


def effective_capabilities(
    selected: set[str],
    *,
    profile: str,
    workspace_kind: str,
) -> set[str]:
    return filter_by_environment(
        close_dependencies(selected),
        profile=profile,
        workspace_kind=workspace_kind,
    )
