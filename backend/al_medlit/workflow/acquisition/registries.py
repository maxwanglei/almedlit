"""Typed registries and external entry-point loader for acquisition seams."""

from __future__ import annotations

import importlib.metadata
import logging
from dataclasses import dataclass
from typing import Any

from al_medlit.core.exceptions import ValidationError

from .contracts import (
    AcquisitionUtilityPlugin,
    CertificateEvaluatorPlugin,
    OperatingModeDescriptor,
    PluginDescriptor,
    PluginKind,
    SamplingLawPlugin,
    SignalProducerPlugin,
)

logger = logging.getLogger(__name__)


class OperatingModeRegistry:
    def __init__(self) -> None:
        self._modes: dict[str, OperatingModeDescriptor] = {}
        self._builtin_keys: frozenset[str] = frozenset()

    def lock_builtin_keys(self) -> frozenset[str]:
        if not self._builtin_keys:
            self._builtin_keys = frozenset(self._modes)
        return self._builtin_keys

    @property
    def builtin_keys(self) -> frozenset[str]:
        return self._builtin_keys

    def _snapshot(self) -> dict[str, OperatingModeDescriptor]:
        return dict(self._modes)

    def _restore(self, snapshot: dict[str, OperatingModeDescriptor]) -> None:
        self._modes = dict(snapshot)

    def register(
        self,
        mode: OperatingModeDescriptor,
        *,
        replace: bool = False,
    ) -> None:
        if not isinstance(mode.key, str) or not mode.key.strip():
            raise ValidationError("Operating mode key cannot be empty")
        if mode.key in self._modes and not replace:
            raise ValidationError(f"Operating mode '{mode.key}' is already registered")
        self._modes[mode.key] = mode

    def unregister(self, key: str) -> None:
        self._modes.pop(key, None)

    def get(self, key: str) -> OperatingModeDescriptor:
        try:
            return self._modes[key]
        except KeyError as exc:
            raise ValidationError(f"Unknown operating mode '{key}'") from exc

    def list(self) -> tuple[OperatingModeDescriptor, ...]:
        return tuple(self._modes[key] for key in sorted(self._modes))

    def list_descriptors(self) -> tuple[OperatingModeDescriptor, ...]:
        return self.list()

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._modes))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._modes


class AcquisitionPluginRegistry[PluginT]:
    def __init__(self, *, expected_kind: PluginKind, label: str) -> None:
        self._expected_kind = expected_kind
        self._label = label
        self._plugins: dict[str, PluginT] = {}
        self._descriptors: dict[str, PluginDescriptor] = {}
        self._builtin_keys: frozenset[str] = frozenset()

    def lock_builtin_keys(self) -> frozenset[str]:
        if not self._builtin_keys:
            self._builtin_keys = frozenset(self._plugins)
        return self._builtin_keys

    @property
    def builtin_keys(self) -> frozenset[str]:
        return self._builtin_keys

    def _snapshot(self) -> tuple[dict[str, PluginT], dict[str, PluginDescriptor]]:
        return (dict(self._plugins), dict(self._descriptors))

    def _restore(
        self,
        snapshot: tuple[dict[str, PluginT], dict[str, PluginDescriptor]],
    ) -> None:
        plugins, descriptors = snapshot
        self._plugins = dict(plugins)
        self._descriptors = dict(descriptors)

    def register(self, plugin: PluginT, *, replace: bool = False) -> None:
        key = getattr(plugin, "key", None)
        if not isinstance(key, str) or not key.strip():
            raise ValidationError(f"{self._label.capitalize()} key cannot be empty")
        if key in self._plugins and not replace:
            raise ValidationError(f"{self._label.capitalize()} '{key}' is already registered")
        descriptor = getattr(plugin, "descriptor", None)
        if not isinstance(descriptor, PluginDescriptor):
            raise ValidationError(
                f"{self._label.capitalize()} '{key}' must provide a PluginDescriptor"
            )
        if descriptor.key != key or descriptor.kind != self._expected_kind:
            raise ValidationError(
                f"{self._label.capitalize()} descriptor key/kind must match '{key}' "
                f"and '{self._expected_kind}'"
            )
        self._plugins[key] = plugin
        self._descriptors[key] = descriptor

    def unregister(self, key: str) -> None:
        self._plugins.pop(key, None)
        self._descriptors.pop(key, None)

    def get(self, key: str) -> PluginT:
        try:
            return self._plugins[key]
        except KeyError as exc:
            raise ValidationError(f"Unknown {self._label} '{key}'") from exc

    def get_descriptor(self, key: str) -> PluginDescriptor:
        try:
            return self._descriptors[key]
        except KeyError as exc:
            raise ValidationError(f"Unknown {self._label} descriptor '{key}'") from exc

    def list(self) -> tuple[PluginT, ...]:
        return tuple(self._plugins[key] for key in sorted(self._plugins))

    def list_descriptors(self) -> tuple[PluginDescriptor, ...]:
        return tuple(self._descriptors[key] for key in sorted(self._descriptors))

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._plugins))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._plugins


class _IdempotentRegistryProxy[PluginT]:
    """Wraps a registry during external entry-point loading.

    External plugins may idempotently reload their own keys, but cannot
    register, replace, or unregister locked built-in keys.
    """

    def __init__(self, target: AcquisitionPluginRegistry[PluginT] | OperatingModeRegistry) -> None:
        self._target = target

    def register(self, item, *, replace: bool = True) -> None:
        key = getattr(item, "key", None)
        if isinstance(key, str) and key in self._target.builtin_keys:
            raise ValidationError(
                f"External acquisition plugin cannot replace built-in key '{key}'"
            )
        self._target.register(item, replace=replace)

    def unregister(self, key: str) -> None:
        if key in self._target.builtin_keys:
            raise ValidationError(
                f"External acquisition plugin cannot unregister built-in key '{key}'"
            )
        self._target.unregister(key)

    def __getattr__(self, name: str):
        return getattr(self._target, name)


@dataclass(frozen=True)
class AcquisitionRegistryBundle:
    operating_modes: OperatingModeRegistry | _IdempotentRegistryProxy
    signal_producers: AcquisitionPluginRegistry[SignalProducerPlugin] | _IdempotentRegistryProxy
    acquisition_utilities: (
        AcquisitionPluginRegistry[AcquisitionUtilityPlugin] | _IdempotentRegistryProxy
    )
    sampling_laws: AcquisitionPluginRegistry[SamplingLawPlugin] | _IdempotentRegistryProxy
    certificate_evaluators: (
        AcquisitionPluginRegistry[CertificateEvaluatorPlugin] | _IdempotentRegistryProxy
    )


operating_modes = OperatingModeRegistry()
signal_producers: AcquisitionPluginRegistry[SignalProducerPlugin] = AcquisitionPluginRegistry(
    expected_kind="signal_producer",
    label="signal producer",
)
acquisition_utilities: AcquisitionPluginRegistry[AcquisitionUtilityPlugin] = (
    AcquisitionPluginRegistry(
        expected_kind="utility",
        label="acquisition utility",
    )
)
sampling_laws: AcquisitionPluginRegistry[SamplingLawPlugin] = AcquisitionPluginRegistry(
    expected_kind="sampling_law",
    label="sampling law",
)
certificate_evaluators: AcquisitionPluginRegistry[CertificateEvaluatorPlugin] = (
    AcquisitionPluginRegistry(
        expected_kind="certificate",
        label="certificate evaluator",
    )
)

_ALL_REGISTRIES: tuple[OperatingModeRegistry | AcquisitionPluginRegistry[Any], ...] = (
    operating_modes,
    signal_producers,
    acquisition_utilities,
    sampling_laws,
    certificate_evaluators,
)


def lock_builtin_acquisition_registries() -> None:
    """Snapshot built-in keys across all five acquisition registries."""
    for registry in _ALL_REGISTRIES:
        registry.lock_builtin_keys()


def _assert_builtins_unchanged(
    snapshots: list[Any],
) -> None:
    for registry, snapshot in zip(_ALL_REGISTRIES, snapshots, strict=True):
        if isinstance(registry, OperatingModeRegistry):
            for key in registry.builtin_keys:
                if key in snapshot and registry._modes.get(key) is not snapshot[key]:
                    raise ValidationError(
                        f"External acquisition plugin cannot replace built-in key '{key}'"
                    )
        else:
            snap_plugins, snap_descriptors = snapshot
            for key in registry.builtin_keys:
                if key in snap_plugins and (
                    registry._plugins.get(key) is not snap_plugins[key]
                    or registry._descriptors.get(key) is not snap_descriptors[key]
                ):
                    raise ValidationError(
                        f"External acquisition plugin cannot replace built-in key '{key}'"
                    )


def validate_plugin_compatibility(
    descriptor: PluginDescriptor,
    *,
    task_kind: str | None = None,
    unit_mode: str | None = None,
    operating_mode: str | None = None,
) -> None:
    """Enforce declared task-kind, unit-mode, and operating-mode compatibility."""
    if (
        task_kind is not None
        and descriptor.compatible_task_kinds
        and task_kind not in descriptor.compatible_task_kinds
    ):
        supported = ", ".join(descriptor.compatible_task_kinds)
        raise ValidationError(
            f"{descriptor.kind} plugin {descriptor.key!r} does not support task_kind "
            f"{task_kind!r}; supported task kinds: {supported}"
        )
    if unit_mode == "group" and not descriptor.supports_group_units:
        raise ValidationError(
            f"{descriptor.kind} plugin {descriptor.key!r} does not support unit_mode='group'"
        )
    compatible_modes = getattr(descriptor, "compatible_operating_modes", ())
    if (
        operating_mode is not None
        and compatible_modes
        and operating_mode not in compatible_modes
    ):
        supported_modes = ", ".join(str(m) for m in compatible_modes)
        raise ValidationError(
            f"{descriptor.kind} plugin {descriptor.key!r} does not support operating_mode "
            f"{operating_mode!r}; supported modes: {supported_modes}"
        )


def load_external_acquisition_plugins(
    entry_point_group: str = "al_medlit.acquisition_plugins",
) -> tuple[str, ...]:
    """Load and register external acquisition plugins from Python entry points safely."""
    bundle = AcquisitionRegistryBundle(
        operating_modes=_IdempotentRegistryProxy(operating_modes),
        signal_producers=_IdempotentRegistryProxy(signal_producers),
        acquisition_utilities=_IdempotentRegistryProxy(acquisition_utilities),
        sampling_laws=_IdempotentRegistryProxy(sampling_laws),
        certificate_evaluators=_IdempotentRegistryProxy(certificate_evaluators),
    )
    loaded_names: list[str] = []
    for entry_point in importlib.metadata.entry_points(group=entry_point_group):
        snapshots = [registry._snapshot() for registry in _ALL_REGISTRIES]
        try:
            registrar = entry_point.load()
            registrar(bundle)
            _assert_builtins_unchanged(snapshots)
        except Exception:
            for registry, snapshot in zip(_ALL_REGISTRIES, snapshots, strict=True):
                registry._restore(snapshot)
            logger.exception(
                "Skipping external acquisition plugin '%s' from entry-point group '%s'",
                entry_point.name,
                entry_point_group,
            )
            continue
        loaded_names.append(entry_point.name)
    return tuple(loaded_names)
