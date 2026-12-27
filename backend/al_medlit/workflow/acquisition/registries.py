"""Typed registries and external entry-point loader for acquisition seams."""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass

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


class OperatingModeRegistry:
    def __init__(self) -> None:
        self._modes: dict[str, OperatingModeDescriptor] = {}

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
    """Wraps a registry during external entry-point loading so reloads replace cleanly."""

    def __init__(self, target: AcquisitionPluginRegistry[PluginT] | OperatingModeRegistry) -> None:
        self._target = target

    def register(self, item, *, replace: bool = True) -> None:
        self._target.register(item, replace=replace)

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


def load_external_acquisition_plugins(
    entry_point_group: str = "al_medlit.acquisition_plugins",
) -> tuple[str, ...]:
    """Load and register external acquisition plugins from Python entry points idempotently."""
    bundle = AcquisitionRegistryBundle(
        operating_modes=_IdempotentRegistryProxy(operating_modes),
        signal_producers=_IdempotentRegistryProxy(signal_producers),
        acquisition_utilities=_IdempotentRegistryProxy(acquisition_utilities),
        sampling_laws=_IdempotentRegistryProxy(sampling_laws),
        certificate_evaluators=_IdempotentRegistryProxy(certificate_evaluators),
    )
    loaded_names: list[str] = []
    for entry_point in importlib.metadata.entry_points(group=entry_point_group):
        registrar = entry_point.load()
        registrar(bundle)
        loaded_names.append(entry_point.name)
    return tuple(loaded_names)
