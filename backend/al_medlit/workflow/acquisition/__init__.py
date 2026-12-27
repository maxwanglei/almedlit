"""Multi-mode active-learning engine, 4-seam registries, propensity laws, and pool governance."""

from . import registries as _registries
from .certificates import (
    evaluate_project_certificates,
    register_builtin_certificate_evaluators,
)
from .contracts import (
    AcquisitionUtilityPlugin,
    BudgetMode,
    CertificateEvaluatorPlugin,
    OperatingModeDescriptor,
    PluginDescriptor,
    PluginKind,
    SampledUnit,
    SamplingBudget,
    SamplingLawPlugin,
    ScoredUnit,
    SignalProducerPlugin,
    UnitMode,
    UtilityContext,
)
from .modes import BUILTIN_OPERATING_MODES, register_builtin_operating_modes
from .pool_governance import (
    consume_check_set_gate,
    protected_pool_splits,
    validate_pool_policy,
)
from .producers import register_builtin_signal_producers
from .registries import (
    AcquisitionPluginRegistry,
    AcquisitionRegistryBundle,
    OperatingModeRegistry,
    load_external_acquisition_plugins,
    lock_builtin_acquisition_registries,
)
from .sampling_laws import register_builtin_sampling_laws
from .unit_aggregation import aggregate_scored_units
from .utilities_classic import register_builtin_classic_utilities
from .utilities_egl import (
    canonical_task_output_signature,
    register_builtin_egl_plugins,
)

operating_modes = _registries.operating_modes
signal_producers = _registries.signal_producers
acquisition_utilities = _registries.acquisition_utilities
sampling_laws = _registries.sampling_laws
certificate_evaluators = _registries.certificate_evaluators

register_builtin_operating_modes(operating_modes)
register_builtin_signal_producers(signal_producers)
register_builtin_classic_utilities(acquisition_utilities)
register_builtin_egl_plugins(
    producers_registry=signal_producers,
    utilities_registry=acquisition_utilities,
)
register_builtin_sampling_laws(sampling_laws)
register_builtin_certificate_evaluators(certificate_evaluators)
lock_builtin_acquisition_registries()

__all__ = [
    "AcquisitionPluginRegistry",
    "AcquisitionRegistryBundle",
    "AcquisitionUtilityPlugin",
    "BUILTIN_OPERATING_MODES",
    "BudgetMode",
    "CertificateEvaluatorPlugin",
    "OperatingModeDescriptor",
    "OperatingModeRegistry",
    "PluginDescriptor",
    "PluginKind",
    "SampledUnit",
    "SamplingBudget",
    "SamplingLawPlugin",
    "ScoredUnit",
    "SignalProducerPlugin",
    "UnitMode",
    "UtilityContext",
    "acquisition_utilities",
    "aggregate_scored_units",
    "canonical_task_output_signature",
    "certificate_evaluators",
    "consume_check_set_gate",
    "evaluate_project_certificates",
    "load_external_acquisition_plugins",
    "operating_modes",
    "protected_pool_splits",
    "register_builtin_certificate_evaluators",
    "register_builtin_egl_plugins",
    "register_builtin_signal_producers",
    "sampling_laws",
    "signal_producers",
    "validate_pool_policy",
]
