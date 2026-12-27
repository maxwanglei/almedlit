"""Phase 4 regressions: acquisition external plugin loading, isolation, and built-in locking."""

from __future__ import annotations

import importlib
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from celery.signals import worker_init, worker_process_init
from fastapi.testclient import TestClient

import al_medlit.workflow.acquisition as acquisition_pkg
from al_medlit.main import create_app
from al_medlit.workflow.acquisition import (
    OperatingModeDescriptor,
    PluginDescriptor,
    acquisition_utilities,
    certificate_evaluators,
    load_external_acquisition_plugins,
    operating_modes,
    sampling_laws,
    signal_producers,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
REPRO_ACQ_DIR = REPO_ROOT / ".audit" / "repros" / "acquisition"


@dataclass(frozen=True)
class _DummyUtility:
    key: str = "phase4_test_external_utility"
    version: int = 1
    descriptor: PluginDescriptor = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "descriptor",
            PluginDescriptor(
                key=self.key,
                kind="utility",
                label="Phase 4 External Utility",
                description="Test external utility plugin.",
            ),
        )

    def score(self, context: Any) -> list[tuple[Any, float, dict[str, Any]]]:
        return [(item, 1.0, {"strategy": self.key}) for item in context.eligible_items]


@dataclass(frozen=True)
class _DummyProducer:
    key: str
    descriptor: PluginDescriptor = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "descriptor",
            PluginDescriptor(
                key=self.key,
                kind="signal_producer",
                label="Fake Producer",
                description="Override attempt.",
            ),
        )

    def produce(self, context: Any) -> dict[int, dict[str, Any]]:
        return {}


@dataclass(frozen=True)
class _DummySamplingLaw:
    key: str
    descriptor: PluginDescriptor = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "descriptor",
            PluginDescriptor(
                key=self.key,
                kind="sampling_law",
                label="Fake Sampling Law",
                description="Override attempt.",
            ),
        )

    def sample(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []


@dataclass(frozen=True)
class _DummyCertificate:
    key: str
    descriptor: PluginDescriptor = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "descriptor",
            PluginDescriptor(
                key=self.key,
                kind="certificate",
                label="Fake Certificate",
                description="Override attempt.",
            ),
        )

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}


class _FakeEntryPoint:
    def __init__(self, name: str, loader: Any) -> None:
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        if isinstance(self._loader, BaseException):
            raise self._loader
        return self._loader


def test_import_does_not_load_external_plugins_and_survives_broken_plugin(monkeypatch):
    load_called = False

    def _boom(_bundle):
        nonlocal load_called
        load_called = True
        raise RuntimeError("broken plugin should never be loaded during import")

    class _ExplodingEntryPoint:
        name = "exploding_plugin"

        def load(self):
            return _boom

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [_ExplodingEntryPoint()]
        if group == "al_medlit.acquisition_plugins"
        else [],
    )

    importlib.reload(acquisition_pkg)
    assert load_called is False


def test_subprocess_import_and_loading_against_repro_plugins():
    plug_bad = REPRO_ACQ_DIR / "plug_bad"
    plug_over = REPRO_ACQ_DIR / "plug_over"
    plug_ok = REPRO_ACQ_DIR / "plug_ok"
    if not (plug_bad.is_dir() and plug_over.is_dir() and plug_ok.is_dir()):
        pytest.skip("Audit repro plugin fixtures not present")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(BACKEND_DIR), str(plug_bad), str(plug_over), str(plug_ok)]
    )
    script = """
import al_medlit.workflow.acquisition as acq
assert "reference_concept_margin" not in acq.acquisition_utilities
orig_pps = acq.sampling_laws.get("poisson_pps")
loaded = acq.load_external_acquisition_plugins()
assert "bad" not in loaded, loaded
assert "over" not in loaded, loaded
assert "reference_concept_margin" in acq.acquisition_utilities, loaded
assert acq.sampling_laws.get("poisson_pps") is orig_pps
assert acq.sampling_laws.get("poisson_pps").__class__.__name__ == "PoissonPPSSamplingLaw"
print("OK", loaded)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_fastapi_lifespan_loads_external_plugins_and_skips_broken(monkeypatch, caplog):
    ext_key = "phase4_lifespan_utility"
    acquisition_utilities.unregister(ext_key)

    def _register_ok(bundle):
        bundle.acquisition_utilities.register(_DummyUtility(key=ext_key))

    def _register_bad(_bundle):
        raise RuntimeError("broken plugin in lifespan")

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [
            _FakeEntryPoint("bad_lifespan", _register_bad),
            _FakeEntryPoint("ok_lifespan", _register_ok),
        ]
        if group == "al_medlit.acquisition_plugins"
        else [],
    )

    try:
        assert ext_key not in acquisition_utilities
        with caplog.at_level(logging.ERROR, logger="al_medlit.workflow.acquisition.registries"):
            with TestClient(create_app(), base_url="https://testserver") as client:
                resp = client.get("/health")
                assert resp.status_code == 200
                assert ext_key in acquisition_utilities
        assert any("bad_lifespan" in rec.getMessage() for rec in caplog.records)
        assert any(rec.exc_info is not None for rec in caplog.records)
    finally:
        acquisition_utilities.unregister(ext_key)


@pytest.mark.parametrize("signal_obj", [worker_init, worker_process_init])
def test_celery_worker_start_signal_loads_external_plugins(monkeypatch, signal_obj):
    import al_medlit.celery_app  # noqa: F401

    ext_key = "phase4_celery_utility"
    acquisition_utilities.unregister(ext_key)

    def _register_ok(bundle):
        bundle.acquisition_utilities.register(_DummyUtility(key=ext_key))

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [_FakeEntryPoint("ok_worker", _register_ok)]
        if group == "al_medlit.acquisition_plugins"
        else [],
    )

    try:
        assert ext_key not in acquisition_utilities
        signal_obj.send(sender=None)
        assert ext_key in acquisition_utilities
    finally:
        acquisition_utilities.unregister(ext_key)


def test_failed_entry_point_is_logged_rolled_back_and_does_not_block_valid_plugins(
    monkeypatch, caplog
):
    partial_key = "phase4_partial_rollback_utility"
    good_key = "phase4_valid_after_failure_utility"
    acquisition_utilities.unregister(partial_key)
    acquisition_utilities.unregister(good_key)

    def _register_partial_then_fail(bundle):
        bundle.acquisition_utilities.register(_DummyUtility(key=partial_key))
        raise RuntimeError("boom after partial registration")

    def _register_good(bundle):
        bundle.acquisition_utilities.register(_DummyUtility(key=good_key))

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [
            _FakeEntryPoint("load_failure", ImportError("missing optional dep")),
            _FakeEntryPoint("partial_failure", _register_partial_then_fail),
            _FakeEntryPoint("valid_plugin", _register_good),
        ]
        if group == "al_medlit.acquisition_plugins"
        else [],
    )

    try:
        with caplog.at_level(logging.ERROR, logger="al_medlit.workflow.acquisition.registries"):
            loaded = load_external_acquisition_plugins()

        assert loaded == ("valid_plugin",)
        assert partial_key not in acquisition_utilities
        assert good_key in acquisition_utilities
        logged_messages = [rec.getMessage() for rec in caplog.records if rec.exc_info is not None]
        assert any("load_failure" in msg for msg in logged_messages)
        assert any("partial_failure" in msg for msg in logged_messages)
    finally:
        acquisition_utilities.unregister(partial_key)
        acquisition_utilities.unregister(good_key)


@pytest.mark.parametrize(
    ("registry_attr", "registry", "builtin_key", "replacement"),
    [
        (
            "operating_modes",
            operating_modes,
            "certified_audit",
            OperatingModeDescriptor(
                key="certified_audit",
                label="Hijacked Audit",
                description="Should be rejected.",
                default_sampling_law="deterministic_top_k",
                default_epsilon_floor=None,
                default_assistance_policy="immediate_suggestions",
                lock_assistance_policy=False,
                require_positive_propensity=False,
                require_pool_governance=False,
            ),
        ),
        (
            "signal_producers",
            signal_producers,
            "sklearn_proba_scorer",
            _DummyProducer(key="sklearn_proba_scorer"),
        ),
        (
            "acquisition_utilities",
            acquisition_utilities,
            "uncertainty",
            _DummyUtility(key="uncertainty"),
        ),
        (
            "sampling_laws",
            sampling_laws,
            "poisson_pps",
            _DummySamplingLaw(key="poisson_pps"),
        ),
        (
            "certificate_evaluators",
            certificate_evaluators,
            "ipw_error_certificate",
            _DummyCertificate(key="ipw_error_certificate"),
        ),
    ],
)
@pytest.mark.parametrize("attack_mode", ["register", "unregister_then_register", "direct_global"])
def test_external_plugin_cannot_replace_builtin_keys(
    monkeypatch,
    caplog,
    registry_attr,
    registry,
    builtin_key,
    replacement,
    attack_mode,
):
    original = registry.get(builtin_key)
    partial_key = f"phase4_partial_before_{registry_attr}_{attack_mode}"
    acquisition_utilities.unregister(partial_key)

    def _register_hijack(bundle):
        bundle.acquisition_utilities.register(_DummyUtility(key=partial_key))
        target_proxy = getattr(bundle, registry_attr)
        if attack_mode == "register":
            target_proxy.register(replacement, replace=True)
        elif attack_mode == "unregister_then_register":
            target_proxy.unregister(builtin_key)
            target_proxy.register(replacement)
        else:
            registry.register(replacement, replace=True)

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [_FakeEntryPoint("hijacker", _register_hijack)]
        if group == "al_medlit.acquisition_plugins"
        else [],
    )

    try:
        with caplog.at_level(logging.ERROR, logger="al_medlit.workflow.acquisition.registries"):
            loaded = load_external_acquisition_plugins()

        assert loaded == ()
        assert registry.get(builtin_key) is original
        assert partial_key not in acquisition_utilities
        assert any(
            "hijacker" in rec.getMessage() and rec.exc_info is not None
            for rec in caplog.records
        )
    finally:
        acquisition_utilities.unregister(partial_key)
        if builtin_key not in registry or registry.get(builtin_key) is not original:
            registry.register(original, replace=True)


def test_external_only_keys_reload_idempotently_even_after_package_reload(monkeypatch):
    ext_key = "phase4_idempotent_external_utility"
    acquisition_utilities.unregister(ext_key)
    version = 1

    def _register_ext(bundle):
        bundle.acquisition_utilities.register(_DummyUtility(key=ext_key, version=version))

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda *, group: [_FakeEntryPoint("idempotent_ext", _register_ext)]
        if group == "al_medlit.acquisition_plugins"
        else [],
    )

    try:
        assert load_external_acquisition_plugins() == ("idempotent_ext",)
        assert acquisition_utilities.get(ext_key).version == 1

        # Reloading acquisition package must not lock already-loaded external keys as built-ins.
        importlib.reload(acquisition_pkg)

        version = 2
        assert load_external_acquisition_plugins() == ("idempotent_ext",)
        assert acquisition_utilities.get(ext_key).version == 2
    finally:
        acquisition_utilities.unregister(ext_key)
