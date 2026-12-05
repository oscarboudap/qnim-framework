import ast
import importlib
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_qnim_ibm_qpu_pilot as q8_runner
from src.infrastructure.ibm_quantum_results_collector import (
    IBMQuantumResultsCollector,
)


@pytest.fixture
def legacy_module(monkeypatch):
    classifiers = types.ModuleType(
        "qiskit_machine_learning.algorithms.classifiers"
    )
    classifiers.VQC = object
    algorithms = types.ModuleType("qiskit_machine_learning.algorithms")
    algorithms.classifiers = classifiers
    machine_learning = types.ModuleType("qiskit_machine_learning")
    machine_learning.algorithms = algorithms
    monkeypatch.setitem(sys.modules, "qiskit_machine_learning", machine_learning)
    monkeypatch.setitem(sys.modules, "qiskit_machine_learning.algorithms", algorithms)
    monkeypatch.setitem(
        sys.modules,
        "qiskit_machine_learning.algorithms.classifiers",
        classifiers,
    )
    return importlib.import_module("src.infrastructure.ibm_quantum_adapter")


class _SamplerSentinel:
    instances = 0
    run_calls = 0

    def __init__(self, *args, **kwargs):
        type(self).instances += 1

    def run(self, *args, **kwargs):
        type(self).run_calls += 1
        raise AssertionError("SamplerV2.run must not be reached")


class _ServiceSentinel:
    instances = 0

    def __init__(self, *args, **kwargs):
        type(self).instances += 1
        raise AssertionError("No Runtime service may be created in this test")


def _adapter(legacy_module, *, hardware=True, authorized=False, authorized_by=""):
    adapter = object.__new__(legacy_module.IBMQuantumAdapter)
    adapter.use_real_hardware = hardware
    adapter.legacy_qpu_authorized = authorized
    adapter.legacy_authorized_by = authorized_by
    adapter.token = "unused-test-token"
    adapter.backend_name = "unused-test-backend"
    return adapter


def test_use_real_hardware_alone_does_not_authorize_legacy_submission(
    monkeypatch, legacy_module
):
    monkeypatch.setenv("USE_REAL_HARDWARE", "True")
    _SamplerSentinel.instances = 0
    _SamplerSentinel.run_calls = 0
    _ServiceSentinel.instances = 0
    monkeypatch.setattr(legacy_module, "SamplerV2", _SamplerSentinel)
    monkeypatch.setattr(legacy_module, "QiskitRuntimeService", _ServiceSentinel)
    adapter = _adapter(
        legacy_module,
        hardware=os.getenv("USE_REAL_HARDWARE") == "True",
        authorized=False,
    )

    with pytest.raises(PermissionError, match="explicit legacy_qpu_authorized"):
        adapter.execute_circuit(SimpleNamespace(), np.zeros(1))
    with pytest.raises(PermissionError, match="explicit legacy_qpu_authorized"):
        adapter._execute_on_real_qpu(SimpleNamespace(), np.zeros(1))

    assert _ServiceSentinel.instances == 0
    assert _SamplerSentinel.instances == 0
    assert _SamplerSentinel.run_calls == 0


def test_legacy_authorization_alone_does_not_override_hardware_switch(
    monkeypatch, legacy_module
):
    monkeypatch.setenv("USE_REAL_HARDWARE", "False")
    adapter = _adapter(
        legacy_module,
        hardware=os.getenv("USE_REAL_HARDWARE") == "True",
        authorized=True,
        authorized_by="declared reviewer",
    )
    with pytest.raises(PermissionError, match="USE_REAL_HARDWARE=True"):
        adapter._execute_on_real_qpu(SimpleNamespace(), np.zeros(1))


def test_q8_runner_has_no_legacy_adapter_import():
    tree = ast.parse(Path(q8_runner.__file__).read_text(encoding="utf-8"))
    imported_modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported_modules.append(node.module or "")
    assert not any("ibm_quantum_adapter" in name for name in imported_modules)


def test_legacy_results_collector_refuses_hardware_execution():
    collector = object.__new__(IBMQuantumResultsCollector)
    collector.use_real_hardware = True
    collector.legacy_qpu_authorized = False
    collector.legacy_authorized_by = ""
    collector._get_sampler = lambda: pytest.fail(
        "Legacy results collector must refuse before creating a sampler"
    )
    with pytest.raises(NotImplementedError, match="no ejecuta predicciones en QPU"):
        collector.run_full_experiment(
            np.zeros((1, 1)),
            np.zeros(1, dtype=int),
            np.zeros((1, 1)),
            np.zeros(1, dtype=int),
        )


def test_legacy_results_collector_does_not_create_sampler_without_gate():
    collector = object.__new__(IBMQuantumResultsCollector)
    collector.use_real_hardware = True
    collector.legacy_qpu_authorized = False
    collector.legacy_authorized_by = ""
    collector._connect_ibm = lambda: pytest.fail(
        "Legacy results collector must gate before creating an IBM service"
    )
    with pytest.raises(PermissionError, match="separate explicit authorization"):
        collector._get_sampler()
