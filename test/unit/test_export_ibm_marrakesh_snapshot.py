import pytest

from scripts import export_ibm_marrakesh_snapshot as exporter
from scripts.prepare_qnim_q8_physical_canary import (
    _build_q8_reupload_circuit,
    rank_calibrated_layouts,
)


def test_runtime_service_uses_dotenv_token_without_saved_account(monkeypatch):
    calls = {}
    service = object()

    monkeypatch.setattr(exporter, "get_ibm_quantum_token", lambda: "test-token")
    monkeypatch.setattr(
        exporter,
        "QiskitRuntimeService",
        lambda **kwargs: calls.update(kwargs) or service,
    )

    assert exporter._create_runtime_service() is service
    assert calls == {
        "channel": "ibm_quantum_platform",
        "token": "test-token",
    }


def test_runtime_service_fails_clearly_without_token(monkeypatch):
    monkeypatch.setattr(exporter, "get_ibm_quantum_token", lambda: "")
    monkeypatch.setattr(
        exporter,
        "QiskitRuntimeService",
        lambda **kwargs: pytest.fail("must not authenticate without a token"),
    )

    with pytest.raises(RuntimeError, match="IBM_QUANTUM_TOKEN"):
        exporter._create_runtime_service()


def test_layout_ranking_prefers_lower_calibrated_connected_path():
    edges = [
        (qubit, qubit + 1)
        for start in (0, 8)
        for qubit in range(start, start + 7)
    ]
    readout_errors = {
        qubit: (0.03 if qubit < 8 else 0.01) for qubit in range(16)
    }
    sx_errors = {
        qubit: (0.003 if qubit < 8 else 0.001) for qubit in range(16)
    }
    cz_errors = {
        (qubit, qubit + 1): (0.02 if qubit < 8 else 0.005)
        for start in (0, 8)
        for qubit in range(start, start + 7)
    }

    ranked = rank_calibrated_layouts(
        edges,
        readout_errors,
        cz_errors,
        sx_errors,
    )

    assert len(ranked) == 2
    assert ranked[0]["layout"] == list(range(8, 16))


def test_canary_circuit_matches_frozen_q8_circuit_builder():
    from scripts.run_qnim_aer_scaling_study_v2 import build_reupload_circuit

    actual, _, _ = _build_q8_reupload_circuit()
    expected, _, _ = build_reupload_circuit(8)

    def signature(circuit):
        return [
            (
                item.operation.name,
                tuple(circuit.find_bit(qubit).index for qubit in item.qubits),
                tuple(str(parameter) for parameter in item.operation.params),
            )
            for item in circuit.data
        ]

    assert signature(actual) == signature(expected)
