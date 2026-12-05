import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.transpiler import Layout, TranspileLayout

from scripts import run_qnim_ibm_qpu_pilot as runner
from src.infrastructure import qiskit_vqc_trainer as trainer
from src.infrastructure import qnim_ibm_qpu_pilot as pilot


ROOT = Path(__file__).resolve().parents[2]
LAYOUT = [3, 4, 5, 6, 7, 8, 9, 10]
COUNTS = {"00000000": 32, "00000001": 32}


def _store(directory, *, history_status="verified"):
    return pilot.DurableJobRecordStore(
        directory,
        max_jobs=16,
        max_shots=60_000,
        initial_history_status=history_status,
        history_provenance={"source": "isolated unit-test fixture"},
    )


def _metadata(phase, run_id="unit-run"):
    return {
        "run_id": run_id,
        "submission_authorization_run_id": run_id,
        "experiment_id": pilot.PILOT_EXPERIMENT_ID,
        "phase": phase,
        "protocol_hash": pilot.sha256_file(pilot.PILOT_PROTOCOL_PATH),
        "dataset_hashes": {},
        "dataset_provenance": {"dataset_accessed": False},
        "pca_hash": None,
        "parameter_hash": "parameter-hash",
        "logical_qubits": 8,
        "backend": "ibm_marrakesh",
        "physical_layout": LAYOUT,
        "transpiler_configuration": {
            **pilot.PILOT_TRANSPILER_CONFIGURATION,
            "initial_layout": LAYOUT,
        },
        "optimizer_state": {
            "optimizer": "none" if phase == "canary" else "HardwareSPSAOptimizer",
            "phase": phase,
        },
        "random_seed": 42,
        "sampling_policy": {"role": phase},
        "calibration_metadata": {},
        "authorization": {
            "phase": phase,
            "authorized_by": "unit-test",
        },
    }


def _completed_canary(store, record_id="canary-1", job_id="runtime-job-1"):
    metadata = _metadata("canary", record_id)
    record_path = store.create_intent(
        record_id,
        metadata,
        pubs=1,
        shots_per_pub=64,
        circuit_sha256="a" * 64,
    )
    result_bytes = json.dumps(
        [COUNTS], sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    result_file = store.save_result(record_path, result_bytes)
    store.update(
        record_path,
        {
            "status": "submitted",
            "job_id": job_id,
        },
    )
    store.update(
        record_path,
        {
            "status": "evaluation_incomplete",
            "runtime_status": "done",
            "result_file": result_file,
            "result_sha256": hashlib.sha256(result_bytes).hexdigest(),
            "canary_validation": {
                "valid": True,
                "register_names": ["meas"],
                "num_bits": 8,
                "num_shots": 64,
                "counts_total": 64,
                "counts": COUNTS,
                "runtime_status": "done",
            },
        },
    )
    store.finalize_success(record_path, {})
    return record_path


def _attach_layout(circuit):
    source = QuantumCircuit(8)
    circuit._layout = TranspileLayout(
        initial_layout=Layout(
            {source.qubits[index]: physical for index, physical in enumerate(LAYOUT)}
        ),
        input_qubit_mapping={
            qubit: index for index, qubit in enumerate(source.qubits)
        },
        final_layout=None,
        _input_qubit_count=8,
        _output_qubit_list=circuit.qubits,
    )
    return circuit


def _measured_pairs(circuit):
    return {
        (
            circuit.find_bit(instruction.qubits[0]).index,
            circuit.find_bit(instruction.clbits[0]).index,
        )
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }


def test_missing_history_initializes_usage_unknown_and_blocks_submission(tmp_path):
    store = _store(tmp_path / "jobs", history_status="usage_unknown")
    recovered = pilot.DurableJobRecordStore(
        tmp_path / "jobs", max_jobs=16, max_shots=60_000
    )
    assert recovered.ledger_summary()["history_status"] == "usage_unknown"
    manifest = json.loads((tmp_path / "jobs" / "ledger_manifest.json").read_text())
    assert manifest["experiment_id"] == pilot.PILOT_EXPERIMENT_ID
    assert manifest["ledger_scope"] == "canary_and_pilot"
    assert manifest["history_provenance"]["source"] == "isolated unit-test fixture"
    with pytest.raises(pilot.PilotPreflightError, match="usage_unknown"):
        store.require_usage_verified()

    manifest["history_status"] = "verified"
    (tmp_path / "jobs" / "ledger_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(pilot.PilotPreflightError, match="attestation"):
        recovered.require_usage_verified()


def test_unrecognized_legacy_ledger_artifacts_are_not_treated_as_empty(tmp_path):
    directory = tmp_path / "jobs"
    directory.mkdir()
    (directory / "previous-results.csv").write_text("job,shots\n", encoding="utf-8")
    with pytest.raises(pilot.PilotPreflightError, match="Unrecognized files"):
        pilot.DurableJobRecordStore(directory)


def test_cumulative_ledger_counts_canary_and_pilot_jobs_pubs_and_shots(tmp_path):
    store = _store(tmp_path / "jobs")
    _completed_canary(store)
    pilot_metadata = _metadata("pilot", "pilot-run")
    pilot_metadata["optimizer_state"] = {
        "optimizer": "HardwareSPSAOptimizer",
        "evaluation_role": "spsa_plus",
        "step": 1,
    }
    pilot_metadata["sampling_policy"] = {"sample_indices": [0, 1, 2, 3]}
    record = store.create_intent(
        "pilot-job-1",
        pilot_metadata,
        pubs=4,
        shots_per_pub=128,
        circuit_sha256="b" * 64,
    )
    pilot_result = b"[]"
    pilot_result_file = store.save_result(record, pilot_result)
    store.update(record, {"status": "submitted", "job_id": "pilot-runtime-job"})
    store.update(
        record,
        {
            "status": "evaluation_incomplete",
            "result_file": pilot_result_file,
            "result_sha256": hashlib.sha256(pilot_result).hexdigest(),
        },
    )
    store.finalize_success(record, {"evaluation_loss": 0.25})
    assert store.ledger_summary()["ledger_job_records"] == 2
    assert store.check_budget(14, 59_424, additional_pubs=10) == {
        "jobs": 16,
        "pubs": 15,
        "shots": 60_000,
    }
    with pytest.raises(pilot.PilotBudgetError, match="job budget"):
        store.check_budget(15, 0)
    with pytest.raises(pilot.PilotBudgetError, match="shot budget"):
        store.check_budget(0, 59_425)


def test_canary_hard_limit_is_not_recovered_by_completion_or_new_run_id(tmp_path):
    store = _store(tmp_path / "jobs")
    _completed_canary(store)
    with pytest.raises(pilot.PilotBudgetError, match="one job"):
        store.check_budget(1, 64, additional_pubs=1, phase="canary")
    with pytest.raises(pilot.PilotBudgetError, match="one job"):
        store.create_intent(
            "canary-2",
            _metadata("canary", "new-canary-run"),
            pubs=1,
            shots_per_pub=64,
            circuit_sha256="c" * 64,
        )
    bad_shot_store = _store(tmp_path / "bad-shot-jobs")
    with pytest.raises(pilot.PilotBudgetError, match="exactly 64"):
        bad_shot_store.create_intent(
            "canary-wrong-shots",
            _metadata("canary", "other-run"),
            pubs=1,
            shots_per_pub=32,
            circuit_sha256="d" * 64,
        )


def test_ambiguous_jobs_and_tampered_snapshots_block_continuation(tmp_path):
    store = _store(tmp_path / "jobs")
    record = store.create_intent(
        "canary-pending",
        _metadata("canary"),
        pubs=1,
        shots_per_pub=64,
        circuit_sha256="e" * 64,
    )
    with pytest.raises(pilot.PilotPreflightError, match="unresolved"):
        store.check_budget(0, 0)
    payload = json.loads(record.read_text())
    payload["status"] = "completed"
    record.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(pilot.PilotPreflightError, match="append-only ledger"):
        store.ledger_summary()


def test_human_acceptance_is_hash_bound_and_requires_successful_canary(tmp_path):
    store = _store(tmp_path / "jobs")
    _completed_canary(store)
    with pytest.raises(pilot.PilotPreflightError, match="not unique"):
        store.accept_canary("wrong-job-id", "reviewer")
    acceptance = store.accept_canary("runtime-job-1", "reviewer")
    assert acceptance["job_id"] == "runtime-job-1"
    assert store.require_accepted_canary("runtime-job-1") == acceptance
    with pytest.raises(pilot.PilotPreflightError, match="supplied job ID"):
        store.require_accepted_canary("other-job-id")

    failed_store = _store(tmp_path / "failed-jobs")
    failed_path = failed_store.create_intent(
        "failed-canary",
        _metadata("canary", "failed-canary"),
        pubs=1,
        shots_per_pub=64,
        circuit_sha256="b" * 64,
    )
    failed_store.update(
        failed_path,
        {"status": "submitted", "job_id": "failed-runtime-job"},
    )
    failed_store.reconcile_job(
        "failed-runtime-job",
        final_status="failed",
        evidence={
            "job_id": "failed-runtime-job",
            "final_status": "failed",
            "status_source": "unit fixture",
        },
        evidence_source="isolated unit-test fixture",
        evidence_sha256=pilot.canonical_json_sha256(
            {
                "job_id": "failed-runtime-job",
                "final_status": "failed",
                "status_source": "unit fixture",
            }
        ),
        reason="Test a reconciled failed canary",
        reviewer="unit reviewer",
        timestamp_utc="2026-11-21T12:00:00+00:00",
    )
    with pytest.raises(pilot.PilotPreflightError, match="cannot be accepted"):
        failed_store.accept_canary("failed-runtime-job", "reviewer")
    with pytest.raises(pilot.PilotPreflightError, match="unresolved"):
        failed_store.check_budget(0, 0)


def test_pilot_context_requires_a_human_accepted_canary(tmp_path, monkeypatch):
    store = _store(tmp_path / "jobs")
    protocol = pilot.load_protocol()
    protocol["submission_enabled"] = True
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(pilot, "PILOT_PROTOCOL_PATH", protocol_path)
    monkeypatch.setattr(pilot, "PILOT_JOB_RECORD_DIR", store.directory)
    monkeypatch.setattr(pilot, "load_protocol", lambda: protocol)
    metadata = _metadata("pilot")
    metadata["protocol_hash"] = pilot.sha256_file(protocol_path)
    metadata["canary_job_id"] = "missing-canary"
    with pytest.raises(pilot.PilotPreflightError, match="persisted canary"):
        pilot.validate_pilot_job_context(store, metadata)

    _completed_canary(store)
    store.accept_canary("runtime-job-1", "reviewer")
    metadata["canary_job_id"] = "runtime-job-1"
    pilot.validate_pilot_job_context(store, metadata)
    metadata["canary_job_id"] = "wrong-job-id"
    with pytest.raises(pilot.PilotPreflightError, match="supplied job ID"):
        pilot.validate_pilot_job_context(store, metadata)


def test_canary_builder_uses_real_qnim_circuit_binding_and_safe_measurement(
    monkeypatch,
):
    backend = SimpleNamespace(name="ibm_marrakesh", num_qubits=156)
    compiled = _attach_layout(QuantumCircuit(156))
    calls = []

    def fake_transpile(circuit, **kwargs):
        calls.append((circuit, kwargs))
        assert not circuit.parameters
        return compiled.copy()

    monkeypatch.setattr("qiskit.transpile", fake_transpile)
    monkeypatch.setattr(
        runner,
        "load_train_validation_splits",
        lambda *args, **kwargs: pytest.fail("Canary must not load a dataset"),
    )
    circuit, metadata = runner._build_canary_circuit(backend, tuple(LAYOUT))
    assert len(calls) == 1
    assert calls[0][1]["backend"] is backend
    assert calls[0][1]["initial_layout"] == LAYOUT
    assert calls[0][1]["optimization_level"] == 1
    assert calls[0][1]["seed_transpiler"] == 42
    assert circuit.num_qubits == 156
    assert circuit.num_clbits == 8
    assert len(circuit.cregs) == 1 and circuit.cregs[0].name == "meas"
    assert _measured_pairs(circuit) == {
        (physical, logical) for logical, physical in enumerate(LAYOUT)
    }
    assert metadata["synthetic_input"] == np.linspace(-0.2, 0.2, 8).tolist()
    assert set(metadata["ansatz_parameters"]) == {0.0}
    assert metadata["logical_qubits"] == metadata["pca_components"] == 8
    assert metadata["classes"] == 13


def test_q8_pilot_pins_the_completed_canary_instance(monkeypatch):
    import qiskit_ibm_runtime

    assert runner.PILOT_IBM_INSTANCE == (
        "crn:v1:bluemix:public:quantum-computing:us-east:"
        "a/977b7f2761524fe8a66798f7b0124787:"
        "5da461ab-39fe-40fd-bcbd-26a5029f840f::"
    )

    calls = []

    class RuntimeService:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", RuntimeService)
    model = trainer.QiskitVQCTrainer(
        mode="fallback",
        ibm_instance=runner.PILOT_IBM_INSTANCE,
    )
    model._create_runtime_service()
    assert model.ibm_instance == runner.PILOT_IBM_INSTANCE
    assert calls == [
        {
            "channel": "ibm_quantum_platform",
            "token": "",
            "instance": runner.PILOT_IBM_INSTANCE,
        }
    ]
    initial_parameters = model.initialize_hardware_parameters(
        n_qubits=8,
        n_features=8,
        n_classes=13,
        seed=42,
    )
    assert np.array_equal(
        initial_parameters,
        model.initialize_hardware_parameters(
            n_qubits=8,
            n_features=8,
            n_classes=13,
            seed=42,
        ),
    )
    assert initial_parameters.ndim == 1
    assert np.isfinite(initial_parameters).all()


def test_canary_and_pilot_authorizations_are_separate_and_disabled_by_default(
    monkeypatch,
):
    args = runner._build_parser().parse_args([])
    assert args.submit is False
    assert args.authorize_canary is False
    assert args.authorize_pilot is False
    protocol = pilot.load_protocol()
    assert protocol["submission_enabled"] is False
    with pytest.raises(pilot.PilotPreflightError, match="disabled"):
        runner._execute_canary(
            protocol,
            backend_name="ibm_marrakesh",
            physical_layout=tuple(LAYOUT),
            authorized_by="reviewer",
            authorization_declared=True,
        )
    monkeypatch.setenv("USE_REAL_HARDWARE", "True")
    with pytest.raises(pilot.PilotPreflightError, match="USE_REAL_HARDWARE"):
        runner._execute_canary(
            protocol,
            backend_name="ibm_marrakesh",
            physical_layout=tuple(LAYOUT),
            authorized_by="reviewer",
            authorization_declared=True,
        )
    monkeypatch.delenv("USE_REAL_HARDWARE")
    with pytest.raises(pilot.PilotPreflightError, match="disabled"):
        runner.main(
            [
                "--execute-pilot",
                "--submit",
                "--authorize-pilot",
                "--pilot-authorized-by",
                "reviewer",
                "--canary-job-id",
                "runtime-job",
                "--backend",
                "ibm_marrakesh",
                "--layout",
                "3,4,5,6,7,8,9,10",
            ]
        )


def test_usage_unknown_exception_is_one_shot_and_does_not_change_global_gates(
    tmp_path,
):
    store = _store(tmp_path / "jobs", history_status="usage_unknown")
    metadata = _metadata("canary", "exceptional-run")
    metadata["source_circuit_sha256"] = "a" * 64
    metadata["job_tags"] = ["qnim-canary"]
    record_id = "exceptional-run-job-0001"

    authorization_id, record_path = store.authorize_exceptional_canary_intent(
        record_id,
        metadata,
        pubs=1,
        shots_per_pub=64,
        circuit_sha256="a" * 64,
        authorized_by="oscarboudap",
    )

    events = store._read_events_locked()
    assert [event["event_type"] for event in events[-2:]] == [
        "exceptional_canary_authorized",
        "job_record_created",
    ]
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["exceptional_canary_authorization_id"] == authorization_id
    assert record["status"] == "submission_intent"
    assert store.ledger_summary()["history_status"] == "usage_unknown"
    assert pilot.load_protocol()["submission_enabled"] is False

    with pytest.raises(pilot.PilotPreflightError, match="already consumed"):
        store.authorize_exceptional_canary_intent(
            record_id,
            metadata,
            pubs=1,
            shots_per_pub=64,
            circuit_sha256="a" * 64,
            authorized_by="oscarboudap",
        )

    pilot_metadata = _metadata("pilot", "pilot-run")
    with pytest.raises(pilot.PilotPreflightError, match="usage_unknown"):
        store.create_intent(
            "pilot-run-job-0001",
            pilot_metadata,
            pubs=1,
            shots_per_pub=64,
            circuit_sha256="b" * 64,
        )


def test_exceptional_canary_records_intent_before_runtime_and_runs_once(
    tmp_path, monkeypatch
):
    import qiskit_ibm_runtime

    import src.ibm_credentials

    jobs_dir = tmp_path / "jobs"
    monkeypatch.setattr(runner, "PILOT_JOB_RECORD_DIR", jobs_dir)
    monkeypatch.setattr(
        src.ibm_credentials, "get_ibm_quantum_token", lambda: "test-token"
    )
    monkeypatch.setattr(
        runner,
        "_build_canary_source",
        lambda protocol: (
            QuantumCircuit(8),
            {
                "synthetic_input": [0.0] * 8,
                "input_sha256": "c" * 64,
                "ansatz_parameters": [0.0],
                "ansatz_parameters_sha256": "d" * 64,
                "logical_qubits": 8,
                "pca_components": 8,
                "classes": 13,
            },
        ),
    )
    measured = QuantumCircuit(156, 8)
    for logical, physical in enumerate(LAYOUT):
        measured.measure(physical, logical)
    monkeypatch.setattr(
        runner,
        "_build_canary_circuit",
        lambda *args, **kwargs: (
            measured,
            {
                "ansatz_parameters_sha256": "d" * 64,
                "logical_to_physical": LAYOUT,
                "transpiler_configuration": {
                    **pilot.PILOT_TRANSPILER_CONFIGURATION,
                    "initial_layout": LAYOUT,
                },
                "logical_qubits": 8,
                "pca_components": 8,
                "classes": 13,
            },
        ),
    )
    monkeypatch.setattr(
        runner,
        "_backend_calibration_metadata",
        lambda backend: {"operational": True},
    )
    monkeypatch.setattr(
        runner,
        "safe_instance_metadata",
        lambda service: {"instance": "test-instance"},
    )

    class Backend:
        name = "ibm_marrakesh"
        num_qubits = 156
        coupling_map = SimpleNamespace(
            get_edges=lambda: [(qubit, qubit + 1) for qubit in range(3, 10)]
        )

    class Measurement:
        num_bits = 8
        num_shots = 64

        @staticmethod
        def get_counts():
            return COUNTS

    class RuntimeResult:
        def __init__(self):
            self.pub_result = SimpleNamespace(
                data=SimpleNamespace(keys=lambda: ["meas"], meas=Measurement())
            )

        def __iter__(self):
            return iter([self.pub_result])

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return [self.pub_result][index]

    class RuntimeJob:
        def __init__(self):
            self.tag_updates = []
            self.result_calls = 0

        def job_id(self):
            return "new-canary-job"

        def update_tags(self, tags):
            self.tag_updates.append(tags)
            return tags

        def result(self):
            self.result_calls += 1
            return RuntimeResult()

        def metrics(self):
            return {"usage": {"quantum_seconds": 0.25, "resource_units": 0.5}}

        def status(self):
            return "DONE"

    runtime_job = RuntimeJob()

    class RuntimeService:
        calls = 0

        def __init__(self, **kwargs):
            type(self).calls += 1
            store = _store(jobs_dir, history_status="usage_unknown")
            events = store._read_events_locked()
            assert [event["event_type"] for event in events[-2:]] == [
                "exceptional_canary_authorized",
                "job_record_created",
            ]
            self.instance = "test-instance"

        def backend(self, name):
            assert name == "ibm_marrakesh"
            return Backend()

    class RuntimeSampler:
        calls = 0

        def __init__(self, *, mode):
            assert mode.name == "ibm_marrakesh"

        def run(self, pubs, *, shots):
            type(self).calls += 1
            assert len(pubs) == 1 and shots == 64
            store = _store(jobs_dir, history_status="usage_unknown")
            record = json.loads(
                (jobs_dir / "qnim-ibm-canary-test-run-job-0001.json").read_text(
                    encoding="utf-8"
                )
            )
            assert record["status"] == "submission_intent"
            assert len(record["submitted_circuit_sha256"]) == 64
            return runtime_job

    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", RuntimeService)
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", RuntimeSampler)
    monkeypatch.setattr(
        "src.infrastructure.qiskit_vqc_trainer._extract_runtime_counts",
        lambda *args, **kwargs: COUNTS,
    )
    monkeypatch.setattr(runner.uuid, "uuid4", lambda: SimpleNamespace(hex="test-run"))

    result = runner._execute_canary(
        pilot.load_protocol(),
        backend_name="ibm_marrakesh",
        physical_layout=tuple(LAYOUT),
        authorized_by="oscarboudap",
        authorization_declared=True,
        usage_unknown_exception_authorized=True,
    )

    assert RuntimeService.calls == 1
    assert RuntimeSampler.calls == 1
    assert runtime_job.result_calls == 1
    assert runtime_job.tag_updates == [
        ["qnim", "qnim-canary", "qnim-ibm-qpu-pilot-v1", "qnim-ibm-canary-test-run"]
    ]
    assert result["job_id"] == "new-canary-job"
    assert result["shots"] == 64 and result["pubs"] == 1
    assert result["status"] == "completed"
    assert result["qpu_seconds"] == 0.25
    assert result["resource_units"] == 0.5
    assert result["canary_validation"]["counts"] == COUNTS
    assert pilot.DurableJobRecordStore(
        jobs_dir, max_jobs=16, max_shots=60_000
    ).ledger_summary()["history_status"] == "usage_unknown"


def test_validation_metrics_and_stratified_bootstrap_are_known_and_reproducible():
    truth = np.array([0, 0, 1, 1])
    prediction = np.array([0, 1, 1, 1])
    probabilities = np.array(
        [[0.8, 0.2], [0.4, 0.6], [0.1, 0.9], [0.1, 0.9]]
    )
    first = trainer._validation_metrics(
        truth, prediction, 2, class_probabilities=probabilities
    )
    second = trainer._validation_metrics(
        truth, prediction, 2, class_probabilities=probabilities
    )
    assert first["accuracy"] == 0.75
    assert first["balanced_accuracy"] == 0.75
    assert first["confusion_matrix"] == [[1, 1], [0, 2]]
    assert first["precision_per_class"] == [1.0, pytest.approx(2 / 3)]
    assert first["recall_per_class"] == [0.5, 1.0]
    assert first["macro_f1"] == pytest.approx(11 / 15)
    assert first["cross_entropy"] == pytest.approx(
        -np.log([0.8, 0.4, 0.9, 0.9]).mean()
    )
    assert first["accuracy_wilson_95"][0] <= 0.75
    assert first["accuracy_wilson_95"][1] >= 0.75
    assert first["bootstrap_95"] == second["bootstrap_95"]
    assert first["bootstrap_95"]["replicates"] == 10_000
    assert first["bootstrap_95"]["seed"] == 314_159
    assert first["bootstrap_95"]["seed_independent_of_validation_selection"] is True
    assert first["bootstrap_95"]["approval_status"] == "pending scientific review"
    with pytest.raises(ValueError, match="probabilities"):
        trainer._validation_metrics(
            truth, prediction, 2, class_probabilities=probabilities[:, ::-1]
        )
