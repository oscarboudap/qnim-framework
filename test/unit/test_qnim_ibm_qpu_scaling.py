from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import pytest

from src.infrastructure import qnim_ibm_qpu_pilot as pilot
from src.infrastructure import qnim_ibm_qpu_scaling as scaling
from src.infrastructure.qnim_ibm_qpu_pilot import (
    DurableJobRecordStore,
    DurableSampler,
    PilotPreflightError,
    sha256_file,
)
from src.infrastructure.qnim_ibm_qpu_scaling import (
    SCALING_EXPERIMENT_ID,
    ScalingStepBatcher,
    build_spsa_pub_manifest,
    build_validation_pub_manifest,
    estimate_scaling_resources,
    load_scaling_protocol,
    require_scaling_submission,
    select_pca_features,
    select_stratified_indices,
)
from scripts.run_qnim_ibm_qpu_scaling import _make_loss_fn


def _write_scaling_authorization(monkeypatch, tmp_path, run_id):
    protocol = load_scaling_protocol()
    job_dir = tmp_path / "jobs"
    authorization_path = tmp_path / "submission_authorization.json"
    resume_path = tmp_path / "submission_authorization_resume.json"
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_bytes(pilot.SCALING_PROTOCOL_PATH.read_bytes())
    authorization_dir = tmp_path / "submission_authorizations"
    monkeypatch.setattr(pilot, "SCALING_PROTOCOL_PATH", protocol_path)
    monkeypatch.setattr(pilot, "SCALING_AUTHORIZATION_DIR", authorization_dir)
    monkeypatch.setattr(pilot, "SCALING_JOB_RECORD_DIR", job_dir)
    monkeypatch.setattr(pilot, "SCALING_AUTHORIZATION_PATH", authorization_path)
    monkeypatch.setattr(pilot, "SCALING_RESUME_AUTHORIZATION_PATH", resume_path)
    monkeypatch.setattr(scaling, "SCALING_PROTOCOL_PATH", protocol_path)
    monkeypatch.setattr(scaling, "SCALING_AUTHORIZATION_DIR", authorization_dir)
    monkeypatch.setattr(scaling, "SCALING_JOB_RECORD_DIR", job_dir)
    monkeypatch.setattr(scaling, "SCALING_AUTHORIZATION_PATH", authorization_path)
    monkeypatch.setattr(scaling, "SCALING_RESUME_AUTHORIZATION_PATH", resume_path)
    authorization = {
        "schema_version": 1,
        "authorization_id": f"test-auth-{run_id}",
        "authorization_file": "submission_authorization.json",
        "run_id": run_id,
        "experiment_id": SCALING_EXPERIMENT_ID,
        "status": "authorized_single_run",
        "authorized_by": "test-authorizer",
        "authorized_at": "2026-11-21T00:00:00+00:00",
        "protocol_sha256": sha256_file(pilot.SCALING_PROTOCOL_PATH),
        "backend": protocol["backend"]["name"],
        "instance": protocol["backend"]["instance"],
        "canary_job_id": protocol["canary"]["job_id"],
        "canary_record_id": "test-canary-record",
        "global_history_status": "usage_unknown",
        "global_history_status_modified": False,
        "submission_enabled_at_authorization": False,
        "scope": {
            "max_new_jobs": 9,
            "max_pubs": 420,
            "max_shots": 53_760,
            "allowed_phases": ["scaling_training", "scaling_validation"],
            "test_access": False,
            "simulator": False,
            "automatic_retries": False,
        },
    }
    authorization["authorization_sha256"] = hashlib.sha256(
        json.dumps(
            authorization,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return authorization, job_dir


def test_scaling_resource_estimate_matches_protocol_and_includes_canary():
    protocol = load_scaling_protocol()
    resources = estimate_scaling_resources(protocol)

    assert protocol["model"] == {"classes": 13, "input_dimension": 64}
    assert resources["training_jobs"] == 5
    assert resources["training_pubs"] == 160
    assert resources["training_shots"] == 20_480
    assert resources["validation_jobs"] == 4
    assert resources["validation_pubs"] == 260
    assert resources["validation_shots"] == 33_280
    assert (resources["total_jobs"], resources["total_pubs"], resources["total_shots"]) == (
        10,
        421,
        53_824,
    )


def test_validation_indices_are_deterministic_and_stratified():
    labels = np.repeat(np.arange(13), 50)

    first = select_stratified_indices(labels, examples=65, seed=43)
    second = select_stratified_indices(labels, examples=65, seed=43)

    np.testing.assert_array_equal(first, second)
    assert len(first) == 65
    assert len(np.unique(first)) == 65
    assert np.array_equal(np.bincount(labels[first], minlength=13), np.full(13, 5))


def test_scaling_uses_the_same_prefix_of_pca_features():
    features = np.arange(24, dtype=float).reshape(2, 12)

    selected = select_pca_features(features, 8)

    np.testing.assert_array_equal(selected, features[:, :8])
    assert selected.dtype == np.float64
    with pytest.raises(ValueError, match="cannot provide"):
        select_pca_features(features, 13)


def test_training_loss_uses_the_supplied_pca8_training_split(monkeypatch):
    captured = {}

    def fake_loss_factory(**kwargs):
        captured.update(kwargs)
        return "loss"

    monkeypatch.setattr(
        "src.infrastructure.qiskit_vqc_trainer._make_vqc_loss_fn",
        fake_loss_factory,
    )
    train_features = np.zeros((4, 8))
    splits = type(
        "Splits",
        (),
        {"X_train": train_features, "y_train": np.zeros(4, dtype=int)},
    )()
    model = load_scaling_protocol()["models"][0]

    assert _make_loss_fn(
        model=model,
        protocol=load_scaling_protocol(),
        splits=splits,
        backend=object(),
        sampler_adapter=object(),
    ) == "loss"
    assert captured["X_train"] is train_features


def test_fixed_eight_feature_readout_and_circuit_complexity_match_protocol():
    from src.infrastructure.qiskit_vqc_trainer import (
        _build_feature_map_and_ansatz,
        _n_readout_params,
        _qubit_readout_features,
        _readout_feature_count,
    )

    protocol = load_scaling_protocol()
    assert protocol["architecture"]["readout_mode"] == "marginals_first_8"
    assert [model["input_dimension"] for model in protocol["models"]] == [8] * 4
    expected_models = protocol["circuit_complexity"]["models"]

    for model, expected in zip(protocol["models"], expected_models):
        qubits = model["logical_qubits"]
        circuit, x_params, ansatz_params = _build_feature_map_and_ansatz(
            qubits,
            n_features=model["input_dimension"],
            feature_map_reps=protocol["architecture"]["feature_map_reps"],
            ansatz_reps=protocol["architecture"]["ansatz_reps"],
            entanglement=protocol["architecture"]["entanglement"],
        )
        expanded = circuit.decompose(reps=10)
        readout_features = _readout_feature_count(
            qubits, protocol["architecture"]["readout_mode"]
        )
        readout_parameters = _n_readout_params(
            readout_features,
            protocol["architecture"]["classes"],
            protocol["architecture"]["readout_hidden_size"],
        )

        assert len(x_params) == 8
        assert readout_features == 8
        assert readout_parameters == protocol["circuit_complexity"][
            "classical_readout_trainable_parameters"
        ]
        assert len(ansatz_params) == expected["quantum_trainable_parameters"]
        assert len(ansatz_params) + readout_parameters == expected[
            "total_trainable_parameters"
        ]
        assert expanded.depth() == expected["logical_depth"]
        assert {
            str(name): int(count) for name, count in expanded.count_ops().items()
        } == expected["logical_gate_counts"]

    qubits = 20
    counts = {"0" * qubits: 1}
    for logical_index in range(qubits):
        bits = ["0"] * qubits
        bits[-(logical_index + 1)] = "1"
        counts["".join(bits)] = logical_index + 1
    all_marginals = _qubit_readout_features(counts, qubits, "marginals")
    fixed_readout = _qubit_readout_features(
        counts, qubits, "marginals_first_8"
    )
    assert fixed_readout.shape == (8,)
    np.testing.assert_array_equal(fixed_readout, all_marginals[:8])


def test_pub_manifests_preserve_model_step_sign_example_and_shots():
    protocol = load_scaling_protocol()
    models = protocol["models"]
    evaluations = {
        (model["model_id"], sign): {
            "sample_indices": [step, step + 1, step + 2, step + 3],
            "parameters_sha256": f"{model['logical_qubits']:064x}",
        }
        for model in models
        for sign, step in (("plus", 10), ("minus", 20))
    }

    training = build_spsa_pub_manifest(
        models, evaluations, step=3, shots=128, batch_size=4
    )
    validation = build_validation_pub_manifest(
        models[0], [101, 202, 303], shots=128
    )

    assert len(training) == 32
    for sign in ("plus", "minus"):
        assert {
            tuple(
                item["example_index"]
                for item in training
                if item["model_id"] == model["model_id"]
                and item["spsa_sign"] == sign
            )
            for model in models
        } == {(10, 11, 12, 13) if sign == "plus" else (20, 21, 22, 23)}
    assert {
        (item["model_id"], item["logical_qubits"], item["spsa_step"])
        for item in training
    } == {
        (model["model_id"], model["logical_qubits"], 3)
        for model in models
    }
    assert {item["spsa_sign"] for item in training} == {"plus", "minus"}
    assert all(item["shots"] == 128 for item in training)
    assert len(validation) == 3
    assert [item["example_index"] for item in validation] == [101, 202, 303]
    assert all(item["model_id"] == "QNIM-8" for item in validation)


def test_grouped_step_submits_one_job_and_keeps_model_slices_independent(tmp_path):
    models = [
        {
            "model_id": f"QNIM-{qubits}",
            "logical_qubits": qubits,
            "physical_layout": list(range(qubits)),
            "spsa_seed": qubits,
        }
        for qubits in (8, 12, 16, 20)
    ]

    class FakeJob:
        def __init__(self, pubs):
            self._pubs = list(pubs)

        def job_id(self):
            return "shared-step-job"

        def metrics(self):
            return {}

        def result(self):
            return self._pubs

    class FakeSampler:
        last_record_path = tmp_path / "shared-step.json"

        def __init__(self):
            self.context = None
            self.calls = []

        def set_execution_context(self, context):
            self.context = context

        def run(self, pubs, *, shots):
            self.calls.append((list(pubs), shots))
            return FakeJob(pubs)

    class FakeStore:
        def __init__(self):
            self.finalized = []

        def finalize_success(self, path, updates):
            self.finalized.append((path, updates))

    sampler = FakeSampler()
    store = FakeStore()
    batcher = ScalingStepBatcher(
        models,
        sampler,
        store,
        batch_size=4,
        shots=128,
        wait_timeout_seconds=5,
    )
    batcher.begin_step(1)

    def submit(model, sign):
        model_id = model["model_id"]
        adapter = batcher.adapter(model_id, sign)
        adapter.set_evaluation_context(
            {
                "step": 1,
                "sample_indices": [0, 1, 2, 3],
                "parameters_sha256": f"{model['logical_qubits']:064x}",
            }
        )
        pubs = [(model_id, sign, index) for index in range(4)]
        result = adapter.run(pubs, shots=128)
        return model_id, sign, result.job_id(), result.result()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda args: submit(*args),
                [(model, sign) for model in models for sign in ("plus", "minus")],
            )
        )

    step_updates = {"spsa_model_updates": {"QNIM-8": {"loss_plus": 0.3}}}
    batcher.finalize_step(step_updates)

    assert len(sampler.calls) == 1
    submitted_pubs, submitted_shots = sampler.calls[0]
    assert len(submitted_pubs) == 32
    assert submitted_shots == 128
    assert sampler.context["optimizer_state"]["evaluation_role"] == (
        "shared_spsa_plus_minus"
    )
    assert len(sampler.context["pub_manifest"]) == 32
    assert len(results) == 8
    assert all(job_id == "shared-step-job" for _, _, job_id, _ in results)
    assert all(len(result_slice) == 4 for _, _, _, result_slice in results)
    assert {
        (model_id, sign, len(result_slice))
        for model_id, sign, _, result_slice in results
    } == {
        (model["model_id"], sign, 4)
        for model in models
        for sign in ("plus", "minus")
    }
    assert store.finalized == [(sampler.last_record_path, step_updates)]


def test_scaling_submission_remains_blocked_by_disabled_protocol():
    protocol = load_scaling_protocol()

    with pytest.raises(PilotPreflightError, match="explicit --submit"):
        require_scaling_submission(
            protocol,
            submit_requested=False,
            authorized_by="test only",
            canary_job_id=protocol["canary"]["job_id"],
            authorization={},
        )


def test_scaling_resume_authorization_is_bound_to_original_run(
    tmp_path, monkeypatch
):
    run_id = "scaling-resume-test"
    authorization, _ = _write_scaling_authorization(
        monkeypatch, tmp_path, run_id
    )
    resume = {
        "resume_authorization_id": "resume-test-id",
        "parent_authorization_id": authorization["authorization_id"],
        "run_id": run_id,
        "experiment_id": SCALING_EXPERIMENT_ID,
        "status": "resume_claimed",
        "authorized_by": authorization["authorized_by"],
        "prior_job_records": 0,
        "scope": authorization["scope"],
    }
    resume["resume_authorization_sha256"] = hashlib.sha256(
        json.dumps(
            resume,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    resume_path = pilot.SCALING_RESUME_AUTHORIZATION_PATH
    resume_path.write_text(json.dumps(resume), encoding="utf-8")

    metadata = {
        "submission_authorization_resume_id": "resume-test-id",
        "submission_authorization_resume_sha256": resume[
            "resume_authorization_sha256"
        ],
    }
    pilot._validate_scaling_resume_authorization(metadata, authorization)

    with pytest.raises(PilotPreflightError, match="does not match"):
        pilot._validate_scaling_resume_authorization(
            {**metadata, "submission_authorization_resume_id": "other-id"},
            authorization,
        )
    resumed_authorization = {
        **authorization,
        "resume_authorization": resume,
    }
    assert require_scaling_submission(
        load_scaling_protocol(),
        submit_requested=True,
        authorized_by=authorization["authorized_by"],
        canary_job_id=authorization["canary_job_id"],
        authorization=resumed_authorization,
        resume_authorization_id=authorization["authorization_id"],
    )["scaling_jobs"] == 9

    fresh_authorization = {
        **authorization,
        "authorization_id": "test-fresh-authorization",
        "run_id": "scaling-fresh-run",
        "authorization_kind": "fresh",
        "authorization_file": (
            "submission_authorizations/test-fresh-authorization.json"
        ),
    }
    fresh_authorization.pop("authorization_sha256")
    fresh_authorization["authorization_sha256"] = hashlib.sha256(
        json.dumps(
            fresh_authorization,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    fresh_path = pilot.SCALING_AUTHORIZATION_DIR / "test-fresh-authorization.json"
    fresh_path.parent.mkdir()
    fresh_path.write_text(json.dumps(fresh_authorization), encoding="utf-8")
    assert pilot._scaling_authorization_path(
        {"submission_authorization_file": fresh_authorization["authorization_file"]}
    ) == fresh_path
    assert require_scaling_submission(
        load_scaling_protocol(),
        submit_requested=True,
        authorized_by=fresh_authorization["authorized_by"],
        canary_job_id=fresh_authorization["canary_job_id"],
        authorization=fresh_authorization,
        fresh_run=True,
    )["scaling_jobs"] == 9


def test_scaling_job_tags_are_sent_to_runtime_and_kept_in_the_ledger(
    tmp_path, monkeypatch
):
    protocol = load_scaling_protocol()
    run_id = "scaling-test"
    authorization, job_dir = _write_scaling_authorization(
        monkeypatch, tmp_path, run_id
    )

    class FakeJob:
        def __init__(self):
            self.tags = []

        def job_id(self):
            return "tagged-scaling-job"

        def result(self):
            return [{"0": 128} for _ in range(32)]

        def metrics(self):
            return {"usage": {"quantum_seconds": 0}}

        def update_tags(self, tags):
            self.tags = list(tags)
            return self.tags

        def status(self):
            return "DONE"

    class FakeSampler:
        def __init__(self):
            self.job = FakeJob()

        def run(self, pubs, *, shots):
            return self.job

    store = DurableJobRecordStore(
        job_dir,
        max_jobs=9,
        max_pubs=420,
        max_shots=53_760,
        initial_history_status="usage_unknown",
    )
    runtime = FakeSampler()
    tags = [SCALING_EXPERIMENT_ID, "scaling-training", "spsa-step-1"]
    evaluations = {
        (model["model_id"], sign): {
            "sample_indices": [0, 1, 2, 3],
            "parameters_sha256": f"{model['logical_qubits']:064x}",
        }
        for model in protocol["models"]
        for sign in ("plus", "minus")
    }
    sampler = DurableSampler(
        runtime,
        store,
        {
            "run_id": run_id,
            "experiment_id": SCALING_EXPERIMENT_ID,
            "protocol_hash": authorization["protocol_sha256"],
            "dataset_hashes": {},
            "dataset_provenance": {},
            "pca_hash": "b" * 64,
            "parameter_hash": "c" * 64,
            "logical_qubits": 20,
            "backend": "ibm_marrakesh",
            "instance": protocol["backend"]["instance"],
            "physical_layout": list(range(20)),
            "transpiler_configuration": {},
            "phase": "scaling_training",
            "authorized_by": authorization["authorized_by"],
            "submission_authorization_id": authorization["authorization_id"],
            "submission_authorization_sha256": authorization[
                "authorization_sha256"
            ],
            "submission_authorization_run_id": authorization["run_id"],
            "submission_authorization_file": authorization["authorization_file"],
            "canary_job_id": protocol["canary"]["job_id"],
            "optimizer_state": {"step": 1},
            "random_seed": 1,
            "sampling_policy": {},
            "calibration_metadata": {},
            "job_tags": tags,
        },
        circuit_hasher=lambda pubs: "d" * 64,
        defer_success_finalization=True,
        initial_sequence=1,
    )
    sampler.set_execution_context(
        {
            "parameter_hash": "e" * 64,
            "optimizer_state": {"step": 1},
            "sampling_policy": {},
            "pub_manifest": build_spsa_pub_manifest(
                protocol["models"],
                evaluations,
                step=1,
                shots=128,
                batch_size=4,
            ),
        }
    )

    job = sampler.run([object() for _ in range(32)], shots=128)
    job.result()
    step_updates = {
        model["model_id"]: {
            "loss_plus": 0.5,
            "loss_minus": 0.4,
            "spsa_delta_sha256": "a" * 64,
            "updated_parameters_sha256": "b" * 64,
            "steps_completed": 1,
        }
        for model in protocol["models"]
    }
    store.finalize_success(
        sampler.last_record_path,
        {"spsa_model_updates": step_updates, "steps_completed": 1},
    )

    record = json.loads(sampler.last_record_path.read_text(encoding="utf-8"))
    assert runtime.job.tags == tags
    assert record["job_tags"] == tags
    assert record["runtime_tags"] == tags
    assert record["record_id"] == f"{run_id}-job-0002"
    assert record["job_id"] == "tagged-scaling-job"
    assert record["status"] == "completed"
    assert record["steps_completed"] == 1
    assert set(record["spsa_model_updates"]) == {
        model["model_id"] for model in protocol["models"]
    }


def test_deferred_job_is_finalized_only_after_validation_metadata(tmp_path):
    class FakeJob:
        def job_id(self):
            return "validation-scaling-job"

        def metrics(self):
            return {"usage": {"quantum_seconds": 1.25}}

        def result(self):
            return [{"counts": {"0": 128}}]

        def update_tags(self, tags):
            return list(tags)

    class FakeSampler:
        def run(self, pubs, *, shots):
            return FakeJob()

    store = DurableJobRecordStore(
        tmp_path,
        max_jobs=9,
        max_shots=53_760,
        initial_history_status="usage_unknown",
    )
    sampler = DurableSampler(
        FakeSampler(),
        store,
        {
            "run_id": "scaling-validation-test",
            "experiment_id": "QNIM_TEST_DEFERRED",
            "protocol_hash": "a" * 64,
            "dataset_hashes": {},
            "dataset_provenance": {},
            "pca_hash": "b" * 64,
            "parameter_hash": "c" * 64,
            "logical_qubits": 8,
            "backend": "ibm_marrakesh",
            "physical_layout": list(range(8)),
            "transpiler_configuration": {},
            "optimizer_state": {},
            "random_seed": 1,
            "sampling_policy": {},
            "calibration_metadata": {},
        },
        circuit_hasher=lambda pubs: "d" * 64,
        defer_success_finalization=True,
    )
    sampler.set_execution_context(
        {
            "parameter_hash": "e" * 64,
            "optimizer_state": {},
            "sampling_policy": {},
            "pub_manifest": [{"model_id": "QNIM-8", "shots": 128}],
        }
    )

    job = sampler.run([object()], shots=128)
    job.result()
    record_path = sampler.last_record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["status"] == "evaluation_incomplete"
    assert record["qpu_seconds"] == 1.25

    sampler.update_last_record({"validation_metrics": {"accuracy": 1.0}})
    store.finalize_success(record_path, {})

    completed = json.loads(record_path.read_text(encoding="utf-8"))
    assert completed["status"] == "completed"
    assert completed["validation_metrics"] == {"accuracy": 1.0}
