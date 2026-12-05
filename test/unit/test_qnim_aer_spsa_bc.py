import numpy as np
import pytest

from scripts.run_qnim_aer_spsa_bc import (
    _atomic_json,
    _balanced_batch_plan,
    _canonical_sha256,
    _indices_sha256,
    _make_step_record,
    _select_diagnostic_indices,
    _validate_shared_state,
    _validate_step_chain,
    estimate_resources,
)


def _shared_index_state():
    train_indices = np.arange(100, 142, dtype=np.int64)
    validation_indices = np.arange(200, 213, dtype=np.int64)
    warm_start_indices = np.arange(100, 113, dtype=np.int64)
    diagnostic_indices = np.arange(113, 126, dtype=np.int64)
    batch_global_indices = np.arange(126, 142, dtype=np.int64)
    step_plan = [
        {
            "batch_local_indices": np.arange(26, 42, dtype=np.int64).tolist(),
            "batch_global_indices": batch_global_indices.tolist(),
            "batch_indices_sha256": _indices_sha256(batch_global_indices),
        }
    ]
    diagnostic_hash = _indices_sha256(diagnostic_indices)
    common_configuration = {
        "head_examples_per_class": 1,
        "diagnostic_examples_per_class": 1,
    }
    shared = {
        "model": "Q8_PCA8",
        "seed": 42,
        "common_configuration": common_configuration,
        "train_indices": train_indices.tolist(),
        "train_indices_sha256": _indices_sha256(train_indices),
        "validation_indices": validation_indices.tolist(),
        "validation_indices_sha256": _indices_sha256(validation_indices),
        "head_indices": warm_start_indices.tolist(),
        "head_indices_sha256": _indices_sha256(warm_start_indices),
        "warm_start_indices": warm_start_indices.tolist(),
        "warm_start_indices_sha256": _indices_sha256(warm_start_indices),
        "diagnostic_indices": diagnostic_indices.tolist(),
        "diagnostic_indices_sha256": diagnostic_hash,
        "head_parameters_sha256": "head-hash",
        "step_plan": step_plan,
        "step_plan_sha256": _canonical_sha256(step_plan),
        "diagnostic_step_0": {
            "indices_sha256": diagnostic_hash,
            "head_sha256": "head-hash",
            "unperturbed": True,
        },
    }
    shared["shared_state_sha256"] = _canonical_sha256(shared)
    return shared


def test_shared_state_persists_and_validates_warm_start_and_diagnostic_indices():
    shared = _shared_index_state()

    _validate_shared_state(
        shared,
        expected_model="Q8_PCA8",
        expected_seed=42,
        expected_configuration=shared["common_configuration"],
    )

    assert shared["warm_start_indices"] == shared["head_indices"]
    assert shared["warm_start_indices_sha256"] == _indices_sha256(
        shared["warm_start_indices"]
    )
    assert shared["diagnostic_indices_sha256"] == _indices_sha256(
        shared["diagnostic_indices"]
    )


@pytest.mark.parametrize(
    "overlap",
    ["warm-start", "SPSA batch", "validation"],
)
def test_shared_state_rejects_diagnostic_overlap(overlap):
    shared = _shared_index_state()
    diagnostic = np.asarray(shared["diagnostic_indices"], dtype=np.int64)
    if overlap == "warm-start":
        diagnostic[0] = shared["warm_start_indices"][0]
    elif overlap == "SPSA batch":
        diagnostic[0] = shared["step_plan"][0]["batch_global_indices"][0]
    else:
        diagnostic[0] = shared["validation_indices"][0]
    shared["diagnostic_indices"] = diagnostic.tolist()
    shared["diagnostic_indices_sha256"] = _indices_sha256(diagnostic)
    shared["diagnostic_step_0"]["indices_sha256"] = _indices_sha256(diagnostic)
    shared["shared_state_sha256"] = _canonical_sha256(
        {key: value for key, value in shared.items() if key != "shared_state_sha256"}
    )

    with pytest.raises(RuntimeError):
        _validate_shared_state(
            shared,
            expected_model="Q8_PCA8",
            expected_seed=42,
            expected_configuration=shared["common_configuration"],
        )


def test_shared_state_rejects_spsa_batch_overlap_with_validation():
    shared = _shared_index_state()
    batch = np.asarray(
        shared["step_plan"][0]["batch_global_indices"], dtype=np.int64
    )
    batch[0] = shared["validation_indices"][0]
    shared["step_plan"][0]["batch_global_indices"] = batch.tolist()
    shared["step_plan"][0]["batch_indices_sha256"] = _indices_sha256(batch)
    shared["step_plan_sha256"] = _canonical_sha256(shared["step_plan"])
    shared["shared_state_sha256"] = _canonical_sha256(
        {key: value for key, value in shared.items() if key != "shared_state_sha256"}
    )

    with pytest.raises(RuntimeError, match="Forbidden index overlap"):
        _validate_shared_state(
            shared,
            expected_model="Q8_PCA8",
            expected_seed=42,
            expected_configuration=shared["common_configuration"],
        )


def test_balanced_plan_covers_all_classes_and_reuses_one_delta_sequence():
    labels = np.repeat(np.arange(13), 12)
    local_indices = np.arange(len(labels), dtype=np.int64)
    global_indices = local_indices + 1000
    plan_a = _balanced_batch_plan(
        labels, local_indices, global_indices, 48, 42, 8, 3
    )
    plan_b = _balanced_batch_plan(
        labels, local_indices, global_indices, 48, 42, 8, 3
    )

    assert plan_a == plan_b
    for step in plan_a:
        assert len(step["batch_local_indices"]) == 16
        assert set(step["batch_class_ids"]) == set(range(13))
        assert set(step["delta"]) <= {-1, 1}
        assert len(step["positive_simulator_seeds"]) == 3
        assert len(step["negative_simulator_seeds"]) == 3
        assert len(
            set(step["positive_simulator_seeds"] + step["negative_simulator_seeds"])
        ) == 6
        assert step["batch_indices_sha256"] == _indices_sha256(
            step["batch_global_indices"]
        )


def test_diagnostic_sample_is_disjoint_from_head_warm_start():
    labels = np.repeat(np.arange(13), 10)
    global_indices = np.arange(500, 630, dtype=np.int64)
    head = np.asarray([10 * class_id for class_id in range(13)], dtype=np.int64)

    diagnostic = _select_diagnostic_indices(
        labels, head, global_indices, seed=42, examples_per_class=2
    )

    assert len(diagnostic) == 26
    assert not np.intersect1d(diagnostic, head).size
    assert np.array_equal(
        np.bincount(labels[diagnostic], minlength=13), np.full(13, 2)
    )


def test_spsa_update_averages_sign_losses_before_one_rademacher_update():
    plan = {
        "step": 1,
        "batch_local_indices": list(range(16)),
        "batch_global_indices": list(range(100, 116)),
        "batch_indices_sha256": _indices_sha256(list(range(100, 116))),
        "batch_class_ids": list(range(13)) + [0, 1, 2],
        "delta": [1, -1],
        "delta_sha256": _canonical_sha256([1, -1]),
        "positive_simulator_seeds": [11, 12, 13],
        "negative_simulator_seeds": [21, 22, 23],
    }

    record, updated = _make_step_record(
        variant="C",
        plan=plan,
        plus_losses=[2.0, 4.0, 6.0],
        minus_losses=[1.0, 3.0, 5.0],
        repeats=3,
        a_k=0.1,
        c_k=0.5,
        parameters_before=np.zeros(2),
        previous_record_sha256="0" * 64,
    )

    np.testing.assert_allclose(record["spsa_estimate"], [1.0, -1.0])
    np.testing.assert_allclose(record["update"], [-0.1, 0.1])
    np.testing.assert_allclose(updated, [-0.1, 0.1])
    assert record["positive_loss_mean"] == 4.0
    assert record["negative_loss_mean"] == 3.0
    assert record["measurement_repeats_per_sign"] == 3


def test_checkpoint_chain_detects_loss_or_parameter_tampering():
    plan = {
        "step": 1,
        "batch_local_indices": list(range(16)),
        "batch_global_indices": list(range(100, 116)),
        "batch_indices_sha256": _indices_sha256(list(range(100, 116))),
        "batch_class_ids": list(range(13)) + [0, 1, 2],
        "delta": [1, -1],
        "delta_sha256": _canonical_sha256([1, -1]),
        "positive_simulator_seeds": [11],
        "negative_simulator_seeds": [21],
    }
    record, updated = _make_step_record(
        variant="B",
        plan=plan,
        plus_losses=[2.0],
        minus_losses=[1.0],
        repeats=1,
        a_k=0.1,
        c_k=0.5,
        parameters_before=np.zeros(2),
        previous_record_sha256="0" * 64,
    )
    checkpoint = {
        "initial_parameters": [0.0, 0.0],
        "parameters": updated.tolist(),
        "completed_steps": 1,
        "history": [record],
    }

    _validate_step_chain(checkpoint, 2)
    checkpoint["history"][0]["positive_losses"][0] = 9.0
    with pytest.raises(RuntimeError, match="hash mismatch"):
        _validate_step_chain(checkpoint, 2)


def test_atomic_json_rejects_nonfinite_values_without_replacing_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.json"
    _atomic_json(path, {"completed_steps": 3})

    with pytest.raises(ValueError):
        _atomic_json(path, {"completed_steps": 4, "loss": float("nan")})

    assert path.read_text(encoding="utf-8") == '{\n  "completed_steps": 3\n}\n'


def test_full_resource_estimate_includes_shared_setup_and_diagnostics():
    estimate = estimate_resources()

    assert estimate["shared_setup"]["circuit_executions"] == 15795
    assert estimate["B"]["circuit_executions"] == 66015
    assert estimate["C"]["circuit_executions"] == 152415
    assert estimate["total"] == {
        "circuit_executions": 234225,
        "shots": 29980800,
        "logical_pubs": 11178,
    }
