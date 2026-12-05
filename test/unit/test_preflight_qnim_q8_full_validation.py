from types import SimpleNamespace

import numpy as np

from scripts.preflight_qnim_q8_full_validation import _job_plan
from scripts.prepare_qnim_q8_physical_canary import _bound_measurement_circuits


def test_job_plan_uses_backend_pub_and_shot_limits():
    backend = SimpleNamespace(
        configuration=lambda: SimpleNamespace(
            max_experiments=300,
            max_shots=100_000,
        )
    )

    plan = _job_plan(backend)

    assert plan["required_jobs"] == 7
    assert plan["per_job_pubs"] == [300, 300, 300, 300, 300, 300, 150]
    assert plan["per_job_shots"] == [38_400] * 6 + [19_200]
    assert plan["all_jobs_within_advertised_limits"] is True


def test_job_plan_does_not_invent_missing_pubs_limit():
    backend = SimpleNamespace(
        configuration=lambda: SimpleNamespace(
            max_experiments=None,
            max_shots=100_000,
        )
    )

    plan = _job_plan(backend)

    assert plan["required_jobs"] is None
    assert plan["per_job_pubs"] == []


def test_measurement_circuit_builder_scales_to_requested_rows():
    labels = np.array([4], dtype=np.int64)
    angles = np.zeros((1, 8), dtype=np.float64)
    theta = np.zeros(48, dtype=np.float64)
    selected = [{"validation_row_index": 0, "class_id": 4}]

    circuits, metadata = _bound_measurement_circuits(
        angles, theta, selected, labels
    )

    assert [item["basis"] for item in metadata] == ["Z", "X", "Y"]
    assert len(circuits) == 3
    assert all(circuit.num_parameters == 0 for circuit in circuits)
