import hashlib
import json

import pytest

from src.infrastructure import qnim_ibm_qpu_pilot as pilot


def _store(directory, history="verified"):
    return pilot.DurableJobRecordStore(
        directory,
        max_jobs=16,
        max_shots=60_000,
        initial_history_status=history,
        history_provenance={"source": "isolated hardening test"},
    )


def _record(store, record_id, job_id, status="submission_intent"):
    metadata = {
        "run_id": record_id,
        "experiment_id": "LEDGER_HARDENING_TEST",
        "phase": "test",
        "protocol_hash": "protocol",
        "dataset_hashes": {},
        "dataset_provenance": {},
        "pca_hash": None,
        "parameter_hash": "parameters",
        "logical_qubits": 8,
        "backend": "test-backend",
        "physical_layout": list(range(8)),
        "transpiler_configuration": {},
        "optimizer_state": {},
        "random_seed": 1,
        "sampling_policy": {},
        "calibration_metadata": {},
    }
    path = store.create_intent(
        record_id, metadata, pubs=1, shots_per_pub=64, circuit_sha256="a" * 64
    )
    if status == "submission_unknown":
        store.update(path, {"status": status, "failure_type": "TimeoutError"})
        return path
    if status == "submission_intent":
        return path

    store.update(path, {"status": "submitted", "job_id": job_id})
    if status == "submitted":
        return path
    if status in {"completion_unknown", "completed_unhashed"}:
        store.update(path, {"status": status})
        return path
    if status == "evaluation_incomplete":
        result = b"[]"
        result_file = store.save_result(path, result)
        store.update(
            path,
            {
                "status": status,
                "result_file": result_file,
                "result_sha256": hashlib.sha256(result).hexdigest(),
            },
        )
        return path
    if status in {"failed", "cancelled"}:
        evidence = {"job_id": job_id, "final_status": status}
        store.reconcile_job(
            job_id,
            final_status=status,
            evidence=evidence,
            evidence_source="isolated test evidence",
            evidence_sha256=pilot.canonical_json_sha256(evidence),
            reason="Exercise blocked terminal status",
            reviewer="test reviewer",
            timestamp_utc="2026-11-21T12:00:00+00:00",
        )
        return path
    raise AssertionError(f"Uncovered state in test fixture: {status}")


def _evidence(job_id, status):
    return {"job_id": job_id, "final_status": status, "source_status": status}


@pytest.mark.parametrize("state", sorted(pilot.JOB_BLOCKING_STATES))
def test_every_blocking_state_blocks_budget(tmp_path, state):
    store = _store(tmp_path / state)
    _record(store, "record-1", "runtime-job-1", state)
    with pytest.raises(pilot.PilotPreflightError, match="unresolved"):
        store.check_budget(0, 0)


@pytest.mark.parametrize("terminal", ["completed", "failed", "cancelled"])
def test_update_cannot_clear_or_replace_blocking_state(tmp_path, terminal):
    store = _store(tmp_path / terminal)
    path = _record(store, "record-1", "runtime-job-1")
    with pytest.raises(pilot.PilotPreflightError, match="Invalid job state"):
        store.update(path, {"status": terminal})
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "submission_intent"
    with pytest.raises(pilot.PilotPreflightError, match="unresolved"):
        store.check_budget(0, 0)


def test_reconciliation_rejects_missing_mismatched_and_bad_hash_evidence(tmp_path):
    store = _store(tmp_path / "jobs")
    _record(store, "record-1", "runtime-job-1", "submitted")
    evidence = _evidence("different-job", "failed")

    with pytest.raises(pilot.PilotPreflightError, match="does not identify"):
        store.reconcile_job(
            "runtime-job-1",
            final_status="failed",
            evidence=evidence,
            evidence_source="test",
            evidence_sha256=pilot.canonical_json_sha256(evidence),
            reason="test",
            reviewer="reviewer",
            timestamp_utc="2026-11-21T12:00:00+00:00",
        )
    evidence = _evidence("runtime-job-1", "failed")
    with pytest.raises(pilot.PilotPreflightError, match="hash does not match"):
        store.reconcile_job(
            "runtime-job-1",
            final_status="failed",
            evidence=evidence,
            evidence_source="test",
            evidence_sha256="0" * 64,
            reason="test",
            reviewer="reviewer",
            timestamp_utc="2026-11-21T12:00:00+00:00",
        )
    with pytest.raises(pilot.PilotPreflightError, match="must be UTC"):
        store.reconcile_job(
            "runtime-job-1",
            final_status="failed",
            evidence=evidence,
            evidence_source="test",
            evidence_sha256=pilot.canonical_json_sha256(evidence),
            reason="test",
            reviewer="reviewer",
            timestamp_utc="2026-11-21T12:00:00+01:00",
        )
    for fields, message in (
        ({"evidence_source": ""}, "evidence source"),
        ({"reason": ""}, "reason"),
        ({"reviewer": ""}, "declared reviewer"),
    ):
        kwargs = {
            "evidence_source": "test",
            "reason": "test",
            "reviewer": "reviewer",
            "timestamp_utc": "2026-11-21T12:00:00+00:00",
            **fields,
        }
        with pytest.raises(pilot.PilotPreflightError, match=message):
            store.reconcile_job(
                "runtime-job-1",
                final_status="failed",
                evidence=evidence,
                evidence_sha256=pilot.canonical_json_sha256(evidence),
                **kwargs,
            )


def test_completed_reconciliation_needs_a_hash_verified_result(tmp_path):
    store = _store(tmp_path / "jobs")
    _record(store, "record-1", "runtime-job-1", "submitted")
    evidence = _evidence("runtime-job-1", "completed")
    with pytest.raises(pilot.PilotPreflightError, match="hash-verified result"):
        store.reconcile_job(
            "runtime-job-1",
            final_status="completed",
            evidence=evidence,
            evidence_source="test",
            evidence_sha256=pilot.canonical_json_sha256(evidence),
            reason="No persisted result",
            reviewer="reviewer",
            timestamp_utc="2026-11-21T12:00:00+00:00",
        )


def test_valid_reconciliation_is_audited_and_does_not_verify_global_history(tmp_path):
    store = _store(tmp_path / "jobs", history="usage_unknown")
    _record(store, "record-1", "runtime-job-1", "submitted")
    evidence = _evidence("runtime-job-1", "failed")
    store.reconcile_job(
        "runtime-job-1",
        final_status="failed",
        evidence=evidence,
        evidence_source="mocked Runtime metadata",
        evidence_sha256=pilot.canonical_json_sha256(evidence),
        reason="Confirm terminal state for this job only",
        reviewer="declared reviewer",
        timestamp_utc="2026-11-21T12:00:00+00:00",
    )

    events = store._read_events_locked()
    reconciliation = events[-1]["payload"]["reconciliation"]
    assert events[-1]["event_type"] == "job_reconciled"
    assert reconciliation["job_id"] == "runtime-job-1"
    assert reconciliation["evidence_sha256"] == pilot.canonical_json_sha256(evidence)
    assert store.ledger_summary()["history_status"] == "usage_unknown"
    assert store.ledger_summary()["unresolved_records"] == ["record-1"]
    with pytest.raises(pilot.PilotPreflightError, match="usage_unknown"):
        store.check_budget(0, 0)


def test_valid_completed_reconciliation_records_evidence_and_resolves_one_job(tmp_path):
    store = _store(tmp_path / "jobs")
    _record(store, "record-1", "runtime-job-1", "evaluation_incomplete")
    evidence = _evidence("runtime-job-1", "completed")
    store.reconcile_job(
        "runtime-job-1",
        final_status="completed",
        evidence=evidence,
        evidence_source="mocked Runtime metadata",
        evidence_sha256=pilot.canonical_json_sha256(evidence),
        reason="Confirm success for this job only",
        reviewer="declared reviewer",
        timestamp_utc="2026-11-21T12:00:00+00:00",
    )
    summary = store.ledger_summary()
    assert summary["unresolved_records"] == []
    assert summary["ledger_job_records"] == 1
    assert store._read_events_locked()[-1]["event_type"] == "job_reconciled"
    assert store.check_budget(0, 0)["jobs"] == 1


def test_update_cannot_rewrite_budget_fields(tmp_path):
    store = _store(tmp_path / "jobs")
    path = _record(store, "record-1", "runtime-job-1", "submitted")
    with pytest.raises(pilot.PilotPreflightError, match="fields outside"):
        store.update(path, {"shots": 0})


def test_disabled_pilot_gate_prevents_any_durable_sampler_run(tmp_path):
    class RunSentinel:
        calls = 0

        def run(self, *args, **kwargs):
            type(self).calls += 1
            raise AssertionError("Pilot sampler must not run while disabled")

    sampler = RunSentinel()
    store = _store(tmp_path / "jobs")
    with pytest.raises(pilot.PilotPreflightError, match="disabled"):
        pilot.DurableSampler(
            sampler,
            store,
            {"experiment_id": pilot.PILOT_EXPERIMENT_ID},
        )
    assert RunSentinel.calls == 0


def test_shared_ledger_cannot_be_initialized_as_verified(tmp_path, monkeypatch):
    shared_path = tmp_path / "shared-jobs"
    monkeypatch.setattr(pilot, "PILOT_JOB_RECORD_DIR", shared_path)
    with pytest.raises(pilot.PilotPreflightError, match="assumed history"):
        pilot.DurableJobRecordStore(
            shared_path,
            initial_history_status="verified",
            history_provenance={"source": "not an attestation"},
        )
