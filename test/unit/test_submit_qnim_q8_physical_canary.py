import json

import pytest

from scripts import submit_qnim_q8_physical_canary as canary


def test_submit_requires_explicit_flag_and_authorizer():
    with pytest.raises(SystemExit):
        canary._parse_args(["--submit"])
    with pytest.raises(SystemExit):
        canary._parse_args(["--submit", "--authorize-canary"])

    args = canary._parse_args(
        [
            "--submit",
            "--authorize-canary",
            "--authorized-by",
            "researcher",
        ]
    )
    assert args.submit
    assert args.authorized_by == "researcher"


def test_expectation_decoder_uses_classical_bit_zero_as_rightmost():
    counts = {"00000001": 128}

    assert canary._expectation_from_counts(counts, [0], 128) == -1.0
    assert canary._expectation_from_counts(counts, [1], 128) == 1.0
    assert canary._expectation_from_counts(counts, [0, 1], 128) == -1.0


def test_feature_summary_is_descriptive_and_never_computes_accuracy():
    rows = [
        {
            "basis": basis,
            "qpu_expectation": "0.5",
            "mps_expectation_128_shot": "0.25",
        }
        for basis in ("Z", "X", "Y")
    ]

    summary = canary._feature_transfer_summary(rows)

    assert summary["all_bases"]["observable_count"] == 3
    assert summary["all_bases"]["mean_absolute_difference"] == 0.25
    assert summary["all_bases"]["mean_signed_difference"] == 0.25
    assert summary["all_bases"]["pearson_correlation"] is None
    assert "accuracy" not in summary


def test_sampler_intent_is_persisted_before_single_run(tmp_path):
    observed = {"run_calls": 0}
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    class Job:
        def job_id(self):
            return "job-123"

    class FakeSampler:
        def __init__(self, mode):
            assert mode == "backend"
            ledger = (run_dir / "submission_ledger.jsonl").read_text()
            assert json.loads(ledger.splitlines()[0])["event"] == "SUBMISSION_INTENT"

        def run(self, pubs, shots):
            observed["run_calls"] += 1
            assert len(pubs) == 39
            assert shots == 128
            return Job()

    intent = {
        "run_id": "test-run",
        "authorized_by": "researcher",
        "event": "SUBMISSION_INTENT",
    }
    job, job_id = canary._dispatch_single_job(
        FakeSampler, "backend", [object() for _ in range(39)], run_dir, intent
    )

    events = [
        json.loads(line)
        for line in (run_dir / "submission_ledger.jsonl").read_text().splitlines()
    ]
    assert job_id == "job-123"
    assert isinstance(job, Job)
    assert observed["run_calls"] == 1
    assert [event["event"] for event in events] == [
        "SUBMISSION_INTENT",
        "SAMPLER_READY",
        "JOB_ACCEPTED",
    ]


def test_ambiguous_runtime_error_is_ledgered_without_retry(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    calls = []

    class FakeSampler:
        def __init__(self, mode):
            pass

        def run(self, pubs, shots):
            calls.append((len(pubs), shots))
            raise TimeoutError("simulated lost response")

    with pytest.raises(RuntimeError, match="ambiguous"):
        canary._dispatch_single_job(
            FakeSampler,
            "backend",
            [object() for _ in range(39)],
            run_dir,
            {"event": "SUBMISSION_INTENT", "run_id": "test-run"},
        )

    events = [
        json.loads(line)
        for line in (run_dir / "submission_ledger.jsonl").read_text().splitlines()
    ]
    assert calls == [(39, 128)]
    assert events[-1]["event"] == "SUBMISSION_UNKNOWN"
    assert events[-1]["retry_permitted"] is False
