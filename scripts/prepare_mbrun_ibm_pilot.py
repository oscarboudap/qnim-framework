"""Freeze validation circuits and create a no-submission IBM pilot preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

import joblib
import numpy as np
from qiskit import transpile
from qiskit.converters import circuit_to_dag
from qiskit.qpy import dump as qpy_dump
from qiskit.qpy import load as qpy_load
from qiskit_aer import AerSimulator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_qnim_aer_scaling_study_v2 import load_train_only
from src.ibm_credentials import get_ibm_quantum_token
from src.infrastructure.mbrun.evaluation_stats import (
    classification_metrics,
    paired_bootstrap_difference,
)
from src.infrastructure.mbrun.exact_features import exact_features
from src.infrastructure.mbrun.mbrun_circuit import build_mbrun_circuit
from src.infrastructure.mbrun.pilot_circuit import build_pilot_circuit
from src.infrastructure.mbrun.observables import counts_to_features
from src.infrastructure.mbrun.scaling_spec import (
    MBRunSpec,
    READOUT_BASES,
)

AUDIT_PATH = ROOT / "results" / "hardware_research" / "preflight" / "ibm_environment_audit.json"
OUTPUT_ROOT = ROOT / "results" / "hardware_research" / "mbrun" / "hardware_preflight"
N_VALIDATION_PER_MODEL = 65
SHOT_GRID = (128, 256, 512, 1024)
DEFAULT_SHOTS = 128


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_run_dir(run_id: str) -> Path:
    roots = (
        ROOT / "results" / "hardware_research" / "mbrun" / "runs",
        ROOT / "results" / "hardware_research" / "mbrun" / "optimizer_pilots",
    )
    matches = [
        root / run_id
        for root in roots
        if (root / run_id / "manifest.json").is_file()
        and (root / run_id / "results.json").is_file()
    ]
    if not matches:
        raise FileNotFoundError("The specified local MB-RUN study is incomplete")
    if len(matches) > 1:
        raise RuntimeError(f"Run ID {run_id!r} exists in multiple locations")
    return matches[0]


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_budget_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MB-RUN IBM pilot preflight (no jobs submitted)",
        "",
        f"- Source run: `{report['source_run_id']}`",
        f"- Backend: `{report['backend']}`",
        f"- Calibration snapshot: `{report['backend_calibration_snapshot']}`",
        f"- Circuit count: **{report['circuit_count']}**",
        f"- Shots per circuit: **{report['shots_per_circuit']}**",
        f"- Total shots: **{report['total_shots']}**",
        "- TEST accessed: **No**",
        "- IBM jobs submitted / runtime consumed: **No / No**",
        "",
        "## Frozen models and layouts",
        "",
        "| Model | Optimizer | Seed | Layout | ISA depth | 2Q depth | SWAPs | QPY SHA-256 |",
        "|---|---|---:|---|---:|---:|---:|---|",
    ]
    for model_key, selected in report["selection_rule"]["selected"].items():
        circuit = report["circuits"][model_key]
        lines.append(
            f"| {model_key} | {selected['optimizer']} | {selected['seed']} | "
            f"`{circuit['layout']}` | {circuit['depth_max']} | "
            f"{circuit['two_qubit_depth_max']} | {circuit['swap_gate_count']} | "
            f"`{circuit['qpy_sha256']}` |"
        )
    estimate = report["qpu_runtime_estimate"]
    lines.extend(
        [
            "",
            "## Runtime estimate",
            "",
            estimate["status"],
        ]
    )
    lines.extend(["", "## Shot-budget scenarios", ""])
    lines.append("| Shots/circuit | Circuits | Total shots |")
    lines.append("|---:|---:|---:|")
    for shots, total in report["total_shots_by_scenario"].items():
        lines.append(
            f"| {shots} | {report['circuit_count']} | {total} |"
        )
    if "critical_path_seconds" in estimate:
        lines.extend(
            [
                f"- Critical-path gate-time envelope: `{estimate['critical_path_seconds']}` seconds.",
                f"- Fully serialized gate-time envelope: `{estimate['fully_serialized_gate_seconds']}` seconds.",
                "- These omit reset/repetition overhead, classical processing, setup and queue time. They are not a provider runtime guarantee.",
            ]
        )
    lines.extend(
        [
            "",
            "## Quota",
            "",
            "Remaining IBM runtime was not exposed by the read-only API. Check the IBM dashboard before any authorization.",
            "",
            "## Authorization gate",
            "",
            "This directory contains a preflight only. No sampler/session submission code was called.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _calibration_path_score(
    backend_record: dict[str, Any], layout: list[int]
) -> float | None:
    calibration = backend_record.get("calibration", {})
    if not calibration.get("available"):
        return None
    readout = {
        row["physical_qubit"]: row["readout_error"]
        for row in calibration.get("qubits", [])
        if row.get("readout_error") is not None
    }
    edge_values: dict[tuple[int, int], list[float]] = {}
    for row in calibration.get("two_qubit_gates", []):
        error = row.get("gate_error")
        if error is not None:
            edge = tuple(sorted(row["qubits"]))
            edge_values.setdefault(edge, []).append(float(error))
    edge_errors = {
        edge: fmean(values) for edge, values in edge_values.items()
    }
    readout_values = [readout.get(qubit) for qubit in layout]
    gate_values = [
        edge_errors.get(tuple(sorted((left, right))))
        for left, right in zip(layout, layout[1:])
    ]
    if any(value is None for value in readout_values + gate_values):
        return None
    return float(sum(readout_values) + 2.0 * sum(gate_values))


def _choose_backend_and_layout(
    audit: dict[str, Any],
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    ranked = []
    for backend_record in audit.get("backends", []):
        if (
            backend_record.get("simulator")
            or backend_record.get("status", {}).get("operational") is not True
        ):
            continue
        paths = (
            backend_record.get("connected_linear_layout_candidates", {})
            .get("24", {})
            .get("layouts", [])
        )
        for layout in paths:
            score = _calibration_path_score(backend_record, layout)
            if score is not None:
                ranked.append((score, backend_record["name"], layout, backend_record))
    if not ranked:
        raise RuntimeError("No calibrated operational 24-qubit path is available")
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, layout, backend_record = ranked[0]
    return backend_record, layout, [
        {
            "backend": name,
            "combined_calibration_score": float(score),
            "layout": candidate,
        }
        for score, name, candidate, _ in ranked[:5]
    ]


def _select_frozen_models(
    run_dir: Path, results: dict[str, Any]
) -> dict[int, tuple[int, str, dict[str, Any], Path]]:
    selected = {}
    for q in (8, 16, 24):
        candidate_scores: dict[str, list[tuple[int, float, str]]] = {
            "adam": [],
            "lbfgs": [],
        }
        for key, result in results["models"].items():
            if result["n_qubits"] != q or result["variant"] not in candidate_scores:
                continue
            score = float(
                result["final_validation_metrics"]["balanced_accuracy"]
            )
            candidate_scores[result["variant"]].append(
                (int(result["seed"]), score, key)
            )
        optimizer_means = {
            name: fmean(score for _, score, _ in rows)
            for name, rows in candidate_scores.items()
            if rows
        }
        if not optimizer_means:
            raise RuntimeError(f"No trained checkpoints found for Q{q}")
        optimizer = max(
            optimizer_means,
            key=lambda name: (optimizer_means[name], name == "adam"),
        )
        rows = sorted(candidate_scores[optimizer], key=lambda row: (row[1], row[0]))
        if len(rows) < 3:
            raise RuntimeError(
                f"Q{q} needs at least three seeds before hardware selection"
            )
        seed, _, key = rows[len(rows) // 2]
        result = results["models"][key]
        checkpoint_path = run_dir / result["checkpoint_file"]
        if _sha256_file(checkpoint_path) != result["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint integrity check failed for {key}")
        selected[q] = (
            seed,
            optimizer,
            joblib.load(checkpoint_path),
            checkpoint_path,
        )
    return selected


def _bound_circuit(
    built: Any, basis: str, inputs: np.ndarray, parameters: np.ndarray
) -> Any:
    bindings = {
        parameter: float(value)
        for parameter, value in zip(built.input_parameters, inputs)
    }
    bindings.update(
        {
            parameter: float(value)
            for parameter, value in zip(built.quantum_parameters, parameters)
        }
    )
    return built.measured_circuits[basis].assign_parameters(
        bindings, inplace=False
    )


def _target_duration(target: Any, instruction: Any, circuit: Any) -> float | None:
    try:
        qubits = tuple(
            circuit.find_bit(qubit).index for qubit in instruction.qubits
        )
        properties = target[instruction.operation.name].get(qubits)
        if properties is None or properties.duration is None:
            return None
        return float(properties.duration)
    except (KeyError, TypeError, AttributeError):
        return None


def _duration_bounds(circuit: Any, target: Any) -> tuple[float, float] | None:
    sequential = 0.0
    critical_path = 0.0
    dag = circuit_to_dag(circuit)
    for layer in dag.layers():
        durations = []
        for node in layer["graph"].op_nodes():
            duration = _target_duration(target, node, circuit)
            if duration is not None:
                durations.append(duration)
        if durations:
            sequential += sum(durations)
            critical_path += max(durations)
    if sequential <= 0 or critical_path <= 0:
        return None
    return critical_path, sequential


def _circuit_summary(circuits: list[Any], target: Any) -> dict[str, Any]:
    gate_counts: dict[str, int] = {}
    depths, two_qubit_depths = [], []
    swaps = 0
    duration_bounds = []
    for circuit in circuits:
        for name, count in circuit.count_ops().items():
            gate_counts[name] = gate_counts.get(name, 0) + int(count)
        depths.append(int(circuit.depth()))
        two_qubit_depths.append(
            int(
                circuit.depth(
                    filter_function=lambda instruction: instruction.operation.num_qubits
                    == 2
                )
            )
        )
        swaps += int(circuit.count_ops().get("swap", 0))
        bound = _duration_bounds(circuit, target)
        if bound is not None:
            duration_bounds.append(bound)
    return {
        "circuit_count": len(circuits),
        "depth_min": min(depths),
        "depth_max": max(depths),
        "two_qubit_depth_min": min(two_qubit_depths),
        "two_qubit_depth_max": max(two_qubit_depths),
        "gate_counts_total": gate_counts,
        "swap_gate_count": swaps,
        "duration_bounds_seconds_per_circuit": (
            {
                "critical_path_min": min(row[0] for row in duration_bounds),
                "critical_path_max": max(row[0] for row in duration_bounds),
                "serialized_min": min(row[1] for row in duration_bounds),
                "serialized_max": max(row[1] for row in duration_bounds),
            }
            if len(duration_bounds) == len(circuits)
            else None
        ),
    }


def _features_from_memory_result(
    result: Any, n_examples: int, n_qubits: int, shots: int
) -> np.ndarray:
    n_circuits = n_examples * len(READOUT_BASES)
    if len(result.results) != n_circuits:
        raise ValueError("Aer result circuit count does not match validation data")
    memory = [result.get_memory(index) for index in range(n_circuits)]
    features = np.empty(
        (n_examples, 3 * (2 * n_qubits - 1)), dtype=np.float64
    )
    for row in range(n_examples):
        counts_by_basis = {
            basis: dict(
                Counter(
                    memory[row * len(READOUT_BASES) + basis_index][:shots]
                )
            )
            for basis_index, basis in enumerate(READOUT_BASES)
        }
        features[row] = counts_to_features(
            counts_by_basis, n_qubits, expected_shots=shots
        )
    return features


def _balanced_accuracy_sample_curve(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    seed: int,
    n_resamples: int = 500,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    prediction = np.asarray(probabilities).argmax(axis=1)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    rows_by_class = [np.flatnonzero(labels == label) for label in classes]
    curve = {}
    for per_class in range(1, min(map(len, rows_by_class)) + 1):
        selected = np.concatenate(
            [
                rng.choice(rows, per_class, replace=False)
                for rows in rows_by_class
            ]
        )
        observed = float(np.mean(prediction[selected] == labels[selected]))
        bootstrap = np.empty(n_resamples, dtype=np.float64)
        selected_by_class = [
            selected[labels[selected] == label] for label in classes
        ]
        for sample_index in range(n_resamples):
            bootstrap[sample_index] = np.mean(
                [
                    np.mean(
                        prediction[sampled] == labels[sampled]
                    )
                    for sampled in (
                        rng.choice(rows, per_class, replace=True)
                        for rows in selected_by_class
                    )
                ]
            )
        curve[str(per_class * len(classes))] = {
            "examples_total": per_class * len(classes),
            "examples_per_class": per_class,
            "balanced_accuracy": observed,
            "bootstrap_95_percentile_interval": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
            "bootstrap_resamples": n_resamples,
        }
    return curve


def _simulate_validation(
    compiled: list[Any],
    built: Any,
    checkpoint: dict[str, Any],
    input_angles: np.ndarray,
    labels: np.ndarray,
    *,
    q: int,
    shots_grid: tuple[int, ...],
    ideal_simulator: Any,
    noisy_simulator: Any,
) -> dict[str, Any]:
    parameters = np.asarray(checkpoint["parameters"], dtype=np.float64)
    exact_features_matrix = exact_features(
        ideal_simulator, built, input_angles[:, :q], parameters
    )
    exact_probabilities = checkpoint["head"].predict_proba(
        exact_features_matrix
    )
    max_shots = max(shots_grid)
    ideal_result = ideal_simulator.run(
        compiled, shots=max_shots, seed_simulator=4201, memory=True
    ).result()
    noisy_result = noisy_simulator.run(
        compiled, shots=max_shots, seed_simulator=4201, memory=True
    ).result()
    scenarios = {}
    for shots in shots_grid:
        ideal_sampled_features = _features_from_memory_result(
            ideal_result, len(labels), q, shots
        )
        noisy_features = _features_from_memory_result(
            noisy_result, len(labels), q, shots
        )
        ideal_probabilities = checkpoint["head"].predict_proba(
            ideal_sampled_features
        )
        noisy_probabilities = checkpoint["head"].predict_proba(noisy_features)
        scenarios[str(shots)] = {
            "shots_per_circuit": shots,
            "circuits_per_model": len(compiled),
            "ideal_exact_expectation": classification_metrics(
                labels, exact_probabilities
            ),
            "aer_ideal_finite_shots": classification_metrics(
                labels, ideal_probabilities
            ),
            "aer_backend_noise_finite_shots": classification_metrics(
                labels, noisy_probabilities
            ),
            "probability_hashes": {
                "ideal_exact": _sha256_array(exact_probabilities),
                "ideal_finite_shot": _sha256_array(ideal_probabilities),
                "backend_noise_finite_shot": _sha256_array(noisy_probabilities),
            },
            "balanced_accuracy_sample_size_curve": {
                "ideal": _balanced_accuracy_sample_curve(
                    labels, ideal_probabilities, seed=4201
                ),
                "backend_noise": _balanced_accuracy_sample_curve(
                    labels, noisy_probabilities, seed=4202
                ),
            },
            "paired_noise_effect": paired_bootstrap_difference(
                labels,
                ideal_probabilities,
                noisy_probabilities,
                metric="balanced_accuracy",
                n_resamples=500,
                seed=4203,
            ),
        }
    return {
        "by_shots_per_circuit": scenarios,
        "qpu_jobs_submitted": False,
    }


def prepare(
    run_id: str,
    shots: int,
    *,
    simulate_aer: bool = False,
    resume: bool = False,
    output_tag: str | None = None,
) -> Path:
    run_dir = _resolve_run_dir(run_id)
    manifest_path = run_dir / "manifest.json"
    results_path = run_dir / "results.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Hardware preparation requires a complete local run")
    if manifest["configuration"].get("study_profile") not in (
        "full",
        "optimizer_pilot",
    ):
        raise RuntimeError("Smoke-run checkpoints cannot be frozen for QPU")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    selected = _select_frozen_models(run_dir, results)
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    backend_record, layout24, ranked_paths = _choose_backend_and_layout(audit)
    if not get_ibm_quantum_token():
        raise RuntimeError("IBM authentication is not configured")

    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=get_ibm_quantum_token(),
    )
    backend = service.backend(backend_record["name"])
    if not getattr(backend.status(), "operational", False):
        raise RuntimeError("Selected IBM backend is not currently operational")

    X, y, source_metadata = load_train_only()
    indices = np.load(run_dir / "indices.npz", allow_pickle=False)
    hardware_indices = indices["hardware_validation_indices"]
    if len(hardware_indices) > N_VALIDATION_PER_MODEL:
        raise RuntimeError("Hardware validation subset exceeds 65 examples")
    preprocessing = np.load(
        run_dir / "preprocessing.npz", allow_pickle=False
    )
    pca_scores = (
        X[hardware_indices] - preprocessing["pca_mean"]
    ) @ preprocessing["pca_components"].T
    standardized = (
        pca_scores - preprocessing["scaler_mean"]
    ) / preprocessing["scaler_scale"]
    input_angles = np.pi * np.tanh(standardized / 2.0)
    labels = y[hardware_indices]
    if not np.all(np.bincount(labels, minlength=13) == len(hardware_indices) // 13):
        raise RuntimeError("Hardware validation subset is not class-balanced")

    output_name = f"{run_id}_{output_tag}" if output_tag else run_id
    output_dir = OUTPUT_ROOT / output_name
    if output_dir.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_path = output_dir / "validation_inputs.npz"
    if validation_path.is_file():
        with np.load(validation_path, allow_pickle=False) as saved:
            if not (
                np.array_equal(saved["indices"], hardware_indices)
                and np.array_equal(saved["input_angles"], input_angles)
                and np.array_equal(saved["labels"], labels)
            ):
                raise RuntimeError("Persisted hardware validation data do not match")
    else:
        np.savez_compressed(
            validation_path,
            indices=hardware_indices,
            input_angles=input_angles,
            labels=labels,
        )
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_id": run_id,
        "preflight_output_tag": output_tag,
        "source_run_manifest_sha256": _sha256_file(manifest_path),
        "source_dataset": source_metadata,
        "test_accessed": False,
        "qpu_jobs_submitted": False,
        "qpu_runtime_consumed": False,
        "backend": backend_record["name"],
        "backend_recorded_status": backend_record["status"],
        "backend_calibration_snapshot": backend_record["calibration"].get(
            "last_update_date"
        ),
        "layout_selection": {
            "ranking_method": "sum(readout_error) + 2*sum(adjacent two-qubit gate_error), from read-only calibration snapshot",
            "ranked_candidates": ranked_paths,
            "logical_to_physical_layout_q24": layout24,
            "layouts_by_size": {
                f"q{q}": layout24[:q] for q in (8, 16, 24)
            },
        },
        "validation": {
            "examples_per_model": len(hardware_indices),
            "class_count": 13,
            "indices_sha256": _sha256_array(hardware_indices),
            "angles_sha256": _sha256_array(input_angles),
            "labels_sha256": _sha256_array(labels),
            "same_examples_for_all_sizes": True,
            "reserved_from_selection_early_stopping": True,
        },
        "selection_rule": {
            "optimizer": "highest mean selection-validation balanced accuracy across seeds; ties prefer Adam",
            "seed": "median-ranked selection-validation balanced accuracy among the chosen optimizer's seeds",
            "selected": {},
        },
        "shots_per_circuit": shots,
        "shots_per_circuit_scenarios": list(SHOT_GRID),
        "aer_simulator_methods": {
            "ideal": "matrix_product_state",
            "backend_noise": "matrix_product_state",
        },
        "aer_shot_sampling": (
            "Each circuit is sampled once at the maximum shot count; lower-shot "
            "scenarios use nested prefixes of the same memory."
        ),
        "circuit_count": 0,
        "total_shots": 0,
        "total_shots_by_scenario": {},
        "qpu_runtime_estimate": {
            "status": "not estimated until circuit transpilation is inspected",
            "warning": "Shot count is not a QPU runtime estimate.",
        },
        "circuits": {},
        "aer_validation": {},
        "aer_simulation_executed": simulate_aer,
        "quota": {
            "reported_by_read_only_API": False,
            "current_remaining_runtime": "unknown; check IBM dashboard before authorization",
            "official_plan_limit_reference": audit.get("open_plan", {}),
        },
    }
    partial_path = output_dir / "hardware_preflight.partial.json"
    final_path = output_dir / "hardware_preflight.json"
    if final_path.is_file():
        raise FileExistsError(f"Completed preflight already exists: {final_path}")
    if partial_path.is_file():
        if not resume:
            raise FileExistsError(f"Partial preflight exists: {partial_path}")
        previous = json.loads(partial_path.read_text(encoding="utf-8"))
        fingerprint_keys = (
            "source_run_id",
            "preflight_output_tag",
            "source_run_manifest_sha256",
            "backend",
            "backend_calibration_snapshot",
            "layout_selection",
            "validation",
            "shots_per_circuit",
            "shots_per_circuit_scenarios",
            "aer_simulator_methods",
            "aer_shot_sampling",
            "aer_simulation_executed",
        )
        if any(previous.get(key) != report.get(key) for key in fingerprint_keys):
            raise RuntimeError("Partial preflight configuration does not match")
        report = previous
    elif resume:
        _atomic_json(partial_path, report)
    total_circuits = 0
    ideal_simulator = (
        AerSimulator(method="matrix_product_state") if simulate_aer else None
    )
    noisy_simulator = (
        AerSimulator.from_backend(
            backend, method="matrix_product_state"
        )
        if simulate_aer
        else None
    )
    for q, (seed, optimizer, checkpoint, checkpoint_path) in selected.items():
        if checkpoint.get("test_accessed") or checkpoint.get("qpu_jobs_submitted"):
            raise RuntimeError("Checkpoint metadata violates the no-test/no-job guard")
        if checkpoint.get("architecture") == "pilot-final-layer":
            built = build_pilot_circuit(
                MBRunSpec(
                    q,
                    seed=seed,
                    entanglement=checkpoint["spec"]["entanglement"],
                ),
                include_entanglement=checkpoint["spec"]["entanglement"],
            )
        else:
            built = build_mbrun_circuit(MBRunSpec(q, seed=seed))
        parameters = np.asarray(checkpoint["parameters"], dtype=np.float64)
        q_circuits = [
            _bound_circuit(built, basis, input_angles[row], parameters)
            for row in range(len(hardware_indices))
            for basis in READOUT_BASES
        ]
        compiled = transpile(
            q_circuits,
            backend=backend,
            initial_layout=layout24[:q],
            optimization_level=1,
            seed_transpiler=42,
        )
        qpy_path = output_dir / f"q{q}_isa.qpy"
        if qpy_path.is_file():
            with qpy_path.open("rb") as stream:
                saved_circuits = qpy_load(stream)
            if len(saved_circuits) != len(compiled) or any(
                saved != current
                for saved, current in zip(saved_circuits, compiled)
            ):
                raise RuntimeError(f"Persisted QPY does not match q{q} circuit")
        else:
            temporary_qpy_path = qpy_path.with_suffix(".qpy.tmp")
            with temporary_qpy_path.open("wb") as stream:
                qpy_dump(compiled, stream)
            temporary_qpy_path.replace(qpy_path)
        summary = _circuit_summary(compiled, backend.target)
        total_circuits += len(compiled)
        report["selection_rule"]["selected"][f"q{q}"] = {
            "seed": seed,
            "optimizer": optimizer,
            "selection_validation_metrics": results["models"][
                f"q{q}_seed{seed}_{optimizer}"
            ]["final_validation_metrics"],
            "checkpoint_sha256": _sha256_file(checkpoint_path),
        }
        report["circuits"][f"q{q}"] = {
            **summary,
            "shots": shots,
            "total_shots": len(compiled) * shots,
            "qpy_file": qpy_path.name,
            "qpy_sha256": _sha256_file(qpy_path),
            "logical_parameters": int(len(parameters)),
            "layout": layout24[:q],
        }
        if resume:
            report["circuit_count"] = total_circuits
            report["total_shots"] = total_circuits * shots
            _atomic_json(partial_path, report)
        if simulate_aer:
            if f"q{q}" not in report["aer_validation"]:
                report["aer_validation"][f"q{q}"] = _simulate_validation(
                    compiled,
                    built,
                    checkpoint,
                    input_angles,
                    labels,
                    q=q,
                    shots_grid=SHOT_GRID,
                    ideal_simulator=ideal_simulator,
                    noisy_simulator=noisy_simulator,
                )
                if resume:
                    _atomic_json(partial_path, report)

    report["circuit_count"] = total_circuits
    report["total_shots"] = total_circuits * shots
    report["total_shots_by_scenario"] = {
        str(scenario): total_circuits * scenario for scenario in SHOT_GRID
    }
    duration_values = [
        record["duration_bounds_seconds_per_circuit"]
        for record in report["circuits"].values()
    ]
    if all(duration_values):
        critical_min = sum(
            row["critical_path_min"] * report["circuits"][key]["circuit_count"] * shots
            for key, row in ((key, record["duration_bounds_seconds_per_circuit"]) for key, record in report["circuits"].items())
        )
        critical_max = sum(
            row["critical_path_max"] * report["circuits"][key]["circuit_count"] * shots
            for key, row in ((key, record["duration_bounds_seconds_per_circuit"]) for key, record in report["circuits"].items())
        )
        serialized_min = sum(
            row["serialized_min"] * report["circuits"][key]["circuit_count"] * shots
            for key, row in ((key, record["duration_bounds_seconds_per_circuit"]) for key, record in report["circuits"].items())
        )
        serialized_max = sum(
            row["serialized_max"] * report["circuits"][key]["circuit_count"] * shots
            for key, row in ((key, record["duration_bounds_seconds_per_circuit"]) for key, record in report["circuits"].items())
        )
        report["qpu_runtime_estimate"] = {
            "status": "device gate-duration envelope only; not an IBM Runtime billing/runtime promise",
            "critical_path_seconds": [critical_min, critical_max],
            "fully_serialized_gate_seconds": [serialized_min, serialized_max],
            "omits": [
                "reset/repetition overhead",
                "classical processing",
                "job setup and queue time",
                "provider-specific runtime accounting",
            ],
        }
    else:
        report["qpu_runtime_estimate"] = {
            "status": "unavailable; complete gate-duration metadata was not available for every transpiled circuit",
            "warning": "Shot count is not a QPU runtime estimate.",
        }
    _atomic_json(final_path, report)
    _write_budget_markdown(output_dir / "hardware_preflight.md", report)
    if partial_path.is_file():
        partial_path.unlink()
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS)
    parser.add_argument(
        "--simulate-aer",
        action="store_true",
        help="Also compare ideal and backend-noise Aer on the frozen 65-example validation set",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a partial preflight after verifying persisted inputs and circuits",
    )
    parser.add_argument(
        "--output-tag",
        help="Save this preflight in a distinct output directory without replacing another attempt",
    )
    args = parser.parse_args()
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("--run-id must be a plain run identifier")
    if args.output_tag and not args.output_tag.replace("-", "").replace("_", "").isalnum():
        parser.error("--output-tag must be a plain identifier")
    if args.shots < 1:
        parser.error("--shots must be positive")
    output_dir = prepare(
        args.run_id,
        args.shots,
        simulate_aer=args.simulate_aer,
        resume=args.resume,
        output_tag=args.output_tag,
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "preflight": str(output_dir / "hardware_preflight.json"),
                "qpu_jobs_submitted": False,
                "qpu_runtime_consumed": False,
                "test_accessed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
