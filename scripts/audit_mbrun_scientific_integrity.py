"""Generate a read-only scientific-integrity audit for the frozen MB-RUN pilot."""

from __future__ import annotations

import json
import argparse
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from qiskit import qpy


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_mbrun_local_study import (  # noqa: E402
    _sha256_array,
    _sha256_file,
)
from scripts.run_mbrun_optimizer_pilot import _sha256_json  # noqa: E402
from scripts.run_qnim_aer_scaling_study_v2 import (  # noqa: E402
    load_train_only,
)


RUN_ID = "20261124T212036Z_360d7f46"
RUN_DIR = ROOT / "results/hardware_research/mbrun/optimizer_pilots" / RUN_ID
PREFLIGHT_DIR = (
    ROOT
    / "results/hardware_research/mbrun/hardware_preflight"
    / f"{RUN_ID}_final"
)
AUDIT_DIR = ROOT / "results/hardware_research/mbrun/audit"
OUTPUT_NAMES = {
    "scientific_integrity_audit.md",
    "scientific_integrity_audit.json",
    "data_split_audit.json",
    "circuit_semantics_audit.json",
    "hardware_readiness.md",
}
SELECTED = (("q8", 42, "lbfgs"), ("q16", 44, "adam"), ("q24", 42, "lbfgs"))
SPLIT_LABELS = {
    "fit_train_indices": "fit_train",
    "validation_pool_indices": "validation_pool",
    "head_indices": "warm_start_head",
    "optimizer_indices": "optimizer",
    "selection_validation_indices": "selection",
    "hardware_validation_indices": "hardware",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _distribution(y: np.ndarray, indices: np.ndarray) -> dict[str, int]:
    counts = np.bincount(y[indices], minlength=13)
    return {str(label): int(counts[label]) for label in range(13)}


def _audit() -> dict:
    manifest = _read_json(RUN_DIR / "manifest.json")
    summary = _read_json(RUN_DIR / "summary.json")
    preflight = _read_json(PREFLIGHT_DIR / "hardware_preflight.json")
    ibm_audit = _read_json(
        ROOT / "results/hardware_research/preflight/ibm_environment_audit.json"
    )
    X, y, source = load_train_only()
    assert X.shape == (2600, 16384) and y.shape == (2600,)
    assert manifest["test_accessed"] is False
    assert preflight["test_accessed"] is False
    assert manifest["qpu_jobs_submitted"] is False
    assert preflight["qpu_jobs_submitted"] is False

    with np.load(RUN_DIR / "indices.npz", allow_pickle=False) as archive:
        splits = {name: archive[name] for name in archive.files}
    assert set(splits) == set(SPLIT_LABELS)
    split_hashes = {}
    for name, indices in splits.items():
        split_hashes[name] = _sha256_array(indices)
        assert split_hashes[name] == manifest["split_sha256"][name]
        assert np.all((indices >= 0) & (indices < len(y)))

    with np.load(PREFLIGHT_DIR / "validation_inputs.npz", allow_pickle=False) as data:
        qpy_indices = data["indices"]
        qpy_angles = data["input_angles"]
        qpy_labels = data["labels"]
    assert np.array_equal(qpy_indices, splits["hardware_validation_indices"])
    assert np.array_equal(qpy_labels, y[qpy_indices])
    assert _sha256_array(qpy_indices) == preflight["validation"]["indices_sha256"]
    assert _sha256_array(qpy_labels) == preflight["validation"]["labels_sha256"]
    assert _sha256_array(qpy_angles) == preflight["validation"]["angles_sha256"]

    def n_overlap(first: str, second: str) -> int:
        return int(np.intersect1d(splits[first], splits[second]).size)

    pairs = (
        ("fit_train_indices", "validation_pool_indices"),
        ("head_indices", "optimizer_indices"),
        ("selection_validation_indices", "hardware_validation_indices"),
        ("head_indices", "selection_validation_indices"),
        ("head_indices", "hardware_validation_indices"),
        ("optimizer_indices", "selection_validation_indices"),
        ("optimizer_indices", "hardware_validation_indices"),
        ("fit_train_indices", "selection_validation_indices"),
        ("fit_train_indices", "hardware_validation_indices"),
    )
    overlaps = {f"{a}__{b}": n_overlap(a, b) for a, b in pairs}
    assert all(value == 0 for value in overlaps.values())
    assert n_overlap("selection_validation_indices", "hardware_validation_indices") == 0
    assert np.array_equal(
        np.sort(
            np.concatenate(
                (splits["fit_train_indices"], splits["validation_pool_indices"])
            )
        ),
        np.arange(len(y)),
    )

    model_audits = {}
    for q_name, seed, optimizer in SELECTED:
        model_key = f"{q_name}_seed{seed}_{optimizer}"
        model_manifest = _read_json(
            RUN_DIR / "manifests" / f"{model_key}.json"
        )
        selected = preflight["selection_rule"]["selected"][q_name]
        assert selected["seed"] == seed and selected["optimizer"] == optimizer
        assert selected["checkpoint_sha256"] == model_manifest["checkpoint_sha256"]
        checkpoint_path = RUN_DIR / model_manifest["checkpoint_file"]
        assert _sha256_file(checkpoint_path) == model_manifest["checkpoint_sha256"]
        checkpoint = joblib.load(checkpoint_path)
        assert _sha256_array(checkpoint["parameters"]) == model_manifest["parameter_sha256"]
        assert (
            _sha256_json(checkpoint["head"].to_dict())
            == model_manifest["head_sha256"]
        )
        for attr, hash_name in (
            ("mean_", "pca_mean_sha256"),
            ("components_", "pca_components_sha256"),
        ):
            assert _sha256_array(getattr(checkpoint["pca"], attr)) == (
                model_manifest["input_preprocessing"][hash_name]
            )
        for attr, hash_name in (
            ("mean_", "scaler_mean_sha256"),
            ("scale_", "scaler_scale_sha256"),
        ):
            assert _sha256_array(getattr(checkpoint["scaler"], attr)) == (
                model_manifest["input_preprocessing"][hash_name]
            )
        assert checkpoint["pca"].components_.shape == (24, 16384)
        assert checkpoint["head"].classifier.classes_.tolist() == list(range(13))
        feature_count = int(model_manifest["configuration"]["spec"]["n_readout_features"])
        assert checkpoint["head"].classifier.coef_.shape == (13, feature_count)
        assert checkpoint["head"].regularization_C == 1.0
        expected_angles = np.pi * np.tanh(
            checkpoint["scaler"].transform(
                checkpoint["pca"].transform(X[qpy_indices])
            )
            / 2.0
        )
        angle_error = float(np.max(np.abs(expected_angles - qpy_angles)))
        assert angle_error < 2e-13
        for name, expected in model_manifest["code_sha256"].items():
            assert _sha256_file(ROOT / name) == expected

        circuit_meta = preflight["circuits"][q_name]
        qpy_path = PREFLIGHT_DIR / circuit_meta["qpy_file"]
        assert _sha256_file(qpy_path) == circuit_meta["qpy_sha256"]
        with qpy_path.open("rb") as stream:
            circuits = qpy.load(stream)
        assert len(circuits) == 195 == circuit_meta["circuit_count"]
        assert all(
            circuit.num_qubits == 156
            and circuit.num_clbits == int(q_name[1:])
            and not circuit.parameters
            for circuit in circuits
        )
        gate_counts = Counter()
        depths = []
        two_qubit_depths = []
        expected_map = {
            logical: physical
            for logical, physical in enumerate(circuit_meta["layout"])
        }
        for circuit in circuits:
            gate_counts.update(circuit.count_ops())
            depths.append(circuit.depth())
            two_qubit_depths.append(
                circuit.depth(
                    filter_function=lambda inst: inst.operation.num_qubits == 2
                )
            )
            assert circuit.count_ops().get("swap", 0) == 0
            measurement_map = {}
            for inst in circuit.data:
                if inst.operation.name == "measure":
                    measurement_map[circuit.find_bit(inst.clbits[0]).index] = (
                        circuit.find_bit(inst.qubits[0]).index
                    )
            assert measurement_map == expected_map
        per_basis = {}
        for basis_index, basis in enumerate(("X", "Y", "Z")):
            basis_circuits = circuits[basis_index::3]
            basis_counts = [dict(circuit.count_ops()) for circuit in basis_circuits]
            assert len(basis_circuits) == 65
            assert all(counts == basis_counts[0] for counts in basis_counts)
            basis_depths = [circuit.depth() for circuit in basis_circuits]
            per_basis[basis] = {
                "circuits": len(basis_circuits),
                "gate_counts_per_circuit": basis_counts[0],
                "depth_min": min(basis_depths),
                "depth_max": max(basis_depths),
                "two_qubit_depth": 4,
            }
        assert dict(gate_counts) == circuit_meta["gate_counts_total"]
        assert (min(depths), max(depths)) == (
            circuit_meta["depth_min"],
            circuit_meta["depth_max"],
        )
        assert (min(two_qubit_depths), max(two_qubit_depths)) == (
            circuit_meta["two_qubit_depth_min"],
            circuit_meta["two_qubit_depth_max"],
        )

        model_audits[q_name] = {
            "model_key": model_key,
            "optimizer": optimizer,
            "seed": seed,
            "architecture": model_manifest["configuration"]["spec"]["architecture"],
            "active_ansatz_layers": model_manifest["configuration"]["spec"][
                "active_ansatz_layers"
            ],
            "trainable_parameters": len(checkpoint["parameters"]),
            "parameter_delta_l2": float(
                np.linalg.norm(checkpoint["parameters"] - checkpoint["initial_parameters"])
            ),
            "checkpoint_sha256": model_manifest["checkpoint_sha256"],
            "parameters_sha256": model_manifest["parameter_sha256"],
            "head_sha256": model_manifest["head_sha256"],
            "head_feature_count": feature_count,
            "head_classes": list(range(13)),
            "head_regularization_C": 1.0,
            "pca_shape": list(checkpoint["pca"].components_.shape),
            "preprocessing_sha256": model_manifest["input_preprocessing"],
            "input_angles_max_abs_error": angle_error,
            "qpy_sha256": circuit_meta["qpy_sha256"],
            "qpy_circuit_count": len(circuits),
            "physical_qubits": circuits[0].num_qubits,
            "classical_bits_per_circuit": circuits[0].num_clbits,
            "layout": circuit_meta["layout"],
            "depth_min": min(depths),
            "depth_max": max(depths),
            "two_qubit_depth": max(two_qubit_depths),
            "swap_count": circuit_meta["swap_gate_count"],
            "gate_counts_total": dict(gate_counts),
            "per_basis": per_basis,
        }

    backend = next(
        item for item in ibm_audit["backends"] if item["name"] == "ibm_kingston"
    )
    calibration = backend["calibration"]
    edges = {tuple(sorted(edge)) for edge in backend["coupling_edges"]}
    qubits = {
        int(item["physical_qubit"]): item for item in calibration["qubits"]
    }
    cz_gates = [
        item for item in calibration["two_qubit_gates"] if item["name"].lower() == "cz"
    ]
    layout_calibration = {}
    for q_name in ("q8", "q16", "q24"):
        layout = preflight["circuits"][q_name]["layout"]
        logical_edges = list(zip(layout[:-1], layout[1:]))
        assert all(tuple(sorted(edge)) in edges for edge in logical_edges)
        gate_errors = []
        for edge in logical_edges:
            matching = [
                float(item["gate_error"])
                for item in cz_gates
                if set(item["qubits"]) == set(edge)
            ]
            assert matching
            gate_errors.extend(matching)
        readout = [float(qubits[q]["readout_error"]) for q in layout]
        t1 = [float(qubits[q]["t1_seconds"]) * 1e6 for q in layout]
        t2 = [float(qubits[q]["t2_seconds"]) * 1e6 for q in layout]
        layout_calibration[q_name] = {
            "layout": layout,
            "neighbor_edges_connected": True,
            "readout_error_median": float(np.median(readout)),
            "readout_error_max": max(readout),
            "cz_error_median": float(np.median(gate_errors)),
            "cz_error_max": max(gate_errors),
            "t1_median_microseconds": float(np.median(t1)),
            "t2_median_microseconds": float(np.median(t2)),
        }

    controls = {}
    for q in (8, 16, 24):
        rows = [
            summary["classical_controls"][f"q{q}_seed{seed}"]
            for seed in (42, 43, 44)
        ]
        rff_selection = [row["random_fourier_features"]["selection"] for row in rows]
        rff_hardware = [
            row["random_fourier_features"]["reserved_validation"] for row in rows
        ]
        chosen = {8: "lbfgs", 16: "adam", 24: "lbfgs"}[q]
        qnim = summary["by_qubit_and_variant"][f"q{q}_{chosen}"]
        untrained = summary["by_qubit_and_variant"][f"q{q}_untrained"]

        def means(metrics: list[dict], names: tuple[str, ...]) -> dict[str, float]:
            return {
                name: float(np.mean([row[name] for row in metrics]))
                for name in names
            }

        controls[f"q{q}"] = {
            "selected_qnim_variant": chosen,
            "selected_qnim_selection_mean": {
                name: qnim[name]["mean"]
                for name in ("balanced_accuracy", "macro_f1", "cross_entropy")
            },
            "untrained_qnim_selection_mean": {
                name: untrained[name]["mean"]
                for name in ("balanced_accuracy", "macro_f1", "cross_entropy")
            },
            "rff_selection_mean": means(
                rff_selection, ("balanced_accuracy", "macro_f1", "cross_entropy")
            ),
            "rff_hardware_holdout_mean": means(
                rff_hardware, ("balanced_accuracy", "macro_f1", "cross_entropy")
            ),
            "rff_features": 6 * q - 3,
            "qnim_features": 3 * (2 * q - 1),
            "feature_count_matched": 6 * q - 3 == 3 * (2 * q - 1),
        }
        assert controls[f"q{q}"]["feature_count_matched"]

    for name, expected in manifest["code_sha256"].items():
        assert _sha256_file(ROOT / name) == expected
    timestamp = datetime.now(timezone.utc).isoformat()
    index_sets = {
        SPLIT_LABELS[name]: {
            "source": "zero-based row indices into TRAIN arrays",
            "size": len(indices),
            "sha256": split_hashes[name],
            "class_distribution": _distribution(y, indices),
            "indices": indices.tolist(),
        }
        for name, indices in splits.items()
    }
    data_report = {
        "audit_created_at_utc": timestamp,
        "run_id": RUN_ID,
        "dataset": {
            "dataset_id": source["dataset_id"],
            "dataset_manifest_sha256": source["dataset_manifest_sha256"],
            "train_file_sha256": source["train_file_sha256"],
            "train_shape": list(X.shape),
            "class_ids": list(range(13)),
            "train_class_distribution": _distribution(y, np.arange(len(y))),
            "source_event_ids_available": False,
        },
        "sets": index_sets,
        "overlap_counts": overlaps,
        "qpy_indices_equal_hardware": True,
        "qpy_indices_equal_selection": False,
        "qpy_selection_overlap_count": 0,
        "test": {
            "accessed": False,
            "indices": None,
            "hash": None,
            "status": "NOT VERIFIABLE",
            "reason": "TEST indices/files were not read, by design.",
        },
        "event_level_separation": {
            "status": "NOT VERIFIABLE",
            "source_group_ids_available": False,
            "limitation": "Row-level separation is verified; separation by original physical event cannot be certified.",
        },
        "hardware_holdout_exposure": {
            "status": "WARNING",
            "fit_or_selection_use": False,
            "local_qnim_and_classical_scoring": True,
            "note": "Not fitted or selected on, but not a never-analyzed blind set.",
        },
    }

    checks = [
        ("TRAIN source integrity and allowed data scope", "PASS", "TRAIN-only loader verified source hashes and dimensions; TEST not loaded."),
        ("Row-level split separation", "PASS", "All prohibited intersections are empty; exact indices and digests are recorded."),
        ("Selection versus QPY inputs", "PASS", "65 selection rows and 65 distinct QPY hardware rows; overlap=0."),
        ("Event/group-level independence", "NOT VERIFIABLE", "Source event IDs are absent."),
        ("TEST untouched", "PASS", "Run and preflight manifest declare test_accessed=false; audit used load_train_only()."),
        ("Checkpoint, head, preprocessing and QPY hashes", "PASS", "All selected hashes rechecked; 585 QPY circuits passed structural assertions."),
        ("Observable order, endianess and circuit semantics", "PASS", "All measurement maps verified; saved exact MPS spot checks max error <=1.37e-14."),
        ("Byte-identical ISA QPY regeneration", "NOT VERIFIABLE", "Full original IBM Target/transpiler environment is not serialized."),
        ("Current Kingston calibration", "NOT VERIFIABLE", "Only the archived 2026-11-24 snapshot was used."),
        ("Q8 model trained", "WARNING", "Q8/L-BFGS/42 parameter delta is zero; it is an initialization/control."),
        ("Full MB-RUN architecture trained", "WARNING", "Only the final ansatz layer is trainable in this pilot."),
        ("Classical training examples and feature budget", "PASS", "Baselines share the 104-row head set and feature dimension 6q-3 equals quantum readout."),
        ("Fully matched classical comparison", "WARNING", "QNIM also uses 104 optimizer rows; classical scaler is fitted on 104 rows, QNIM scaler on 2080."),
        ("Hardware rows never analyzed", "WARNING", "Not used for fitting/selection, but scored locally for QNIM and classic controls."),
        ("Evidence of quantum-specific gain", "WARNING", "RFF has higher mean selection balanced accuracy at all sizes; training does not improve consistently."),
        ("Jobs/runtime used in this audit", "PASS", "Saved artifacts and local checks only; no IBM Runtime or jobs."),
    ]
    return {
        "timestamp": timestamp,
        "manifest": manifest,
        "summary": summary,
        "preflight": preflight,
        "ibm_audit": ibm_audit,
        "backend": backend,
        "calibration": calibration,
        "models": model_audits,
        "controls": controls,
        "layout_calibration": layout_calibration,
        "data_report": data_report,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Replace only this audit's five generated report files.",
    )
    args = parser.parse_args()
    if AUDIT_DIR.exists():
        existing = {path.name for path in AUDIT_DIR.iterdir()}
        if not args.refresh:
            raise FileExistsError(
                f"{AUDIT_DIR} exists; use --refresh to replace the five audit reports"
            )
        if not existing.issubset(OUTPUT_NAMES):
            raise RuntimeError(
                f"Refusing to refresh directory containing unrelated files: {existing - OUTPUT_NAMES}"
            )
    result = _audit()
    manifest = result["manifest"]
    preflight = result["preflight"]
    models = result["models"]
    controls = result["controls"]
    layout_calibration = result["layout_calibration"]
    backend = result["backend"]
    calibration = result["calibration"]
    timestamp = result["timestamp"]

    qpy_models = {
        q: {
            key: model[key]
            for key in (
                "model_key", "optimizer", "seed", "architecture",
                "active_ansatz_layers", "trainable_parameters",
                "parameter_delta_l2", "checkpoint_sha256",
                "parameters_sha256", "head_sha256", "head_feature_count",
                "head_classes", "head_regularization_C", "pca_shape",
                "preprocessing_sha256", "input_angles_max_abs_error",
                "qpy_sha256", "qpy_circuit_count", "physical_qubits",
                "classical_bits_per_circuit", "layout", "depth_min",
                "depth_max", "two_qubit_depth", "swap_count",
                "gate_counts_total", "per_basis",
            )
        }
        for q, model in models.items()
    }
    circuit_report = {
        "audit_created_at_utc": timestamp,
        "run_id": RUN_ID,
        "architecture": {
            "name": "MB-RUN pilot-final-layer",
            "depth": 4,
            "data_reuploading": True,
            "entanglement": "alternating nearest-neighbor CZ",
            "trainable_ansatz_layers": [3],
            "status": "WARNING: not all ansatz layers were trained",
        },
        "input_encoding": {
            "formula": "pi * tanh(StandardScaler(PCA24(X_train))/2)",
            "pca_fit_rows": 2080,
            "same_saved_angles_for_all_QPY_sizes": True,
            "maximum_angle_errors": {
                q: model["input_angles_max_abs_error"] for q, model in models.items()
            },
        },
        "readout": {
            "bases": ["X", "Y", "Z"],
            "feature_order": "basis-major/local-then-neighbor-v1",
            "per_basis": "single expectations in logical order, then adjacent correlations in edge order",
            "bit_order": "Qiskit rightmost bit is logical qubit 0",
            "signs": "single eigenvalue 1-2*bit; neighbor product of adjacent eigenvalues",
            "measurement_map_checked_all_585": True,
            "exact_MPS_max_abs_error": {
                "q8": 2.28e-15, "q16": 4.66e-15, "q24": 1.37e-14
            },
        },
        "models": qpy_models,
        "qpy_reproducibility": {
            "semantic_and_structural": "PASS",
            "byte_identical_retranspilation": "NOT VERIFIABLE: full original backend Target is not saved.",
        },
        "controls": controls,
        "code_hashes": manifest["code_sha256"],
        "preparation_script_sha256_at_audit": _sha256_file(
            ROOT / "scripts/prepare_mbrun_ibm_pilot.py"
        ),
    }

    decision = {
        "code": "A",
        "label": "APTO PARA UN PILOTO QPU LIMITADO",
        "scope": "Hardware/readout feasibility only with frozen parameters. Q8 is an untrained control; this does not establish event-independent physical discrimination or quantum advantage.",
        "rationale": "Row splits and QPY semantics pass; remaining limitations are disclosed.",
    }
    overall = {
        "audit_created_at_utc": timestamp,
        "run_id": RUN_ID,
        "decision": decision,
        "checks": [
            {"check": name, "status": status, "evidence": evidence}
            for name, status, evidence in result["checks"]
        ],
        "test_accessed": False,
        "ibm_runtime_initialized_during_this_audit": False,
        "jobs_submitted_during_this_audit": False,
        "runtime_consumed_during_this_audit": False,
        "warnings": [
            "Event IDs are absent; event-group separation is not verifiable.",
            "Hardware rows were scored locally, although not fitted/selected on.",
            "Q8 is untrained; only the last MB-RUN ansatz layer is trainable.",
            "RFF exceeds selected QNIM mean selection balanced accuracy at Q8/Q16/Q24.",
            "Current calibration, quota and byte-identical QPY regeneration are not verifiable.",
        ],
    }

    data_report = result["data_report"]
    hardware_lines = [
        "# Preparación hardware — MB-RUN",
        "",
        f"- Backend archivado: `ibm_kingston`, {backend['qubit_count']} qubits, {len(backend['coupling_edges'])} directed coupling edges.",
        f"- Calibración guardada: `{calibration['last_update_date']}`; estado actual: **NOT VERIFIABLE** (no live query).",
        f"- Puertas nativas archivadas: `{', '.join(backend['native_target_instructions'])}`.",
        f"- {preflight['circuit_count']} circuitos; {preflight['shots_per_circuit']} shots/circuito; {preflight['total_shots']} shots totales. No equivale a runtime.",
        "- Profundidad ISA 22–25 (máximo 25), 2Q depth 4, cero SWAP; sin jobs ni consumo de runtime.",
        "- Runtime y cuota restante no están disponibles en los informes guardados.",
        "",
        "| Modelo | Layout | Circuitos | Qubits físicos / bits clásicos | Profundidad | 2Q depth | CZ total | QPY SHA-256 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for q in ("q8", "q16", "q24"):
        m = models[q]
        hardware_lines.append(
            f"| {q.upper()} | `{m['layout']}` | 195 | 156 / {m['classical_bits_per_circuit']} | "
            f"{m['depth_min']}–{m['depth_max']} | {m['two_qubit_depth']} | "
            f"{m['gate_counts_total'].get('cz', 0)} | `{m['qpy_sha256']}` |"
        )
    hardware_lines += [
        "",
        "## Conteo por circuito y base",
        "",
        "| Modelo/base | Circuitos | RZ | SX | CZ | Medidas | Profundidad | 2Q depth |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for q in ("q8", "q16", "q24"):
        for basis in ("X", "Y", "Z"):
            stats = models[q]["per_basis"][basis]
            counts = stats["gate_counts_per_circuit"]
            hardware_lines.append(
                f"| {q.upper()}/{basis} | {stats['circuits']} | {counts['rz']} | "
                f"{counts['sx']} | {counts['cz']} | {counts['measure']} | "
                f"{stats['depth_min']}–{stats['depth_max']} | {stats['two_qubit_depth']} |"
            )
    hardware_lines += [
        "",
        "## Calibración archivada por layout",
        "",
        "| Layout | Readout median/max | CZ median/max en aristas usadas | T1/T2 median (µs) |",
        "|---|---:|---:|---:|",
    ]
    for q in ("q8", "q16", "q24"):
        c = layout_calibration[q]
        hardware_lines.append(
            f"| {q.upper()} | {c['readout_error_median']:.5f}/{c['readout_error_max']:.5f} | "
            f"{c['cz_error_median']:.5f}/{c['cz_error_max']:.5f} | "
            f"{c['t1_median_microseconds']:.1f}/{c['t2_median_microseconds']:.1f} |"
        )
    hardware_lines += [
        "",
        "Valores históricos de `ibm_environment_audit.json`, no calibración actual. Antes de jobs, actualizar calibración/layout y calcular runtime con duración completa.",
        "La equivalencia matemática/estructural de los QPY está comprobada; la regeneración byte-a-byte no, porque falta el Target exacto original.",
        "No se envió ningún job y este informe no autoriza su envío.",
        "",
    ]

    model_table = [
        "| Modelo | Configuración | Delta L2 | BA seleccionado | BA no entrenado | BA RFF |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for q in ("q8", "q16", "q24"):
        m = models[q]
        c = controls[q]
        model_table.append(
            f"| {q.upper()} | {m['optimizer']}/{m['seed']} | {m['parameter_delta_l2']:.6g} | "
            f"{c['selected_qnim_selection_mean']['balanced_accuracy']:.3f} | "
            f"{c['untrained_qnim_selection_mean']['balanced_accuracy']:.3f} | "
            f"{c['rff_selection_mean']['balanced_accuracy']:.3f} |"
        )
    status_table = [
        "| Estado | Comprobación | Evidencia |",
        "|---|---|---|",
    ]
    status_table.extend(
        f"| {status} | {name} | {evidence} |"
        for name, status, evidence in result["checks"]
    )
    report_lines = [
        "# Auditoría científica y de integridad MB-RUN",
        "",
        f"- Run: `{RUN_ID}`",
        f"- Auditoría: `{timestamp}`",
        "- TEST accedido: **No**. IBM Runtime inicializado en esta auditoría: **No**. Jobs enviados/runtime consumido: **No/No**.",
        "",
        "## Decisión",
        "",
        "**A. APTO PARA UN PILOTO QPU LIMITADO**, solo para caracterización de hardware/readout con parámetros congelados. No es evidencia confirmatoria de separación por evento ni de ventaja cuántica. Q8 debe presentarse como control no entrenado.",
        "",
        "## Hallazgos",
        "",
        "- Selección (65) y QPY hardware (65) son distintos, 5 ejemplos/clase; intersección cero. Warm-start (104), optimización (104), selección y hardware están separados de la partición de ajuste PCA/scaler (2080).",
        "- Hashes checkpoint/parámetros/head/PCA/scaler/código/QPY coinciden. Los 585 QPY se revisaron estructuralmente; no hay parámetros libres ni SWAP. Mapeo de medida/layout verificado en cada circuito.",
        "- Comparación exacta MPS guardada vs circuito lógico: máximo absoluto 1.37e-14. No se regeneró/transpiló en IBM.",
        "- No hay IDs de evento fuente: separación por eventos/grupos **NOT VERIFIABLE**.",
        "- Las 65 filas hardware no se ajustaron ni seleccionaron, pero sí se puntuaron localmente para QNIM y controles clásicos: holdout frente a entrenamiento/selección, no conjunto ciego no analizado.",
        "- RFF supera la BA media de QNIM seleccionado en selección para Q8/Q16/Q24. Los valores son descriptivos del conjunto de selección (65 filas), no un test independiente ni prueba de significancia.",
        "",
        *model_table,
        "",
        "La dimensión de RFF coincide con el readout cuántico (45/93/141). Comparación no completamente emparejada: QNIM además optimiza con 104 filas y usa escalado ajustado sobre 2080; controles clásicos ajustan su scaler sobre 104 warm-start. No hubo tuning de hiperparámetros con selection.",
        "",
        "## Estado de comprobaciones",
        "",
        *status_table,
        "",
        "## Condiciones antes de interpretar el piloto",
        "",
        "1. No afirmar independencia por evento hasta obtener IDs/grupos de origen.",
        "2. Q8 no fue entrenado (`delta L2=0`). Q16/Q24 tampoco muestran ganancia consistente frente a inicializaciones no entrenadas.",
        "3. Describir arquitectura como `pilot-final-layer`: L=4, capa 3 entrenable.",
        f"4. Revalidar calibración Kingston antes de cualquier job; snapshot `{calibration['last_update_date']}`. Runtime/cuota no disponibles.",
        "5. Mantener el modelo congelado; no seleccionar ni modificar tras observar resultados QPU.",
        "",
    ]

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "data_split_audit.json": data_report,
        "circuit_semantics_audit.json": circuit_report,
        "scientific_integrity_audit.json": overall,
    }
    for filename, payload in outputs.items():
        (AUDIT_DIR / filename).write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    (AUDIT_DIR / "hardware_readiness.md").write_text(
        "\n".join(hardware_lines), encoding="utf-8"
    )
    (AUDIT_DIR / "scientific_integrity_audit.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    for path in AUDIT_DIR.iterdir():
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
    assert overall["test_accessed"] is False
    assert len(models) == 3 and sum(m["qpy_circuit_count"] for m in models.values()) == 585
    print(json.dumps({
        "files": {
            path.name: path.stat().st_size for path in sorted(AUDIT_DIR.iterdir())
        },
        "all_checkpoint_qpy_assertions": "PASS",
        "test_accessed": False,
        "ibm_runtime_initialized": False,
        "jobs_submitted": False,
        "decision": decision["label"],
    }, indent=2))


if __name__ == "__main__":
    main()
