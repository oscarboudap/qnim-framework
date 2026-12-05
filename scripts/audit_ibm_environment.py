"""Write a sanitized, read-only IBM Quantum environment audit."""

from __future__ import annotations

import importlib.metadata
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ibm_credentials import get_ibm_quantum_token
from src.infrastructure.qnim_ibm_qpu_pilot import (
    _backend_edges,
    find_connected_linear_layouts,
    safe_instance_metadata,
)

OUTPUT_DIR = ROOT / "results" / "hardware_research" / "preflight"
JSON_PATH = OUTPUT_DIR / "ibm_environment_audit.json"
MARKDOWN_PATH = OUTPUT_DIR / "ibm_environment_audit.md"
REPORT_PDF = ROOT / "QNIM qubit-scaling research diagnosis and proposal.pdf"
QUANTUM_SIZES = (8, 16, 24)


def _package_versions() -> dict[str, str | None]:
    result = {}
    for package in (
        "qiskit",
        "qiskit-ibm-runtime",
        "qiskit-aer",
        "qiskit-machine-learning",
        "numpy",
        "scipy",
        "scikit-learn",
        "pytest",
        "python-dotenv",
    ):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def _property_value(parameters: list[Any], name: str) -> float | None:
    for item in parameters:
        if getattr(item, "name", None) == name:
            value = getattr(item, "value", None)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _summary(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "min": ordered[0],
        "max": ordered[-1],
    }


def _calibration(backend: Any) -> dict[str, Any]:
    properties = backend.properties()
    if properties is None:
        return {"available": False}

    qubits = []
    readout_errors = []
    t1_values = []
    t2_values = []
    for index, parameters in enumerate(properties.qubits):
        row = {
            "physical_qubit": index,
            "readout_error": _property_value(parameters, "readout_error"),
            "t1_seconds": _property_value(parameters, "T1"),
            "t2_seconds": _property_value(parameters, "T2"),
        }
        qubits.append(row)
        if row["readout_error"] is not None:
            readout_errors.append(row["readout_error"])
        if row["t1_seconds"] is not None:
            t1_values.append(row["t1_seconds"])
        if row["t2_seconds"] is not None:
            t2_values.append(row["t2_seconds"])

    two_qubit_gates = []
    gate_errors = []
    for gate in properties.gates:
        if len(getattr(gate, "qubits", ())) != 2:
            continue
        error = _property_value(gate.parameters, "gate_error")
        two_qubit_gates.append(
            {
                "name": gate.gate,
                "qubits": [int(qubit) for qubit in gate.qubits],
                "gate_error": error,
            }
        )
        if error is not None:
            gate_errors.append(error)

    return {
        "available": True,
        "last_update_date": str(properties.last_update_date),
        "qubits": qubits,
        "two_qubit_gates": two_qubit_gates,
        "readout_error_summary": _summary(readout_errors),
        "two_qubit_gate_error_summary": _summary(gate_errors),
        "t1_seconds_summary": _summary(t1_values),
        "t2_seconds_summary": _summary(t2_values),
    }


def _backend_record(backend: Any) -> dict[str, Any]:
    name = str(backend.name)
    qubit_count = int(backend.num_qubits)
    try:
        status_obj = backend.status()
        status = {
            "operational": getattr(status_obj, "operational", None),
            "pending_jobs": getattr(status_obj, "pending_jobs", None),
            "message": getattr(status_obj, "status_msg", None),
        }
    except Exception as exc:
        status = {"error_type": type(exc).__name__}

    edges = sorted(_backend_edges(backend))
    target = getattr(backend, "target", None)
    operations = sorted(
        str(operation) for operation in getattr(target, "operation_names", ())
    )
    simulator = bool(getattr(backend, "simulator", False))
    calibration: dict[str, Any] = {"available": False, "reason": "simulator"}
    if not simulator and qubit_count >= min(QUANTUM_SIZES):
        try:
            calibration = _calibration(backend)
        except Exception as exc:
            calibration = {
                "available": False,
                "error_type": type(exc).__name__,
            }

    layouts = {
        str(size): find_connected_linear_layouts(
            edges, qubit_count, logical_qubits=size
        )
        for size in QUANTUM_SIZES
        if qubit_count >= size
    }
    return {
        "name": name,
        "qubit_count": qubit_count,
        "simulator": simulator,
        "backend_version": getattr(backend, "backend_version", None),
        "status": status,
        "native_target_instructions": operations,
        "coupling_edges": [list(edge) for edge in edges],
        "connected_linear_layout_candidates": layouts,
        "calibration": calibration,
    }


def _recommend(backends: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        item
        for item in backends
        if not item["simulator"]
        and item["qubit_count"] >= 24
        and item["status"].get("operational") is True
        and item["calibration"].get("available") is True
        and item["connected_linear_layout_candidates"].get("24", {}).get("layouts")
    ]
    if not candidates:
        return {
            "backend": None,
            "reason": "No current operational, calibrated backend with a connected 24-qubit path was verified.",
        }

    def score(backend: dict[str, Any]) -> tuple[float, int, str]:
        calibration = backend["calibration"]
        readout = calibration.get("readout_error_summary") or {}
        two_qubit = calibration.get("two_qubit_gate_error_summary") or {}
        missing = int(not readout or not two_qubit)
        value = float(readout.get("mean", 1.0)) + float(
            two_qubit.get("mean", 1.0)
        )
        kingston_priority = 0 if backend["name"] == "ibm_kingston" else 1
        return missing * 10 + value, kingston_priority, backend["name"]

    selected = min(candidates, key=score)
    layout_records = selected["connected_linear_layout_candidates"]["24"]["layouts"]
    chosen_layout = layout_records[0]
    return {
        "backend": selected["name"],
        "provisional_24_qubit_layout": chosen_layout,
        "reason": (
            "Operational and calibrated now, sufficient qubits, and connected "
            "brickwork path. The path is provisional; final choice must be "
            "transpiled and calibration-ranked before budget approval."
        ),
    }


def collect_audit() -> dict[str, Any]:
    token = get_ibm_quantum_token()
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "packages": _package_versions(),
        "authentication_configured": bool(token),
        "credential_values_recorded": False,
        "ibm_account_query_performed": False,
        "backends": [],
        "qpu_jobs_submitted": False,
        "qpu_runtime_consumed": False,
        "test_accessed": False,
        "reference_report": {
            "expected_path": str(REPORT_PDF.relative_to(ROOT)),
            "available": REPORT_PDF.is_file(),
            "note": (
                "The named MB-RUN proposal PDF was not found in the repository. "
                "Its claims could not be independently checked."
            ),
        },
        "open_plan": {
            "status": "not verified for this account",
            "remaining_quota": "not exposed by the read-only backend metadata API",
            "official_usage_window": "See official IBM plans documentation.",
        },
    }
    if not token:
        report["account_query_error_type"] = "NoCredentialConfigured"
        report["recommended_backend"] = _recommend([])
        return report

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=token,
        )
        report["ibm_account_query_performed"] = True
        report["account_metadata"] = {
            key: value
            for key, value in safe_instance_metadata(service).items()
            if key in ("instance", "region")
        }
        backends = service.backends()
        report["backends"] = [_backend_record(backend) for backend in backends]
        report["recommended_backend"] = _recommend(report["backends"])
    except Exception as exc:
        report["account_query_error_type"] = type(exc).__name__
        report["recommended_backend"] = _recommend([])
    return report


def _markdown(report: dict[str, Any]) -> str:
    versions = report["packages"]
    lines = [
        "# IBM Quantum environment audit — QNIM MB-RUN",
        "",
        f"- Captured UTC: `{report['created_at_utc']}`",
        f"- Python: `{report['python'].split()[0]}`",
        f"- Authentication configured: `{report['authentication_configured']}` (credential values were not recorded)",
        f"- Account metadata query performed: `{report['ibm_account_query_performed']}`",
        f"- QPU jobs submitted / runtime consumed: `false / false`",
        f"- TEST accessed: `false`",
        "",
        "## Installed packages",
        "",
        "| Package | Version |",
        "|---|---|",
    ]
    lines.extend(
        f"| {name} | {version if version is not None else 'not installed'} |"
        for name, version in versions.items()
    )
    lines.extend(
        [
            "",
            "## IBM backends",
            "",
            "| Backend | Qubits | Operational | Pending jobs | Native gates | Calibrated |",
            "|---|---:|---|---:|---|---|",
        ]
    )
    for backend in report["backends"]:
        status = backend["status"]
        lines.append(
            f"| {backend['name']} | {backend['qubit_count']} | "
            f"{status.get('operational', 'unknown')} | "
            f"{status.get('pending_jobs', 'unknown')} | "
            f"{', '.join(backend['native_target_instructions'])} | "
            f"{backend['calibration'].get('available', False)} |"
        )
    recommendation = report["recommended_backend"]
    lines.extend(
        [
            "",
            "## Provisional recommendation",
            "",
            f"- Backend: `{recommendation.get('backend') or 'none verified'}`",
            f"- Reason: {recommendation['reason']}",
            f"- Layout: `{recommendation.get('provisional_24_qubit_layout', 'not available')}`",
            "",
            "No QPU workload was run. Calibration values are a point-in-time snapshot, not a promise of availability or runtime.",
            "",
            "## Open Plan and quota",
            "",
            "The account plan and remaining usage are not established by backend metadata. IBM's official plans documentation describes Open Plan usage as up to 10 minutes of QPU time per rolling 28-day window; current account balance should be checked in the IBM Quantum Platform dashboard before authorization.",
            "",
            "## MB-RUN reference",
            "",
            report["reference_report"]["note"],
            "",
            "## Official IBM documentation",
            "",
            "- https://quantum.cloud.ibm.com/docs/en/guides/plans-overview",
            "- https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/job-limits",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    if JSON_PATH.exists() or MARKDOWN_PATH.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing IBM environment audit."
        )
    report = collect_audit()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    MARKDOWN_PATH.write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "audit_json": str(JSON_PATH),
                "audit_markdown": str(MARKDOWN_PATH),
                "authentication_configured": report["authentication_configured"],
                "ibm_account_query_performed": report["ibm_account_query_performed"],
                "backend_count": len(report["backends"]),
                "recommended_backend": report["recommended_backend"],
                "qpu_jobs_submitted": False,
                "qpu_runtime_consumed": False,
                "test_accessed": False,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
