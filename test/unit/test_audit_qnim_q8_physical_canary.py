import hashlib
import math

import pytest

from scripts.audit_qnim_q8_physical_canary import (
    BASES,
    _expectation,
    _standard_error,
    _validate_measurement_map,
    _validate_mps_sampling_provenance,
    _validate_pub_feature_vectors,
    _verify_file_sha256,
)


@pytest.mark.parametrize("shots", [0, -1])
def test_expectation_rejects_nonpositive_shots(shots):
    with pytest.raises(ValueError, match="positive integer"):
        _expectation({"00000000": 1}, [0], shots)


@pytest.mark.parametrize("qubit", [-1, 8])
def test_expectation_rejects_out_of_range_qubits(qubit):
    with pytest.raises(ValueError, match=r"\[0, 7\]"):
        _expectation({"00000000": 1}, [qubit], 1)


def test_expectation_rejects_duplicate_qubits():
    with pytest.raises(ValueError, match="unique"):
        _expectation({"00000000": 1}, [2, 2], 1)


@pytest.mark.parametrize("count", [0, -1])
def test_expectation_rejects_nonpositive_counts(count):
    with pytest.raises(ValueError, match="Count must be positive"):
        _expectation({"00000000": count}, [0], 1)


def test_expectation_rejects_count_total_mismatch():
    with pytest.raises(ValueError, match="do not sum"):
        _expectation({"00000000": 2}, [0], 1)


@pytest.mark.parametrize("bitstring", ["000", "0000000x"])
def test_expectation_rejects_malformed_bitstrings(bitstring):
    with pytest.raises(ValueError, match="Invalid eight-bit"):
        _expectation({bitstring: 1}, [0], 1)


def test_expectation_decodes_single_and_pair_observables():
    counts = {"00000000": 4, "00000001": 4}

    assert _expectation(counts, [0], 8) == 0.0
    assert _expectation(counts, [1], 8) == 1.0
    assert _expectation(counts, [0, 1], 8) == 0.0


def test_expectation_removes_register_separators_in_bitstrings():
    assert _expectation({"0000 0001": 4}, [0], 4) == -1.0
    assert _expectation({"0000 0000": 4}, [0, 1], 4) == 1.0


@pytest.mark.parametrize("shots", [0, -1])
def test_standard_error_rejects_nonpositive_shots(shots):
    with pytest.raises(ValueError, match="positive integer"):
        _standard_error(0.0, shots)


@pytest.mark.parametrize("expectation", [-1.01, 1.01, float("nan"), float("inf")])
def test_standard_error_rejects_invalid_expectations(expectation):
    with pytest.raises(ValueError, match="finite and in"):
        _standard_error(expectation, 128)


def test_standard_error_at_pauli_extremes_and_zero():
    assert _standard_error(-1.0, 128) == 0.0
    assert math.isclose(_standard_error(0.0, 128), math.sqrt(1 / 128))
    assert _standard_error(1.0, 128) == 0.0


def test_standard_error_decreases_with_more_shots():
    assert _standard_error(0.25, 1024) < _standard_error(0.25, 128)


def _feature_entries_and_vectors():
    entries = []
    vectors = []
    for class_id in range(13):
        sample_id = f"sample-{class_id:02d}"
        for basis in BASES:
            circuit_id = f"{sample_id}_{basis}"
            entries.append(
                {"circuit_id": circuit_id, "sample_id": sample_id, "basis": basis}
            )
            vector = {
                "sample_id": sample_id,
                "class_id": class_id,
                "validation_row_index": class_id,
                "basis": basis,
                "qpy_sha256": "hash",
                "shots": 128,
            }
            vector.update({f"{basis}_q{qubit}": 0.0 for qubit in range(8)})
            vector.update(
                {
                    f"{basis}{basis}_q{qubit}_q{qubit + 1}": 0.0
                    for qubit in range(7)
                }
            )
            vectors.append(vector)
    return entries, vectors


def test_pub_vectors_have_15_features_for_each_of_39_pubs():
    entries, vectors = _feature_entries_and_vectors()

    _validate_pub_feature_vectors(entries, vectors)
    assert len(entries) == 39
    assert all(
        len(set(vector) - {
            "sample_id",
            "class_id",
            "validation_row_index",
            "basis",
            "qpy_sha256",
            "shots",
        })
        == 15
        for vector in vectors
    )


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_pub_vector_validation_rejects_missing_or_duplicate_pubs(mutation):
    entries, vectors = _feature_entries_and_vectors()
    if mutation == "missing":
        vectors.pop()
    else:
        vectors.append(vectors[0].copy())

    with pytest.raises(ValueError, match="Duplicate|missing or unexpected"):
        _validate_pub_feature_vectors(entries, vectors)


def test_pub_vector_validation_rejects_duplicate_manifest_pub():
    entries, vectors = _feature_entries_and_vectors()
    entries[-1] = entries[0].copy()

    with pytest.raises(ValueError, match="duplicate or invalid"):
        _validate_pub_feature_vectors(entries, vectors)


def test_pub_vector_validation_rejects_missing_feature():
    entries, vectors = _feature_entries_and_vectors()
    vectors[0].pop("Z_q0")

    with pytest.raises(ValueError, match="exactly 15 expected features"):
        _validate_pub_feature_vectors(entries, vectors)


def test_measurement_map_preserves_logical_qubit_to_classical_bit_order():
    expected = [
        {"logical_qubit": qubit, "physical_qubit": 100 + qubit, "classical_bit": qubit}
        for qubit in range(8)
    ]

    _validate_measurement_map(expected.copy(), expected)

    swapped = [item.copy() for item in expected]
    swapped[0]["classical_bit"], swapped[1]["classical_bit"] = 1, 0
    with pytest.raises(ValueError, match="logical q"):
        _validate_measurement_map(swapped, expected)


@pytest.mark.parametrize("artifact", ["QPY", "source artifact"])
def test_file_hash_guard_detects_artifact_alteration(tmp_path, artifact):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"frozen content")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    assert _verify_file_sha256(path, expected, artifact) == expected

    path.write_bytes(b"altered content")
    with pytest.raises(ValueError, match=f"{artifact} SHA-256 mismatch"):
        _verify_file_sha256(path, expected, artifact)


def test_mps_provenance_confirms_sampled_aer_counts_not_exact_expectations():
    manifest = {
        "quantum_feature_extraction": {
            "backend": "Qiskit Aer matrix_product_state",
            "simulator_only": True,
            "shots_per_circuit": 128,
            "validation_seed_shared_by_theta_variants": 20261127,
        }
    }

    provenance = _validate_mps_sampling_provenance(manifest)

    assert provenance["finite_shot_sampling"] is True
    assert provenance["standard_error_applicable"] is True
    assert provenance["validation_seed"] == 20261127
    assert "get_counts" in provenance["estimator"]
    assert "not exact" in provenance["estimator"]


def test_mps_provenance_rejects_deterministic_or_unverified_features():
    manifest = {
        "quantum_feature_extraction": {
            "backend": "exact statevector",
            "simulator_only": True,
            "shots_per_circuit": 128,
            "validation_seed_shared_by_theta_variants": 20261127,
        }
    }

    with pytest.raises(ValueError, match="sampling provenance"):
        _validate_mps_sampling_provenance(manifest)
