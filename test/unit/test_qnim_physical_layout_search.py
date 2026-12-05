from __future__ import annotations

from scripts.prepare_qnim_physical_scaling import _choose_nested_layout


class _CouplingMap:
    def get_edges(self):
        return [(qubit, qubit + 1) for qubit in range(39)]


class _Backend:
    num_qubits = 40
    coupling_map = _CouplingMap()


def test_nested_layout_search_extends_a_fixed_calibrated_prefix():
    qubits = {
        qubit: {
            "readout_error": 0.02,
            "sx_error": 0.01,
            "sx_duration_seconds": 4e-8,
            "T1_seconds": 100e-6,
            "T2_seconds": 80e-6,
        }
        for qubit in range(40)
    }
    cz = {
        (qubit, qubit + 1): {"error": 0.01, "duration_seconds": 3e-7}
        for qubit in range(39)
    }
    sizes = (8, 12, 16, 18, 20, 24, 32)
    prefix = tuple(range(16))

    result = _choose_nested_layout(
        _Backend(),
        qubits,
        cz,
        sizes=sizes,
        fixed_prefix=prefix,
        beam_width=16,
    )

    assert result["selected_path"][:16] == list(prefix)
    assert len(result["selected_path"]) == 32
    assert result["nested"] is True
    for size in sizes:
        assert result["layouts"][f"Q{size}"] == result["selected_path"][:size]
