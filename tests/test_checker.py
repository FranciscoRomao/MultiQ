"""Tests for the checker. Run with: uv run python -m unittest discover tests"""
import os
import tempfile
import unittest

from qiskit import QuantumCircuit, transpile
from zac.ds.architecture import Architecture

from multiq.checker import Checker, ReconstructionError

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Storage SLM 0; entanglement zone 0 with SLMs 1 (left) and 2 (right) forming 1x2 Rydberg sites.
ARCH_SPEC = {
    "arch_range": [[0, 0], [100, 100]],
    "rydberg_range": [[[0, 40], [100, 100]]],
    "storage_zones": [{"zone_id": 0, "slms": [
        {"id": 0, "site_seperation": [3, 3], "r": 2, "c": 4, "location": [0, 0]}]}],
    "entanglement_zones": [{"zone_id": 0, "slms": [
        {"id": 1, "site_seperation": [12, 10], "r": 1, "c": 2, "location": [0, 50]},
        {"id": 2, "site_seperation": [12, 10], "r": 1, "c": 2, "location": [2, 50]}]}],
    "aods": [{"id": 0, "site_seperation": 2, "r": 10, "c": 10}],
}


def _program(nqubits, moves, pairs):
    """init in storage row 0, one rearrangeJob with `moves` {qubit: [slm, row, col]}, one Rydberg pulse."""
    init_locs = [[q, 0, 0, q] for q in range(nqubits)]
    return [
        {"type": "init", "id": 0, "init_locs": init_locs},
        {"type": "rearrangeJob", "id": 1,
         "begin_locs": [init_locs[q] for q in moves],
         "end_locs": [[q, *loc] for q, loc in moves.items()]},
        {"type": "rydberg", "id": 2, "zone_id": 0, "pairs": pairs},
    ]


class TranslateTest(unittest.TestCase):
    def setUp(self):
        self.arch = Architecture(ARCH_SPEC)
        self.checker = Checker(config=None)

    def test_atoms_at_same_site_give_cz_and_lone_atom_none(self):
        program = _program(3, {0: [1, 0, 0], 1: [2, 0, 0], 2: [1, 0, 1]}, [[0, 1]])
        circuit = self.checker.translate_ZAIR_to_circuit(program, 3, self.arch)

        expected = QuantumCircuit(3)
        expected.cz(0, 1)
        self.assertEqual(circuit, expected)

    def test_undeclared_interaction_breaks_equivalence(self):
        # Qubits 2 and 3 are parked at the second Rydberg site, but only (0, 1) is declared.
        program = _program(4, {0: [1, 0, 0], 1: [2, 0, 0], 2: [1, 0, 1], 3: [2, 0, 1]}, [[0, 1]])
        circuit = self.checker.translate_ZAIR_to_circuit(program, 4, self.arch)

        original = QuantumCircuit(4)
        original.cz(0, 1)
        self.assertEqual(circuit.count_ops().get("cz"), 2)
        self.assertFalse(self.checker.check_equivalence(original, circuit))

    def test_two_atoms_in_one_trap_raise(self):
        program = _program(2, {0: [1, 0, 0], 1: [1, 0, 0]}, [[0, 1]])
        with self.assertRaises(ReconstructionError):
            self.checker.translate_ZAIR_to_circuit(program, 2, self.arch)

    def test_mid_circuit_measurement_is_unsupported(self):
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.cz(0, 1)
        self.assertIn("measure", Checker.unsupported_reason(circuit))

        unitary = QuantumCircuit(2)
        unitary.cz(0, 1)
        self.assertIsNone(Checker.unsupported_reason(unitary))


class ElidedSwapTest(unittest.TestCase):
    """Regression: the planner's transpile elides SWAPs into a final layout (an output relabeling).
    The compiled program runs the transpiled gates, so the check must not count the layout as a difference."""

    def setUp(self):
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.cz(0, 1)
        circuit.swap(0, 2)
        circuit.rx(0.3, 0)
        circuit.cz(0, 1)
        self.original = transpile(circuit, basis_gates=["cz", "u3"], optimization_level=3, seed_transpiler=0)
        self.assertNotEqual(self.original.layout.final_index_layout(), [0, 1, 2])  # the SWAP was elided

    def _reconstruction(self, original):
        """The original's gates without its layout, as translate_ZAIR_to_circuit returns them."""
        reconstruction = QuantumCircuit(original.num_qubits)
        for instruction in original.data:
            qubits = [original.find_bit(q).index for q in instruction.qubits]
            if instruction.operation.name == "cz":
                reconstruction.cz(*qubits)
            else:
                reconstruction.u(*instruction.operation.params, qubits[0])
        return reconstruction

    def test_same_gates_are_equivalent(self):
        self.assertTrue(Checker(config=None).check_equivalence(self.original, self._reconstruction(self.original)))

    def test_different_gates_are_not_equivalent(self):
        reconstruction = self._reconstruction(self.original)
        reconstruction.cz(0, 2)
        self.assertFalse(Checker(config=None).check_equivalence(self.original, reconstruction))


class CompiledTilesTest(unittest.TestCase):
    """Regression: the checker must verify the compiled tiles (it used to see empty, uncompiled copies)."""

    def test_compiled_circuits_are_equivalent(self):
        from multiq.multiq import MultiQ

        with tempfile.TemporaryDirectory() as results_dir:
            multiq = MultiQ(config_file=os.path.join(REPO_ROOT, "config/multiq/e2e_config.yaml"))
            multiq.config.enable_verification = True
            multiq.config.results_dir = results_dir

            with self.assertLogs("multiq", level="INFO") as logs:
                multiq.set_inputs([os.path.join(REPO_ROOT, "data/benchmarks/single/bv_n14.qasm"),
                                   os.path.join(REPO_ROOT, "data/benchmarks/single/ghz_n23.qasm")])

        verdicts = [line for line in logs.output if "equivalent after compilation" in line]
        self.assertEqual(len(verdicts), 2, logs.output)
        self.assertFalse([line for line in verdicts if "not equivalent" in line], verdicts)
        self.assertGreater(multiq.timing["verification"], 0.0)


if __name__ == "__main__":
    unittest.main()
