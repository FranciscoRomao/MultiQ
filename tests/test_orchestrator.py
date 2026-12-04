"""Tests for the orchestrator's routing. Run with: uv run python -m unittest discover tests"""
import os
import unittest

from multiq.checker import Checker
from multiq.compiler.orchestrator import Orchestrator
from multiq.compiler.planner import Planner
from multiq.compiler.scheduler import CircuitSelector
from multiq.configuration import MultiQConfig

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _compile_single(qasm_file):
    """Plan and compile one circuit alone on the QPU; return the compiled tile."""
    config = MultiQConfig.from_config_file(os.path.join(REPO_ROOT, "config/multiq/e2e_config.yaml"))
    planner = Planner(config)
    planner.set_input_circuits([qasm_file], optimization_level=3)
    bins = CircuitSelector(config).select(planner.set_best_architectures())
    orchestrator = Orchestrator(config)
    orchestrator.set_programs(bins[0])
    orchestrator.compile()
    return [tile for row in orchestrator.tiles for tile in row if tile][0]


def _misplaced_moves(instructions):
    """Moves whose begin location is not where the atom currently is."""
    locs, misplaced = {}, []
    for instruction in instructions:
        if instruction["type"] == "init":
            locs = {loc[0]: tuple(loc[1:]) for loc in instruction["init_locs"]}
        elif instruction["type"] == "rearrangeJob":
            for begin, end in zip(instruction["begin_locs"], instruction["end_locs"]):
                if locs[begin[0]] != tuple(begin[1:]):
                    misplaced.append((instruction["id"], begin[0]))
                locs[end[0]] = tuple(end[1:])
    return misplaced


class GateLayerWithoutMovesTest(unittest.TestCase):
    """Regression: a gate layer with no forward movement (atoms reused in the entanglement
    zone) was skipped by route_layer, together with its Rydberg pulse and reverse moves."""

    @classmethod
    def setUpClass(cls):
        cls.tile = _compile_single(os.path.join(REPO_ROOT, "tests/data/repeated_cz.qasm"))
        cls.instructions = cls.tile.result_json["instructions"]

    def test_every_planned_cz_gets_a_rydberg_pair(self):
        planned = sum(len(layer) for layer in self.tile.gate_scheduling)
        compiled = sum(len(i["pairs"]) for i in self.instructions if i["type"] == "rydberg")
        self.assertEqual(compiled, planned)

    def test_moves_start_where_the_atom_is(self):
        self.assertEqual(_misplaced_moves(self.instructions), [])

    def test_compiled_program_is_equivalent(self):
        checker = Checker(config=None)
        translated = checker.translate_ZAIR_to_circuit(self.instructions, self.tile.n_q, self.tile.architecture)
        self.assertTrue(checker.check_equivalence(self.tile.circuit, translated))


if __name__ == "__main__":
    unittest.main()
