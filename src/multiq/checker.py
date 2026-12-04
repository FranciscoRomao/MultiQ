from collections import defaultdict
from mqt import qcec
from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp
from typing import Dict
from zac.ds.architecture import Architecture
from multiq.configuration import MultiQConfig
import logging

logger = logging.getLogger("multiq.checker")


class ReconstructionError(ValueError):
    """The compiled program cannot be translated back into a circuit (e.g. an invalid Rydberg interaction)."""


class Checker:
    """Translates ZAIR instructions back into a Qiskit circuit and checks equivalence with the original."""

    def __init__(self, config: MultiQConfig):
        self.config: MultiQConfig = config


    def translate_ZAIR_to_circuit(self, instructions: Dict, nqubits: int, architecture: Architecture) -> QuantumCircuit:
        """Translate ZAIR instructions to a Qiskit circuit.

        The position of every atom is tracked through the program. The CZ gates of a Rydberg
        pulse are derived from these positions, not from the instruction's declared pairs:
        two atoms at the same Rydberg site of the pulsed zone interact.
        """
        circuit = QuantumCircuit(nqubits)

        qubit_locs = [[] for _ in range(nqubits)]  # [slm_id, row, col] of each qubit

        for instruction in instructions:
            op = instruction['type']

            if op == 'init':
                for i in range(nqubits):
                    qubit_locs[i] = instruction['init_locs'][i][1:]  # skip the atom ID

            elif op == 'row1qGate':  # treated as a u3 gate
                for idx, loc in enumerate(instruction['locs']):
                    qubit_idx = loc[0]
                    params = instruction['params'][idx]

                    if len(params) != 3:
                        logger.error(f"Invalid number of parameters for u3 gate: {params}")
                        raise ValueError(f"Invalid number of parameters for u3 gate, 3 parameters expected, got {len(params)}.")

                    circuit.u(params[0], params[1], params[2], qubit_idx)

            elif op == 'rearrangeJob':
                for locs in instruction['end_locs']:
                    qubit_locs[locs[0]] = locs[1:]

            elif op == 'rydberg':
                pairs = self._interacting_pairs(qubit_locs, instruction['zone_id'], architecture, instruction['id'])

                declared = {frozenset(pair) for pair in instruction['pairs']}
                if set(pairs) != declared:
                    logger.warning(f"Rydberg instruction {instruction['id']}: atom positions give pairs "
                                   f"{sorted(sorted(p) for p in pairs)}, the instruction declares "
                                   f"{sorted(sorted(p) for p in declared)}")

                for pair in sorted(sorted(p) for p in pairs):
                    circuit.cz(pair[0], pair[1])

            else:
                logger.error(f"Unknown instruction type: {op}")
                raise ValueError(f"Unknown instruction type: {op}")

        return circuit

    @staticmethod
    def _interacting_pairs(qubit_locs: list, zone_id: int, architecture: Architecture, instruction_id: int) -> list[frozenset]:
        """Pairs of qubits sharing a Rydberg site of the pulsed entanglement zone."""
        traps = {}
        sites = defaultdict(list)
        for qubit, (slm_id, row, col) in enumerate(qubit_locs):
            slm = architecture.dict_SLM[slm_id]
            if slm.entanglement_id != zone_id:
                continue  # in storage or in another entanglement zone: not affected by this pulse

            if (slm_id, row, col) in traps:
                raise ReconstructionError(f"Rydberg instruction {instruction_id}: qubits {traps[(slm_id, row, col)]} "
                                          f"and {qubit} occupy the same trap {(slm_id, row, col)}.")
            traps[(slm_id, row, col)] = qubit
            # A site is the same (row, col) across the SLMs of a zone that share a y offset,
            # the grouping Architecture.entanglement_zone uses.
            sites[(slm.location[1], row, col)].append(qubit)

        pairs = []
        for site, qubits in sites.items():
            if len(qubits) > 2:
                raise ReconstructionError(f"Rydberg instruction {instruction_id}: qubits {qubits} share Rydberg "
                                          f"site (row {site[1]}, col {site[2]}) of zone {zone_id}, "
                                          f"an interaction that is not a CZ gate.")
            if len(qubits) == 2:
                pairs.append(frozenset(qubits))
        return pairs

    @staticmethod
    def unsupported_reason(circuit: QuantumCircuit) -> str | None:
        """Why the circuit cannot be checked for unitary equivalence, or None if it can.

        The compiled program has no measurements, resets or classical control, so a circuit
        that still contains them (e.g. mid-circuit measurements; final ones are removed by
        the planner) cannot be compared with it.
        """
        non_unitary = sorted({instruction.operation.name for instruction in circuit.data
                              if instruction.operation.name in ("measure", "reset")
                              or getattr(instruction.operation, "condition", None) is not None
                              or isinstance(instruction.operation, ControlFlowOp)})
        if non_unitary:
            return f"contains non-unitary operations ({', '.join(non_unitary)})"
        return None

    def check_equivalence(self, circuit0: QuantumCircuit, circuit1: QuantumCircuit) -> bool:
        """Check that circuit1, the circuit reconstructed from circuit0's compiled program, is equivalent to circuit0.

        The planner's transpile can elide SWAP gates into circuit0's final layout, a relabeling of the
        output qubits. The compiled program runs circuit0's gates, so circuit1 gets the same layout:
        QCEC would otherwise apply the relabeling to circuit0 only and report a false difference.
        """
        if circuit0.layout is not None and circuit1.layout is None:
            circuit1 = circuit1.copy()
            circuit1._layout = circuit0.layout  # QuantumCircuit.layout is read-only; transpile sets _layout too

        result = qcec.verify(circuit0, circuit1,
                             run_alternating_checker=True,
                             run_zx_checker=True,
                             numerical_tolerance=2e-13)

        return result.considered_equivalent()
