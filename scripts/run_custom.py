"""Compile any set of OpenQASM 2 circuits with MultiQ on any QPU configuration, and summarize the result.

    uv run python scripts/run_custom.py --config examples/custom_qpu.yaml examples/my_circuit.qasm data/benchmarks/single/ghz_n23.qasm

For each circuit it prints the bin it was bundled into (circuits in the same bin run side by side on the QPU),
its tile width, the modeled fidelity and execution time, and the checker's verdict.
The compiled programs are written to the results_dir of the configuration, the compiler log to <results_dir>/compile.log.
"""
import argparse
import glob
import json
import logging
import os
import shutil
import sys
import time

from qiskit import QuantumCircuit

from multiq.multiq import MultiQ
from status import output_to_log, status

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="examples/custom_qpu.yaml", help="MultiQ configuration (default: %(default)s)")
    parser.add_argument("circuits", nargs="+", help="OpenQASM 2 circuit files")
    args = parser.parse_args()

    # The configurations use paths relative to the repository root.
    config = os.path.abspath(args.config)
    circuits = [os.path.abspath(c) for c in args.circuits]
    os.chdir(REPO_ROOT)
    for path in [config, *circuits]:
        if not os.path.isfile(path):
            sys.exit(f"File not found: {path}")
    stems = [os.path.splitext(os.path.basename(c))[0] for c in circuits]
    if len(set(stems)) < len(stems):
        sys.exit("The circuit file names must be distinct: MultiQ names its output files after them.")
    for circuit in circuits:
        try:
            QuantumCircuit.from_qasm_file(circuit)
        except Exception as e:
            sys.exit(f"{circuit} is not a valid OpenQASM 2 circuit: {e}")

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    mq = MultiQ(config_file=config)
    results_dir = mq.config.results_dir
    # Bins of an earlier run are removed, so the results directory only holds this run.
    for old_bin in glob.glob(os.path.join(results_dir, "test_bin*")):
        shutil.rmtree(old_bin)
    log_file = os.path.join(results_dir, "compile.log")
    if os.path.exists(log_file):
        os.remove(log_file)

    status(f"Compiling {len(circuits)} circuits with {os.path.relpath(config)} (log in {log_file})")
    start = time.perf_counter()
    try:
        with output_to_log(log_file):
            output_files = mq.set_inputs(circuits)
    except AssertionError:
        if "No enough sites for gates" in open(log_file).read():
            sys.exit("ZAC, which MultiQ uses to place each circuit, failed: a layer of the circuit has more two-qubit gates "
                     "than its tile has entanglement sites, and ZAC stops instead of splitting the layer. This is a known "
                     "limitation (see the README). A higher perf_weight in the configuration gives wider tiles and avoids it.")
        raise
    status(f"Done in {time.perf_counter() - start:.1f} s\n")

    c = mq.config
    print(f"QPU: {c.qpu_width} x {c.qpu_height} um, {c.grid_rows} grid rows, {c.num_aods} AODs, "
          f"bundler: {c.selection_algorithm}, seed {c.seed}")
    print(f"{len(circuits)} circuits bundled into {len(output_files)} bins (circuits in one bin run in parallel)\n")

    header = f"{'bin':>3}  {'circuit':<28} {'qubits':>6} {'tile width':>10} {'fidelity':>9} {'time [us]':>10}  verification"
    print(header)
    print("-" * len(header))
    # The output files of a bin are in grid order, not input order: match them to the inputs by name.
    by_stem = {os.path.splitext(os.path.basename(c))[0]: c for c in circuits}
    for bin_idx, fidelity_files in enumerate(output_files):
        for fidelity_file in fidelity_files:
            stats = json.load(open(fidelity_file))
            code = json.load(open(fidelity_file.replace("_fidelity.json", ".json")))
            source = by_stem[os.path.basename(fidelity_file).removesuffix("_fidelity.json")]
            qubits = QuantumCircuit.from_qasm_file(source).num_qubits
            verdict = mq.verification.get(source, "not run (enable_verification is off)")
            print(f"{bin_idx:>3}  {os.path.basename(source):<28} {qubits:>6} {code['tile_width']:>10} "
                  f"{stats['cir_fidelity']:>9.4f} {stats['cir_duration']:>10.1f}  {verdict}")

    t = mq.timing
    print(f"\nCompile time {t['total']:.2f} s (planning {t['planning']:.2f}, bundling {t['bundling']:.2f}, "
          f"scheduling {t['scheduling']:.2f}, placement {t['placement']:.2f}, routing {t['routing']:.2f}); "
          f"verification {t['verification']:.2f} s")
    print(f"Compiled programs: {results_dir}/test_bin<bin>/<circuit>.json, fidelity breakdown in <circuit>_fidelity.json")

    if any(v.startswith("not equivalent") for v in mq.verification.values()):
        sys.exit("The checker found a circuit that is not equivalent after compilation, see the log.")


if __name__ == "__main__":
    main()
