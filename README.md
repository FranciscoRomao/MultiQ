# MultiQ

MultiQ is a compiler-runtime system for multi-programming neutral atom (NA) quantum processing units (QPUs), meaning co-executing multiple independent circuits on the same QPU.
It packs circuits into **virtual layouts**, bundles these layouts to fill the available hardware space, and parallelizes their execution so that a single hardware instruction (for example, an AOD movement) operates across independent circuits.
A checker based on ZX-calculus then verifies that the bundled circuits remain functionally independent.
This repository contains the MultiQ implementation, the baseline compilers used in the evaluation (ZAC, PachinQo, Atomique, PowerMove, QMAP, and ZAP), the benchmarks, and the scripts that reproduce the figures of the paper.

Paper: *MultiQ: A Compiler-Runtime and Verifier for Multiprogramming Neutral Atom Architectures*, CGO 2027.

## Repository structure

```text
MultiQ/
├── src/multiq/            MultiQ itself
│   ├── multiq.py          Entry point (MultiQ class)
│   ├── compiler/          Planner, placement, bundling, scheduler, and orchestrator
│   ├── router/            Movement routing between storage and entanglement zones
│   ├── checker.py         ZX-calculus-based equivalence checker
│   └── simulator.py       Fidelity and execution time model
├── compilers/             Baseline compilers (ZAC, PachinQo, PowerMove, ZAP, Atomique), see compilers/README.md
├── config/
│   ├── multiq/            MultiQ hardware and compiler configurations
│   └── zac/               ZAC architecture files (also used to derive the baselines' architectures)
├── data/
│   ├── benchmarks/single/ Benchmark circuits (QASMBench and MQT Bench)
│   └── *_bench_list*.txt  Benchmark sets used by each experiment
├── scripts/
│   ├── run_evaluation.py  Runs the experiments and plots all figures
│   ├── eval_functions.py  Plotting functions used by run_evaluation.py
│   ├── introduction.py    Introduction experiment (Figure 1)
│   ├── baselines/         One runner per compiler
│   ├── plotting/          Plotting helpers
│   └── tools/             Benchmark and architecture generation, and make_artifact.sh (builds MultiQ.zip)
├── tests/                 Tests, used to check the installation
├── Dockerfile             Container with both Python environments (see Alternative: Docker)
└── results/               Raw results (CSV/JSON) and plots (results/plots), created by the scripts
```

ZAC and PachinQo are installed by uv as local packages from `compilers/`, QMAP is installed from PyPI, and PowerMove and ZAP are imported directly from `compilers/`.
The versions and the changes made to each baseline are listed in `compilers/README.md`.

## Requirements

- Linux or macOS. No special hardware is required; all experiments run on a CPU.
- Python 3.12 (and Python 3.10 for the Atomique baseline; uv downloads both if needed)
- [uv](https://docs.astral.sh/uv/) for dependency management
- About 2 GB of disk space, including both Python environments
- Alternatively, only [Docker](https://docs.docker.com/get-docker/) (see [Alternative: Docker](#alternative-docker))

## Installation

1. Download and extract the artifact:

   ```bash
   unzip MultiQ.zip
   cd MultiQ
   ```

2. Install MultiQ and the baselines that run in the same environment (ZAC, PachinQo, PowerMove, QMAP, ZAP). uv creates the virtual environment in `.venv` and installs the versions pinned in `uv.lock`:

   ```bash
   uv sync
   ```

3. Atomique was written against Qiskit 0.38, which is incompatible with the Qiskit 2.x version used by MultiQ and does not install on Python 3.12. Thus, it runs as a subprocess in its own Python 3.10 environment:

   ```bash
   uv venv --python 3.10 compilers/atomique/.venv
   uv pip install --python compilers/atomique/.venv/bin/python -r compilers/atomique/requirements-runner.txt
   ```

   **macOS on Apple Silicon:** Qiskit 0.38 depends on `tweedledum`, which has no prebuilt arm64 wheel, and its source distribution fails to build. Create this environment with an x86_64 Python instead, which runs through Rosetta 2. The main MultiQ environment from step 2 stays native.

   ```bash
   softwareupdate --install-rosetta --agree-to-license   # only if Rosetta 2 is not installed yet
   uv venv --clear --python cpython-3.10-macos-x86_64-none compilers/atomique/.venv
   uv pip install --python compilers/atomique/.venv/bin/python -r compilers/atomique/requirements-runner.txt
   ```

   This only changes how fast Atomique compiles, not the results in Figure 1, which reports modeled circuit duration rather than compile time.

   Atomique is only used by the introduction experiment (Figure 1). This step can be skipped if Figure 1 is not regenerated.

4. Check the installation by running the tests (about 30 s). They compile small circuits with MultiQ, verify them with the checker, and check that every baseline can be imported:

   ```bash
   uv run python -m unittest discover tests
   ```

   The compiler log is printed while the tests run; the last lines should be `Ran 12 tests` and `OK`. If the Atomique environment from step 3 is not installed, its test is skipped and the result is `OK (skipped=1)`.

### Alternative: Docker

The `Dockerfile` runs steps 2 and 3 inside a Linux image, so the only requirement is Docker. From the extracted `MultiQ` folder, build the image (about 3 min) and check it with the tests:

```bash
docker build --platform linux/amd64 -t multiq-artifact .
docker run --rm multiq-artifact python -m unittest discover tests
```

The tests should end with `Ran 12 tests` and `OK`. Then run the evaluation, writing the results to `results/` in the current folder:

```bash
mkdir -p results
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/results:/MultiQ/results" multiq-artifact python scripts/run_evaluation.py --all
```

Any command from [Reproducing the results](#reproducing-the-results) works the same way: replace `uv run python` with the `docker run ...` prefix above. `--user` makes the result files belong to you rather than to root.

The image is built for x86-64 because Qiskit 0.38, used by Atomique, does not install on arm64. On a Mac with Apple Silicon, Docker Desktop runs it under emulation. The fidelities and modeled execution times are unaffected, but compilation is slower, so the compile times in Figure 13 do not reflect the native performance of MultiQ there. For Figure 13, prefer the native installation above.

## Reproducing the results

All figures are generated by `scripts/run_evaluation.py`, which accepts the following options:

| Option | Effect |
|---|---|
| `--list` | List the available experiments |
| `--all` | Run every experiment (default) |
| `--only NAME[,NAME...]` | Run only the selected experiments |
| `--data-only` | Run the compilers and store the results, without plotting |
| `--plots-only` | Regenerate the plots from the results already in `results/`, without running any compiler |

To run the complete evaluation:

```bash
uv run python scripts/run_evaluation.py --all
```

The raw results are written to `results/` and the plots to `results/plots/`.
Running an experiment again replaces its earlier results.
The terminal only shows which experiment and which run is in progress, for example `ZAC [5/14] single/qft_n20.qasm`.
The full compiler output of each experiment is written to `results/logs/<experiment>.log`.
The benchmark circuits listed in `data/*_bench_list*.txt` are generated with MQT Bench if they are missing.

### Figures and experiments

| Paper | Experiment (`--only`) | Output (`results/plots/`) | Approx. runtime |
|---|---|---|---|
| Figure 1 | `introduction` | `introduction_plots.pdf` | 5 min |
| Figure 8 | `e2e`, then `e2e_total_runtime` | `e2e_durations.pdf` | 17 min |
| Figure 9 | `rows_sweep`, then `e2e` | `e2e_plot_detailed.pdf` | 1 min, plus `e2e` |
| Figure 10 | `planner` | `planner_plot.pdf` | 11 min |
| Figure 11 | `bundler` | `bundler_plot.pdf` | 32 min |
| Figure 12 | `controller` | `controller_plot.pdf` | 5 min |
| Figure 13 | `overhead_circuit_size`, `overhead_qpu_size`, then `overhead_combined` (needs `e2e`) | `multiq_overhead_combined.pdf` | 54 min |
| Table 4 | `e2e_means_table` (needs `e2e`) | `e2e_means_table.tex` | seconds |
| Figure 17 | `e2e_detailed_full` (needs `e2e`) | `e2e_plot_detailed_full.pdf` | seconds |

The runtimes above were measured on a shared server with an AMD EPYC 7713P (64 cores, up to 3.7 GHz) and 900 GB of RAM, and the complete evaluation (`--all`) took about 2 hours.
The overhead experiments (Figure 13) and the bundler experiment (Figure 11) take most of this time.
Figure 9 (c) reads the output of `rows_sweep`, so `rows_sweep` must run before the `e2e` plot; `--all` already runs the experiments in the order of `--list`.

### Expected results

MultiQ's bundler and grid placement use simulated annealing with a fixed seed (`seed` in the configuration), so repeated runs of MultiQ give the same results.
Some baselines rely on heuristics with time limits, so their results can differ slightly between runs.
The fidelity and execution time results are expected to be within about 5% of the values reported in the paper.
The compilation times in Figure 13 depend on the CPU and on the load of the machine. Their absolute values can differ substantially between machines, and even between runs on the same machine; two of our runs on the same server differed by 30–50%.
Compare MultiQ's relative overhead instead (for example, +250% in the paper), which is expected to stay close to the paper's value, while the ordering between the configurations stays the same.

Figure 11 differs from the paper. The paper's run of the bundler was not seeded, so its bundles depended on the random state left by the compilations that ran before it; the artifact seeds it and reproduces the same bundles on every run. The FIFO bars of Figure 11(a) also differ: the paper divided FIFO's total tile width by the number of circuits instead of the number of bins, which is corrected in the artifact.

#### Expected warnings

The controller experiment (Figure 12) compiles each merged benchmark set as a single program with every baseline.
Two baselines cannot compile the largest sets: PowerMove fails for 10, 12, and 14 programs, and ZAP for 14 programs. The terminal shows warnings such as:

```text
PowerMove  WARNING: could not compile merged set of size 14 (list index out of range), skipping. ...
ZAP        WARNING: could not compile merged set of size 14 (No valid pair found), skipping. ...
```

These warnings are expected. They come from the baseline compilers, not from MultiQ: PowerMove's grid only covers the entanglement zone, so the merged circuit does not fit, and ZAP's placer runs out of candidate site pairs.
The run continues, and Figure 12 marks these missing results with an x.

QMAP places atoms with A* search, which can run out of memory or time on the largest circuits. QMAP then compiles the circuit with its IDS placement instead, and the terminal shows a warning such as:

```text
QMAP       WARNING: PlacementMethod.astar placement failed on ghz_n23-...-dj_n16.qasm, falling back to PlacementMethod.ids. ...
```

This warning is also expected and does not come from MultiQ; the circuit is still compiled, so no result is missing.

## Using MultiQ on other circuits

MultiQ takes a list of OpenQASM 2 circuits and a configuration file describing the QPU and the compiler parameters.
`scripts/run_custom.py` compiles any circuits on any configuration and prints a summary. `examples/custom_qpu.yaml` describes a QPU that differs from the one in the paper (300 × 220 µm, two AODs, a different error model, simulated-annealing bundling), and `examples/my_circuit.qasm` is a small hand-written circuit:

```bash
uv run python scripts/run_custom.py --config examples/custom_qpu.yaml examples/my_circuit.qasm \
    data/benchmarks/single/{ghz_n23,bv_n14,qaoa_maxcut_n14,hamsim_n18,swap_test_n25}.qasm
```

This takes about 1 min and prints, for each circuit, the bin it was bundled into (circuits in the same bin run in parallel on the QPU), its tile width, the modeled fidelity and execution time, and the checker's verdict:

```text
QPU: 300 x 220 um, 2 grid rows, 2 AODs, bundler: sa, seed 42
6 circuits bundled into 2 bins (circuits in one bin run in parallel)

bin  circuit                      qubits tile width  fidelity  time [us]  verification
--------------------------------------------------------------------------------------
  0  swap_test_n25.qasm               25       47.0    0.4261    17623.3  equivalent
  1  ghz_n23.qasm                     23       28.5    0.7409     8304.6  equivalent
  1  qaoa_maxcut_n14.qasm             14       27.0    0.7389     6685.6  equivalent
  1  bv_n14.qasm                      14       17.0    0.8501     6871.3  equivalent
  1  hamsim_n18.qasm                  18       27.0    0.7931     7750.9  equivalent
  1  my_circuit.qasm                   6        7.5    0.9486     3698.5  equivalent
```

To try another QPU, copy `examples/custom_qpu.yaml` and change its parameters (see the table below). The compiled programs are written to `results/custom/`, and the compiler log to `results/custom/compile.log`.

**Known limitation.** MultiQ places each circuit within its tile with ZAC, which stops when a layer has more two-qubit gates than the tile has entanglement sites, instead of splitting the layer. This happened, for example, when `qft_n18` and `adder_n18` were compiled with other circuits at the default `perf_weight` of 0.4. `run_custom.py` then reports it; a higher `perf_weight` (1.0 in this case) gives the circuits wider tiles and avoids it.

MultiQ can also be called from Python:

```python
from multiq.multiq import MultiQ

multiq = MultiQ(config_file="config/multiq/e2e_config.yaml")
multiq.set_inputs(["data/benchmarks/single/ghz_n23.qasm", "data/benchmarks/single/bv_n14.qasm"])
```

The results (compiled program, fidelity, and execution time per circuit) are written to the `results_dir` set in the configuration file.
The main configuration parameters are:

| Parameter | Description |
|---|---|
| `qpu_width`, `qpu_height` | QPU size in µm |
| `grid_rows` | Number of storage zones: 1 (single) or 2 (one on each side of the entanglement zone) |
| `num_aods` | Number of AODs that move atoms in parallel |
| `fidelity_1q_gate`, `fidelity_2q_gate`, `fidelity_atom_transfer` | Hardware error model |
| `perf_weight` | Weight of single-circuit performance against spatial utilization in the planner (Section 5.2) |
| `selection_algorithm` | Bundling algorithm, `fifo` or simulated annealing (`sa`) |
| `seed` | Seed of MultiQ's simulated annealing (bundler and grid placement), set at the start of every compilation (default 42); the same seed gives the same result |
| `enable_verification` | Run the checker on each compiled circuit (on in the supplied configs; it adds about 1 s per benchmark set, and the time is reported separately, not in the compile time) |

## Citation

```bibtex
<placeholder: BibTeX entry>
```

## License

MultiQ is released under the MIT License (see `LICENSE`). Each baseline in `compilers/` keeps its upstream license, see `compilers/README.md`.
