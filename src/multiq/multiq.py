import logging
import os
import json
import random
import time

from qiskit import qasm2

from multiq.compiler.planner import Planner
from multiq.compiler.orchestrator import Orchestrator
from multiq.animator.animator import Animator
from multiq.configuration import MultiQConfig
from multiq.compiler.scheduler import CircuitSelector
from multiq.checker import Checker, ReconstructionError
from multiq.simulator import Simulator

logger = logging.getLogger("multiq")

class MultiQ:
    def __init__(self, config_file: str = "config/multiq/e2e_config.yaml"):
        self.config = MultiQConfig.from_config_file(config_file)

    def set_inputs(self, input_files: list[str]) -> list[list]:

        # Seeding here makes each compilation independent of what ran before it in the same process.
        random.seed(self.config.seed)

        total_start = time.perf_counter()

        planning_start = time.perf_counter()
        self.planner = Planner(self.config)
        self.planner.set_input_circuits(input_files, optimization_level=3)
        tiles = self.planner.set_best_architectures()
        planning_time = time.perf_counter() - planning_start

        bundling_start = time.perf_counter()
        self.selector = CircuitSelector(self.config)

        # The selector cost can become negative in some cases, which does not seem to affect results.
        self.bins = self.selector.select(tiles, seed=self.config.seed)
        bundling_time = time.perf_counter() - bundling_start

        logger.debug("Bundled tiles:")
        for i, result in enumerate(self.bins):
            logger.info(f"Result bin {i}: {[tile.source_name.split('/')[-1] for tile in result if tile is not None]}")

        output_files:list[list] = []

        logger.info(f"Number of grid cols: {self.config.grid_cols}")

        scheduling_time = 0.0
        placement_time = 0.0
        routing_time = 0.0
        verification_time = 0.0
        # Checker verdict per input circuit: "equivalent", "not equivalent", or why it was not verified.
        self.verification = {}

        for idx, bin in enumerate(self.bins):
            logger.info(f"Starting compilation for bin {idx} with {len(bin)} tiles")
            logger.debug("-" * 50)
            compiler = Orchestrator(self.config)
            compiler.set_programs(bin)
            compiler.compile()
            scheduling_time += compiler.timing.get("scheduling", 0.0)
            placement_time += compiler.timing.get("placement", 0.0)
            routing_time += compiler.timing.get("routing", 0.0)
            json_files = compiler.write_output(os.path.join(self.config.results_dir, f"test_bin{idx}"))
            output_files.append([])

            logger.info(f"Compilation finished for bin {idx}, writing output files...")
            logger.info(f'Starting fidelity simulation for bin {idx} with {len(bin)} tiles')

            for tile_idx, tile in enumerate(bin):
                    sim = Simulator(self.config)
                    sim.parse(json_files[tile_idx])
                    fidelity_result = sim.simulate()
    
                    fidelity_file = f"{json_files[tile_idx].split('.')[0]}_fidelity.json"
                    output_files[idx].append(fidelity_file)

                    with open(fidelity_file, 'w') as f:  
                        json.dump(fidelity_result, f, indent = 2)
                    
            if self.config.enable_verification:
                verification_start = time.perf_counter()
                checker = Checker(self.config)

                # compile() works on copies of the tiles in `bin`.
                compiled_tiles = [tile for row in compiler.tiles for tile in row if tile]
                for tile in compiled_tiles:
                    bin_dir = os.path.join(self.config.results_dir, f"test_bin{idx}")
                    stem = os.path.splitext(os.path.basename(tile.source_name))[0]
                    original_file = os.path.join(bin_dir, f"{stem}_original.qasm")
                    compiled_file = os.path.join(bin_dir, f"{stem}_compiled.qasm")

                    unsupported = checker.unsupported_reason(tile.circuit)
                    if unsupported:
                        logger.warning(f"Tile {tile.source_name} not verified: the circuit {unsupported}.")
                        self.verification[tile.source_name] = f"not verified (the circuit {unsupported})"
                        continue

                    try:
                        translated_circuit = checker.translate_ZAIR_to_circuit(
                            tile.result_json['instructions'], tile.n_q, tile.architecture)
                    except ReconstructionError as e:
                        qasm2.dump(tile.circuit, original_file)
                        logger.error(f"Tile {tile.source_name} failed verification: {e} "
                                     f"Original circuit written to {original_file}.")
                        self.verification[tile.source_name] = "not equivalent (compiled program could not be translated back)"
                        continue

                    equivalence = checker.check_equivalence(tile.circuit, translated_circuit)

                    self.verification[tile.source_name] = "equivalent" if equivalence else "not equivalent"
                    if not equivalence:
                        qasm2.dump(tile.circuit, original_file)
                        qasm2.dump(translated_circuit, compiled_file)
                        logger.error(f"Tile {tile.source_name} is not equivalent after compilation! "
                                     f"Original and compiled circuits written to {original_file} and {compiled_file}.")
                    else:
                        logger.info(f"Tile {tile.source_name} is equivalent after compilation.")

                verification_time += time.perf_counter() - verification_start

            if self.config.animation:
                logger.info(f"Producing animation...")
                anim = Animator(self.config, self.config.grid_rows, self.config.grid_cols)
                anim.multi_animate(compiler.tiles, os.path.join(self.config.results_dir, f"test_bin{idx}"))

        self.timing = {
            "planning": planning_time,
            "bundling": bundling_time,
            "scheduling": scheduling_time,
            "placement": placement_time,
            "routing": routing_time,
            "verification": verification_time,
            # Excludes verification.
            "total": time.perf_counter() - total_start - verification_time,
        }

        return output_files

        
