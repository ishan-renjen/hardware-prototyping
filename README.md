 to set up conda env:
1. conda create -n fpga-jax python=3.12
2. conda activate fpga-jax
3. pip install "jax[cuda12]==0.11.2"   (NVIDIA GPU, driver 525 or newer; CUDA libraries come from pip)
   or, for CPU only: pip install "jax==0.11.2" "jaxlib==0.11.2"
4. optional, for the framework adapters in test-programs (offload_haiku.py, offload_torch.py):
   pip install "torch==2.12.0" --index-url https://download.pytorch.org/whl/cpu
   pip install "dm-haiku==0.0.17" "torchax==0.0.13"
   (torchax 0.0.13 does not import with torch 2.15; the CPU build of torch avoids a second set of CUDA libraries)
5. AlphaFold 2 (git submodule in alphafold/, used by test-programs/alphafold_blocks_test.py):
   git submodule update --init
   pip install ml-collections
   optional real weights (5.6 GB download, 5.3 GB on disk, git-ignored):
   mkdir -p alphafold_params/params && cd alphafold_params/params
   curl -O https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
   tar -xf alphafold_params_2022-12-06.tar && rm alphafold_params_2022-12-06.tar
   The AlphaFold blocks the gateway models are specified in grpc-server/alphafold_blocks.py.

6. running a real protein through AlphaFold with the blocks on the device (needs step 5 with real weights):
   pip install tensorflow-cpu==2.21.0 biopython==1.88   (TensorFlow is only used for AlphaFold's feature processing)
   cd test-programs
   python alphafold_msa.py ubiquitin MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
       sends the sequence to the public ColabFold MSA server (api.colabfold.com): public proteins only.
       Set COLABFOLD_USER_AGENT to identify yourself to that service. Cached in alphafold_inputs/<name>/.
   python alphafold_features.py ubiquitin
   python alphafold_run.py ubiquitin [--num-recycle 0] [--no-check] [--trace-layers 0,23,47]   (gateway running)
       writes alphafold_outputs/<name>/: host.pdb, device.pdb, ranges.csv, traces/*.npz
   The full run makes 960 device calls (4 passes x 48 layers x 5 blocks); --num-recycle 0 makes 240.

notes for running on a GPU:
- JAX reserves most of the GPU's memory at start-up; on a shared GPU set XLA_PYTHON_CLIENT_PREALLOCATE=false
  and pick a card with CUDA_VISIBLE_DEVICES.
- JAX's default matmul precision on the GPU is reduced (about 1e-3 relative error on an A100). For results
  comparable with the hardware, call jax.config.update("jax_default_matmul_precision", "float32").

## Arithmetic units

The gateway (`grpc-server/server.py`) exposes three two-operand hardware models from
`grpc-server/arithmetic_units.py`:

| device id | kind                | module         | s32 datapath                         |
|-----------|---------------------|----------------|--------------------------------------|
| 5         | `ripple_adder`      | `jit_add`      | 32-bit ripple-carry adder            |
| 6         | `ripple_subtractor` | `jit_subtract` | same adder computing `a + ~b + 1`    |
| 7         | `array_multiplier`  | `jit_multiply` | shift-and-add, low 32 bits kept      |

Integer results wrap on overflow like int32 in JAX. f32/f16 operands use a behavioral
floating-point path that rounds in the operand dtype. Both operands must share a dtype;
they broadcast like `jnp.add` and friends.

To target a unit from JAX, the `program` name must match the module minus its `jit_` prefix:

```python
from offload import offload

@offload(kind="ripple_adder", program="add")
def add(x, y): return x + y
```

## Devices and tests

The gateway serves both lines of work side by side:

| id | kind                | modules                                                    |
|----|---------------------|------------------------------------------------------------|
| 0  | `adder`             | `jit_add_one`                                              |
| 1  | `scaler`            | `jit_times_two`                                            |
| 2  | `vector`            | `jit_vec_add`, `jit_vec_mul`, `jit_vec_gt`, `jit_dot`, `jit_axpy`, `jit_vec_sum`, `jit_matvec` |
| 3  | `trimul`            | `jit_tri_mul`, `jit_tri_block`, `jit_tri_block_torch`      |
| 4  | `alphafold`         | `jit_transition`, `jit_triangle_multiplication_{outgoing,incoming}`, `jit_outer_product_mean` |
| 5  | `ripple_adder`      | `jit_add`                                                  |
| 6  | `ripple_subtractor` | `jit_subtract`                                             |
| 7  | `array_multiplier`  | `jit_multiply`                                             |

Run the whole suite with the gateway up:

```
python grpc-server/server.py &
python test-programs/run_all.py          # add --quick to skip haiku/torch/AlphaFold, -v for output
```

`run_all.py` runs, in order: the gateway tests (`grpc-server/gateway_test.py`, every device model over
gRPC; these need no JAX or plugin and also run alone with
`python -m unittest discover -s grpc-server -p gateway_test.py`), the JAX backend check, the scalar,
vector and arithmetic-unit tests, `combined_test.py` (one AlphaFold pair update whose relative-position
and mask arithmetic runs on the integer units, transition on the alphafold device and residual add on the
ripple adder), then the Haiku/torch adapter tests and the AlphaFold Evoformer block test. Stages whose
optional dependencies are missing are reported as SKIP.

## Timing simulation (Icarus Verilog)

`rtl/` holds gate-level Verilog for the three arithmetic units: a five-gate full adder, the 32-bit
ripple-carry adder built from it, the subtractor (`a + ~b + 1` on that adder) and the shift-and-add
array multiplier (32 rows of ripple adders). Every gate has a propagation delay set in
`rtl/gate_delays.vh`. These are illustrative values, not from a real cell library.

```
brew install icarus-verilog          # or: apt install iverilog
python timesim/run_timesim.py        # --period <ns> per vector (default 20), --no-plots
```

The script applies a few named worst cases, then the same int32 vectors as `grpc-server/gateway_test.py`.
It checks every result against `grpc-server/arithmetic_units.py` (the models the gateway serves) and
reports each unit's worst settle time, the vector that caused it and the implied maximum clock. It
writes these PNGs to `timesim/waveforms/` (needs matplotlib):

- `arith_overview.png`: the named vectors on all three units
- `adder_carry_ripple.png`: the carry rippling bit by bit through the adder on `0xffffffff + 1`
- `multiplier_worst_case.png`: the slowest multiplier vector, with its output glitches

The VCD stays in `timesim/build/`; to browse it interactively, run `gtkwave timesim/arith_timing.gtkw`.
`run_all.py` runs this as its `timesim` stage.

## AlphaFold timesim (terminal)

`timesim/alphafold_timesim.py` replays a protein's AlphaFold run as a timeline in the terminal. Each
timestep is one device call: one Evoformer block (MSA transition, outer product mean, triangle
multiplication outgoing/incoming, pair transition) of one layer of one recycling pass, in the order
AlphaFold makes them. A full run is 4 passes x 48 layers x 5 blocks = 960 steps.

Each line shows the simulated hardware time for that step and the running total. The time comes from a
simple cycle model of a MAC array (1024 lanes by default). Its clock comes from the gate-level timesim
above: one MAC per cycle, cycle time = array multiplier settle + ripple adder settle. The model adds the
time to move the call's operands over the host link. It is an estimate, not a cycle-accurate simulation.

```
python timesim/alphafold_timesim.py ubiquitin                     # timing model only, runs anywhere
python timesim/alphafold_timesim.py ubiquitin --execute           # also run each block on the device models
python timesim/alphafold_timesim.py ubiquitin --execute --gateway localhost:50051   # ... over gRPC
python timesim/alphafold_timesim.py myprotein --sequence MKTAYIAK...  --delay 0.05  # watch it step
```

Useful options: `--every N` prints every Nth step (0 = pass summaries only), `--num-recycle`, `--layers`,
`--msa-depth`, `--lanes`, `--link-gbs` and `--weights-resident` (what if weights stayed on the device).
Sizes come from `alphafold_inputs/<name>/features_model_3.npz` when it exists, otherwise from the
sequence with a full 512-row MSA.

`--jax` (implies `--execute`) also shows the JAX side of every step, i.e. what `offload()` does on the client:
the XLA module JAX lowers each block to (`jit_transition`, `jit_outer_product_mean`, ...), the operands it
sends in wire order with their shapes, and the CPU reference check. Each step's device result is compared
with the same block compiled by JAX on the CPU, at `alphafold_run.py`'s tolerance (rtol = atol = 1e-3), and
three extra columns show the JAX time, the difference and ok/FAIL. `--show-jax` also prints each block's
jaxpr. The JAX versions of the blocks are in `timesim/alphafold_jax.py`.

`--execute` sends each step's operands through the gateway's AlphaFold block models and applies the
residual update, so you see the MSA and pair representations change at every step. It uses random
weights and skips attention, so it shows the dataflow, not a structure. For the real structure, run
`alphafold_run.py` with `--timesim`. That prints the same timeline live during the device run, with the
real weights and the wall time between calls.

## Drawing the predicted structure

`test-programs/alphafold_render.py` draws an AlphaFold PDB as a PNG. It shows two cartoon views
(coloured by secondary structure, and by pLDDT confidence), the per-residue pLDDT with a
secondary-structure track, and the Cα distance map, which is what the Evoformer's pair representation
is trained to predict. Secondary structure comes from a small DSSP-style hydrogen-bond calculation.
It needs only numpy and matplotlib.

```
python test-programs/alphafold_render.py ubiquitin                 # alphafold_outputs/ubiquitin/device.pdb vs host.pdb
python test-programs/alphafold_render.py some.pdb --residues 1-76 -o some.png
```

`alphafold_run.py` writes `structure.png` this way after each run. Its third view colours each residue by
how far the device run's structure moved from the host run's.

## Full co-simulation transcript

`timesim/cosim_demo.py` runs everything in order and writes one annotated transcript to
`timesim/cosim_output.txt`:
1. the gate-level RTL timing simulation
2. the gateway started as its own process on a free port, logging every call
3. a gRPC client driving the arithmetic units (`timesim/arith_cosim_client.py`)
4. the JAX side of the arithmetic units (`timesim/arith_jax.py`): the module, jaxpr and StableHLO JAX
   builds for each unit, and every RTL test value checked three ways (JAX, gateway, gate-level Verilog)
5. a gRPC client driving the AlphaFold blocks with the JAX check
6. the gateway's own log of every call

Each section starts with a note on what it shows and how to read it. `--quick` runs 2 Evoformer layers
instead of all 960 steps.

## Terminal captures as PNG

`timesim/term2png.py` turns terminal output, colours included, into a terminal-window PNG. `arith_jax.py`
can do it in one step:

```
python timesim/arith_jax.py --png timesim/captures/arith_jax.png
```

Any other script's output can be piped in. Use `--color` (or run on a terminal) to keep the colours:

```
python timesim/arith_jax.py --color | python timesim/term2png.py -o out.png --title "arith_jax.py"
```

## Client-side timing: JAX on the CPU vs the co-simulation

`timesim/alphafold_timing.py` times the same AlphaFold Evoformer workload for ubiquitin four ways: all nine
modules of every layer of every pass, with random weights.

- **A. JAX alone on the CPU:** the whole Evoformer as one compiled program, also split into the 4
  attention modules (which stay on the host) and the 5 blocks (which are offloaded).
- **B. The co-simulation:** attention in JAX on the host, the 5 blocks sent to the gateway over gRPC.
  Every client-side stage is timed: encode, round trip, decode, residual update, JAX check.
- **C. The same pipeline, device models called in-process:** B − C is the cost of gRPC.
- **D. A projection for the modelled hardware:** host attention time plus the cycle model's block time.

The JAX attention modules are in `timesim/alphafold_jax.py`. The timing covers the main Evoformer stack
only, not the MSA search, extra-MSA stack or structure module.

```
python timesim/alphafold_timing.py                  # full run, about 7 minutes
python timesim/alphafold_timing.py --quick          # 1 pass x 4 layers, about 15 seconds
python timesim/alphafold_timing.py --png timing.png
```
