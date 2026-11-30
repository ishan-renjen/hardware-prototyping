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
