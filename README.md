# JAX hardware co-simulation

JAX offloads chosen functions through a PJRT plugin to simulated hardware:

`@offload` traces `jit_<name>` → PJRT plugin (`jax-client/`, `jax_plugins/fpga/`) → gRPC → gateway (`grpc-server/server.py`, routing only) → one process per device (`grpc-server/device.py`).

| id | kind                | modules                                                                    | model |
|----|---------------------|----------------------------------------------------------------------------|-------|
| 4  | `alphafold`         | `jit_transition`, `jit_triangle_multiplication_{outgoing,incoming}`, `jit_outer_product_mean` | NumPy (`alphafold_blocks.py`) |
| 5  | `ripple_adder`      | `jit_add`                                                                  | `rtl/` in Icarus Verilog |
| 6  | `ripple_subtractor` | `jit_subtract`                                                             | `rtl/` in Icarus Verilog |
| 7  | `array_multiplier`  | `jit_multiply`                                                             | `rtl/` in Icarus Verilog |

Devices 5-7 take int32 only and wrap on overflow. Each device logs every call, with its compute time, to `grpc-server/logs/device<N>.log`; `DEVICE_FAULT_IDS=4,5` makes those devices return zeros.

```python
from offload import offload

@offload(kind="ripple_adder", program="add")  # program = module name minus jit_
def add(x, y): return x + y
```

## Setup
```
conda create -n fpga-jax python=3.12 && conda activate fpga-jax
pip install "jax[cuda12]==0.11.2"                       # CPU only: pip install "jax==0.11.2" "jaxlib==0.11.2"
conda install -c conda-forge iverilog matplotlib        # devices 5-7 need Icarus Verilog
pip install grpcio grpcio-tools dm-haiku==0.0.17 ml-collections
(cd jax-client && bazel build //main:pjrt_c_api_prototype_plugin.so)
ln -sf "$(cd jax-client && bazel info bazel-bin)/main/pjrt_c_api_prototype_plugin.so" jax_plugins/fpga/
export PYTHONPATH=$PWD                                  # so JAX finds jax_plugins/fpga
```

AlphaFold 2 (submodule `alphafold/`) with real weights and a protein:
```
git submodule update --init
mkdir -p alphafold_params/params && cd alphafold_params/params
curl -O https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar && tar -xf alphafold_params_2022-12-06.tar
pip install tensorflow-cpu==2.21.0 biopython==1.88      # feature processing only
cd test-programs
python alphafold_msa.py ubiquitin MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG   # public ColabFold server
python alphafold_features.py ubiquitin
```

On a shared GPU set `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `CUDA_VISIBLE_DEVICES`.

## Run
```
python grpc-server/server.py &                          # gateway + 4 device processes on :50051
cd test-programs
python arith_bench.py                                   # RTL units: JAX CPU vs co-sim (hardware sim vs remaining), 8-vector check
python alphafold_run.py ubiquitin --no-check            # GPU vs co-sim, compile / warm-up / timed; writes alphafold_outputs/<name>/
python alphafold_profile.py ubiquitin                   # per block, GPU vs co-sim, on the traced operands
python alphafold_compare.py ubiquitin                   # figures vs PDB 1UBQ (alphafold_inputs/ubiquitin/1ubq.pdb)
python run_all.py [--quick]                             # tests
```

Timings need a quiet machine: other heavy jobs slow device 4's NumPy by orders of magnitude.

`test-programs/alphafold_render.py` draws any PDB (cartoons, pLDDT, distance map).
