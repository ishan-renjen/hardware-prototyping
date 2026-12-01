"""Gateway tests: every device from both lines of work, over the real gRPC wire.

Starts the gateway in-process on a free port and talks to it with the generated
stub, so it needs only numpy, grpcio and protobuf: no JAX, no PJRT plugin, no
Bazel build. Run from anywhere:

    python -m unittest discover -s grpc-server -p gateway_test.py -v

Covers:
  * the device table: ids 0-4 (scalar, vector, trimul, alphafold) and 5-7
    (ripple adder, subtractor, array multiplier) are all served together
  * the bit-level arithmetic models against NumPy int32/float arithmetic
  * the vector, trimul and AlphaFold block modules
  * a combined AlphaFold pre-processing + Evoformer step that routes its integer
    feature arithmetic through the arithmetic units and its pair update through
    the alphafold device, checked against a pure NumPy reference
  * the gateway's error mapping (NOT_FOUND, UNIMPLEMENTED, INVALID_ARGUMENT)
"""
import os
import sys
import unittest
from concurrent import futures

import grpc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import alphafold_blocks  # noqa: E402
import arithmetic_units  # noqa: E402
import server  # noqa: E402
import unary_sim_pb2  # noqa: E402
import unary_sim_pb2_grpc  # noqa: E402

INT32_EDGES = np.array(
    [0, 1, -1, 2, -2, 7, 255, 65535, -65536, 2**31 - 1, -(2**31), 2**30, -(2**30) - 1],
    dtype=np.int32)

EXPECTED_DEVICES = {
    0: ("adder", ["jit_add_one"]),
    1: ("scaler", ["jit_times_two"]),
    2: ("vector", ["jit_axpy", "jit_dot", "jit_matvec", "jit_vec_add", "jit_vec_gt",
                   "jit_vec_mul", "jit_vec_sum"]),
    3: ("trimul", ["jit_tri_block", "jit_tri_block_torch", "jit_tri_mul"]),
    4: ("alphafold", ["jit_outer_product_mean", "jit_transition",
                      "jit_triangle_multiplication_incoming",
                      "jit_triangle_multiplication_outgoing"]),
    5: ("ripple_adder", ["jit_add"]),
    6: ("ripple_subtractor", ["jit_subtract"]),
    7: ("array_multiplier", ["jit_multiply"]),
}


def int32_pairs():
    """Every pair of edge values, plus random words, as two equal-shape int32 arrays."""
    a, b = np.meshgrid(INT32_EDGES, INT32_EDGES, indexing="ij")
    rng = np.random.default_rng(0)
    ra = rng.integers(-(2**31), 2**31, size=256, dtype=np.int64).astype(np.int32)
    rb = rng.integers(-(2**31), 2**31, size=256, dtype=np.int64).astype(np.int32)
    return np.concatenate([a.ravel(), ra]), np.concatenate([b.ravel(), rb])


class ArithmeticModelTest(unittest.TestCase):
    """The bit-level datapaths themselves, without the wire."""

    def test_full_adder_truth_table(self):
        bits = np.array([0, 1], dtype=np.uint32)
        for a in bits:
            for b in bits:
                for c in bits:
                    s, cout = arithmetic_units.full_adder(a, b, c)
                    total = int(a) + int(b) + int(c)
                    self.assertEqual((int(s), int(cout)), (total & 1, total >> 1))

    def test_ripple_carry_out(self):
        _, carry = arithmetic_units.ripple_carry_add(np.uint32(0xFFFFFFFF), np.uint32(1))
        self.assertEqual(int(carry), 1)
        _, carry = arithmetic_units.ripple_carry_add(np.uint32(0x7FFFFFFF), np.uint32(1))
        self.assertEqual(int(carry), 0)

    def test_int32_matches_numpy_wraparound(self):
        a, b = int32_pairs()
        with np.errstate(over="ignore"):
            for unit, ref in ((arithmetic_units.add, np.add),
                              (arithmetic_units.subtract, np.subtract),
                              (arithmetic_units.multiply, np.multiply)):
                with self.subTest(unit=unit.__name__):
                    got = unit(a, b)
                    self.assertEqual(got.dtype, np.int32)
                    np.testing.assert_array_equal(got, ref(a, b))

    def test_float_paths_keep_dtype(self):
        for dtype in (np.float32, np.float16):
            a = np.linspace(-3, 3, 7, dtype=dtype)
            b = np.full(7, 0.5, dtype=dtype)
            for unit, ref in ((arithmetic_units.add, np.add),
                              (arithmetic_units.subtract, np.subtract),
                              (arithmetic_units.multiply, np.multiply)):
                with self.subTest(dtype=dtype.__name__, unit=unit.__name__):
                    got = unit(a, b)
                    self.assertEqual(got.dtype, dtype)
                    np.testing.assert_array_equal(got, ref(a, b))

    def test_broadcasting(self):
        a = np.arange(4, dtype=np.int32)[:, None]
        b = np.arange(3, dtype=np.int32)[None, :]
        np.testing.assert_array_equal(arithmetic_units.subtract(a, b), a - b)
        np.testing.assert_array_equal(arithmetic_units.multiply(a, np.int32(-3)), a * -3)

    def test_rejects_mixed_and_unsupported_dtypes(self):
        with self.assertRaises(ValueError):
            arithmetic_units.add(np.int32(1), np.float32(1))
        with self.assertRaises(ValueError):
            arithmetic_units.add(np.array([True]), np.array([False]))


class GatewayTest(unittest.TestCase):
    """Every device through the gateway's Execute and ListDevices RPCs."""

    @classmethod
    def setUpClass(cls):
        # The gateway routes; each device runs in its own process, as in server.serve().
        cls.devices, routes = server.start_devices()
        cls.server = grpc.server(futures.ThreadPoolExecutor(max_workers=8), options=server.CHANNEL_OPTIONS)
        server.add_gateway(cls.server, routes)
        port = cls.server.add_insecure_port("127.0.0.1:0")
        cls.server.start()
        cls.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        cls.stub = unary_sim_pb2_grpc.SimulatorStub(cls.channel)
        cls.seq = {}

    @classmethod
    def tearDownClass(cls):
        cls.channel.close()
        cls.server.stop(None)
        server.stop_devices(cls.devices)

    def execute(self, device, module, *inputs):
        seq = self.seq.get(device, 0)
        self.seq[device] = seq + 1
        response = self.stub.Execute(unary_sim_pb2.ExecuteRequest(
            module=module, device=device, seq=seq,
            inputs=[server.encode(np.asarray(x)) for x in inputs]))
        self.assertEqual((response.device, response.seq), (device, seq))
        outputs = [server.decode(t) for t in response.outputs]
        return outputs[0] if len(outputs) == 1 else outputs

    def assertStatus(self, code, device, module, *inputs):
        with self.assertRaises(grpc.RpcError) as caught:
            self.execute(device, module, *inputs)
        self.assertEqual(caught.exception.code(), code, caught.exception.details())

    # ------------------------------------------------------------ device table
    def test_list_devices_reports_both_families(self):
        devices = self.stub.ListDevices(unary_sim_pb2.ListDevicesRequest()).devices
        got = {d.id: (d.kind, list(d.modules)) for d in devices}
        self.assertEqual(got, EXPECTED_DEVICES)

    # ------------------------------------------------------- arithmetic units
    def test_arithmetic_units_int32(self):
        a, b = int32_pairs()
        with np.errstate(over="ignore"):
            cases = ((5, "jit_add", a + b), (6, "jit_subtract", a - b), (7, "jit_multiply", a * b))
        for device, module, want in cases:
            with self.subTest(module=module):
                got = self.execute(device, module, a, b)
                self.assertEqual(got.dtype, np.int32)
                np.testing.assert_array_equal(got, want)

    def test_arithmetic_units_float(self):
        for dtype in (np.float32, np.float16):
            a = np.linspace(-2, 2, 9, dtype=dtype)
            b = np.asarray(1.25, dtype=dtype)  # 0-d operand broadcasts and keeps its shape
            for device, module, ref in ((5, "jit_add", np.add),
                                        (6, "jit_subtract", np.subtract),
                                        (7, "jit_multiply", np.multiply)):
                with self.subTest(dtype=dtype.__name__, module=module):
                    got = self.execute(device, module, a, b)
                    self.assertEqual(got.dtype, dtype)
                    np.testing.assert_array_equal(got, ref(a, b))

    def test_arithmetic_scalar_stays_scalar(self):
        got = self.execute(5, "jit_add", np.int32(2**31 - 1), np.int32(1))
        self.assertEqual(got.shape, ())
        self.assertEqual(int(got), -(2**31))

    def test_arithmetic_mixed_dtypes_rejected(self):
        self.assertStatus(grpc.StatusCode.INVALID_ARGUMENT, 5, "jit_add",
                          np.int32([1]), np.float32([1]))

    # ------------------------------------------- scalar / vector / trimul units
    def test_scalar_devices(self):
        x = np.arange(4, dtype=np.float32)
        np.testing.assert_array_equal(self.execute(0, "jit_add_one", x), x + 1)
        np.testing.assert_array_equal(self.execute(1, "jit_times_two", x), x * 2)

    def test_vector_unit_batched(self):
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        y = np.ones((3, 4), dtype=np.float32)
        w = np.arange(8, dtype=np.float32).reshape(2, 4)
        np.testing.assert_allclose(self.execute(2, "jit_dot", x, y), (x * y).sum(-1))
        np.testing.assert_allclose(self.execute(2, "jit_matvec", w, x), x @ w.T)
        np.testing.assert_array_equal(self.execute(2, "jit_vec_gt", x, y), x > y)

    def test_trimul(self):
        rng = np.random.default_rng(1)
        a, b = (rng.standard_normal((6, 6, 4), dtype=np.float32) for _ in range(2))
        np.testing.assert_allclose(self.execute(3, "jit_tri_mul", a, b),
                                   np.einsum("ikc,jkc->ijc", a, b), rtol=1e-5, atol=1e-5)

    # -------------------------------------------------- combined hardware run
    def test_alphafold_step_on_arithmetic_and_block_hardware(self):
        """One AlphaFold-style pair update, split across both device families.

        Integer feature arithmetic runs on the ripple subtractor and array multiplier,
        the pair transition on the alphafold device, and the residual connection on
        the ripple adder. The same computation in NumPy is the reference.
        """
        rng = np.random.default_rng(2)
        n_res, c = 12, 16
        residue_index = np.cumsum(rng.integers(1, 3, n_res)).astype(np.int32)  # with gaps
        seq_mask = (rng.random(n_res) > 0.2).astype(np.int32)
        pair = rng.standard_normal((n_res, n_res, c), dtype=np.float32)
        weights = dict(
            input_layer_norm_offset=rng.standard_normal(c, dtype=np.float32) * 0.1,
            input_layer_norm_scale=1 + rng.standard_normal(c, dtype=np.float32) * 0.1,
            transition1_bias=rng.standard_normal(4 * c, dtype=np.float32) * 0.1,
            transition1_weights=rng.standard_normal((c, 4 * c), dtype=np.float32) / np.sqrt(c),
            transition2_bias=rng.standard_normal(c, dtype=np.float32) * 0.1,
            transition2_weights=rng.standard_normal((4 * c, c), dtype=np.float32) / np.sqrt(4 * c),
        )
        # The client sends weights in name order; all tensors on this device are float32.
        operands = [weights[k].astype(np.float32) for k in sorted(weights)]

        # Relative positions (AlphaFold's relpos feature) and the pair mask, on the integer units.
        offset = self.execute(6, "jit_subtract", residue_index[:, None], residue_index[None, :])
        pair_mask = self.execute(7, "jit_multiply", seq_mask[:, None], seq_mask[None, :])
        np.testing.assert_array_equal(offset, residue_index[:, None] - residue_index[None, :])
        np.testing.assert_array_equal(pair_mask, np.outer(seq_mask, seq_mask))

        # Pair transition on the alphafold device, residual add on the ripple adder.
        mask_f = pair_mask.astype(np.float32)
        update = self.execute(4, "jit_transition", *operands, pair, mask_f)
        masked_update = self.execute(7, "jit_multiply", update, mask_f[..., None])
        new_pair = self.execute(5, "jit_add", pair, masked_update)

        want = pair + alphafold_blocks.transition(*operands, pair, mask_f) * mask_f[..., None]
        self.assertEqual(new_pair.shape, (n_res, n_res, c))
        np.testing.assert_allclose(new_pair, want, rtol=1e-5, atol=1e-5)

    def test_alphafold_blocks_shapes(self):
        rng = np.random.default_rng(3)
        n_seq, n_res, c_m, c_z = 3, 5, 8, 4
        f = lambda *s: rng.standard_normal(s, dtype=np.float32)  # noqa: E731
        msa, msa_mask = f(n_seq, n_res, c_m), np.ones((n_seq, n_res), np.float32)
        opm = self.execute(4, "jit_outer_product_mean",
                           np.zeros(c_m, np.float32), np.ones(c_m, np.float32),
                           f(32), f(c_m, 32), f(c_z), f(32, 32, c_z), f(32), f(c_m, 32),
                           msa, msa_mask)
        self.assertEqual(opm.shape, (n_res, n_res, c_z))
        pair, pair_mask = f(n_res, n_res, c_z), np.ones((n_res, n_res), np.float32)
        tri_weights = []
        for name in ("center_layer_norm", "gating_linear", "layer_norm_input", "left_gate",
                     "left_projection", "output_projection", "right_gate", "right_projection"):
            norm = "layer_norm" in name
            tri_weights += [np.zeros(c_z, np.float32) if norm else f(c_z),
                            np.ones(c_z, np.float32) if norm else f(c_z, c_z)]
        for module in ("jit_triangle_multiplication_outgoing", "jit_triangle_multiplication_incoming"):
            with self.subTest(module=module):
                self.assertEqual(self.execute(4, module, *tri_weights, pair, pair_mask).shape,
                                 (n_res, n_res, c_z))

    # ------------------------------------------------------------ error paths
    def test_unknown_device_is_not_found(self):
        self.assertStatus(grpc.StatusCode.NOT_FOUND, 99, "jit_add", np.int32(1), np.int32(1))

    def test_module_on_wrong_device_is_unimplemented(self):
        self.assertStatus(grpc.StatusCode.UNIMPLEMENTED, 5, "jit_multiply",
                          np.int32(1), np.int32(1))
        self.assertStatus(grpc.StatusCode.UNIMPLEMENTED, 4, "jit_add", np.int32(1), np.int32(1))

    def test_wrong_arity_is_invalid_argument(self):
        self.assertStatus(grpc.StatusCode.INVALID_ARGUMENT, 6, "jit_subtract", np.int32([1]))


if __name__ == "__main__":
    unittest.main()
