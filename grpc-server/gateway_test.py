"""Gateway + device processes over real gRPC; run: python -m unittest discover -s grpc-server -p gateway_test.py"""
import os
import sys
import unittest
from concurrent import futures

import grpc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import server  # noqa: E402
import unary_sim_pb2  # noqa: E402
import unary_sim_pb2_grpc  # noqa: E402

INT32_EDGES = np.array(
    [0, 1, -1, 2, -2, 7, 255, 65535, -65536, 2**31 - 1, -(2**31), 2**30, -(2**30) - 1],
    dtype=np.int32)

EXPECTED_DEVICES = {
    4: ("alphafold", ["jit_outer_product_mean", "jit_transition",
                      "jit_triangle_multiplication_incoming",
                      "jit_triangle_multiplication_outgoing"]),
    5: ("ripple_adder", ["jit_add"]),
    6: ("ripple_subtractor", ["jit_subtract"]),
    7: ("array_multiplier", ["jit_multiply"]),
}


def int32_pairs():
    """Every pair of edge values plus random words."""
    a, b = np.meshgrid(INT32_EDGES, INT32_EDGES, indexing="ij")
    rng = np.random.default_rng(0)
    ra = rng.integers(-(2**31), 2**31, size=256, dtype=np.int64).astype(np.int32)
    rb = rng.integers(-(2**31), 2**31, size=256, dtype=np.int64).astype(np.int32)
    return np.concatenate([a.ravel(), ra]), np.concatenate([b.ravel(), rb])


class GatewayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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

    def test_list_devices(self):
        devices = self.stub.ListDevices(unary_sim_pb2.ListDevicesRequest()).devices
        self.assertEqual({d.id: (d.kind, list(d.modules)) for d in devices}, EXPECTED_DEVICES)

    def test_arithmetic_units_int32(self):
        a, b = int32_pairs()
        with np.errstate(over="ignore"):
            cases = ((5, "jit_add", a + b), (6, "jit_subtract", a - b), (7, "jit_multiply", a * b))
        for device, module, want in cases:
            with self.subTest(module=module):
                got = self.execute(device, module, a, b)
                self.assertEqual(got.dtype, np.int32)
                np.testing.assert_array_equal(got, want)

    def test_arithmetic_scalar_stays_scalar(self):
        got = self.execute(5, "jit_add", np.int32(2**31 - 1), np.int32(1))
        self.assertEqual(got.shape, ())
        self.assertEqual(int(got), -(2**31))

    def test_arithmetic_broadcasting(self):
        idx = np.arange(5, dtype=np.int32)
        np.testing.assert_array_equal(self.execute(6, "jit_subtract", idx[:, None], idx[None, :]),
                                      idx[:, None] - idx[None, :])

    def test_arithmetic_non_int32_rejected(self):
        self.assertStatus(grpc.StatusCode.INVALID_ARGUMENT, 5, "jit_add", np.int32([1]), np.float32([1]))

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

    def test_unknown_device_is_not_found(self):
        self.assertStatus(grpc.StatusCode.NOT_FOUND, 99, "jit_add", np.int32(1), np.int32(1))

    def test_module_on_wrong_device_is_unimplemented(self):
        self.assertStatus(grpc.StatusCode.UNIMPLEMENTED, 5, "jit_multiply", np.int32(1), np.int32(1))
        self.assertStatus(grpc.StatusCode.UNIMPLEMENTED, 4, "jit_add", np.int32(1), np.int32(1))

    def test_wrong_arity_is_invalid_argument(self):
        self.assertStatus(grpc.StatusCode.INVALID_ARGUMENT, 6, "jit_subtract", np.int32([1]))


if __name__ == "__main__":
    unittest.main()
