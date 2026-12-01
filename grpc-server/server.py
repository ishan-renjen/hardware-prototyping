"""Gateway: routes each Execute, as raw bytes, to the device process that owns it."""
import ctypes
import logging
import os
import signal
import subprocess
import sys
from concurrent import futures

import grpc
import numpy as np

import devices
import unary_sim_pb2
import unary_sim_pb2_grpc

log = logging.getLogger("gateway")
HERE = os.path.dirname(os.path.abspath(__file__))

MAX_MSG = -1  # no gRPC size limit
CHANNEL_OPTIONS = [("grpc.max_receive_message_length", MAX_MSG), ("grpc.max_send_message_length", MAX_MSG)]
DTYPES = {"f32": np.float32, "f16": np.float16, "s32": np.int32, "bool": np.bool_}
REV_DTYPES = {np.dtype(v): k for k, v in DTYPES.items()}

def decode(t):
    if t.dtype not in DTYPES:
        raise ValueError(f"unsupported dtype {t.dtype!r}")
    return np.frombuffer(t.data, dtype=DTYPES[t.dtype]).reshape(tuple(t.dims))

def encode(a):
    a = np.asarray(a)  # keeps 0-d shapes
    if a.dtype not in REV_DTYPES:
        raise ValueError(f"unsupported output dtype {a.dtype}")
    return unary_sim_pb2.Tensor(dtype=REV_DTYPES[a.dtype], dims=list(a.shape), data=a.tobytes())

def _die_with_parent():  # device exits with the gateway
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG

def start_devices():
    """Starts every device process. Returns (processes, {id: (raw Execute callable, DeviceInfo)})."""
    procs = {i: subprocess.Popen([sys.executable, os.path.join(HERE, "device.py"), "--id", str(i)],
                                 cwd=HERE, stdout=subprocess.PIPE, text=True,
                                 preexec_fn=_die_with_parent if sys.platform == "linux" else None)
             for i in devices.DEVICES}
    routes = {}
    for i, proc in procs.items():
        port = proc.stdout.readline().strip()  # printed once listening
        if not port:
            stop_devices(procs)
            raise RuntimeError(f"device {i} failed to start (see {HERE}/logs/device{i}.log)")
        channel = grpc.insecure_channel(f"127.0.0.1:{port}", options=CHANNEL_OPTIONS)
        info = unary_sim_pb2_grpc.SimulatorStub(channel).ListDevices(unary_sim_pb2.ListDevicesRequest()).devices[0]
        # raw bytes both ways
        routes[i] = (channel.unary_unary("/simulator.Simulator/Execute"), info)
        log.info("device %d (%s): pid %d on :%s", i, info.kind, proc.pid, port)
    return procs, routes

def stop_devices(procs):
    for proc in procs.values():
        proc.terminate()
    for proc in procs.values():
        proc.wait(timeout=10)

def _varint(buf, i):
    shift = value = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, i
        shift += 7

def route(raw):
    """(module, device, seq) from a serialized ExecuteRequest, skipping the tensors."""
    fields, i = {}, 0
    while i < len(raw):
        key, i = _varint(raw, i)
        if key & 7 == 0:  # varint: device (3), seq (4)
            fields[key >> 3], i = _varint(raw, i)
        elif key & 7 == 2:  # length-delimited: module (1), inputs (2)
            n, i = _varint(raw, i)
            if key >> 3 == 1:
                fields[1] = bytes(raw[i:i + n]).decode()
            i += n
        else:
            raise ValueError(f"unexpected wire type {key & 7}")
    device = fields.get(3, 0)
    return fields.get(1, ""), device - (1 << 64) if device >= 1 << 63 else device, fields.get(4, 0)

def add_gateway(grpc_server, routes):
    """Registers the routing Simulator service."""
    def list_devices(request, context):
        return unary_sim_pb2.ListDevicesResponse(devices=[info for _, info in routes.values()])

    def execute(raw, context):  # raw serialized ExecuteRequest
        try:
            module, device, seq = route(raw)
        except (ValueError, IndexError, UnicodeDecodeError) as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"malformed ExecuteRequest: {e}")
        if device not in routes:
            context.abort(grpc.StatusCode.NOT_FOUND, f"no device {device}")
        forward, info = routes[device]
        if module not in info.modules:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, f"device {info.id} ({info.kind}) does not implement {module}")
        log.debug("device %d seq %d: %s -> device process", device, seq, module)
        try:
            return forward(raw)  # device decodes, computes, encodes
        except grpc.RpcError as e:
            context.abort(e.code(), e.details())

    grpc_server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("simulator.Simulator", {
        "Execute": grpc.unary_unary_rpc_method_handler(execute),
        "ListDevices": grpc.unary_unary_rpc_method_handler(
            list_devices, request_deserializer=unary_sim_pb2.ListDevicesRequest.FromString,
            response_serializer=unary_sim_pb2.ListDevicesResponse.SerializeToString),
    }),))

def serve(port=50051):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # run cleanup on SIGTERM
    procs, routes = start_devices()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8), options=CHANNEL_OPTIONS)
    add_gateway(server, routes)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    log.info("gateway listening on :%d with %d device(s), each in its own process", port, len(routes))
    try:
        server.wait_for_termination()
    finally:
        server.stop(None)
        stop_devices(procs)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    serve()
