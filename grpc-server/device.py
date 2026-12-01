"""One simulated device as its own process, behind the gateway (server.py).

    python device.py --id N [--port 0]

Builds only device N's modules (devices.py) and serves the Simulator gRPC service for
them: the gateway forwards each Execute for device N here unchanged, and this process
decodes the operands, runs the module and returns the encoded result. Prints the port
it listens on as its first line of output, then logs every call, with this process's
pid, to logs/device<N>.log.

DEVICE_FAULT_IDS=4,5 (comma-separated ids) makes those devices return zeros instead of
their results: a check that the client really uses what the device computes.
"""
import argparse
import logging
import os
import time
from concurrent import futures

import grpc
import numpy as np

import devices
import unary_sim_pb2 as pb
import unary_sim_pb2_grpc as pb_grpc
from server import MAX_MSG, decode, encode

HERE = os.path.dirname(os.path.abspath(__file__))


class Device(pb_grpc.SimulatorServicer):
    def __init__(self, comp, faulty):
        self.comp, self.faulty = comp, faulty

    def ListDevices(self, request, context):
        c = self.comp
        return pb.ListDevicesResponse(devices=[pb.DeviceInfo(id=c.id, kind=c.kind, modules=sorted(c.modules))])

    def Execute(self, request, context):
        c = self.comp
        if request.device != c.id:
            context.abort(grpc.StatusCode.NOT_FOUND, f"this process is device {c.id}, not {request.device}")
        if request.module not in c.modules:
            context.abort(grpc.StatusCode.UNIMPLEMENTED, f"device {c.id} ({c.kind}) does not implement {request.module}")
        try:
            inputs = [decode(t) for t in request.inputs]
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        c.check_seq(request.seq)
        start = time.perf_counter()
        try:
            outputs = c.run(request.module, inputs)
        except Exception as e:  # wrong arity, dtypes or operand shapes for this module
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{request.module} on device {c.id} rejected its inputs: {e}")
        # compute = the device's own work for this call (for devices 5-7 with ARITH_BACKEND=rtl:
        # the RTL simulation, i.e. vector file + vvp + reading its output), excluding decode/encode
        c.log.info("pid %d device %d seq %d: %s %s compute %.3f ms%s", os.getpid(), c.id, request.seq, request.module,
                   " ".join(f"{x.dtype}{list(x.shape)}" for x in inputs), (time.perf_counter() - start) * 1e3,
                   " FAULT: returning zeros" if self.faulty else "")
        if self.faulty:
            outputs = [np.zeros_like(np.asarray(o)) for o in outputs]
        try:
            encoded = [encode(o) for o in outputs]
        except ValueError as e:  # output dtype the wire format can't carry
            context.abort(grpc.StatusCode.INTERNAL, f"{request.module} on device {c.id}: {e}")
        return pb.ExecuteResponse(outputs=encoded, device=request.device, seq=request.seq)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--id", type=int, required=True)
    p.add_argument("--port", type=int, default=0, help="0 = any free port")
    args = p.parse_args()
    kind, factory = devices.DEVICES[args.id]

    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    log = logging.getLogger(f"device{args.id}")
    handler = logging.FileHandler(os.path.join(HERE, "logs", f"device{args.id}.log"), mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s", "%H:%M:%S"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

    faulty = str(args.id) in os.environ.get("DEVICE_FAULT_IDS", "").split(",")
    comp = devices.Component(args.id, kind, factory(), log)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4),
                         options=[("grpc.max_receive_message_length", MAX_MSG),
                                  ("grpc.max_send_message_length", MAX_MSG)])
    pb_grpc.add_SimulatorServicer_to_server(Device(comp, faulty), server)
    port = server.add_insecure_port(f"127.0.0.1:{args.port}")
    server.start()
    log.info("pid %d: device %d (%s) listening on :%d, modules %s%s", os.getpid(), args.id, kind, port,
             sorted(comp.modules), ", FAULT INJECTION ON" if faulty else "")
    print(port, flush=True)  # the gateway reads this to find the device
    server.wait_for_termination()


if __name__ == "__main__":
    main()
