"""Runs matched Haiku modules on a prototype device; weights go first, by full Haiku name."""

import contextlib
import threading

import haiku as hk
import jax
import numpy as np
from haiku._src import base as hk_base

from offload import offload

_OPERAND = object()  # placeholder for an argument that travels to the device


def _has_arrays(value):
    return any(isinstance(leaf, (jax.Array, np.ndarray)) for leaf in jax.tree.leaves(value))


@contextlib.contextmanager
def _without_custom_getters():
    """Suspends outer hk.custom_getters (e.g. layer_stack slicing) around the private transform."""
    stack = hk_base.param_getter_stack
    suspended = []
    while stack:
        suspended.append(stack.pop())
    try:
        yield
    finally:
        for getter in reversed(suspended):
            stack.push(getter)


def _nest(flat):
    nested = {}
    for full_name, value in flat.items():
        module_name, name = full_name.rsplit("/", 1)
        nested.setdefault(module_name, {})[name] = value
    return nested


def offload_haiku_modules(match, **offload_kwargs):
    """Context manager: match(context) returns the device program name, or None."""
    wrappers = {}
    reentry = threading.local()  # set while the module runs on behalf of the pure function

    def interceptor(next_fun, args, kwargs, context):
        program = None if getattr(reentry, "active", False) else match(context)
        if program is None:
            return next_fun(*args, **kwargs)

        # operands vs static values
        operands = []
        arg_slots = [_OPERAND if _has_arrays(a) else a for a in args]
        kwarg_slots = {k: _OPERAND if _has_arrays(v) else v for k, v in kwargs.items()}
        operands.extend(a for a in args if _has_arrays(a))
        operands.extend(v for v in kwargs.values() if _has_arrays(v))

        # trace once to record which params the call reads
        read = {}

        def record(next_getter, value, getter_context):
            read[getter_context.full_name] = getter_context
            return next_getter(value)

        with hk.custom_getter(record):
            next_fun(*args, **kwargs)

        # re-read params as the module sees them
        frame_params = hk_base.current_frame().params
        seen = {}
        for full_name, getter_context in read.items():
            bundle_name, name = full_name.rsplit("/", 1)
            value = frame_params[bundle_name][name]
            if hk_base.param_getter_stack:
                value = hk_base.run_getters(hk_base.param_getter_stack, getter_context, value)
            seen[full_name] = value

        def pure(params, *inputs):
            # call through the module so param names match
            def call(*a):
                a = iter(a)
                call_args = [next(a) if slot is _OPERAND else slot for slot in arg_slots]
                call_kwargs = {k: next(a) if slot is _OPERAND else slot for k, slot in kwarg_slots.items()}
                reentry.active = True
                try:
                    return getattr(context.module, context.method_name)(*call_args, **call_kwargs)
                finally:
                    reentry.active = False

            with _without_custom_getters():
                return hk.without_apply_rng(hk.transform(call)).apply(_nest(params), *inputs)

        static = repr(["array" if slot is _OPERAND else slot for slot in arg_slots]) + repr(
            {k: "array" if slot is _OPERAND else slot for k, slot in kwarg_slots.items()})
        key = (program, context.module.module_name, context.method_name, static)
        if key not in wrappers:
            wrappers[key] = offload(program=program, **offload_kwargs)(pure)
        return wrappers[key](seen, *operands)

    return hk.intercept_methods(interceptor)
