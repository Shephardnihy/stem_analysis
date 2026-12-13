"""Runs one registered operation on an ``SIState``: maps the function over the other axes in chunks,
checks that the step makes sense for the data, and updates the axis calibration."""
import numpy as np

from .registry import OPS
from .state import SIState

CHUNK_BYTES = 64e6          # target size of one block handed to an operation


class Cancelled(Exception):
    """Raised between chunks when the pipeline has been changed and this run is obsolete."""


def _prod(t):
    return int(np.prod(t, dtype=np.int64)) if len(t) else 1


def _blocks(src, lead_ndim, make_dest, run, alive):
    """Apply ``run(block)`` to src[lead...] in chunks; ``block`` has shape (m, *unit). Returns dest.

    Chunks are slices along the last leading axis (no fancy indexing, so large arrays are never copied)."""
    lead = src.shape[:lead_ndim]
    per = max(1, _prod(src.shape[lead_ndim:]))
    step = max(1, int(CHUNK_BYTES // (4 * per)))
    dest = None
    for prefix in np.ndindex(*lead[:-1]):
        for c0 in range(0, lead[-1], step):
            if alive is not None and not alive():
                raise Cancelled()
            sl = prefix + (slice(c0, min(lead[-1], c0 + step)),)
            blk = np.asarray(src[sl], dtype=np.float32)        # (m, *unit)
            r = np.asarray(run(blk), dtype=np.float32)
            if r.ndim < 1 or r.shape[0] != blk.shape[0]:
                raise ValueError(f"operation must return one result per input item (got shape {r.shape} for {blk.shape[0]} items)")
            if dest is None:
                dest = make_dest(r.shape[1:])
            dest[sl] = r
    return dest


def _runner(op, params, state, batch=None):
    fn = op["fn"]
    kw = dict(params)
    if op["wants_state"]:
        kw["state"] = state
    batch = op["batch"] if batch is None else batch
    if batch:
        return lambda blk: fn(blk, **kw)
    return lambda blk: np.stack([np.asarray(fn(b, **kw), dtype=np.float32) for b in blk])


def _calibrate(op, params, axes, shape_in, shape_out):
    if op["calib"] is None:
        return axes
    new = op["calib"](params, [dict(a) for a in axes], tuple(shape_in), tuple(shape_out))
    return [{**a, **n} for a, n in zip(axes, new)]


def apply_step(op, state, params, alive=None):
    """op: an ``OPS[name]`` entry. Returns a new SIState (the input is never modified)."""
    scope, d, S = op["scope"], state.data, state.data.shape[3:]
    T, ny, nx = d.shape[:3]
    run = _runner(op, params, state)

    if scope == "nav":
        src = np.moveaxis(d, (1, 2), (-2, -1))                           # view (T, *S, ny, nx)
        nlead = src.ndim - 2
        holder = {}

        def make_dest(unit):
            out = np.empty((T, unit[0], unit[1]) + tuple(S), np.float32)
            holder["out"] = out
            return np.moveaxis(out, (1, 2), (-2, -1))
        _blocks(src, nlead, make_dest, run, alive)
        out = holder["out"]
        ya, xa = _calibrate(op, params, [state.axes["y"], state.axes["x"]], (ny, nx), out.shape[1:3])
        return state.replace(out, y=ya, x=xa)

    if scope in ("sig", "reduce", "full") and state.n_sig == 0:
        raise ValueError("this step needs signal axes (spectra or diffraction patterns), but the data is an image stack")

    if scope in ("sig", "reduce"):
        holder = {}
        nS = len(S)

        def make_dest(unit):
            holder["out"] = np.empty((T, ny, nx) + (tuple(unit) if scope == "sig" else ()), np.float32)
            return holder["out"]
        if scope == "reduce":
            def run_r(blk):
                r = np.asarray(run(blk), np.float32)
                return r.reshape(len(blk))
            _blocks(d, 3, make_dest, run_r, alive)
            return SIState(holder["out"], {k: v for k, v in state.axes.items() if k != "sig"})
        _blocks(d, 3, make_dest, run, alive)
        out = holder["out"]
        if out.ndim - 3 != nS:
            raise ValueError(f"a 'sig' operation must keep {nS} signal axes, got {out.ndim - 3}")
        sig = _calibrate(op, params, state.axes["sig"], S, out.shape[3:])
        return state.replace(out, sig=sig)

    if scope == "full":
        mat = np.asarray(d.reshape(T * ny * nx, -1), dtype=np.float32)
        r = np.asarray(op["fn"](mat, **({**params, "state": state} if op["wants_state"] else params)), np.float32)
        if r.ndim != 2 or r.shape[0] != mat.shape[0]:
            raise ValueError(f"a 'full' operation must return a (rows, columns) matrix with {mat.shape[0]} rows")
        if r.shape[1] == mat.shape[1]:
            return state.replace(r.reshape(d.shape))
        return SIState(r.reshape(T, ny, nx, r.shape[1]), {**{k: v for k, v in state.axes.items() if k != "sig"}})

    if scope == "dataset":
        out = op["fn"](state, **params)
        if not isinstance(out, SIState):
            raise ValueError("a 'dataset' operation must return an SIState")
        return out
    raise ValueError(f"unknown scope {scope!r}")


def run_steps(state, steps, alive=None, on_step=None):
    """Run a list of ``{"op", "params", "enabled"}`` steps; returns the final state."""
    for k, s in enumerate(steps):
        if not s.get("enabled", True):
            continue
        state = apply_step(OPS[s["op"]], state, s.get("params") or {}, alive)
        if on_step:
            on_step(k, state)
    return state


def run_pipeline(data, steps, intermediates=False):
    """Run pipeline steps on an array / SIState, exactly as the viewer does.

    data: ``SIState`` or an array of shape (ny, nx), (T, ny, nx) or (T, ny, nx, *signal).
    steps: list of ``{"op", "params", "enabled"?}`` (e.g. from ``io.load_pipeline``).
    Returns the final ``SIState`` (``.data``, ``.axes``); with ``intermediates=True`` also the list of
    the state after every enabled step.
    """
    if not isinstance(data, SIState):
        data = np.asarray(data)
        data = SIState(data[None] if data.ndim == 2 else data)
    states = []
    for s in steps:
        if not s.get("enabled", True):
            continue
        if s["op"] not in OPS:
            raise ValueError(f"Unknown operation {s['op']!r}")
        data = apply_step(OPS[s["op"]], data, s.get("params") or {})
        states.append(data)
    return (data, states) if intermediates else data


def load_ops(*paths):
    """Import Python files that register operations with ``@operation`` (used by ``--ops``)."""
    import importlib.util
    import os
    for p in paths:
        p = os.path.abspath(os.path.expanduser(str(p)))
        spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(p))[0] + "_ops", p)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load operations from {p}")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
