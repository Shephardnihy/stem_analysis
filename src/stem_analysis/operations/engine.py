"""Runs one registered operation on an ``SIState``: maps the function over the other axes in chunks,
checks that the step makes sense for the data, and updates the axis calibration."""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .registry import OPS
from .state import SIState

CHUNK_BYTES = 64e6          # target size of one block handed to an operation
MIN_PARALLEL_SECONDS = 0.6  # estimated serial time below which the worker pool is not worth its overhead
_POOL_LOCK = threading.Lock()
_POOL = {"n": 0, "ex": None}


def default_workers():
    """Worker threads for mapped runs: ``STEM_ANALYSIS_WORKERS`` if set, else the core count (at most 8)."""
    try:
        n = int(os.environ.get("STEM_ANALYSIS_WORKERS", ""))
    except ValueError:
        n = min(8, os.cpu_count() or 1)
    return max(1, n)


WORKERS = default_workers()


def set_workers(n):
    """Set the number of worker threads for mapped runs (1 = serial)."""
    global WORKERS
    WORKERS = max(1, int(n))


def _pool():
    with _POOL_LOCK:
        if _POOL["ex"] is None or _POOL["n"] != WORKERS:
            if _POOL["ex"] is not None:
                _POOL["ex"].shutdown(wait=False)
            _POOL["ex"], _POOL["n"] = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="stem-op"), WORKERS
        return _POOL["ex"]


class Cancelled(Exception):
    """Raised between chunks when the pipeline has been changed and this run is obsolete."""


def _prod(t):
    return int(np.prod(t, dtype=np.int64)) if len(t) else 1


def _blocks(src, lead_ndim, make_dest, run, alive):
    """Apply ``run(block)`` to src[lead...] in chunks; ``block`` has shape (m, *unit). Returns dest.

    Chunks are slices along the last leading axis (no fancy indexing, so large arrays are never copied). The first
    chunk runs alone (it fixes the output shape and surfaces errors early); the others run on the worker pool when
    there is more than one worker, more than one chunk left, and the estimated serial time is long enough to pay for it. Every chunk writes its own slice of ``dest``."""
    lead = src.shape[:lead_ndim]
    per = max(1, _prod(src.shape[lead_ndim:]))
    step = max(1, int(CHUNK_BYTES // (4 * per * max(1, WORKERS))))        # smaller chunks: WORKERS of them are in flight
    slices = [prefix + (slice(c0, min(lead[-1], c0 + step)),)
              for prefix in np.ndindex(*lead[:-1]) for c0 in range(0, lead[-1], step)]
    box = {}

    def one(sl):
        if alive is not None and not alive():
            raise Cancelled()
        blk = np.asarray(src[sl], dtype=np.float32)        # (m, *unit)
        r = np.asarray(run(blk), dtype=np.float32)
        if r.ndim < 1 or r.shape[0] != blk.shape[0]:
            raise ValueError(f"operation must return one result per input item (got shape {r.shape} for {blk.shape[0]} items)")
        if "dest" not in box:
            box["dest"] = make_dest(r.shape[1:])
        box["dest"][sl] = r
        return r.shape[1:]

    if not slices:
        return None
    t0 = time.perf_counter()
    unit = one(slices[0])
    rest = slices[1:]
    est = (time.perf_counter() - t0) * len(rest)          # the first chunk times the rest: cheap steps stay serial
    if WORKERS <= 1 or len(rest) < 2 or est < MIN_PARALLEL_SECONDS:
        for sl in rest:
            _check_unit(one(sl), unit)
        return box["dest"]
    futs = [_pool().submit(one, sl) for sl in rest]
    try:
        for f in futs:
            _check_unit(f.result(), unit)
    except BaseException:
        for f in futs:
            f.cancel()
        raise
    return box["dest"]


def _check_unit(got, want):
    if tuple(got) != tuple(want):
        raise ValueError(f"operation returned shape {tuple(got)} for one unit but {tuple(want)} for another; "
                         "the output shape must be the same for every unit")


def _runner(op, params, state, batch=None):
    fn = op["fn"]
    kw = dict(params)
    if op["wants_state"]:
        kw["state"] = state
    batch = op["batch"] if batch is None else batch
    if batch:
        return lambda blk: fn(blk, **kw)

    def per_unit(blk):
        outs = [np.asarray(fn(b, **kw), dtype=np.float32) for b in blk]
        if any(o.shape != outs[0].shape for o in outs[1:]):
            raise ValueError("operation returned different output shapes for different units; "
                             "the output shape must be the same for every unit")
        return np.stack(outs)
    return per_unit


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
