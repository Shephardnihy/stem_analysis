"""Operation registry and background pipeline runner for the viewer.

Register your own step with::

    from stem_analysis.viewer import operation

    @operation("My filter", category="Custom", per_frame=True, sigma=(0, 20))
    def my_filter(img, sigma: float = 1.0):
        ...
        return out

``fn(data, **params)`` gets a float32 array — the whole ``(frames, ny, nx)`` stack, or one
``(ny, nx)`` frame when ``per_frame=True`` — and returns an array of the same kind.
Keyword ranges like ``sigma=(0, 20)`` set the min/max of that parameter's input.
"""
import copy
import inspect
import threading
import typing
from concurrent.futures import ThreadPoolExecutor

import numpy as np

OPS = {}  # name -> dict(fn, category, per_frame, params)


def _param_schema(fn, limits):
    out = []
    for name, p in list(inspect.signature(fn).parameters.items())[1:]:
        ann, default = p.annotation, p.default
        if ann is inspect.Parameter.empty:
            ann = type(default) if default is not inspect.Parameter.empty else float
        spec = {"name": name, "default": None if default is inspect.Parameter.empty else default}
        if typing.get_origin(ann) is typing.Literal:
            spec.update(type="choice", choices=list(typing.get_args(ann)))
        elif ann is bool:
            spec["type"] = "bool"
        elif ann is int:
            spec["type"] = "int"
        elif ann is float:
            spec["type"] = "float"
        else:
            spec["type"] = "str"
        if name in limits:
            spec["min"], spec["max"] = limits[name]
        if spec["default"] is None and spec["type"] in ("int", "float"):
            spec["default"] = 0
        out.append(spec)
    return out


def operation(name=None, category="Other", per_frame=False, **limits):
    def deco(fn):
        n = name or fn.__name__.replace("_", " ").capitalize()
        OPS[n] = dict(fn=fn, category=category, per_frame=per_frame, params=_param_schema(fn, limits))
        return fn
    return deco


def ops_schema():
    return [{"name": n, "category": o["category"], "params": o["params"]} for n, o in OPS.items()]


def _coerce(spec, v):
    t = spec["type"]
    if v is None or v == "":
        v = spec["default"]
    if t == "int":
        return int(float(v))
    if t == "float":
        return float(v)
    if t == "bool":
        return bool(v)
    if t == "choice":
        if v not in spec["choices"]:
            raise ValueError(f"{spec['name']} must be one of {spec['choices']}")
        return v
    return str(v)


class Dataset:
    """One loaded stack plus its analysis pipeline. Runs steps in a background thread."""

    _pool = ThreadPoolExecutor(max_workers=1)

    def __init__(self, i, name, frames, meta, source=None):
        self.id, self.name, self.meta = i, name, meta
        self.source = source or {}   # path, raw (native dtype), axes, metadata, original_metadata
        self.original = np.ascontiguousarray(frames, dtype=np.float32)
        self.result = self.original
        self.steps = []          # last submitted steps (dicts: op, params, enabled)
        self.cache = []          # cache[k] = output array of step k (None if not computed)
        self.status = []         # per step: {"state": pending|running|done|error|skipped, "message": str}
        self.version = 0
        self.running = False
        self._gen = 0
        self._lock = threading.Lock()
        self._info = self._make_info(self.original)

    def set_calibration(self, scale, units):
        sc = [float(x) for x in scale]
        if len(sc) != 2 or any(not (x > 0) for x in sc):
            raise ValueError("pixel sizes must be positive numbers")
        self.meta = {**self.meta, "scale": sc, "units": [str(u) for u in units]}
        self._info = self._make_info(self.result)
        self.version += 1
        return self._info

    def export(self, path, intermediates=()):
        """Save original + pipeline + chosen intermediate steps + result to one HDF5 file."""
        from ..io.writers import save_result
        with self._lock:
            if self.running:
                raise RuntimeError("pipeline is still running; wait for it to finish")
            bad = [k for k, st in enumerate(self.status) if st["state"] == "error"]
            if bad:
                raise RuntimeError(f"step {bad[0] + 1} failed; fix it before exporting")
            steps, cache, result = list(self.steps), list(self.cache), self.result
        if intermediates == "all":
            intermediates = [k for k, c in enumerate(cache) if c is not None]
        inter = {}
        for k in intermediates:
            k = int(k)
            if not (0 <= k < len(steps)) or cache[k] is None:
                raise ValueError(f"step {k + 1} has no result to save (disabled or not computed)")
            inter[k] = np.squeeze(cache[k], 0) if cache[k].shape[0] == 1 else cache[k]
        raw = self.source.get("raw", self.original)
        res = np.squeeze(result, 0) if result.shape[0] == 1 else result
        calib = {"scale": self.meta["scale"], "units": self.meta["units"]}
        return save_result(path, raw.squeeze() if raw.shape[0] == 1 else raw, res,
                           pipeline=steps, intermediates=inter, calibration=calib,
                           source=self.source.get("path") or self.name,
                           metadata=self.source.get("metadata"),
                           original_metadata=self.source.get("original_metadata"),
                           axes=self.source.get("axes"))

    # -- info ---------------------------------------------------------------
    def _make_info(self, arr):
        f, ny, nx = arr.shape
        return {**self.meta, "id": self.id, "name": self.name, "frames": f, "ny": ny, "nx": nx,
                "shape": [f, ny, nx] if f > 1 else [ny, nx],
                "min": float(arr.min()), "max": float(arr.max())}

    def info(self):
        return self._info

    def original_info(self):
        return self._make_info(self.original)

    def status_json(self):
        return {"version": self.version, "running": self.running, "steps": self.status, "info": self._info}

    # -- pipeline -----------------------------------------------------------
    def set_pipeline(self, steps):
        """Validate/normalise steps, find the first changed one, and start a background run."""
        clean = []
        for s in steps:
            op = OPS.get(s.get("op"))
            if op is None:
                raise ValueError(f"Unknown operation '{s.get('op')}'")
            params = {sp["name"]: _coerce(sp, (s.get("params") or {}).get(sp["name"])) for sp in op["params"]}
            clean.append({"op": s["op"], "params": params, "enabled": bool(s.get("enabled", True))})
        with self._lock:
            first = 0
            while first < min(len(clean), len(self.steps)) and clean[first] == self.steps[first]:
                first += 1
            self.steps = clean
            self.cache = self.cache[:first] + [None] * (len(clean) - first)
            self.status = (self.status[:first] +
                           [{"state": "pending", "message": ""} for _ in range(len(clean) - first)])
            self._gen += 1
            gen, steps = self._gen, copy.deepcopy(clean)
            self.running = True
            self.version += 1
        self._pool.submit(self._run, gen, steps, first)

    def _run(self, gen, steps, first):
        def alive():
            return gen == self._gen

        # starting data = output of the last enabled cached step before `first`
        data = self.original
        for k in range(first - 1, -1, -1):
            if steps[k]["enabled"] and self.cache[k] is not None:
                data = self.cache[k]
                break
        last_ok = data
        for k in range(first, len(steps)):
            if not alive():
                return
            s = steps[k]
            if not s["enabled"]:
                self.cache[k] = None
                self.status[k] = {"state": "skipped", "message": ""}
                continue
            self.status[k] = {"state": "running", "message": ""}
            self.version += 1
            try:
                op = OPS[s["op"]]
                if op["per_frame"]:
                    out = []
                    for fr in data:
                        if not alive():
                            return
                        out.append(np.asarray(op["fn"](fr, **s["params"]), dtype=np.float32))
                    out = np.stack(out)
                else:
                    out = np.asarray(op["fn"](data, **s["params"]), dtype=np.float32)
                if out.ndim == 2:
                    out = out[None]
                if out.ndim != 3 or out.size == 0:
                    raise ValueError(f"result must be a non-empty 2-D or 3-D array, got shape {out.shape}")
            except Exception as e:  # leave later steps pending, show last good data
                if not alive():
                    return
                self.status[k] = {"state": "error", "message": f"{type(e).__name__}: {e}"}
                break
            if not alive():
                return
            self.cache[k] = data = out
            last_ok = out
            self.status[k] = {"state": "done", "message": ""}
        if not alive():
            return
        try:
            self.result = np.ascontiguousarray(last_ok)
            self._info = self._make_info(self.result)
        finally:
            self.running = False
            self.version += 1

    def frame(self, n, stage="result"):
        arr = self.original if stage == "original" else self.result
        return np.ascontiguousarray(arr[min(n, arr.shape[0] - 1)], dtype="<f4")


# --------------------------------------------------------------------------- built-ins
from scipy import ndimage as _ndi  # noqa: E402


@operation("Gaussian blur", category="Filter", per_frame=True, sigma=(0, 50))
def gaussian_blur(img, sigma: float = 1.0):
    return _ndi.gaussian_filter(img, sigma)


@operation("Median filter", category="Filter", per_frame=True, size=(1, 25))
def median_filter(img, size: int = 3):
    return _ndi.median_filter(img, size=size)


@operation("Normalize", category="Intensity", per_frame=True)
def normalize(img, mode: typing.Literal["min-max", "z-score", "sum"] = "min-max"):
    if mode == "z-score":
        return (img - img.mean()) / (img.std() or 1)
    if mode == "sum":
        return img / (img.sum() or 1)
    return (img - img.min()) / ((img.max() - img.min()) or 1)


@operation("Log", category="Intensity", per_frame=True)
def log_scale(img, offset: float = 1.0):
    return np.log(np.clip(img - img.min(), 0, None) + offset)


@operation("Subtract background", category="Intensity", per_frame=True, sigma=(1, 500))
def subtract_background(img, sigma: float = 30.0):
    return img - _ndi.gaussian_filter(img, sigma)


@operation("FFT magnitude", category="Transform", per_frame=True)
def fft_magnitude(img, log: bool = True):
    f = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean())))
    return np.log1p(f) if log else f


@operation("Crop", category="Geometry", x0=(0, 1e5), x1=(0, 1e5), y0=(0, 1e5), y1=(0, 1e5))
def crop(data, x0: int = 0, x1: int = 0, y0: int = 0, y1: int = 0):
    """x1/y1 = 0 means 'to the edge'."""
    ny, nx = data.shape[-2:]
    return data[:, y0:(y1 or ny), x0:(x1 or nx)]


@operation("Bin", category="Geometry", factor=(1, 32))
def bin_image(data, factor: int = 2):
    f, ny, nx = data.shape
    ny, nx = ny // factor * factor, nx // factor * factor
    return data[:, :ny, :nx].reshape(f, ny // factor, factor, nx // factor, factor).mean(axis=(2, 4))


@operation("Rotate", category="Geometry", per_frame=True, angle=(-180, 180))
def rotate(img, angle: float = 0.0, reshape: bool = False):
    return _ndi.rotate(img, angle, reshape=reshape, order=1)


@operation("Frame average", category="Stack")
def frame_average(data, first: int = 0, last: int = 0):
    """last = 0 means 'to the end'."""
    return data[first:(last or None)].mean(axis=0, keepdims=True)
