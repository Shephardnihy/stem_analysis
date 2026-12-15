"""Registry of analysis operations (steps usable in the viewer's Analysis panel and in scripts).

Register your own step with::

    from stem_analysis.operations import operation

    @operation("My filter", category="Custom", scope="nav", sigma=(0, 20))
    def my_filter(img, sigma: float = 1.0):          # ONE 2-D image in, one out; the framework loops over the rest
        ...
        return out

The data is a whole spectrum image ``(T, ny, nx, *signal)`` (``*signal`` has 0, 1 or 2 axes). ``scope`` says
what ONE call of your function acts on (one image, one spectrum / pattern); the framework loops over everything
else, in chunks, and runs the chunks on a pool of worker threads when a step is mapped over a big dataset.
Write the single-unit version:

=========  ==============================  ==========================  ====================================
scope      fn gets                         returns                     use
=========  ==============================  ==========================  ====================================
nav        one 2-D image ``(ny, nx)``      one 2-D image               real-space ops: blur, bin, crop, FFT,
                                                                       rotate, regional average ...
sig        one spectrum / pattern          one spectrum / pattern      per-spectrum / per-pattern ops
           ``(*signal)``                   ``(*signal2)``
reduce     one spectrum / pattern          a number -> image stack     virtual detector, energy window
full       matrix ``(T*ny*nx, prod(S))``   same-shape matrix            PCA / NMF denoise
dataset    an ``SIState``                  an ``SIState``              anything else
=========  ==============================  ==========================  ====================================

A function must be pure (result depends only on its input and parameters) and return the same output shape for every
unit, because units may run on several threads. Add ``state`` to your signature to get the ``SIState`` (e.g. ``state.center()``). Keyword ranges like
``sigma=(0, 20)`` set the min/max of that parameter's input. ``calib`` updates axis calibration.
"""
import inspect
import typing

OPS = {}  # name -> dict(fn, category, scope, batch, calib, halo, wants_state, params); batch = internal fast path


def _param_schema(fn, limits):
    out = []
    for name, p in list(inspect.signature(fn).parameters.items())[1:]:
        if name == "state":      # injected by the engine, not a user parameter
            continue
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


SCOPES = ("nav", "sig", "reduce", "full", "dataset")
_BATCH_DEFAULT = {"nav": False, "sig": False, "reduce": False, "full": True, "dataset": True}


def operation(name=None, category="Other", *, scope, calib=None, halo=None, _vectorized=None, **limits):
    """Register an analysis step. See the module docstring for the scopes.

    scope      nav | sig | reduce | full | dataset (required)
    calib      None | callable(params, axes, shape_in, shape_out) -> axes  - how the acted axes' calibration changes
    halo       nav ops: real-space pixels read beyond each output pixel, an int or ``callable(**params) -> int``.
               Declaring it lets the viewer preview the step on a patch around the probe. ``sig`` / ``reduce`` are
               per probe position (halo 0); a ``nav`` op without ``halo`` is global.

    ``_vectorized`` is internal: the built-in spectrum / detector operations use it to receive a block of units
    ``(N, *unit)`` for speed. Operations you write are always per unit.
    """
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; use one of {SCOPES}")

    def deco(fn):
        n = name or fn.__name__.replace("_", " ").capitalize()
        OPS[n] = dict(fn=fn, category=category, scope=scope, batch=(_vectorized if _vectorized is not None else _BATCH_DEFAULT[scope]),
                      calib=calib, halo=halo, wants_state="state" in inspect.signature(fn).parameters,
                      params=_param_schema(fn, limits))
        return fn
    return deco


def op_halo(op, params):
    """Real-space pixels the step reads beyond each output pixel, or None if it needs the whole dataset."""
    if op["scope"] in ("sig", "reduce"):
        return 0
    h = op.get("halo")
    if op["scope"] == "nav" and h is not None:
        return int(h(**params) if callable(h) else h)
    return None


def ops_schema():
    return [{"name": n, "category": o["category"], "scope": o["scope"], "local": o["scope"] in ("sig", "reduce") or (o["scope"] == "nav" and o["halo"] is not None),
             "params": o["params"]} for n, o in OPS.items()]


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
