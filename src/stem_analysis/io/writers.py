"""Saving analysis results (HDF5) and reusable pipelines (JSON).

Export layout (one ``.h5`` per export)::

    /                       attrs: format, version, created, source_path, source_name
    /original/data          the loaded data (native dtype)
    /original               attrs: scale, units, axes_json, metadata_json, original_metadata_json
    /pipeline               attrs: steps_json; one subgroup per step "00_<op>" with params as attrs
    /intermediate/00_<op>   only the steps chosen for saving
    /result/data            attrs: scale, units

The raw source file is NOT embedded; its metadata is stored instead.
"""
import datetime
import json
import os
import re

import numpy as np

EXPORT_FORMAT = "stem_analysis.export"
PIPELINE_FORMAT = "stem_analysis.pipeline"
VERSION = 1


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 10000 else f"<array shape={o.shape} dtype={o.dtype}>"
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)  # anything exotic in vendor metadata


def _dumps(o):
    return json.dumps(_jsonable(o), ensure_ascii=False)


def _step_name(k, step):
    return f"{k:02d}_" + re.sub(r"[^A-Za-z0-9]+", "_", step["op"]).strip("_")


def _calib_attrs(group, calibration):
    if calibration:
        group.attrs["scale"] = np.asarray(calibration.get("scale", [1.0, 1.0]), dtype=float)
        group.attrs["units"] = [str(u) for u in calibration.get("units", ["", ""])]


def _write_data(group, name, arr):
    arr = np.asarray(arr)
    kw = {"compression": "gzip", "compression_opts": 4} if arr.size > 1024 else {}
    return group.create_dataset(name, data=arr, **kw)


def save_result(path, original, result, *, pipeline=None, intermediates=None, calibration=None,
                result_calibration=None, source=None, metadata=None, original_metadata=None, axes=None):
    """Write one HDF5 export.

    original, result : ndarray
    pipeline         : list of {"op", "params", "enabled"} steps (or None)
    intermediates    : {step_index: ndarray} for the steps to keep (or None)
    calibration      : {"scale": [sy, sx], "units": [uy, ux]} of the original
    result_calibration : same for the result (defaults to ``calibration``)
    source           : path of the file the data came from
    metadata, original_metadata, axes : rosettasciio-style metadata of the original
    """
    import h5py
    try:
        from importlib.metadata import version as _v
        pkg_version = _v("stem-analysis")
    except Exception:
        pkg_version = "unknown"
    steps = list(pipeline or [])
    with h5py.File(path, "w") as f:
        f.attrs.update(format=EXPORT_FORMAT, version=VERSION, stem_analysis_version=pkg_version,
                       created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                       source_path=os.fspath(source) if source else "",
                       source_name=os.path.basename(os.fspath(source)) if source else "")
        g = f.create_group("original")
        _write_data(g, "data", original)
        _calib_attrs(g, calibration)
        g.attrs["axes_json"] = _dumps(axes or [])
        g.attrs["metadata_json"] = _dumps(metadata or {})
        g.attrs["original_metadata_json"] = _dumps(original_metadata or {})

        p = f.create_group("pipeline")
        p.attrs["steps_json"] = _dumps(steps)
        for k, s in enumerate(steps):
            sg = p.create_group(_step_name(k, s))
            sg.attrs["op"], sg.attrs["enabled"] = s["op"], bool(s.get("enabled", True))
            sg.attrs["map"] = bool(s.get("map", True))
            for n, v in (s.get("params") or {}).items():
                sg.attrs[n] = v if isinstance(v, (int, float, bool, str)) else _dumps(v)

        if intermediates:
            ig = f.create_group("intermediate")
            for k in sorted(intermediates):
                d = _write_data(ig, _step_name(k, steps[k]) if k < len(steps) else f"{k:02d}", intermediates[k])
                d.attrs["step_index"] = k

        r = f.create_group("result")
        if result is None:   # result == original: link instead of storing twice
            r["data"] = h5py.SoftLink("/original/data")
        else:
            _write_data(r, "data", result)
        _calib_attrs(r, result_calibration or calibration)
    return os.fspath(path)


def load_result(path):
    """Read an export back into a dict of arrays and metadata."""
    import h5py
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != EXPORT_FORMAT:
            raise ValueError(f"{path} is not a stem_analysis export")
        def calib(g):
            if "scale" not in g.attrs:
                return None
            return {"scale": [float(x) for x in g.attrs["scale"]], "units": [str(u) for u in g.attrs["units"]]}
        o, r = f["original"], f["result"]
        out = {
            "attrs": {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()},
            "original": o["data"][()], "calibration": calib(o),
            "axes": json.loads(o.attrs["axes_json"]),
            "metadata": json.loads(o.attrs["metadata_json"]),
            "original_metadata": json.loads(o.attrs["original_metadata_json"]),
            "pipeline": json.loads(f["pipeline"].attrs["steps_json"]),
            "intermediates": {int(d.attrs["step_index"]): d[()] for d in f["intermediate"].values()}
                             if "intermediate" in f else {},
            "result": r["data"][()], "result_calibration": calib(r),
        }
    return out


def is_export(path):
    """True if ``path`` is an HDF5 file written by :func:`save_result` (the viewer's Export)."""
    import h5py
    try:
        with h5py.File(path, "r") as f:
            return f.attrs.get("format") == EXPORT_FORMAT
    except Exception:
        return False


def read_export(path, stage="result"):
    """Read one array out of a viewer export, in the same dict form as :func:`stem_analysis.io.read`.

    stage : "result" (default), "original", or a step number (int) of a saved intermediate.

    Returns ``{"data", "axes", "metadata", "original_metadata", "pipeline", "stage", "source"}``; ``pipeline`` is the
    list of steps (op / params / enabled / map) that produced the result, ready for ``run_pipeline`` or
    ``save_pipeline``. Axes come from the original file's metadata when the shapes match; otherwise the last two axes
    are the (calibrated) image axes and any leading axes are plain samples.
    """
    ex = load_result(path)
    if stage == "result":
        data, cal = ex["result"], ex["result_calibration"] or ex["calibration"]
    elif stage == "original":
        data, cal = ex["original"], ex["calibration"]
    elif isinstance(stage, (int, np.integer)):
        if int(stage) not in ex["intermediates"]:
            raise KeyError(f"step {stage} was not saved in this export; saved steps: {sorted(ex['intermediates'])}")
        data, cal = ex["intermediates"][int(stage)], ex["result_calibration"] or ex["calibration"]
    else:
        raise ValueError("stage must be 'result', 'original' or a step number")
    axes = ex["axes"]
    if len(axes) != data.ndim or [a.get("size") for a in axes] != list(data.shape):
        axes = [{"name": f"axis{i}", "size": int(n), "scale": 1.0, "offset": 0.0, "units": ""} for i, n in enumerate(data.shape)]
        if cal and data.ndim >= 2:
            for a, sc, u in zip(axes[-2:], cal["scale"], cal["units"]):
                a["scale"], a["units"] = float(sc), u
    return {"data": data, "axes": axes, "metadata": ex["metadata"], "original_metadata": ex["original_metadata"],
            "pipeline": ex["pipeline"], "stage": stage, "source": ex["attrs"].get("source_path", "")}


def save_pipeline(path, steps):
    """Save just the pipeline (steps + parameters) as JSON, to reuse on other datasets."""
    steps = [{"op": s["op"], "params": s.get("params") or {}, "enabled": bool(s.get("enabled", True))} for s in steps]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"format": PIPELINE_FORMAT, "version": VERSION,
                   "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                   "steps": _jsonable(steps)}, fh, indent=2, ensure_ascii=False)
    return os.fspath(path)


def pipeline_from_text(text):
    """Parse pipeline JSON text (a saved pipeline, or a bare list of steps)."""
    d = json.loads(text)
    steps = d.get("steps") if isinstance(d, dict) else d
    if not isinstance(steps, list) or not all(isinstance(s, dict) and "op" in s for s in steps):
        raise ValueError("not a pipeline file (expected a list of steps with 'op')")
    return steps


def load_pipeline(path):
    """Load steps from a pipeline ``.json`` or from an export ``.h5``."""
    path = os.fspath(path)
    if path.lower().endswith((".h5", ".hdf5")):
        import h5py
        with h5py.File(path, "r") as f:
            return json.loads(f["pipeline"].attrs["steps_json"])
    with open(path, encoding="utf-8") as fh:
        return pipeline_from_text(fh.read())
