import importlib
import os

_CUSTOM = []  # (extensions, fn) tried after rosettasciio


def register_reader(extensions, fn):
    """Register a fallback reader for formats rosettasciio cannot open.

    fn(path) must return a dict like rosettasciio's: {"data": ndarray, "axes": [{"scale", "units", ...}, ...]}.
    """
    _CUSTOM.append(([e.lstrip(".").lower() for e in extensions], fn))


def supported_extensions():
    from rsciio import IO_PLUGINS
    exts = {e.lower() for p in IO_PLUGINS for e in p["file_extensions"]}
    for e, _ in _CUSTOM:
        exts.update(e)
    return sorted(exts)


def _read_rsciio(path, ext):
    from rsciio import IO_PLUGINS
    errors = []
    for p in IO_PLUGINS:
        if ext not in [e.lower() for e in p["file_extensions"]]:
            continue
        try:
            out = importlib.import_module(p["api"]).file_reader(path)
            return out[-1] if isinstance(out, list) else out
        except Exception as e:  # several plugins can share an extension; try the next
            errors.append(f"{p['name']}: {e}")
    return None, errors


def read(path):
    """Read the first dataset in ``path``. Returns {"data": ndarray, "axes": [...]}.

    A viewer export (``.h5`` written by Export) returns its result; see ``read_export`` for the original or an
    intermediate step."""
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    if ext in ("h5", "hdf5"):
        from .writers import is_export, read_export
        if is_export(path):                      # a viewer export: open its result (use read_export for other stages)
            return read_export(path)
    res = _read_rsciio(path, ext)
    if isinstance(res, dict):
        return res
    errors = res[1] if res else []
    for exts, fn in _CUSTOM:
        if ext in exts:
            try:
                return fn(path)
            except Exception as e:
                errors.append(f"{fn.__name__}: {e}")
    raise ValueError("; ".join(errors) if errors else f"No reader for '.{ext}'")
