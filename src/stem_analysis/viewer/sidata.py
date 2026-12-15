"""Unified dataset with nav / signal / time axes (HyperSpy-style).

``SIDataset`` owns the file's N-D array and the axis roles; the canonical view ``(T, ny, nx, *signal)``
is an ``SIState`` that the analysis pipeline (``pipeline.Dataset``) starts from.
"""
import logging

import numpy as np

from ..io.axes import canonical_order, guess_roles, normalize_axes, validate_roles
from ..operations import SIState, make_axis
from .pipeline import Dataset

log = logging.getLogger("stem_analysis.viewer")


class SIDataset:
    kind = "si"

    def __init__(self, i, name, data, axes, source, roles=None):
        self.id, self.name, self.source = i, name, source
        self.raw = data
        self.axes = normalize_axes(axes, data.shape)
        self.pipe = None
        self.set_roles(roles or guess_roles(self.axes, data.shape))

    # ---- roles / view ----------------------------------------------------------------
    @staticmethod
    def _merge_axes(old, new):
        keys = ("name", "units", "scale", "offset")
        out = [{**a, **{k: (str(v) if k in ("name", "units") else float(v)) for k, v in b.items() if k in keys}}
               for a, b in zip(old, new)]
        if any(a["scale"] == 0 for a in out):
            raise ValueError("scale must be non-zero")
        return out

    def _state0(self, view):
        t, nv, sg = self._t_idx, self._nav, self._sig
        ax = lambda k: {key: self.axes[k][key] for key in ("name", "scale", "offset", "units")}
        return SIState(view, {"t": ax(t[0]) if t else make_axis("t"), "y": ax(nv[0]), "x": ax(nv[1]),
                              "sig": [ax(k) for k in sg]})

    def set_roles(self, roles, axes=None):
        """Re-assign roles (and optionally name/scale/offset/units). State is unchanged if it raises."""
        roles = validate_roles(list(roles), self.raw.shape)
        new_axes = self._merge_axes(self.axes, axes) if axes is not None else self.axes
        if self.pipe is not None and list(roles) == self.roles:
            # same roles: only names / calibration change, so keep the pipeline and re-run it
            self.axes = new_axes
            self.pipe.set_state0(self._state0(self.pipe.state0.data))
            return self
        t, nv, sg = canonical_order(roles)
        view = np.transpose(self.raw, t + nv + sg)
        if not t:
            view = view[None]
        if sg and not view.flags.c_contiguous:
            log.warning("axis order differs from file order: making one contiguous copy (%.1f MB)", view.nbytes / 1e6)
            view = np.ascontiguousarray(view)
        old = self.pipe
        self.axes, self.roles = new_axes, roles
        self._t_idx, self._nav, self._sig = t, nv, sg
        state0 = self._state0(view)
        src = {**self.source, "raw": self.raw, "axes": [{**a, "role": r} for a, r in zip(new_axes, roles)]}
        if old is not None:
            old.close()
        self.pipe = Dataset(self.id, self.name, state0, src)
        if sg:      # start with a sensible default image so the view is never blank
            from ..operations.signal import default_detector, default_window
            step = ({"op": "Virtual detector", "params": default_detector(state0, "bf")} if len(sg) == 2
                    else {"op": "Energy window", "params": default_window(state0)})
            self.pipe.set_pipeline([{**step, "enabled": True, "map": True}])   # the first image must exist, so it is mapped
        return self

    def close(self):
        if self.pipe is not None:
            self.pipe.close()
        self.raw = self.pipe = None

    # ---- info -------------------------------------------------------------------------
    def _wrap(self, d):
        return {**d, "kind": "si", "dtype": str(self.raw.dtype), "shape": list(self.raw.shape),
                "axes": [{**a, "role": r} for a, r in zip(self.axes, self.roles)],
                "has_time": bool(self._t_idx), "pipeline": True,
                "raw_n_sig": len(self._sig), "raw_sig_shape": [self.raw.shape[k] for k in self._sig]}

    def info(self):
        return self._wrap(self.pipe.info())

    def original_info(self):
        return self._wrap(self.pipe.original_info())

    def status_json(self):
        s = self.pipe.status_json()
        return {**s, "info": self._wrap(s["info"])}

    # ---- pipeline / views (delegated) ------------------------------------------------------
    @property
    def steps(self):
        return self.pipe.steps

    def set_pipeline(self, steps):
        return self.pipe.set_pipeline(steps)

    def set_preview(self, k):
        return self.pipe.set_preview(k)

    def set_calibration(self, scale, units):
        sc = [float(x) for x in scale]
        if len(sc) != 2 or any(not (x > 0) for x in sc):
            raise ValueError("pixel sizes must be positive numbers")
        axes = [dict(a) for a in self.axes]
        for k, s, u in zip(self._nav, sc, units):
            axes[k].update(scale=s, units=str(u))
        self.axes = axes
        self.pipe.set_state0(self._state0(self.pipe.state0.data))
        return self.info()

    def frame(self, n, stage="result"):
        return self.pipe.frame(n, stage)

    def signal_at(self, t, y, x, r=0, which="point"):
        return self.pipe.signal_at(t, y, x, r, which)

    def patch(self, t, y, x, r=0, show=8):
        return self.pipe.patch(t, y, x, r, show)

    def export(self, path, intermediates=(), cmap="gray", vrange=None):
        return self.pipe.export(path, intermediates, cmap, vrange)
