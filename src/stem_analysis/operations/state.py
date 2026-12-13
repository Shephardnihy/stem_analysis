"""SIState: the whole spectrum image ``(T, ny, nx, *signal)`` plus its axis calibration.

Every pipeline step takes and returns an ``SIState``; ``n_sig == 0`` means a plain image stack.
"""
import numpy as np


def make_axis(name="", scale=1.0, offset=0.0, units=""):
    return {"name": str(name), "scale": float(scale), "offset": float(offset), "units": str(units)}


class SIState:
    def __init__(self, data, axes=None):
        data = np.asarray(data)
        if not 3 <= data.ndim <= 5:
            raise ValueError(f"state needs shape (T, ny, nx, *signal) with 0-2 signal axes, got {data.shape}")
        self.data = data
        a = dict(axes or {})
        a.setdefault("t", make_axis("t"))
        a.setdefault("y", make_axis("y"))
        a.setdefault("x", make_axis("x"))
        sig = list(a.get("sig") or [])
        sig += [make_axis(f"signal{k}") for k in range(len(sig), data.ndim - 3)]
        a["sig"] = sig[:data.ndim - 3]
        self.axes = a
        self._cache = {}

    # ---- geometry -----------------------------------------------------------------
    @property
    def T(self):
        return self.data.shape[0]

    @property
    def ny(self):
        return self.data.shape[1]

    @property
    def nx(self):
        return self.data.shape[2]

    @property
    def sig_shape(self):
        return list(self.data.shape[3:])

    @property
    def n_sig(self):
        return self.data.ndim - 3

    def replace(self, data=None, **axes):
        """New state with new data and/or updated axes (keys t, y, x, sig)."""
        ax = {k: ([dict(a) for a in v] if k == "sig" else dict(v)) for k, v in self.axes.items()}
        ax.update({k: (list(v) if k == "sig" else dict(v)) for k, v in axes.items()})
        return SIState(self.data if data is None else data, ax)

    def shape_str(self):
        return "(" + ", ".join(str(n) for n in self.data.shape) + ")"

    # ---- views used by the viewer ---------------------------------------------------
    def image(self):
        """(T, ny, nx) float32: the stack itself, or the sum over the signal axes (cached)."""
        if self.n_sig == 0:
            return np.asarray(self.data, dtype=np.float32)
        if "image" not in self._cache:
            T, ny, nx = self.data.shape[:3]
            flat = self.data.reshape(T, ny * nx, -1)
            self._cache["image"] = np.stack([f.sum(axis=1, dtype=np.float64) for f in flat]).astype(np.float32).reshape(T, ny, nx)
        return self._cache["image"]

    def _t(self, t):
        return min(max(int(t), 0), self.T - 1)

    def mean_signal(self, t=0):
        t = self._t(t)
        k = ("mean", t)
        if k not in self._cache:
            flat = self.data[t].reshape(self.ny * self.nx, -1)
            self._cache[k] = flat.mean(axis=0, dtype=np.float64).reshape(self.sig_shape).astype(np.float32)
        return self._cache[k]

    def max_signal(self, t=0):
        t = self._t(t)
        k = ("max", t)
        if k not in self._cache:
            flat = self.data[t].reshape(self.ny * self.nx, -1)
            self._cache[k] = flat.max(axis=0).reshape(self.sig_shape).astype(np.float32)
        return self._cache[k]

    def center(self):
        """Centre of mass of the mean pattern (≈ direct beam), [cy, cx]; 2-D signal only."""
        if self.n_sig != 2:
            raise ValueError("needs two signal axes")
        if "center" not in self._cache:
            m = self.mean_signal(0)
            yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
            tot = float(m.sum()) or 1.0
            self._cache["center"] = [float((m * yy).sum() / tot), float((m * xx).sum() / tot)]
        return self._cache["center"]

    def signal_at(self, t, y, x, r=0, which="point"):
        """Spectrum / pattern at probe (y, x) averaged over a (2r+1)^2 box; or the mean / max over the scan."""
        if self.n_sig == 0:
            raise ValueError("this data has no signal axes")
        t = self._t(t)
        if which == "mean":
            return self.mean_signal(t)
        if which == "max":
            return self.max_signal(t)
        y, x, r = min(max(int(y), 0), self.ny - 1), min(max(int(x), 0), self.nx - 1), max(int(r), 0)
        v = self.data[t]
        if r == 0:
            return np.asarray(v[y, x], dtype=np.float32)
        return v[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
