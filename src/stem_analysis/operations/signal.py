"""Operations on signal axes (spectra / diffraction patterns): virtual imaging and signal-axis numerics."""
import typing

import numpy as np

from .registry import operation


def default_detector(state, mode="bf"):
    """Explicit default parameters for a virtual detector on this data."""
    ky, kx = state.sig_shape
    k = min(ky, kx) / 2
    cy, cx = state.center()
    rin, rout = {"bf": (0, max(2, k * 0.15)), "adf": (max(3, k * 0.3), k * 0.9)}.get(mode, (0, max(3, k * 0.25)))
    return {"mode": mode, "center_y": round(cy, 2), "center_x": round(cx, 2),
            "inner_radius": round(rin, 2), "outer_radius": round(rout, 2)}


def default_window(state):
    n = state.sig_shape[0]
    return {"mode": "sum", "start_channel": round(n * 0.25, 1), "end_channel": round(n * 0.5, 1)}


@operation("Virtual detector", category="Reduce signal", scope="reduce")
def virtual_detector(block, mode: typing.Literal["bf", "adf", "com_mag", "com_x", "com_y"] = "bf",
                     center_y: float = -1, center_x: float = -1,
                     inner_radius: float = 0, outer_radius: float = 0, state=None):
    """4D-STEM: integrate a disk / annulus (bf, adf) or take the centre of mass inside it.
    Radii and centre are in detector pixels; centre -1 = beam centre, outer radius 0 = automatic."""
    if block.ndim != 3:
        raise ValueError("needs two signal axes (diffraction patterns)")
    ky, kx = block.shape[1:]
    d = default_detector(state, mode)
    cy = d["center_y"] if center_y < 0 else center_y
    cx = d["center_x"] if center_x < 0 else center_x
    rin, rout = inner_radius, outer_radius
    if rout <= 0:
        rin, rout = (rin if rin > 0 else d["inner_radius"]), d["outer_radius"]
    if rout <= rin:
        raise ValueError("outer radius must be larger than inner radius")
    yy, xx = np.mgrid[0:ky, 0:kx]
    idx = np.flatnonzero((np.hypot(yy - cy, xx - cx) >= rin) & (np.hypot(yy - cy, xx - cx) <= rout))
    if idx.size == 0:
        raise ValueError("detector covers no pixels")
    sub = block.reshape(len(block), -1)[:, idx]
    total = sub.sum(axis=1, dtype=np.float64)
    if mode in ("bf", "adf"):
        return total
    t = np.where(total == 0, 1, total)
    comy = sub @ (yy - cy).ravel()[idx] / t
    comx = sub @ (xx - cx).ravel()[idx] / t
    return {"com_x": comx, "com_y": comy, "com_mag": np.hypot(comx, comy)}[mode]


@operation("Energy window", category="Reduce signal", scope="reduce")
def energy_window(block, mode: typing.Literal["sum", "mean"] = "sum", start_channel: float = 0, end_channel: float = 0):
    """EELS/EDS: integrate channels [start, end] of the 1-D signal axis (channel indices; 0,0 = middle half)."""
    if block.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    n = block.shape[1]
    a, b = (start_channel, end_channel) if end_channel > start_channel else (n * 0.25, n * 0.5)
    lo, hi = max(int(np.floor(a)), 0), min(int(np.ceil(b)), n - 1)
    if hi < lo:
        raise ValueError("window is outside the signal range")
    w = block[:, lo:hi + 1]
    return w.mean(axis=1) if mode == "mean" else w.sum(axis=1, dtype=np.float64)
