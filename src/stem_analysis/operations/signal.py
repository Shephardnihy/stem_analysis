"""Signal-axis operations: act on spectra / diffraction patterns at each probe position.

Includes the ``reduce`` operations that turn the signal axes into an image (virtual detector, energy window)."""
import typing

import numpy as np
from scipy import ndimage as _ndi

from .calibration import cal_bin as _cal_bin
from .registry import operation


def _cal_crop1d(params, axes, shape_in, shape_out):
    return [{"offset": axes[0]["offset"] + params["start_channel"] * axes[0]["scale"]}]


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


@operation("Gaussian along signal", category="Signal", scope="sig", _vectorized=True, sigma=(0, 50))
def gaussian_along_signal(spectra, sigma: float = 1.0):
    """Smooth every spectrum (N-D signal axis)."""
    if spectra.ndim != 2:
        raise ValueError("needs one signal axis (spectra); 2-D patterns need a custom 'sig' operation")
    return _ndi.gaussian_filter1d(spectra, sigma, axis=1, mode="nearest")


@operation("Bin spectrum", category="Signal", scope="sig", _vectorized=True, calib=_cal_bin, factor=(1, 64))
def bin_spectrum(spectra, factor: int = 2):
    """Sum-free average of groups of `factor` channels (1-D signal axis)."""
    if spectra.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    n = spectra.shape[1] // factor * factor
    if n == 0:
        raise ValueError("factor is larger than the spectrum")
    return spectra[:, :n].reshape(len(spectra), n // factor, factor).mean(axis=2)


@operation("Crop spectrum", category="Signal", scope="sig", _vectorized=True, calib=_cal_crop1d,
           start_channel=(0, 1e6), end_channel=(0, 1e6))
def crop_spectrum(spectra, start_channel: int = 0, end_channel: int = 0):
    """Keep channels [start, end) of the 1-D signal axis (end 0 = to the end)."""
    if spectra.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    out = spectra[:, start_channel:(end_channel or None)]
    if out.shape[1] == 0:
        raise ValueError("empty channel range")
    return out


@operation("Normalize signal", category="Signal", scope="sig", _vectorized=True)
def normalize_signal(signals, mode: typing.Literal["sum", "max", "min-max", "z-score"] = "sum"):
    """Normalise every spectrum / pattern on its own."""
    flat = signals.reshape(len(signals), -1)
    if mode == "sum":
        out = flat / np.where(flat.sum(1, keepdims=True) == 0, 1, flat.sum(1, keepdims=True))
    elif mode == "max":
        out = flat / np.where(flat.max(1, keepdims=True) == 0, 1, flat.max(1, keepdims=True))
    elif mode == "min-max":
        lo, hi = flat.min(1, keepdims=True), flat.max(1, keepdims=True)
        out = (flat - lo) / np.where(hi - lo == 0, 1, hi - lo)
    else:
        sd = flat.std(1, keepdims=True)
        out = (flat - flat.mean(1, keepdims=True)) / np.where(sd == 0, 1, sd)
    return out.reshape(signals.shape)


@operation("Subtract baseline", category="Signal", scope="sig", _vectorized=True, edge=(1, 1000))
def subtract_baseline(spectra, edge: int = 10):
    """Subtract a straight line through the mean of the first and last `edge` channels (1-D signal axis)."""
    if spectra.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    n = spectra.shape[1]
    e = max(1, min(edge, n // 2))
    a, b = spectra[:, :e].mean(1, keepdims=True), spectra[:, -e:].mean(1, keepdims=True)
    t = np.linspace(0, 1, n, dtype=np.float32)[None]
    return spectra - (a + (b - a) * t)


@operation("Exit-Wave Power Cepstrum", category="Signal", scope="sig", _vectorized=True, pad = (1, 1000), crop_output = (100, 200))
def exit_wave_power_cepstrum(spectra):
    """Compute the power cepstrum of the exit-wave signal (1-D signal axis)."""


@operation("Integrated intensity", category="Signal", scope="reduce", _vectorized=True)
def integrated_intensity(signals):
    """Sum over all signal axes: the total counts at every probe position."""
    return signals.reshape(len(signals), -1).sum(axis=1, dtype=np.float64)


@operation("Virtual detector", category="Signal", scope="reduce", _vectorized=True)
def virtual_detector(patterns, mode: typing.Literal["bf", "adf", "com_mag", "com_x", "com_y"] = "bf",
                     center_y: float = -1, center_x: float = -1,
                     inner_radius: float = 0, outer_radius: float = 0, state=None):
    """4D-STEM: integrate a disk / annulus (bf, adf) or take the centre of mass inside it.
    Radii and centre are in detector pixels; centre -1 = beam centre, outer radius 0 = automatic."""
    if patterns.ndim != 3:
        raise ValueError("needs two signal axes (diffraction patterns)")
    ky, kx = patterns.shape[1:]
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
    sub = patterns.reshape(len(patterns), -1)[:, idx]
    total = sub.sum(axis=1, dtype=np.float64)
    if mode in ("bf", "adf"):
        return total
    t = np.where(total == 0, 1, total)
    comy = sub @ (yy - cy).ravel()[idx] / t
    comx = sub @ (xx - cx).ravel()[idx] / t
    return {"com_x": comx, "com_y": comy, "com_mag": np.hypot(comx, comy)}[mode]


@operation("Energy window", category="Signal", scope="reduce", _vectorized=True)
def energy_window(spectra, mode: typing.Literal["sum", "mean"] = "sum", start_channel: float = 0, end_channel: float = 0):
    """EELS/EDS: integrate channels [start, end] of the 1-D signal axis (channel indices; 0,0 = middle half)."""
    if spectra.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    n = spectra.shape[1]
    a, b = (start_channel, end_channel) if end_channel > start_channel else (n * 0.25, n * 0.5)
    lo, hi = max(int(np.floor(a)), 0), min(int(np.ceil(b)), n - 1)
    if hi < lo:
        raise ValueError("window is outside the signal range")
    w = spectra[:, lo:hi + 1]
    return w.mean(axis=1) if mode == "mean" else w.sum(axis=1, dtype=np.float64)
