"""Operations for spectrum images: real-space smoothing, signal-axis numerics, denoising."""
import typing

import numpy as np
from scipy import ndimage as _ndi

from .registry import operation


def _cal_bin(params, axes, shape_in, shape_out):
    return [{"scale": a["scale"] * params["factor"]} for a in axes]


def _cal_crop1d(params, axes, shape_in, shape_out):
    return [{"offset": axes[0]["offset"] + params["start_channel"] * axes[0]["scale"]}]


@operation("Regional average", category="Filter", scope="nav", per_item=True, halo=lambda size: size // 2, size=(1, 51))
def regional_average(img, size: int = 3):
    """Mean over a size x size neighbourhood (real space: averages neighbouring probe positions)."""
    return _ndi.uniform_filter(img, size=size, mode="nearest")


@operation("Gaussian along signal", category="Signal axis", scope="sig", sigma=(0, 50))
def gaussian_along_signal(block, sigma: float = 1.0):
    """Smooth every spectrum (1-D signal axis)."""
    if block.ndim != 2:
        raise ValueError("needs one signal axis (spectra); 2-D patterns need a custom 'sig' operation")
    return _ndi.gaussian_filter1d(block, sigma, axis=1, mode="nearest")


@operation("Bin spectrum", category="Signal axis", scope="sig", calib=_cal_bin, factor=(1, 64))
def bin_spectrum(block, factor: int = 2):
    """Sum-free average of groups of `factor` channels (1-D signal axis)."""
    if block.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    n = block.shape[1] // factor * factor
    if n == 0:
        raise ValueError("factor is larger than the spectrum")
    return block[:, :n].reshape(len(block), n // factor, factor).mean(axis=2)


@operation("Crop spectrum", category="Signal axis", scope="sig", calib=_cal_crop1d,
           start_channel=(0, 1e6), end_channel=(0, 1e6))
def crop_spectrum(block, start_channel: int = 0, end_channel: int = 0):
    """Keep channels [start, end) of the 1-D signal axis (end 0 = to the end)."""
    if block.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    out = block[:, start_channel:(end_channel or None)]
    if out.shape[1] == 0:
        raise ValueError("empty channel range")
    return out


@operation("Normalize signal", category="Signal axis", scope="sig")
def normalize_signal(block, mode: typing.Literal["sum", "max", "min-max", "z-score"] = "sum"):
    """Normalise every spectrum / pattern on its own."""
    flat = block.reshape(len(block), -1)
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
    return out.reshape(block.shape)


@operation("Subtract baseline", category="Signal axis", scope="sig", edge=(1, 1000))
def subtract_baseline(block, edge: int = 10):
    """Subtract a straight line through the mean of the first and last `edge` channels (1-D signal axis)."""
    if block.ndim != 2:
        raise ValueError("needs one signal axis (spectra)")
    n = block.shape[1]
    e = max(1, min(edge, n // 2))
    a, b = block[:, :e].mean(1, keepdims=True), block[:, -e:].mean(1, keepdims=True)
    t = np.linspace(0, 1, n, dtype=np.float32)[None]
    return block - (a + (b - a) * t)


@operation("Integrated intensity", category="Reduce signal", scope="reduce")
def integrated_intensity(block):
    """Sum over all signal axes: the total counts at every probe position."""
    return block.reshape(len(block), -1).sum(axis=1, dtype=np.float64)


@operation("PCA denoise", category="Whole dataset", scope="full", n_components=(1, 512))
def pca_denoise(mat, n_components: int = 5):
    """Keep the first n principal components of the whole SI (rows = probe positions, columns = channels)."""
    rows, cols = mat.shape
    if cols > 8192:
        raise ValueError(f"{cols} channels is too many for PCA; bin the signal axes first")
    k = max(1, min(n_components, cols, rows))
    mean = mat.mean(axis=0, dtype=np.float64)
    x = mat - mean.astype(np.float32)
    cov = (x.T.astype(np.float64) @ x.astype(np.float64)) / max(rows - 1, 1)
    w, v = np.linalg.eigh(cov)
    v = v[:, np.argsort(w)[::-1][:k]].astype(np.float32)
    return (x @ v) @ v.T + mean.astype(np.float32)
