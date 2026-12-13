"""Built-in operations (numpy/scipy). Importing this module registers them."""
import typing

import numpy as np
from scipy import ndimage as _ndi

from .registry import operation
from .state import SIState


def _cal_bin(params, axes, shape_in, shape_out):
    return [{"scale": a["scale"] * params["factor"]} for a in axes]


def _cal_crop(params, axes, shape_in, shape_out):
    starts = [params["y0"], params["x0"]][:len(axes)]
    return [{"offset": a["offset"] + st * a["scale"]} for a, st in zip(axes, starts)]


def _cal_fft(params, axes, shape_in, shape_out):
    out = []
    for a, n in zip(axes, shape_in):
        sc = 1.0 / (n * a["scale"]) if a["scale"] else 1.0
        out.append({"scale": sc, "offset": -(n // 2) * sc, "units": ("1/" + a["units"]) if a["units"] else ""})
    return out


@operation("Gaussian blur", category="Filter", scope="nav", per_item=True, halo=lambda sigma: int(np.ceil(4 * sigma)) + 1, sigma=(0, 50))
def gaussian_blur(img, sigma: float = 1.0):
    return _ndi.gaussian_filter(img, sigma)


@operation("Median filter", category="Filter", scope="nav", per_item=True, halo=lambda size: size // 2 + 1, size=(1, 25))
def median_filter(img, size: int = 3):
    return _ndi.median_filter(img, size=size)


@operation("Normalize", category="Intensity", scope="nav", per_item=True)
def normalize(img, mode: typing.Literal["min-max", "z-score", "sum"] = "min-max"):
    if mode == "z-score":
        return (img - img.mean()) / (img.std() or 1)
    if mode == "sum":
        return img / (img.sum() or 1)
    return (img - img.min()) / ((img.max() - img.min()) or 1)


@operation("Log", category="Intensity", scope="nav", per_item=True)
def log_scale(img, offset: float = 1.0):
    return np.log(np.clip(img - img.min(), 0, None) + offset)


@operation("Subtract background", category="Intensity", scope="nav", per_item=True, sigma=(1, 500))
def subtract_background(img, sigma: float = 30.0):
    return img - _ndi.gaussian_filter(img, sigma)


@operation("FFT magnitude", category="Transform", scope="nav", per_item=True, calib=_cal_fft)
def fft_magnitude(img, log: bool = True):
    f = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean())))
    return np.log1p(f) if log else f


@operation("Crop", category="Geometry", scope="nav", calib=_cal_crop, x0=(0, 1e5), x1=(0, 1e5), y0=(0, 1e5), y1=(0, 1e5))
def crop(data, x0: int = 0, x1: int = 0, y0: int = 0, y1: int = 0):
    """x1/y1 = 0 means 'to the edge'."""
    ny, nx = data.shape[-2:]
    return data[:, y0:(y1 or ny), x0:(x1 or nx)]


@operation("Bin", category="Geometry", scope="nav", calib=_cal_bin, factor=(1, 32))
def bin_image(data, factor: int = 2):
    f, ny, nx = data.shape
    ny, nx = ny // factor * factor, nx // factor * factor
    return data[:, :ny, :nx].reshape(f, ny // factor, factor, nx // factor, factor).mean(axis=(2, 4))


@operation("Rotate", category="Geometry", scope="nav", per_item=True, angle=(-180, 180))
def rotate(img, angle: float = 0.0, reshape: bool = False):
    return _ndi.rotate(img, angle, reshape=reshape, order=1)


@operation("Frame average", category="Stack", scope="dataset")
def frame_average(state, first: int = 0, last: int = 0):
    """Average over the time axis. last = 0 means 'to the end'."""
    d = state.data[first:(last or None)]
    if len(d) == 0:
        raise ValueError("empty frame range")
    out = d.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    return state.replace(out)
