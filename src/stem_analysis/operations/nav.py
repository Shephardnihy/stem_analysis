"""Navigation-axis operations: act on real-space images (scan axes y, x). Importing registers them."""
import typing

import numpy as np
from scipy import ndimage as _ndi

from .calibration import cal_bin as _cal_bin
from .registry import operation


def _cal_crop(params, axes, shape_in, shape_out):
    starts = [params["y0"], params["x0"]][:len(axes)]
    return [{"offset": a["offset"] + st * a["scale"]} for a, st in zip(axes, starts)]


def _cal_fft(params, axes, shape_in, shape_out):
    out = []
    for a, n in zip(axes, shape_in):
        sc = 1.0 / (n * a["scale"]) if a["scale"] else 1.0
        out.append({"scale": sc, "offset": -(n // 2) * sc, "units": ("1/" + a["units"]) if a["units"] else ""})
    return out


@operation("Gaussian blur", category="Navigation", scope="nav", halo=lambda sigma: int(np.ceil(4 * sigma)) + 1, sigma=(0, 50))
def gaussian_blur(img, sigma: float = 1.0):
    return _ndi.gaussian_filter(img, sigma)


@operation("Median filter", category="Navigation", scope="nav", halo=lambda size: size // 2 + 1, size=(1, 25))
def median_filter(img, size: int = 3):
    return _ndi.median_filter(img, size=size)


@operation("Regional average", category="Navigation", scope="nav", halo=lambda size: size // 2, size=(1, 51))
def regional_average(img, size: int = 3):
    """Mean over a size x size neighbourhood (real space: averages neighbouring probe positions)."""
    return _ndi.uniform_filter(img, size=size, mode="nearest")


@operation("Normalize", category="Navigation", scope="nav")
def normalize(img, mode: typing.Literal["min-max", "z-score", "sum"] = "min-max"):
    if mode == "z-score":
        return (img - img.mean()) / (img.std() or 1)
    if mode == "sum":
        return img / (img.sum() or 1)
    return (img - img.min()) / ((img.max() - img.min()) or 1)


@operation("Log", category="Navigation", scope="nav")
def log_scale(img, offset: float = 1.0):
    return np.log(np.clip(img - img.min(), 0, None) + offset)


@operation("Subtract background", category="Navigation", scope="nav", halo=lambda sigma: int(np.ceil(4 * sigma)) + 1, sigma=(1, 500))
def subtract_background(img, sigma: float = 30.0):
    return img - _ndi.gaussian_filter(img, sigma)


@operation("FFT magnitude", category="Navigation", scope="nav", calib=_cal_fft)
def fft_magnitude(img, log: bool = True):
    f = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean())))
    return np.log1p(f) if log else f


@operation("Crop", category="Navigation", scope="nav", calib=_cal_crop, x0=(0, 1e5), x1=(0, 1e5), y0=(0, 1e5), y1=(0, 1e5))
def crop(img, x0: int = 0, x1: int = 0, y0: int = 0, y1: int = 0):
    """x1/y1 = 0 means 'to the edge'."""
    ny, nx = img.shape
    return img[y0:(y1 or ny), x0:(x1 or nx)]


@operation("Bin", category="Navigation", scope="nav", calib=_cal_bin, factor=(1, 32))
def bin_image(img, factor: int = 2):
    ny, nx = img.shape
    ny, nx = ny // factor * factor, nx // factor * factor
    return img[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


@operation("Rotate", category="Navigation", scope="nav", angle=(-180, 180))
def rotate(img, angle: float = 0.0, reshape: bool = False):
    return _ndi.rotate(img, angle, reshape=reshape, order=1)
