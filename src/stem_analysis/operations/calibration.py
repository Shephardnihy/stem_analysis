"""Shared axis-calibration helpers for operations that change sampling."""


def cal_bin(params, axes, shape_in, shape_out):
    """Binning by ``params["factor"]`` makes every acted-on axis' pixel ``factor`` times larger."""
    return [{"scale": a["scale"] * params["factor"]} for a in axes]
