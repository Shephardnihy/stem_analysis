"""Whole-dataset operations: see every probe position (``full``: matrix, ``dataset``: the SIState) at once."""
import numpy as np

from .registry import operation


@operation("PCA denoise", category="Full dataset", scope="full", n_components=(1, 512))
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


@operation("Frame average", category="Full dataset", scope="dataset")
def frame_average(state, first: int = 0, last: int = 0):
    """Average over the time axis. last = 0 means 'to the end'."""
    d = state.data[first:(last or None)]
    if len(d) == 0:
        raise ValueError("empty frame range")
    out = d.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    return state.replace(out)
