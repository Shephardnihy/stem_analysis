"""Analysis operations: the ``@operation`` registry, the engine that runs them, and the built-in steps.

The data is a spectrum image ``(T, ny, nx, *signal)``. Write a function, say what it acts on with
``scope``, and it shows up in the viewer's "Add step" menu (and in ``run_pipeline`` in a notebook)::

    from stem_analysis.operations import operation

    @operation("Unsharp mask", category="My filters", scope="nav", per_item=True, radius=(0.5, 20))
    def unsharp(img, radius: float = 2.0, amount: float = 1.0):      # one real-space 2-D image in, one out
        return img + amount * (img - ndi.gaussian_filter(img, radius))

    @operation("Smooth spectra", category="My filters", scope="sig")
    def smooth(block, sigma: float = 1.0):                           # block = (N, n_channels)
        return ndi.gaussian_filter1d(block, sigma, axis=1)

    @operation("Peak position", category="My filters", scope="reduce")
    def peak(block):                                                 # (N, channels) -> (N,)
        return block.argmax(axis=1)

Load a file of operations in the viewer with ``stem-analysis-viewer data.dm4 --ops my_ops.py`` or import
it before ``serve()``; in a notebook use ``run_pipeline(data, steps)``. See ``registry.py`` for the scopes.
"""
from .registry import OPS, _coerce, op_halo, ops_schema, operation
from .state import SIState, make_axis
from .engine import apply_step, run_steps, run_pipeline, load_ops, Cancelled
from . import builtin, signal, si_ops  # noqa: F401  (registers the built-in operations)

__all__ = ["OPS", "operation", "ops_schema", "SIState", "make_axis", "apply_step", "run_steps", "run_pipeline", "load_ops", "Cancelled"]
