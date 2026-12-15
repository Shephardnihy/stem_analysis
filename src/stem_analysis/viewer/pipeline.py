"""Background pipeline runner for the viewer.

A ``Dataset`` owns the original ``SIState`` and runs a list of steps on it in a worker thread. Every
step takes and returns a whole spectrum image ``(T, ny, nx, *signal)``; the steps themselves are
registered in ``stem_analysis.operations``.

Memory: results with signal axes are large, so only the displayed step, the step feeding the signal
pane, steps flagged "save", and the one currently being computed stay cached; the rest are recomputed
on demand. Image-sized results are always kept.
"""
import copy
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..operations import OPS, Cancelled, SIState, _coerce, apply_step, op_halo

log = logging.getLogger("stem_analysis.viewer")


def _calib(state):
    a = state.axes
    return {"scale": [a["y"]["scale"], a["x"]["scale"]], "units": [a["y"]["units"], a["x"]["units"]]}


def _save_png(path, state, t=0, cmap="gray", vrange=None):
    """Render the result image (frame ``t``) with the nature style and a scale bar; 89 mm wide, 300 dpi."""
    from matplotlib.figure import Figure
    from ..plot import PlotImage
    img = state.image()[min(max(int(t), 0), state.T - 1)]
    a = state.axes
    ok = np.isfinite(img)
    lo, hi = (np.percentile(img[ok], [1, 99.5]) if ok.any() else (0.0, 1.0))
    if vrange and len(vrange) == 2 and np.isfinite(vrange).all() and vrange[1] > vrange[0]:
        lo, hi = vrange                      # the intensity range set in the viewer
    ny, nx = img.shape
    w = 89 / 25.4
    fig = Figure(figsize=(w, w * min(max(ny / nx, 0.3), 3) / 0.9 + 0.1))
    PlotImage(fig, img, float(a["x"]["scale"]) or 1.0, vmin=float(lo), vmax=float(hi), cmap=cmap,
              unit=a["x"]["units"] or "px", show=False)
    fig.savefig(path, dpi=300)
    return path


def _nfull_of(steps):
    """Number of leading steps that run on the whole dataset (the rest run on a patch around the probe)."""
    n = 0
    for k, s in enumerate(steps):
        if s.get("map", False):
            n = k + 1
    return n


class Dataset:
    _pool = ThreadPoolExecutor(max_workers=1)

    def __init__(self, i, name, state0, source=None):
        self.id, self.name = i, name
        self.source = source or {}   # path, raw (native dtype N-D), axes (with roles), metadata, original_metadata
        self.state0 = state0
        self.steps = []          # submitted steps (op, params, enabled, map)
        self.keep = set()        # step indices flagged "save"
        self.cache = []          # cache[k] = SIState after step k (None if not held)
        self.status = []         # per step: {"state", "message", "shape", "n_sig"}
        self.preview = None      # step index shown in the viewer (None = last good step)
        self.version = 0
        self.running = False
        self._gen = 0
        self._lock = threading.Lock()
        self._disp = -1          # index of the displayed state (-1 = original)
        self._src = None         # index of the state that feeds the signal pane (-1 = original, None = no signal)
        self._info = self._make_info()

    # ---- lifecycle ------------------------------------------------------------------
    def close(self):
        """Cancel any running pipeline and drop the arrays so memory can be reclaimed."""
        self._gen += 1
        self.state0 = None
        self.cache = []
        self.source = {}

    def set_state0(self, state0):
        """Replace the original state (e.g. new calibration) and re-run everything."""
        with self._lock:
            self.state0 = state0
            self.cache = [None] * len(self.steps)
            self.status = [{"state": "pending", "message": "", "shape": "", "n_sig": 0} for _ in self.steps]
            self._gen += 1
            gen, steps = self._gen, copy.deepcopy(self.steps)
            self.running = True
            self.version += 1
        self._pool.submit(self._run, gen, steps, 0)

    # ---- helpers ----------------------------------------------------------------------
    def _prev_enabled(self, steps, k):
        k -= 1
        while k >= 0 and not steps[k]["enabled"]:
            k -= 1
        return k

    def _state_at(self, steps, k, alive):
        """State after step k (-1 = original); recomputed from the nearest cached state if evicted."""
        if k < 0:
            return self.state0
        if self.cache[k] is not None:
            return self.cache[k]
        s = steps[k]
        base = self._state_at(steps, self._prev_enabled(steps, k), alive)
        out = apply_step(OPS[s["op"]], base, s["params"], alive)
        self.cache[k] = out
        return out

    def _protected(self, steps):
        prot = set(self.keep)
        if self._disp >= 0:
            prot.add(self._disp)
        if self._src is not None and self._src >= 0:
            prot.add(self._src)
        return prot

    def _choose(self, steps):
        """Pick the displayed step and the step that feeds the signal pane."""
        done = [k for k, s in enumerate(steps) if s["enabled"] and self.status[k]["state"] == "done"]
        p = self.preview
        disp = p if (p is not None and p in done) else (done[-1] if done else -1)
        n_sig = self.state0.n_sig if disp < 0 else self.status[disp]["n_sig"]
        src = disp if n_sig > 0 else None
        if src is None:      # image only: show the signal that the last reduce step before it consumed
            for r in reversed([k for k in done if k <= disp]):
                if OPS[steps[r]["op"]]["scope"] == "reduce":
                    src = self._prev_enabled(steps, r)
                    break
        self._disp, self._src = disp, src

    # ---- pipeline -----------------------------------------------------------------------
    def set_pipeline(self, steps):
        """Validate/normalise steps, find the first changed one, and start a background run."""
        clean, keep = [], set()
        for k, s in enumerate(steps):
            op = OPS.get(s.get("op"))
            if op is None:
                raise ValueError(f"Unknown operation '{s.get('op')}'")
            params = {sp["name"]: _coerce(sp, (s.get("params") or {}).get(sp["name"])) for sp in op["params"]}
            if s.get("over") == "sig":
                raise ValueError(f"step {k + 1} ({s['op']}): 'apply over signal' was removed; use a signal ('sig') operation")
            # a step can run on a patch only if it is local; data without signal axes has no probe, so always map
            can_local = op["scope"] in ("sig", "reduce") or (op["scope"] == "nav" and op["halo"] is not None)
            mp = bool(s.get("map", False)) or not can_local or self.state0.n_sig == 0
            clean.append({"op": s["op"], "params": params, "enabled": bool(s.get("enabled", True)), "map": mp})
            if s.get("keep"):
                keep.add(k)
        for k in range(len(clean) - 2, -1, -1):          # mapped steps form a prefix: a mapped step forces the earlier ones
            clean[k]["map"] = clean[k]["map"] or clean[k + 1]["map"]
        with self._lock:
            first = 0
            while first < min(len(clean), len(self.steps)) and clean[first] == self.steps[first]:
                first += 1
            self.steps, self.keep = clean, keep
            self.cache = self.cache[:first] + [None] * (len(clean) - first)
            self.status = (self.status[:first] + [{"state": "pending", "message": "", "shape": "", "n_sig": 0}
                                                  for _ in range(len(clean) - first)])
            if self.preview is not None and self.preview >= len(clean):
                self.preview = None
            self._gen += 1
            gen, steps_copy = self._gen, copy.deepcopy(clean)
            self.running = True
            self.version += 1
        self._pool.submit(self._run, gen, steps_copy, first)

    def set_preview(self, k):
        """Show step k (None = last). Recomputes it in the background if it was dropped from the cache."""
        with self._lock:
            if k is not None and not (0 <= k < len(self.steps)):
                raise ValueError("no such step")
            self.preview = k
            self._gen += 1
            gen, steps_copy = self._gen, copy.deepcopy(self.steps)
            self.running = True
            self.version += 1
        self._pool.submit(self._run, gen, steps_copy, len(steps_copy))

    def _run(self, gen, steps, first):
        def alive():
            return gen == self._gen
        try:
            # start from the nearest earlier step whose state is still cached (or the original)
            start, state = 0, self.state0
            for j in range(first - 1, -1, -1):
                if steps[j]["enabled"] and self.cache[j] is not None:
                    start, state = j + 1, self.cache[j]
                    break
            nfull = _nfull_of(steps)
            for k in range(nfull, len(steps)):            # unmapped steps run on a patch, not here
                self.cache[k] = None
                self.status[k] = {"state": "local" if steps[k]["enabled"] else "skipped", "message": "", "shape": "", "n_sig": 0}
            for k in range(start, nfull):
                if not alive():
                    return
                s = steps[k]
                if not s["enabled"]:
                    self.cache[k] = None
                    self.status[k] = {"state": "skipped", "message": "", "shape": "", "n_sig": 0}
                    continue
                self.status[k] = {"state": "running", "message": "", "shape": "", "n_sig": 0}
                self.version += 1
                try:
                    state = apply_step(OPS[s["op"]], state, s["params"], alive)
                except Cancelled:
                    return
                except Exception as e:  # leave later steps pending, show the last good state
                    if not alive():
                        return
                    self.status[k] = {"state": "error", "message": f"{type(e).__name__}: {e}", "shape": "", "n_sig": 0}
                    log.warning("step %d (%s) failed: %s", k + 1, s["op"], e, exc_info=True)
                    break
                if not alive():
                    return
                self.cache[k] = state
                self.status[k] = {"state": "done", "message": "", "shape": state.shape_str(), "n_sig": state.n_sig}
                if state.n_sig > 0:     # a newer signal-sized result supersedes the older ones (freed here to cap memory)
                    for i in range(k):
                        c = self.cache[i]
                        if c is not None and c.n_sig > 0 and i not in self.keep and i != self.preview:
                            self.cache[i] = None
            if not alive():
                return
            self._choose(steps)
            for k in (self._disp, self._src):                 # make sure the shown states are in memory
                if k is not None and k >= 0:
                    self._state_at(steps, k, alive)
            if not alive():
                return
            prot = self._protected(steps)
            for i, c in enumerate(self.cache):
                if c is not None and c.n_sig > 0 and i not in prot:
                    self.cache[i] = None
            self._info = self._make_info()
        except Cancelled:
            return
        except Exception as e:
            log.warning("pipeline finalisation failed: %s", e, exc_info=True)
        finally:
            if alive():
                self.running = False
                self.version += 1

    # ---- what the viewer shows -----------------------------------------------------------
    def display_state(self):
        return self.state0 if self._disp < 0 else (self.cache[self._disp] or self.state0)

    def signal_state(self):
        if self._src is None:
            return None
        return self.state0 if self._src < 0 else self.cache[self._src]

    def _make_info(self, state=None):
        st = state or self.display_state()
        img = st.image()
        a = st.axes
        info = {"id": self.id, "name": self.name, "T": st.T, "frames": st.T, "ny": st.ny, "nx": st.nx,
                "n_sig": st.n_sig, "shape": list(st.data.shape), "shape_str": st.shape_str(),
                "min": float(img.min()), "max": float(img.max()),
                "scale": [a["y"]["scale"], a["x"]["scale"]], "units": [a["y"]["units"], a["x"]["units"]],
                "preview": self.preview, "displayed_step": self._disp,
                "has_local": _nfull_of(self.steps) < len(self.steps),
                "halo": sum(op_halo(OPS[q["op"]], q["params"]) or 0
                            for q in self.steps[_nfull_of(self.steps):] if q["enabled"])}
        ss = self.signal_state() if state is None else (st if st.n_sig else None)
        if ss is not None:
            info.update({"sig_n": ss.n_sig, "sig_shape": ss.sig_shape, "sig_axes": ss.axes["sig"],
                         "sig_step": self._src, "sig_T": ss.T})
            if ss.n_sig == 2:
                info["center"] = ss.center()
        else:
            info.update({"sig_n": 0, "sig_shape": [], "sig_axes": [], "sig_step": None})
        return info

    def info(self):
        return self._info

    def original_info(self):
        return self._make_info(self.state0)

    def status_json(self):
        return {"version": self.version, "running": self.running, "steps": self.status, "info": self._info}

    def frame(self, n, stage="result"):
        st = self.state0 if stage == "original" else self.display_state()
        img = st.image()
        return np.ascontiguousarray(img[min(n, img.shape[0] - 1)], dtype="<f4")

    def local(self, y, x, r=0, show=0):
        """Run the unmapped steps on a patch around probe (y, x). Returns None if every step is mapped, else
        (final, signal_state, py, px, y0, x0): the patch after the last step, the patch state that feeds the signal
        pane, the probe inside the patch and the patch origin in the full image."""
        with self._lock:
            steps = copy.deepcopy(self.steps)
            running = self.running
        nfull = _nfull_of(steps)
        unm = [s for s in steps[nfull:] if s["enabled"]]
        if not unm:
            return None
        base_k = self._prev_enabled(steps, nfull)
        if running and base_k >= 0 and self.cache[base_k] is None:
            raise ValueError("pipeline is still running")
        base = self._state_at(steps, base_k, None)
        halos = [op_halo(OPS[s["op"]], s["params"]) for s in unm]
        if any(h is None for h in halos):
            raise ValueError("a step without a halo cannot run on a patch; tick its map box")
        R = sum(halos) + max(int(r), int(show), 0) + 1
        y, x = min(max(int(y), 0), base.ny - 1), min(max(int(x), 0), base.nx - 1)
        y0, y1, x0, x1 = max(0, y - R), min(base.ny, y + R + 1), max(0, x - R), min(base.nx, x + R + 1)
        ay, ax = dict(base.axes["y"]), dict(base.axes["x"])
        ay["offset"] += y0 * ay["scale"]
        ax["offset"] += x0 * ax["scale"]
        st = SIState(base.data[:, y0:y1, x0:x1], {**base.axes, "y": ay, "x": ax})
        states = [st]
        for s in unm:
            states.append(apply_step(OPS[s["op"]], states[-1], s["params"]))
        final, sig = states[-1], None
        if final.n_sig > 0:
            sig = final
        else:
            for j in range(len(unm) - 1, -1, -1):
                if OPS[unm[j]["op"]]["scope"] == "reduce":
                    sig = states[j]
                    break
        return final, sig, y - y0, x - x0, y0, x0

    def patch(self, t, y, x, r=0, show=8):
        """Image of the unmapped steps' result within ``show`` pixels of the probe: (y0, x0, 2-D array), or None if all
        steps are mapped. Only this central region is exact; the outer ring of the computed patch is dropped."""
        loc = self.local(y, x, r, show)
        if loc is None:
            return None
        final, _, py, px, y0, x0 = loc
        img = final.image()
        a = img[min(max(int(t), 0), img.shape[0] - 1)]
        show = max(int(show), 0)
        ya, yb, xa, xb = max(0, py - show), min(a.shape[0], py + show + 1), max(0, px - show), min(a.shape[1], px + show + 1)
        return y0 + ya, x0 + xa, np.ascontiguousarray(a[ya:yb, xa:xb], dtype=np.float32)

    def signal_at(self, t, y, x, r=0, which="point"):
        if which == "point":
            loc = self.local(y, x, r)
            if loc is not None:
                _, sig, py, px, _, _ = loc
                if sig is not None:                  # (image-only steps after a reduce leave the signal pane as it was)
                    return sig.signal_at(t, py, px, r, "point")
        ss = self.signal_state()
        if ss is None:
            raise ValueError("no signal axes to show")
        d = self.display_state()      # the image may be binned / cropped relative to the signal's real-space grid
        y, x = y * ss.ny / d.ny, x * ss.nx / d.nx
        return ss.signal_at(t, y, x, r, which)

    # ---- export -----------------------------------------------------------------------------
    def export(self, path, intermediates=(), cmap="gray", vrange=None):
        """Save original + pipeline + chosen intermediate steps + result to one HDF5 file."""
        from ..io.writers import save_result
        with self._lock:
            if self.running:
                raise RuntimeError("pipeline is still running; wait for it to finish")
            bad = [k for k, st in enumerate(self.status) if st["state"] == "error"]
            if bad:
                raise RuntimeError(f"step {bad[0] + 1} failed; fix it before exporting")
            steps = copy.deepcopy(self.steps)
        enabled = [k for k, s in enumerate(steps) if s["enabled"]]
        if intermediates == "all":
            intermediates = enabled
        inter = {}
        for k in intermediates:
            k = int(k)
            if not (0 <= k < len(steps)) or not steps[k]["enabled"]:
                raise ValueError(f"step {k + 1} has no result to save (disabled or not computed)")
            inter[k] = self._state_at(steps, k, None).data
        last = enabled[-1] if enabled else -1
        final = self._state_at(steps, last, None)
        raw = self.source.get("raw", self.state0.data)
        res = None if last < 0 else final.data
        if res is not None and res.shape[0] == 1 and res.ndim == 3:
            res = res[0]
        out = save_result(path, raw, res, pipeline=steps, intermediates=inter,
                           calibration=_calib(self.state0), result_calibration=_calib(final),
                           source=self.source.get("path") or self.name,
                           metadata=self.source.get("metadata"),
                           original_metadata=self.source.get("original_metadata"),
                           axes=self.source.get("axes"))
        try:
            self.last_png = _save_png(os.path.splitext(os.fspath(path))[0] + ".png", final, cmap=cmap, vrange=vrange)
        except Exception as e:      # the .h5 is already written; report the figure problem without failing the export
            self.last_png = None
            log.warning("PNG export failed: %s", e, exc_info=True)
        return out
