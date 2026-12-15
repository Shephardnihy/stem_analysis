"""Tiny micrograph viewer: tornado server + static page. Readers come from rosettasciio."""
import argparse # parse arguments
import atexit # cleanup on exit (interpreter)
import gc # garbage collection
import itertools
import json
import logging
import os
import tempfile
import webbrowser

import numpy as np
import tornado.ioloop
import tornado.web
import tornado.websocket

from ..io import read
from ..io.writers import load_pipeline, pipeline_from_text, save_pipeline
from . import errorlog
from .sidata import SIDataset
from ..operations import load_ops, ops_schema, set_workers
from .pipeline import Dataset

STATIC = os.path.join(os.path.dirname(__file__), "static")
DATASETS = {}  # id -> pipeline.Dataset
_ids = itertools.count(1)


def register(path, name, source_path=None, roles=None):
    """source_path: where the data really came from (None for browser uploads read from a temp file)."""
    return register_array(read(path), name, source_path, roles)


def register_array(d, name, source_path=None, roles=None):
    """d: rsciio-style dict {"data", "axes"}, or a plain ndarray. roles: optional list of nav/sig/time per axis."""
    if not isinstance(d, dict):
        d = {"data": d}
    data = np.asarray(d["data"])
    axes = list(d.get("axes", []))
    keep = [k for k, n in enumerate(data.shape) if n > 1]      # drop singleton axes
    if len(keep) < 2:
        raise ValueError(f"Data has shape {data.shape}; need at least 2 non-singleton axes")
    if len(keep) < data.ndim:
        data = data.reshape([data.shape[k] for k in keep])
        axes = [axes[k] if k < len(axes) else {} for k in keep]
    i = next(_ids)
    source = {"path": source_path, "metadata": d.get("metadata", {}), "original_metadata": d.get("original_metadata", {})}
    DATASETS[i] = SIDataset(i, name, data, axes, source, roles)
    return DATASETS[i].info()


class Log(tornado.web.RequestHandler):
    """GET entries after ?since=ID; POST reports a browser-side error; DELETE clears."""
    def get(self):
        self.write({"entries": errorlog.entries(int(self.get_argument("since", 0))), "file": str(errorlog.LOG_FILE)})

    def post(self):
        b = json.loads(self.request.body or b"{}")
        errorlog.log.log(logging.ERROR if b.get("level") == "error" else logging.WARNING,
                         "[browser %s] %s%s", self.request.headers.get("Referer", "").split("//")[-1].split("?")[0],
                         str(b.get("msg", ""))[:2000], ("\n" + str(b["tb"])[:4000]) if b.get("tb") else "")

    def delete(self):
        errorlog.clear()


class ConsoleJS(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Content-Type", "text/javascript")
        with open(os.path.join(STATIC, "console.js"), "rb") as f:
            self.write(f.read())


class Index(tornado.web.RequestHandler):
    def initialize(self, page="si.html"):
        self.page = page

    def get(self):
        self.set_header("Content-Type", "text/html")
        with open(os.path.join(STATIC, self.page), "rb") as f:
            self.write(f.read())


def _fail(handler, e):
    errorlog.log.warning("%s %s failed: %s", handler.request.method, handler.request.path, e, exc_info=True)
    handler.set_status(400)
    handler.write({"error": str(e)})


class SISignal(tornado.web.RequestHandler):
    def get(self, i):
        ds = _ds(i)
        g = lambda k, d=0: float(self.get_argument(k, d))
        try:
            sp = ds.signal_at(int(g("t")), g("y"), g("x"), g("r"), self.get_argument("which", "point"))
        except ValueError as e:
            return _fail(self, e)
        self.set_header("Content-Type", "application/octet-stream")
        self.write(np.ascontiguousarray(sp, dtype="<f4").tobytes())


class SIPatch(tornado.web.RequestHandler):
    def get(self, i):
        """Result of the unmapped steps on a patch around the probe: int32 [y0, x0, h, w] + float32 image."""
        ds = _ds(i)
        g = lambda k, d=0: float(self.get_argument(k, d))
        try:
            p = ds.patch(int(g("t")), g("y"), g("x"), g("r"), int(g("show", 8)))
        except ValueError as e:
            return _fail(self, e)
        self.set_header("Content-Type", "application/octet-stream")
        if p is None:
            return self.write(np.array([0, 0, 0, 0], "<i4").tobytes())
        y0, x0, a = p
        self.write(np.array([y0, x0, a.shape[0], a.shape[1]], "<i4").tobytes() + np.ascontiguousarray(a, "<f4").tobytes())


class Preview(tornado.web.RequestHandler):
    def put(self, i):
        """Body: {"step": k | null} — which pipeline step the viewer shows."""
        try:
            k = json.loads(self.request.body).get("step")
            _ds(i).set_preview(None if k is None else int(k))
            self.write({"ok": True})
        except Exception as e:
            _fail(self, e)


class Axes(tornado.web.RequestHandler):
    def put(self, i):
        """Body: {"roles": [...], "axes": [{name, scale, offset, units}, ...]} (axes optional)."""
        try:
            b = json.loads(self.request.body)
            ds = _ds(i)
            ds.set_roles(b.get("roles") or ds.roles, b.get("axes"))
            self.write(ds.info())
        except Exception as e:
            _fail(self, e)


_UPLOADS = []


@atexit.register
def _cleanup_uploads():
    for p in _UPLOADS:
        try:
            os.unlink(p)
        except OSError:
            pass


MAX_UPLOAD = 64 * 1024**3


async def _register_async(*args):
    """Read the file off the event loop so the server keeps answering while a big file loads."""
    return await tornado.ioloop.IOLoop.current().run_in_executor(None, register, *args)


class Open(tornado.web.RequestHandler):
    """Open a file that is already on this machine, by path (nothing is uploaded)."""
    async def post(self):
        try:
            path = os.path.expanduser(json.loads(self.request.body)["path"].strip().strip('"'))
            if not os.path.isfile(path):
                raise FileNotFoundError(f"no such file: {path}")
            self.write(await _register_async(path, os.path.basename(path), os.path.abspath(path)))
        except Exception as e:
            errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
            self.set_status(400)
            self.write({"error": str(e)})


@tornado.web.stream_request_body
class Upload(tornado.web.RequestHandler):
    """Upload streamed straight to a temp file chunk by chunk: memory use stays small at any size.

    The browser sends the raw file as the request body (no multipart); the name is in ?name=.
    """
    def prepare(self):
        self.request.connection.set_max_body_size(MAX_UPLOAD)
        self.name = os.path.basename(self.get_argument("name", "upload"))
        self.tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(self.name)[1], delete=False)
        self.received = 0

    def data_received(self, chunk):
        self.tmp.write(chunk)
        self.received += len(chunk)

    def on_connection_close(self):  # browser cancelled / tab closed mid-upload
        self._discard()

    def _discard(self):
        if getattr(self, "tmp", None) is not None:
            self.tmp.close()
            try:
                os.unlink(self.tmp.name)
            except OSError:
                pass
            self.tmp = None

    async def post(self):
        self.tmp.close()
        path = self.tmp.name
        try:
            if self.received == 0:
                raise ValueError("empty upload")
            info = await _register_async(path, self.name, None)
            _UPLOADS.append(path)        # normally deleted when the dataset is released; else at exit
            DATASETS[info["id"]].temp_path = path
            self.tmp = None
            self.write(info)
        except Exception as e:
            self._discard()
            errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
            self.set_status(400)
            self.write({"error": str(e)})


# ---- releasing memory when the viewer tab is closed ---------------------------------------
# Each open page holds a WebSocket to /ws/<id>. When the last one for a dataset closes, the
# dataset is freed after a short grace period (so a reload or the 2D -> 4D redirect keeps it).
RELEASE_GRACE = 8.0
_clients = {}   # id -> number of open pages
_timers = {}    # id -> pending release handle


def release_dataset(i):
    ds = DATASETS.pop(i, None)
    _clients.pop(i, None)
    _timers.pop(i, None)
    if ds is None:
        return
    if hasattr(ds, "close"):
        ds.close()
    tmp = getattr(ds, "temp_path", None)
    del ds
    if tmp:
        try:
            os.unlink(tmp)
            _UPLOADS.remove(tmp)
        except (OSError, ValueError):
            pass
    gc.collect()
    print(f"Released dataset {i} (viewer closed)")


class Session(tornado.websocket.WebSocketHandler):
    def check_origin(self, origin):      # local app: only accept pages served from this host
        return origin.split("://", 1)[-1].split("/")[0].split(":")[0] in ("localhost", "127.0.0.1")

    def open(self, i):
        self.i = int(i)
        if self.i not in DATASETS:
            self.close(4404, "dataset not found")
            return
        _clients[self.i] = _clients.get(self.i, 0) + 1
        t = _timers.pop(self.i, None)
        if t is not None:
            tornado.ioloop.IOLoop.current().remove_timeout(t)

    def on_message(self, message):       # page heartbeat; nothing to do
        pass

    def on_close(self):
        i = getattr(self, "i", None)
        if i is None or i not in _clients:
            return
        _clients[i] -= 1
        if _clients[i] <= 0:
            _timers[i] = tornado.ioloop.IOLoop.current().call_later(RELEASE_GRACE, release_dataset, i)


def _ds(i):
    ds = DATASETS.get(int(i))
    if ds is None:
        raise tornado.web.HTTPError(404)
    return ds


class Info(tornado.web.RequestHandler):
    def get(self, i):
        ds = _ds(i)
        self.write(ds.original_info() if self.get_argument("stage", "") == "original" else ds.info())


class Data(tornado.web.RequestHandler):
    def get(self, i):
        ds = _ds(i)
        n = int(self.get_argument("frame", 0))
        self.set_header("Content-Type", "application/octet-stream")
        self.write(ds.frame(n, self.get_argument("stage", "result")).tobytes())


def _cmaps():
    """matplotlib colormaps (colorcet's register themselves as ``cet_*``), grouped, without the ``_r`` twins."""
    import matplotlib
    import colorcet  # noqa: F401  (registers its maps with matplotlib)
    names = sorted((n for n in matplotlib.colormaps if not n.endswith("_r")), key=str.lower)
    cet = [n for n in names if n.startswith("cet_")]
    return [{"group": "matplotlib", "names": [n for n in names if n not in cet]},
            {"group": "colorcet", "names": cet}]


class Colormaps(tornado.web.RequestHandler):
    def get(self, name=None):
        import matplotlib
        import numpy as np
        if not name:
            self.write({"groups": _cmaps()})
            return
        if name not in matplotlib.colormaps:
            raise tornado.web.HTTPError(404)
        lut = (matplotlib.colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(int)
        self.write({"lut": lut.ravel().tolist()})


class Ops(tornado.web.RequestHandler):
    def get(self):
        self.write({"ops": ops_schema()})


class Pipeline(tornado.web.RequestHandler):
    def get(self, i):
        self.write({"steps": _ds(i).steps})

    def put(self, i):
        try:
            _ds(i).set_pipeline(json.loads(self.request.body)["steps"])
            self.write({"ok": True})
        except Exception as e:
            errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
            self.set_status(400)
            self.write({"error": str(e)})


def _default_export_path(ds):
    src = ds.source.get("path")
    folder = os.path.dirname(src) if src else os.getcwd()
    stem = os.path.splitext(ds.name)[0] or "data"
    p, n = os.path.join(folder, f"{stem}_analysis.h5"), 1
    while os.path.exists(p):
        p, n = os.path.join(folder, f"{stem}_analysis_{n}.h5"), n + 1
    return p


def _check_export_path(path, overwrite):
    path = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
    if os.path.isdir(path):
        raise ValueError("that is a folder; add a file name ending in .h5")
    if not path.lower().endswith((".h5", ".hdf5")):
        path += ".h5"
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        raise ValueError(f"folder does not exist: {folder}")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(path)
    return path


class Export(tornado.web.RequestHandler):
    def get(self, i):
        """Default save location, shown in the UI before exporting."""
        self.write({"path": _default_export_path(_ds(i))})

    def post(self, i):
        try:
            ds = _ds(i)
            b = json.loads(self.request.body or b"{}")
            try:
                path = _check_export_path(b.get("path") or _default_export_path(ds), b.get("overwrite"))
            except FileExistsError as e:
                errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
                self.set_status(409)
                self.write({"error": f"{e} already exists", "exists": True})
                return
            ds.export(path, b.get("intermediates") or [], cmap=b.get("cmap") or "gray", vrange=b.get("range"))
            ds.last_export = path
            self.write({"path": path, "png": getattr(ds.pipe, "last_png", None)})
        except Exception as e:
            errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
            self.set_status(400)
            self.write({"error": str(e)})


def _ask_save_path(initial):
    """Native Save-As dialog on the machine running the server (it is a local app)."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return filedialog.asksaveasfilename(
            parent=root, title="Export analysis result", defaultextension=".h5",
            initialdir=os.path.dirname(initial) or os.getcwd(), initialfile=os.path.basename(initial),
            filetypes=[("HDF5", "*.h5 *.hdf5"), ("All files", "*.*")]) or ""
    finally:
        root.destroy()


class Browse(tornado.web.RequestHandler):
    async def post(self, i):
        b = json.loads(self.request.body or b"{}")
        initial = b.get("path") or _default_export_path(_ds(i))
        try:
            path = await tornado.ioloop.IOLoop.current().run_in_executor(None, _ask_save_path, initial)
            self.write({"path": path})
        except Exception as e:
            errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
            self.set_status(400)
            self.write({"error": f"Could not open a file dialog: {e}"})


class ExportDownload(tornado.web.RequestHandler):
    def get(self, i):
        path = getattr(_ds(i), "last_export", None)
        if not path or not os.path.exists(path):
            raise tornado.web.HTTPError(404)
        self.set_header("Content-Type", "application/x-hdf5")
        self.set_header("Content-Disposition", f'attachment; filename="{os.path.basename(path)}"')
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                self.write(chunk)


class PipelineFile(tornado.web.RequestHandler):
    def get(self, i):
        ds = _ds(i)
        with tempfile.TemporaryDirectory() as d:
            p = save_pipeline(os.path.join(d, "p.json"), ds.steps)
            with open(p, encoding="utf-8") as fh:
                body = fh.read()
        stem = os.path.splitext(ds.name)[0] or "pipeline"
        self.set_header("Content-Type", "application/json")
        self.set_header("Content-Disposition", f'attachment; filename="{stem}_pipeline.json"')
        self.write(body)

    def post(self, i):
        try:
            ds = _ds(i)
            f = self.request.files["file"][0]
            if f["filename"].lower().endswith((".h5", ".hdf5")):
                with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as t:
                    t.write(f["body"])
                try:
                    steps = load_pipeline(t.name)
                finally:
                    os.unlink(t.name)
            else:
                steps = pipeline_from_text(f["body"].decode("utf-8"))
            ds.set_pipeline(steps)  # validates every op before touching the current pipeline
            self.write({"steps": ds.steps})
        except Exception as e:
            errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
            self.set_status(400)
            self.write({"error": str(e)})


class Calib(tornado.web.RequestHandler):
    def put(self, i):
        try:
            b = json.loads(self.request.body)
            self.write(_ds(i).set_calibration(b["scale"], b["units"]))
        except Exception as e:
            errorlog.log.warning("%s %s failed: %s", self.request.method, self.request.path, e, exc_info=True)
            self.set_status(400)
            self.write({"error": str(e)})


class Status(tornado.web.RequestHandler):
    def get(self, i):
        self.write(_ds(i).status_json())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Micrograph viewer")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ops", nargs="*", default=[], help="Python files that register operations with @operation")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker threads for mapped runs (default: core count, at most 8; env STEM_ANALYSIS_WORKERS)")
    a = ap.parse_args(argv)
    if a.workers:
        set_workers(a.workers)
    if a.ops:
        load_ops(*a.ops)
    serve(a.file, a.port)


def serve(source=None, port=8765, roles=None):
    """Start the viewer. source: file path, numpy array (2-D/3-D), or None."""
    app = tornado.web.Application(
        [(r"/", Index), (r"/4d", tornado.web.RedirectHandler, {"url": "/"}),
         (r"/api/preview/(\d+)", Preview), (r"/api/si/(\d+)/signal", SISignal), (r"/api/si/(\d+)/patch", SIPatch), (r"/api/axes/(\d+)", Axes), (r"/ws/(\d+)", Session), (r"/api/log", Log), (r"/console.js", ConsoleJS), (r"/api/open", Open), (r"/api/upload", Upload), (r"/api/info/(\d+)", Info), (r"/api/data/(\d+)", Data),
         (r"/api/ops", Ops), (r"/api/colormaps", Colormaps), (r"/api/colormap/([\w.+-]+)", Colormaps), (r"/api/pipeline/(\d+)", Pipeline), (r"/api/status/(\d+)", Status), (r"/api/calib/(\d+)", Calib),
         (r"/api/export/(\d+)", Export), (r"/api/export/(\d+)/download", ExportDownload),
         (r"/api/export/(\d+)/browse", Browse),
         (r"/api/pipelinefile/(\d+)", PipelineFile)],
    )
    # normal requests keep tornado's 100 MB default; only /api/upload streams larger bodies to disk
    errorlog.install()
    errorlog.install_loop_handler(tornado.ioloop.IOLoop.current().asyncio_loop)
    app.listen(port, address="127.0.0.1")
    url = f"http://localhost:{port}/"
    if source is not None:
        info = (register(source, os.path.basename(source), os.path.abspath(source), roles)
                if isinstance(source, (str, os.PathLike))
                else register_array(source, "array", roles=roles))
        url += f"?id={info['id']}"
    print("Serving", url, f"(errors are logged to {errorlog.LOG_FILE})")
    webbrowser.open(url)
    tornado.ioloop.IOLoop.current().start()
