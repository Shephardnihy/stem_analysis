"""Tiny micrograph viewer: tornado server + static page. Readers come from rosettasciio."""
import argparse
import itertools
import json
import os
import tempfile
import webbrowser

import numpy as np
import tornado.ioloop
import tornado.web

from ..io import read
from ..io.writers import load_pipeline, pipeline_from_text, save_pipeline
from .pipeline import Dataset, ops_schema

STATIC = os.path.join(os.path.dirname(__file__), "static")
DATASETS = {}  # id -> pipeline.Dataset
_ids = itertools.count(1)


def register(path, name, source_path=None):
    """source_path: where the data really came from (None for browser uploads read from a temp file)."""
    return register_array(read(path), name, source_path)


def register_array(d, name, source_path=None):
    """d: rsciio-style dict {"data", "axes"}, or a plain ndarray."""
    if not isinstance(d, dict):
        d = {"data": d}
    data = np.squeeze(np.asarray(d["data"]))
    if data.ndim < 2:
        raise ValueError(f"Data is {data.ndim}-D after squeeze; need at least 2-D")
    # last two axes are image (y, x); everything else is flattened into frames
    ny, nx = data.shape[-2:]
    frames = data.reshape(-1, ny, nx)
    ax = d.get("axes", [])
    xa = ax[-1] if len(ax) >= 1 else {}
    ya = ax[-2] if len(ax) >= 2 else {}
    i = next(_ids)
    meta = {
        "dtype": str(data.dtype),
        "scale": [float(ya.get("scale", 1) or 1), float(xa.get("scale", 1) or 1)],
        "units": [str(ya.get("units", "") or ""), str(xa.get("units", "") or "")],
    }
    meta["file_scale"], meta["file_units"] = list(meta["scale"]), list(meta["units"])
    source = {"path": source_path, "raw": frames, "axes": d.get("axes", []),
              "metadata": d.get("metadata", {}), "original_metadata": d.get("original_metadata", {})}
    DATASETS[i] = Dataset(i, name, frames, meta, source)
    return DATASETS[i].info()


class Index(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Content-Type", "text/html")
        with open(os.path.join(STATIC, "index.html"), "rb") as f:
            self.write(f.read())


class Open(tornado.web.RequestHandler):
    def post(self):
        try:
            if self.request.files:
                f = self.request.files["file"][0]
                suffix = os.path.splitext(f["filename"])[1]
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as t:
                    t.write(f["body"])
                try:
                    info = register(t.name, f["filename"], None)
                finally:
                    os.unlink(t.name)
            else:
                path = json.loads(self.request.body)["path"]
                info = register(path, os.path.basename(path), os.path.abspath(path))
            self.write(info)
        except Exception as e:
            self.set_status(400)
            self.write({"error": str(e)})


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
                self.set_status(409)
                self.write({"error": f"{e} already exists", "exists": True})
                return
            ds.export(path, b.get("intermediates") or [])
            ds.last_export = path
            self.write({"path": path})
        except Exception as e:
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
            self.set_status(400)
            self.write({"error": str(e)})


class Calib(tornado.web.RequestHandler):
    def put(self, i):
        try:
            b = json.loads(self.request.body)
            self.write(_ds(i).set_calibration(b["scale"], b["units"]))
        except Exception as e:
            self.set_status(400)
            self.write({"error": str(e)})


class Status(tornado.web.RequestHandler):
    def get(self, i):
        self.write(_ds(i).status_json())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Micrograph viewer")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    serve(a.file, a.port)


def serve(source=None, port=8765):
    """Start the viewer. source: file path, numpy array (2-D/3-D), or None."""
    app = tornado.web.Application(
        [(r"/", Index), (r"/api/open", Open), (r"/api/info/(\d+)", Info), (r"/api/data/(\d+)", Data),
         (r"/api/ops", Ops), (r"/api/pipeline/(\d+)", Pipeline), (r"/api/status/(\d+)", Status), (r"/api/calib/(\d+)", Calib),
         (r"/api/export/(\d+)", Export), (r"/api/export/(\d+)/download", ExportDownload),
         (r"/api/export/(\d+)/browse", Browse),
         (r"/api/pipelinefile/(\d+)", PipelineFile)],
        max_body_size=4 * 1024**3,
    )
    app.listen(port, address="127.0.0.1")
    url = f"http://localhost:{port}/"
    if source is not None:
        info = (register(source, os.path.basename(source), os.path.abspath(source))
                if isinstance(source, (str, os.PathLike))
                else register_array(source, "array"))
        url += f"?id={info['id']}"
    print("Serving", url)
    webbrowser.open(url)
    tornado.ioloop.IOLoop.current().start()
