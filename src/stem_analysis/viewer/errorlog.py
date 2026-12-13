"""Records every warning/error from the viewer: server code, background threads, and the browser.

Entries go to (1) an in-memory ring buffer shown in the page's Console drawer, (2) the terminal
(stderr) and (3) a rotating log file, so errors survive a closed tab or a restarted server.
"""
import collections
import itertools
import logging
import logging.handlers
import sys
import threading
import time
import traceback
from pathlib import Path

LOG_FILE = Path.home() / ".stem_analysis" / "viewer.log"
_buf = collections.deque(maxlen=1000)
_ids = itertools.count(1)
_installed = False
log = logging.getLogger("stem_analysis.viewer")
_SKIP = ("tornado.access",)   # one line per request; real failures are logged by our handlers


def add(level, source, msg, tb=""):
    _buf.append({"id": next(_ids), "t": time.time(), "level": level, "source": source, "msg": msg, "tb": tb})


def entries(since=0):
    return [e for e in list(_buf) if e["id"] > since]


def clear():
    _buf.clear()


class _Ring(logging.Handler):
    def emit(self, record):
        if record.name.startswith(_SKIP):
            return
        tb = "".join(traceback.format_exception(*record.exc_info)) if record.exc_info else ""
        add(record.levelname, record.name, record.getMessage(), tb)


def install():
    """Idempotent. Call once at server start."""
    global _installed
    if _installed:
        return
    _installed = True
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    ring = _Ring(logging.WARNING)
    err = logging.StreamHandler(sys.stderr)
    err.setFormatter(fmt)
    err.addFilter(lambda r: not r.name.startswith(_SKIP))
    root.addHandler(ring)
    root.addHandler(err)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        fh.addFilter(lambda r: not r.name.startswith(_SKIP))
        root.addHandler(fh)
    except OSError as e:   # read-only home etc.: keep running without a file
        log.warning("could not open log file %s: %s", LOG_FILE, e)

    def _exc(exc_type, exc, tb):
        log.error("Uncaught exception", exc_info=(exc_type, exc, tb))
    sys.excepthook = _exc
    threading.excepthook = lambda a: log.error("Uncaught exception in thread %s", getattr(a.thread, "name", "?"),
                                              exc_info=(a.exc_type, a.exc_value, a.exc_traceback))


def install_loop_handler(loop):
    """Errors inside executor jobs / callbacks on the event loop."""
    def handler(_loop, ctx):
        exc = ctx.get("exception")
        log.error("asyncio: %s", ctx.get("message", ""), exc_info=(type(exc), exc, exc.__traceback__) if exc else None)
    loop.set_exception_handler(handler)
