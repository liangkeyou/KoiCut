"""Cooperative checkpoints; plain library calls need no GUI or event loop."""
from contextlib import contextmanager
from contextvars import ContextVar


class Cancelled(Exception):
    pass


_sink = ContextVar("koicut_progress", default=None)


@contextmanager
def reporting(callback):
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


def checkpoint(percent=None, message=""):
    callback = _sink.get()
    if callback is not None:
        callback(percent, message)
