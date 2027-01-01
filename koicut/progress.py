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


@contextmanager
def stage(start, end, low=25, high=40):
    """Map a nested converter's progress without losing cancellation checks."""
    parent = _sink.get()
    if parent is None:
        yield
        return

    def forward(percent, message):
        if percent is not None:
            fraction = min(1., max(0., (percent-low)/(high-low)))
            percent = round(start + (end-start)*fraction)
        parent(percent, message)

    with reporting(forward):
        yield
