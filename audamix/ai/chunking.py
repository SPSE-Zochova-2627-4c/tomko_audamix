"""Process a long 1-D signal in overlapping chunks, joined with linear cross-fades.

Pure NumPy, so it can be imported without Torch. Diffusion models need memory that grows with
the chunk length, so long selections are split; the cross-fade hides the seams.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np

cancel = threading.Event()  # set by the UI to stop a long AI effect


class Cancelled(BaseException):
    """The user cancelled the running effect.

    Not an ``Exception``: the model libraries' own ``except Exception`` must not swallow it."""


def check_cancel(*_: object) -> None:
    if cancel.is_set():
        raise Cancelled


@contextmanager
def interruptible() -> Iterator[None]:
    """While active, Cancel also stops a Torch model between two of its layers, not only between chunks."""
    try:
        from torch.nn.modules.module import register_module_forward_pre_hook
    except ImportError:
        yield
        return
    handle = register_module_forward_pre_hook(check_cancel)
    try:
        yield
    finally:
        handle.remove()


def chunked(x: np.ndarray, chunk: int, overlap: int,
            process: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply ``process`` to ``x`` in chunks of ``chunk`` samples that overlap by ``overlap``.

    ``process`` must return an array of the same length as its input. Each chunk fades in over
    the overlap with the previous one and out over the overlap with the next one; the weights are
    normalised, so a constant signal comes out unchanged.
    """
    if chunk <= 0 or not 0 <= overlap < chunk:
        raise ValueError("Need chunk > 0 and 0 <= overlap < chunk")
    data = np.asarray(x, dtype=np.float64)
    n = data.shape[0]
    if n <= chunk:
        check_cancel()
        return np.asarray(process(data), dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    weight = np.zeros(n, dtype=np.float64)
    start = 0
    while True:
        check_cancel()
        end = min(n, start + chunk)
        segment = np.asarray(process(data[start:end]), dtype=np.float64)
        if segment.shape[0] != end - start:
            raise ValueError("process must return the same number of samples it receives")
        w = np.ones(end - start, dtype=np.float64)
        if start > 0 and overlap:
            w[:overlap] = np.linspace(0.0, 1.0, overlap)
        if end < n and overlap:
            w[-overlap:] = np.linspace(1.0, 0.0, overlap)
        out[start:end] += segment * w
        weight[start:end] += w
        if end >= n:
            break
        start = end - overlap
    return out / np.maximum(weight, 1e-12)
