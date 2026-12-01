"""One loaded instance per model name, shared by every effect run.

This module must not import Torch or audio_ai, so the classical part of the app keeps working
without the optional AI packages.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

_models: dict[str, Any] = {}
_lock = threading.Lock()


def get(name: str, loader: Callable[[], Any]) -> Any:
    """Return the cached model for ``name``, calling ``loader`` the first time only.

    If the loader raises, nothing is cached, so the next call tries again.
    """
    with _lock:
        if name not in _models:
            _models[name] = loader()
        return _models[name]


def put(name: str, model: Any) -> None:
    """Install a model directly. Tests use this to put in fakes."""
    with _lock:
        _models[name] = model


def clear() -> None:
    """Forget every cached model so the next use loads it again."""
    with _lock:
        _models.clear()
