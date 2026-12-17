"""Windows are closed after every test; they must not wait for an answer about unsaved changes."""

from __future__ import annotations

import pytest

from audamix_frontend.window import MainWindow


@pytest.fixture(autouse=True)
def discard_unsaved_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MainWindow, "_ask_unsaved", lambda self, unsaved: "discard")
