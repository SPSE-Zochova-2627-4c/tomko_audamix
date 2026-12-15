"""The export dialog: where to save, which format and encoding, and the text tags to write."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from audamix.data import ffmpeg_export
from audamix.data.audio_data import SUPPORTED_AUDIO_EXTENSIONS, TAG_SUPPORT

from .dialogs import _OK_CANCEL, EXPORT_FORMATS
from .model import ExportOptions

_PCM = (("16-bit PCM", "PCM_16"), ("24-bit PCM", "PCM_24"), ("32-bit PCM", "PCM_32"),
        ("32-bit float", "FLOAT"))
ENCODINGS: dict[str, tuple[tuple[str, str], ...]] = {
    "WAV": (*_PCM, ("64-bit float", "DOUBLE"), ("8-bit PCM", "PCM_U8")),
    "FLAC": (("16-bit", "PCM_16"), ("24-bit", "PCM_24")),
    "OGG/Opus": (("Vorbis", "VORBIS"), ("Opus", "OPUS")),
    "AIFF": _PCM, "AU": _PCM, "CAF": _PCM,
    "MP3": (("MP3", "MPEG_LAYER_III"),),
}
SUFFIXES = {"WAV": ".wav", "FLAC": ".flac", "OGG/Opus": ".ogg", "AIFF": ".aiff", "AU": ".au",
            "CAF": ".caf", "MP3": ".mp3"}
RATES = (8000, 16000, 22050, 32000, 44100, 48000, 96000)
OPUS_RATES = (8000, 12000, 16000, 24000, 48000)  # all libsndfile's Opus encoder accepts
TAG_LABELS = (("title", "Title"), ("artist", "Artist"), ("album", "Album"), ("genre", "Genre"),
              ("date", "Year"), ("tracknumber", "Track number"), ("comment", "Comment"),
              ("copyright", "Copyright"), ("license", "License"))


CUSTOM = "Custom (FFmpeg)"


def suffix_for(format_name: str, encoding: str) -> str:
    if format_name == CUSTOM:
        return str(ffmpeg_export.PRESETS[encoding][3])
    return ".opus" if encoding == "OPUS" else SUFFIXES[format_name]


def tag_summary(tags: dict[str, str]) -> str:
    shown = [f"{label}: {tags[key]}" for key, label in TAG_LABELS if tags.get(key)]
    return ", ".join(shown) if shown else "No metadata"


class MetadataDialog(QDialog):
    """The tag editor. Fields the chosen file type cannot store are greyed out but keep their text."""

    def __init__(self, tags: dict[str, str], kept: frozenset[str], note: str,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit metadata")
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.edits: dict[str, QLineEdit] = {}
        for key, label in TAG_LABELS:
            edit = QLineEdit(tags.get(key, ""), self)
            edit.setEnabled(key in kept)
            self.edits[key] = edit
            form.addRow(label, edit)
        hint = QLabel(note, self)
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QDialogButtonBox(_OK_CANCEL)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict[str, str]:
        return {key: edit.text().strip() for key, edit in self.edits.items()}


def with_suffix(text: str, suffix: str) -> str:
    """Swap a known audio extension for ``suffix``; any other dot in the name belongs to the name."""
    path = Path(text)
    known = (*SUPPORTED_AUDIO_EXTENSIONS, *ffmpeg_export.CUSTOM_EXTENSIONS)
    return str(path.with_suffix(suffix) if path.suffix.lower() in known
               else path.with_name(path.name + suffix))


class ExportDialog(QDialog):
    def __init__(self, stem: str, folder: str, default_format: str, project_rate: int, project_channels: int,
                 tags: dict[str, str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export audio")
        self.setMinimumWidth(520)
        self._project_rate = project_rate
        layout = QVBoxLayout(self)

        where = QGroupBox("Save as", self)
        row = QHBoxLayout(where)
        self.path_edit = QLineEdit(self)
        self.path_edit.setPlaceholderText("Choose where to save the file")
        browse = QPushButton("Browse…", self)
        browse.clicked.connect(self._browse)
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        layout.addWidget(where)

        form_box = QGroupBox("Format", self)
        form = QFormLayout(form_box)
        self.format = QComboBox(self)
        self.format.addItems([*EXPORT_FORMATS, CUSTOM])
        if ffmpeg_export.ffmpeg_path() is None:
            item = self.format.model().item(self.format.count() - 1)  # type: ignore[attr-defined]
            item.setEnabled(False)
            item.setToolTip("Custom export needs FFmpeg, which was not found on this computer.")
        self.format.setCurrentText(default_format if default_format in EXPORT_FORMATS else "WAV")
        self.encoding = QComboBox(self)
        self.rate = QComboBox(self)
        self.channels = QComboBox(self)
        self.channels.addItem(f"Same as the project ({'stereo' if project_channels == 2 else 'mono'})", None)
        self.channels.addItem("Mono (mixes both sides together)", 1)
        self.channels.addItem("Stereo", 2)
        form.addRow("File type", self.format)
        self.encoding_label = QLabel("Encoding", self)
        form.addRow(self.encoding_label, self.encoding)
        form.addRow("Sample rate", self.rate)
        form.addRow("Channels", self.channels)
        self.bit_rate = QComboBox(self)
        self.bit_rate.addItem("Default", None)
        for value in ffmpeg_export.BIT_RATES:
            self.bit_rate.addItem(f"{value} kbit/s", value)
        self.extra = QLineEdit(self)
        self.extra.setPlaceholderText("Optional, for example: -q:a 2")
        form.addRow("Bit rate", self.bit_rate)
        form.addRow("FFmpeg options", self.extra)
        self._form = form
        layout.addWidget(form_box)

        tag_box = QGroupBox("Metadata", self)
        tag_row = QHBoxLayout(tag_box)
        self.tags = dict(tags)
        self.tag_label = QLabel(self)
        self.tag_label.setObjectName("muted")
        self.tag_label.setWordWrap(True)
        self.tag_button = QPushButton("Edit metadata…", self)
        self.tag_button.clicked.connect(self._edit_tags)
        tag_row.addWidget(self.tag_label, 1)
        tag_row.addWidget(self.tag_button)
        layout.addWidget(tag_box)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, self)
        self.export_button = buttons.addButton("Export", QDialogButtonBox.ButtonRole.AcceptRole)
        self.export_button.setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.format.currentTextChanged.connect(self._format_changed)
        self.encoding.currentIndexChanged.connect(self._encoding_changed)
        self._format_changed(self.format.currentText())
        stem_path = Path(folder or ".") / stem
        self.path_edit.setText(with_suffix(f"{stem_path}-edited", self._suffix()))

    def _suffix(self) -> str:
        return suffix_for(self.format.currentText(), str(self.encoding.currentData()))

    def _format_changed(self, name: str) -> None:
        self.encoding.blockSignals(True)
        self.encoding.clear()
        if name == CUSTOM:
            for key, preset in ffmpeg_export.PRESETS.items():
                self.encoding.addItem(preset[0], key)
        else:
            for label, subtype in ENCODINGS[name]:
                self.encoding.addItem(label, subtype)
        self.encoding.blockSignals(False)
        self.encoding_label.setText("Codec" if name == CUSTOM else "Encoding")
        self._encoding_changed()

    def _kept_tags(self) -> frozenset[str]:
        name = self.format.currentText()
        if name == CUSTOM:
            return frozenset(key for key, _ in TAG_LABELS)
        return frozenset(TAG_SUPPORT["OGG" if name == "OGG/Opus" else name])

    def _encoding_changed(self) -> None:
        """Keep the file name, the sample rates and the custom rows in step with the choice."""
        custom = self.format.currentText() == CUSTOM
        previous = self.rate.currentData()
        self.rate.clear()
        if self.encoding.currentData() == "OPUS":
            for value in OPUS_RATES:
                self.rate.addItem(f"{value} Hz", value)
            self.rate.setCurrentIndex(max(0, self.rate.findData(
                previous if previous in OPUS_RATES else self._project_rate if self._project_rate in OPUS_RATES
                else 48000)))
        else:
            self.rate.addItem(f"Same as the project ({self._project_rate} Hz)", None)
            for value in RATES:
                self.rate.addItem(f"{value} Hz", value)
            self.rate.setCurrentIndex(max(0, self.rate.findData(previous)))
        lossy = custom and ffmpeg_export.PRESETS[str(self.encoding.currentData())][4]
        self._form.setRowVisible(self.bit_rate, lossy)
        self._form.setRowVisible(self.extra, custom)
        text = self.path_edit.text()
        if text:
            self.path_edit.setText(with_suffix(text, self._suffix()))
        self._show_tags()

    def _show_tags(self) -> None:
        kept = self._kept_tags()
        stored = {key: value for key, value in self.tags.items() if key in kept}
        self.tag_label.setText(tag_summary(stored) if kept else "This file type cannot store metadata.")
        self.tag_button.setEnabled(bool(kept))

    def _edit_tags(self) -> None:
        kept = self._kept_tags()
        if self.format.currentText() == CUSTOM:
            note = "FFmpeg ignores the fields its format has no place for."
        elif len(kept) == len(TAG_LABELS):
            note = ""
        else:
            note = "Greyed-out fields cannot be stored in this file type."
        dialog = MetadataDialog(self.tags, kept, note, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.tags = dialog.values()
            self._show_tags()

    def _browse(self) -> None:
        suffix = self._suffix()
        path, _ = QFileDialog.getSaveFileName(self, "Save as", self.path_edit.text(),
                                              f"{self.format.currentText()} (*{suffix})")
        if path:
            self.path_edit.setText(with_suffix(path, suffix))

    def path(self) -> str:
        return with_suffix(self.path_edit.text().strip(), self._suffix())

    def options(self) -> ExportOptions:
        common = {"sample_rate": self.rate.currentData(), "channels": self.channels.currentData(),
                  "tags": dict(self.tags)}  # the writer drops what the file type cannot hold
        if self.format.currentText() == CUSTOM:
            return ExportOptions(**common, ffmpeg=ffmpeg_export.build_args(
                str(self.encoding.currentData()), self.bit_rate.currentData(), self.extra.text()))
        return ExportOptions(**common, subtype=str(self.encoding.currentData()))

    def accept(self) -> None:
        if not self.path_edit.text().strip():
            QMessageBox.warning(self, "Export audio", "Choose where to save the file.")
            return
        try:
            self.options()
        except ValueError:
            QMessageBox.warning(self, "Export audio", "The FFmpeg options have an unmatched quote.")
            return
        target = Path(self.path())
        if not target.parent.is_dir():
            QMessageBox.warning(self, "Export audio", f"The folder {target.parent} does not exist.")
            return
        if target.exists() and QMessageBox.question(
                self, "Export audio", f"{target.name} already exists. Replace it?",
        ) != QMessageBox.StandardButton.Yes:
            return
        super().accept()
