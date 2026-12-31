"""Minimal Krita 5.x LipSync 2D Docker widget (PyQt6 and PyQt5 compatible)."""

from __future__ import annotations

from typing import Any

try:
    from PyQt6.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QHBoxLayout,
        QLineEdit,
        QMessageBox,
        QPushButton,
        QSpinBox,
        QToolButton,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    from PyQt5.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QHBoxLayout,
        QLineEdit,
        QMessageBox,
        QPushButton,
        QSpinBox,
        QToolButton,
        QVBoxLayout,
        QWidget,
    )

try:
    from krita import DockWidget as _KritaDockWidgetBase, Krita
except ImportError:
    class _KritaDockWidgetBase(QWidget):  # type: ignore[no-redef]
        def __init__(self) -> None:
            super().__init__()

        def canvas(self) -> Any:
            return None

    Krita = None  # type: ignore[assignment]

from .document import apply_cues_to_document, detect_document_audio, find_mouth_sources, release_mouth_sources
from .engine import analyze_audio_file

_MODE_TAGS: dict[str, str] = {
    "anime": " [あいうえお]",
    "openness4": " [口パク 4]",
    "openness3": " [口パク 3]",
}


class LipSync2DDocker(_KritaDockWidgetBase):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LipSync 2D")
        self._source_specs: list[tuple[str, str]] = []
        self._last_doc_key: str | None = None

        root = QWidget(self)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        form = QFormLayout()
        form.setSpacing(6)

        # Audio row
        audio_row = QHBoxLayout()
        audio_row.setContentsMargins(0, 0, 0, 0)
        audio_row.setSpacing(4)
        self.audio_edit = QLineEdit()
        self.audio_edit.setPlaceholderText("WAV / MP3 / .ustx / .svp / .ust / .lab")
        browse_btn = QToolButton()
        browse_btn.setText("…")
        browse_btn.setToolTip("Choose audio or vocal-synth score file")
        browse_btn.clicked.connect(self._on_browse_audio)
        audio_row.addWidget(self.audio_edit, 1)
        audio_row.addWidget(browse_btn)
        form.addRow("Audio", audio_row)

        # Mouth source row
        mouth_row = QHBoxLayout()
        mouth_row.setContentsMargins(0, 0, 0, 0)
        mouth_row.setSpacing(4)
        self.mouth_combo = QComboBox()
        refresh_btn = QToolButton()
        refresh_btn.setText("↻")
        refresh_btn.setToolTip("Refresh mouth layers")
        refresh_btn.clicked.connect(self._refresh_sources)
        mouth_row.addWidget(self.mouth_combo, 1)
        mouth_row.addWidget(refresh_btn)
        form.addRow("Mouths", mouth_row)

        # Start frame & denoise
        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 100000)
        self.start_spin.setValue(0)
        form.addRow("Start", self.start_spin)

        self.denoise_combo = QComboBox()
        self.denoise_combo.addItem("Auto", "auto")
        self.denoise_combo.addItem("On", "on")
        self.denoise_combo.addItem("Off", "off")
        form.addRow("Denoise", self.denoise_combo)

        outer.addLayout(form)

        self.generate_btn = QPushButton("Generate")
        self.generate_btn.setMinimumHeight(30)
        self.generate_btn.clicked.connect(self._on_generate)
        outer.addWidget(self.generate_btn)
        outer.addStretch(1)

        if hasattr(self, "setWidget"):
            self.setWidget(root)

    def _active_document(self) -> Any:
        if Krita is None:
            return None
        return Krita.instance().activeDocument()

    def canvasChanged(self, canvas: Any) -> None:
        if canvas is None:
            self._source_specs.clear()
            self._last_doc_key = None
            self.mouth_combo.clear()
            self.mouth_combo.addItem("No mouth group (X..H / あ..お / 閉..大)")
            self.audio_edit.clear()
            return
        self._refresh_sources()
        doc = self._active_document()
        if doc is None:
            self._last_doc_key = None
            self.audio_edit.clear()
            return
        root = doc.rootNode() if hasattr(doc, "rootNode") else None
        uid = str(root.uniqueId()) if (root is not None and hasattr(root, "uniqueId")) else ""
        doc_key = uid or f"{doc.name() if hasattr(doc, 'name') else ''}|{doc.fileName() if hasattr(doc, 'fileName') else ''}"
        switched = doc_key != self._last_doc_key
        self._last_doc_key = doc_key
        if switched or not self.audio_edit.text().strip():
            detected = detect_document_audio(doc)
            if detected:
                self.audio_edit.setText(detected)
            elif switched:
                self.audio_edit.clear()

    def _refresh_sources(self) -> None:
        doc = self._active_document()
        sources = find_mouth_sources(doc) if doc is not None else []
        self._source_specs = [(src.label, src.mode) for src in sources]
        release_mouth_sources(sources)
        prev_label = self.mouth_combo.currentText()
        self.mouth_combo.clear()
        if not self._source_specs:
            self.mouth_combo.addItem("No mouth group (X..H / あ..お / 閉..大)")
        else:
            for lbl, mode in self._source_specs:
                self.mouth_combo.addItem(f"{lbl}{_MODE_TAGS.get(mode, '')}")
            idx = self.mouth_combo.findText(prev_label)
            if idx >= 0:
                self.mouth_combo.setCurrentIndex(idx)

    def _on_browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Audio or Vocal Score",
            "",
            "Audio & Vocal Scores (*.wav *.mp3 *.ogg *.flac *.m4a *.ustx *.svp *.ust *.vsqx *.lab);;All Files (*)",
        )
        if path:
            self.audio_edit.setText(path)

    def _on_generate(self) -> None:
        doc = self._active_document()
        if doc is None:
            QMessageBox.warning(self, "LipSync 2D", "Open an animated document first.")
            return

        sources = find_mouth_sources(doc)
        self._source_specs = [(src.label, src.mode) for src in sources]
        if not sources:
            release_mouth_sources(sources)
            QMessageBox.warning(
                self,
                "LipSync 2D",
                "Create a group layer with mouth layers named X..H, あ..お, 閉/小/中/大, 閉/半開/開, or 00..03.",
            )
            return

        audio_path = self.audio_edit.text().strip() or detect_document_audio(doc)
        if not audio_path:
            release_mouth_sources(sources)
            QMessageBox.warning(self, "LipSync 2D", "Choose an audio file or attach audio to the timeline.")
            return
        self.audio_edit.setText(audio_path)

        idx = max(0, min(self.mouth_combo.currentIndex(), len(sources) - 1))
        source = sources[idx]
        release_mouth_sources(sources, keep=source)
        denoise = str(self.denoise_combo.currentData() or "auto")
        start_frame = int(self.start_spin.value())

        app = Krita.instance() if Krita is not None else None
        add_action = app.action("add_blank_frame") if app is not None else None
        add_fn = add_action.trigger if add_action is not None else None

        try:
            self.generate_btn.setEnabled(False)
            cues, duration = analyze_audio_file(audio_path, denoise=denoise, mode=source.mode)
            n_keys = apply_cues_to_document(
                doc,
                cues,
                source,
                start_frame=start_frame,
                duration_s=duration,
                add_blank_frame_fn=add_fn,
                process_events_fn=QApplication.processEvents,
            )
            QMessageBox.information(self, "LipSync 2D", f"Generated {n_keys} mouth keyframes on 'Mouth (LipSync)'.")
        except Exception as exc:
            QMessageBox.warning(self, "LipSync 2D", str(exc))
        finally:
            release_mouth_sources([source])
            self.generate_btn.setEnabled(True)
