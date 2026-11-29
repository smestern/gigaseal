"""
FilePanel — dock widget contents for browsing ABF / NWB files.

Provides a folder selector, protocol filter combo, file list, and a
SweepSelector that appears once a file is selected.

The list holds *recordings*: an ABF file is one recording, an NWB file with
several protocols is listed once per protocol (``cell.nwb [Long Pulse]``).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressDialog,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QGroupBox,
)

from ..recordings import Recording, find_files, recordings_for_file
from ..widgets.sweep_selector import SweepSelector

NO_FILTER = "[No Filter]"


class FilePanel(QWidget):
    """
    File browser panel: folder selection → protocol filter → recording list →
    sweep selector.

    Signals
    -------
    folder_opened(str)
        Emitted when a folder is successfully opened.
    file_selected(str, str, str)
        ``(display_name, full_path, protocol)`` when a recording is clicked.
        ``protocol`` is the one to load ("" if unknown).
    sweeps_changed(list)
        Forwarded from the embedded SweepSelector.
    protocol_changed(str)
        Emitted when the protocol filter changes.
    """

    folder_opened = Signal(str)
    file_selected = Signal(str, str, str)
    sweeps_changed = Signal(list)
    protocol_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._recordings: list[Recording] = []  # every recording in the folder
        self._visible: list[Recording] = []     # rows of the file list, in order
        self._protocol_file_map: dict[str, list[int]] = {}  # protocol -> indexes into _recordings
        self._current_folder: str = ""
        self._setup_ui()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # --- Folder selection ---
        folder_row = QHBoxLayout()
        self._btn_open = QPushButton("Open Folder")
        self._btn_open.clicked.connect(self._on_open_folder)
        folder_row.addWidget(self._btn_open)
        self._lbl_folder = QLabel("No folder selected")
        self._lbl_folder.setWordWrap(True)
        self._lbl_folder.setStyleSheet("color: gray; font-size: 10px;")
        folder_row.addWidget(self._lbl_folder, stretch=1)
        layout.addLayout(folder_row)

        # --- Protocol filter ---
        proto_row = QHBoxLayout()
        proto_row.addWidget(QLabel("Protocol:"))
        self._combo_protocol = QComboBox()
        self._combo_protocol.addItem(NO_FILTER)
        self._combo_protocol.currentTextChanged.connect(self._on_protocol_changed)
        proto_row.addWidget(self._combo_protocol, stretch=1)
        layout.addLayout(proto_row)

        # --- File list ---
        self._file_list = QListWidget()
        self._file_list.setAlternatingRowColors(True)
        self._file_list.currentRowChanged.connect(self._on_file_clicked)
        layout.addWidget(self._file_list, stretch=3)

        # --- Sweep selector ---
        sweep_group = QGroupBox("Sweeps")
        sweep_layout = QVBoxLayout(sweep_group)
        self._sweep_selector = SweepSelector()
        self._sweep_selector.selection_changed.connect(self.sweeps_changed.emit)
        sweep_layout.addWidget(self._sweep_selector)
        layout.addWidget(sweep_group, stretch=1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_selected_sweeps(self) -> list[int]:
        return self._sweep_selector.get_selected()

    def get_current_file(self) -> Optional[tuple[str, str]]:
        rec = self.get_current_recording()
        return (rec.name, rec.path) if rec is not None else None

    def get_current_recording(self) -> Optional[Recording]:
        row = self._file_list.currentRow()
        if 0 <= row < len(self._visible):
            return self._visible[row]
        return None

    def get_protocol_filter(self) -> Optional[str]:
        """The selected protocol filter, or None for "[No Filter]"."""
        text = self._combo_protocol.currentText()
        return None if text in ("", NO_FILTER) else text

    def highlight_file(self, filename: str, protocol: str = ""):
        """Select the row for *filename* (a basename), and *protocol* when given."""
        for i, rec in enumerate(self._visible):
            if rec.filename != filename and rec.name != filename:
                continue
            if protocol and rec.protocol and rec.protocol != protocol:
                continue
            self._file_list.setCurrentRow(i)
            break

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select data folder (ABF / NWB)")
        if not folder:
            return
        self._current_folder = folder
        self._lbl_folder.setText(folder)
        self._scan_folder(folder)
        self.folder_opened.emit(folder)

    def _scan_folder(self, folder: str):
        files = find_files(folder)

        # Scan protocols (header / metadata only); NWB files can hold several
        progress = QProgressDialog("Scanning files…", "Cancel", 0, len(files), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(300)

        self._recordings = []
        self._protocol_file_map.clear()

        for idx, path in enumerate(files):
            if progress.wasCanceled():
                break
            progress.setValue(idx)
            for rec in recordings_for_file(path):
                if rec.protocol:
                    self._protocol_file_map.setdefault(rec.protocol, []).append(len(self._recordings))
                self._recordings.append(rec)
        progress.setValue(len(files))

        # Populate protocol combo
        self._combo_protocol.blockSignals(True)
        self._combo_protocol.clear()
        self._combo_protocol.addItem(NO_FILTER)
        for p in sorted(self._protocol_file_map):
            self._combo_protocol.addItem(p)
        self._combo_protocol.blockSignals(False)

        # Populate file list (unfiltered)
        self._populate_file_list()

    def _populate_file_list(self, indices=None):
        self._file_list.clear()
        if indices is None:
            indices = range(len(self._recordings))
        self._visible = [self._recordings[i] for i in indices]
        for rec in self._visible:
            item = QListWidgetItem(rec.name)
            item.setToolTip(rec.path if not rec.protocol else f"{rec.path}\nprotocol: {rec.protocol}")
            self._file_list.addItem(item)

    def _on_protocol_changed(self, text: str):
        if text == NO_FILTER or text == "":
            self._populate_file_list()
        else:
            indices = self._protocol_file_map.get(text, [])
            self._populate_file_list(indices)
        self.protocol_changed.emit(text)

    def _on_file_clicked(self, row: int):
        if row < 0 or row >= len(self._visible):
            return
        rec = self._visible[row]
        self.file_selected.emit(rec.name, rec.path, rec.protocol)

    # ------------------------------------------------------------------
    # Called externally after ABF is loaded
    # ------------------------------------------------------------------

    def update_sweep_selector(self, sweep_count: int):
        """Rebuild the sweep checkboxes for a newly-loaded file."""
        self._sweep_selector.set_sweeps(sweep_count, initially_checked=True)
