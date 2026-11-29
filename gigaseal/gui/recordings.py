"""
Recordings shown in the GUI file list (Qt-free, so it can be tested headless).

An ABF file holds one protocol, so it is one recording. An NWB file can hold
several protocols; each one is listed as its own recording, e.g.
``cell.nwb [Long Pulse]`` and ``cell.nwb [Short Pulse]``, and selecting it
loads only that protocol's sweeps.
"""

from __future__ import annotations

import glob
import logging
import os
from dataclasses import dataclass
from typing import List

from gigaseal.analysis.core.runner import DATA_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Recording:
    name: str      # display name in the file list
    path: str      # full path to the file
    protocol: str  # protocol to load; "" if the file's protocol is unknown

    @property
    def filename(self) -> str:
        return os.path.basename(self.path)


def find_files(folder: str) -> List[str]:
    """ABF / NWB files under *folder* (recursive), sorted by path."""
    found = set()
    for ext in DATA_EXTENSIONS:
        found.update(glob.glob(os.path.join(folder, "**", f"*{ext}"), recursive=True))
    return sorted(found)


def recordings_for_file(path: str) -> List[Recording]:
    """One Recording per protocol in *path* (a single one if it has one or none)."""
    from gigaseal.loadFile import list_protocols

    name = os.path.basename(path)
    try:
        protocols = list_protocols(path)
    except Exception as exc:  # unreadable header: still list the file
        logger.debug("Could not read protocols of %s: %s", path, exc)
        protocols = []
    if len(protocols) <= 1:
        return [Recording(name, path, protocols[0] if protocols else "")]
    return [Recording(f"{name} [{p}]", path, p) for p in protocols]
