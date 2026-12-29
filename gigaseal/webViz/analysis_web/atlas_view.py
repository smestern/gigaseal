"""JSON for the atlas map panel: the atlas cells (once per page) and the user's cells on it."""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from typing import List

import pandas as pd

from gigaseal.database.atlas_map import load_reference, map_cells, nearest_cells

# What the atlas cells can be coloured by
_COLOUR_BY = ["coarse_cluster", "fine_cluster", "species", "brain_region", "dandiset"]
MAX_NEIGHBOURS = 15


@lru_cache(maxsize=1)
def reference_payload() -> bytes:
    """Gzipped {schema, n_cells, x, y, groups: {column: {labels, codes}}}; codes index labels."""
    ref = load_reference()
    groups = {}
    for col in _COLOUR_BY:
        codes, labels = pd.factorize(ref.table[col].fillna("Unknown").astype(str), sort=True)
        groups[col] = {"labels": labels.tolist(), "codes": codes.tolist()}
    body = {
        "schema": ref.config["schema"], "built": ref.config["built"], "n_cells": len(ref.table),
        "x": ref.table["map_x"].round(3).tolist(), "y": ref.table["map_y"].round(3).tolist(),
        "groups": groups,
    }
    return gzip.compress(json.dumps(body, separators=(",", ":")).encode("utf-8"), mtime=0)


def map_view(table: pd.DataFrame) -> List[dict]:
    """The map position of each row, in table order: {row, cell, file, map_x, ...}."""
    name = "file" if "file" in table.columns else "filename"
    out = map_cells(table).reset_index(drop=True)
    out.insert(0, "row", range(len(out)))
    out.insert(1, "cell", (table["cell"] if "cell" in table.columns else table[name]).astype(str).to_numpy())
    out.insert(2, "file", table[name].astype(str).to_numpy())
    return out.to_dict(orient="records")


def neighbour_view(table: pd.DataFrame, row: int, k: int) -> List[dict]:
    """The nearest atlas cells of one row of the table."""
    return nearest_cells(table.iloc[[row]], k=k)[0]
