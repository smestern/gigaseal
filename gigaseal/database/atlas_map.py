"""Place cells on the DANDI atlas map from their long square features.

The atlas is a stored 2D UMAP of ~16k public cells (reference/dandi_atlas_v1.csv.gz, exported by
pypatchOTDA/scripts/export_gigaseal_reference.py). A cell is compared with the atlas cells on the
ten features the map was built from, transformed as they were for the map (log10 of some, robust
scaling, clipping). It is placed at the medoid of its 15 nearest atlas cells, and gets the cluster
most of them belong to. There is no domain adaptation: a systematic offset between your recordings
and the atlas is not corrected (patchOTDA does that).

Leaving out each cell's whole dandiset, placement recovers the coarse cluster for ~88% of cells and
the fine one for ~79%, but species for only ~54%; so species and region are reported for the
neighbours only, never predicted.

numpy / pandas / scipy only, so this module works without ipfx.
"""
import json
import threading
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .atlas import to_atlas_frame

REFERENCE_DIR = Path(__file__).with_name("reference")
N_NEIGHBOURS = 15          # atlas cells that decide the position and the cluster
MIN_MAP_FEATURES = 6       # of the ten map features; with fewer a cell is not placed
FAR_PERCENTILE = 99.0      # further from its neighbours than this % of atlas cells: flagged
SAME_CELL_DISTANCE = 1e-3  # an atlas cell this close is the same recording

MAP_COLUMNS = ["map_status", "map_x", "map_y", "coarse_cluster", "coarse_agreement", "fine_cluster",
               "fine_agreement", "n_map_features", "neighbour_distance", "distance_percentile",
               "map_notes", "map_schema"]
#what is known about an atlas cell, shown for a cell's neighbours
PROVENANCE = ["dandiset", "species", "brain_region", "brain_subregion", "lab", "coarse_cluster",
              "fine_cluster", "ctke_type", "visp_t_type", "visp_met_type"]


def _medoids(points):
    """For each set of points (n, k, 2), the one with the smallest summed distance to the others.
    Unlike a mean it is always the position of a real cell, never the empty space between two groups."""
    dist = np.linalg.norm(points[:, :, None, :] - points[:, None, :, :], axis=-1).sum(axis=2)
    return points[np.arange(len(points)), dist.argmin(axis=1)]


def _vote(labels):
    """(most common label, share of labels that have it); ties go to the nearest cell's label."""
    values, first, counts = np.unique(labels, return_index=True, return_counts=True)
    best = min(range(len(values)), key=lambda i: (-counts[i], first[i]))
    return str(values[best]), counts[best] / len(labels)


class AtlasReference:
    """The atlas cells and how to compare a cell with them."""

    def __init__(self, table: pd.DataFrame, config: dict):
        self.table = table
        self.config = config
        feats = config["map_features"]
        self.features = [f["name"] for f in feats]
        self._log = np.array([f["log10"] for f in feats])
        self._center = np.array([f["center"] for f in feats])
        self._scale = np.array([f["scale"] for f in feats])
        self.xy = table[["map_x", "map_y"]].to_numpy(dtype=float)
        self._scaled = self.transform(table)
        self._searches = {}
        self._lock = threading.Lock()

    def transform(self, frame) -> np.ndarray:
        """The map features of an atlas frame in the map's own space; NaN where missing."""
        X = frame.reindex(columns=self.features).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        X = np.where(np.isfinite(X), X, np.nan)
        X[:, self._log] = np.log10(np.clip(X[:, self._log], 1e-6, None))
        clip = self.config["clip"]
        return np.clip((X - self._center) / self._scale, -clip, clip)

    def _search(self, present):
        """(tree, atlas row of each tree row, sorted typical neighbour distances) for cells that
        have the features in the boolean mask *present*. Built once per mask."""
        key = tuple(present)
        with self._lock:
            if key not in self._searches:
                rows = np.flatnonzero(np.isfinite(self._scaled[:, present]).all(axis=1))
                X = self._scaled[rows][:, present]
                tree = cKDTree(X)
                sample = X[np.random.default_rng(0).choice(len(X), min(2000, len(X)), replace=False)]
                dist, _ = tree.query(sample, k=N_NEIGHBOURS + 1)  # + 1: the nearest is the cell itself
                self._searches[key] = tree, rows, np.sort(dist[:, 1:].mean(axis=1))
            return self._searches[key]

    def neighbours(self, scaled, k):
        """Yields (positions in *scaled*, atlas rows (n, k), distances (n, k), typical distances) for
        each group of cells with the same features. Cells with too few features are left out."""
        present = np.isfinite(scaled)
        usable = present.sum(axis=1) >= MIN_MAP_FEATURES
        for mask in np.unique(present[usable], axis=0):
            pos = np.flatnonzero(usable & (present == mask).all(axis=1))
            tree, rows, typical = self._search(mask)
            dist, idx = tree.query(scaled[pos][:, mask], k=k)
            yield pos, rows[idx.reshape(len(pos), k)], dist.reshape(len(pos), k), typical

    def trace_urls(self, cell_id) -> dict:
        """{"Trace": url, "FI curve": url} of an atlas cell's images on the DANDI explorer."""
        cfg = self.config["traces"]
        base = cfg["overrides"].get(str(cell_id).split("/")[0], cfg["base_url"])
        return {label: base + quote(str(cell_id), safe="/") + suffix for label, suffix in cfg["images"].items()}


@lru_cache(maxsize=1)
def load_reference() -> AtlasReference:
    """The bundled atlas (read on first use)."""
    text = ["dandiset", "coarse_cluster", "fine_cluster"]  # "000020" and "1.10" are not numbers
    table = pd.read_csv(REFERENCE_DIR / "dandi_atlas_v1.csv.gz", index_col=0, low_memory=False,
                        dtype={c: str for c in text})
    config = json.loads((REFERENCE_DIR / "dandi_atlas_v1.json").read_text(encoding="utf-8"))
    return AtlasReference(table, config)


def _atlas_frame(df, ref):
    """df as atlas columns: a long square feature table is converted, an atlas CSV used as it is."""
    return df if set(ref.features) & set(df.columns) else to_atlas_frame(df)


def _text(df, col):
    if col not in df.columns:
        return [""] * len(df)
    return ["" if pd.isna(v) else str(v).strip() for v in df[col]]


def map_cells(df: pd.DataFrame, reference: AtlasReference = None) -> pd.DataFrame:
    """Place each row (one recording) of a long square feature table, or of an atlas CSV, on the map.

    Returns a frame with df's index and MAP_COLUMNS. map_status is "mapped", "check" (placed, but
    map_notes says why to be careful) or "not placed". Agreement is the share of the 15 nearest atlas
    cells in the named cluster. distance_percentile says how far those cells are compared with atlas
    cells and their own neighbours: 50 is typical, 99+ means few atlas cells are like it."""
    ref = reference or load_reference()
    scaled = ref.transform(_atlas_frame(df, ref))
    n = len(df)
    present = np.isfinite(scaled)
    out = pd.DataFrame(index=df.index, columns=MAP_COLUMNS, dtype=object)
    num = {c: np.full(n, np.nan) for c in ("map_x", "map_y", "coarse_agreement", "fine_agreement",
                                           "neighbour_distance", "distance_percentile")}
    labels = {c: np.full(n, None, dtype=object) for c in ("coarse_cluster", "fine_cluster")}
    placed, nearest = np.zeros(n, dtype=bool), np.full(n, None, dtype=object)

    ref_labels = {c: ref.table[c].to_numpy(dtype=str) for c in labels}
    for pos, rows, dist, typical in ref.neighbours(scaled, N_NEIGHBOURS):
        placed[pos] = True
        num["map_x"][pos], num["map_y"][pos] = _medoids(ref.xy[rows]).T
        mean = dist.mean(axis=1)
        num["neighbour_distance"][pos] = mean
        num["distance_percentile"][pos] = 100 * np.searchsorted(typical, mean) / len(typical)
        for p, r, d in zip(pos, rows, dist):
            for level in ("coarse", "fine"):
                labels[f"{level}_cluster"][p], num[f"{level}_agreement"][p] = \
                    _vote(ref_labels[f"{level}_cluster"][r])
            if d[0] < SAME_CELL_DISTANCE:
                nearest[p] = ref.table.index[r[0]]

    schemas, flags = _text(df, "feature_schema"), _text(df, "qc_flags")
    errors = _text(df, "error_message")
    status, notes = [], []
    for i in range(n):
        cautions, info = [], []
        missing = [f for f, ok in zip(ref.features, present[i]) if not ok]
        if errors[i]:
            cautions.append(f"feature extraction stopped early: {errors[i]}")
        if not placed[i]:
            cautions.append(f"only {len(ref.features) - len(missing)} of the {len(ref.features)} map features "
                            f"(at least {MIN_MAP_FEATURES} are needed)")
        elif missing:
            cautions.append(f"placed without {', '.join(missing)}")
        if schemas[i] and schemas[i] != ref.config["schema"]:
            cautions.append(f"features were not computed with the atlas settings ({schemas[i]})")
        if flags[i]:
            cautions.append(f"features outside the plausible range: {flags[i]}")
        if num["distance_percentile"][i] >= FAR_PERCENTILE:
            cautions.append("few atlas cells are like this one, so the position is approximate")
        if nearest[i]:
            info.append(f"this recording is in the atlas ({nearest[i]})")
        status.append("not placed" if not placed[i] else "check" if cautions else "mapped")
        notes.append("; ".join(cautions + info))

    for col, values in {**num, **labels}.items():
        out[col] = values
    out["n_map_features"] = present.sum(axis=1)
    out["map_status"], out["map_notes"] = status, notes
    out["map_schema"] = ref.config["schema"]
    return out


def nearest_cells(df: pd.DataFrame, k: int = 5, reference: AtlasReference = None) -> list:
    """For each row of df, its k nearest atlas cells, nearest first, as dicts: id, distance, map_x,
    map_y, the PROVENANCE columns, traces ({label: url}). An empty list for cells not placed."""
    ref = reference or load_reference()
    out = [[] for _ in range(len(df))]
    for pos, rows, dist, _ in ref.neighbours(ref.transform(_atlas_frame(df, ref)), k):
        for p, r, d in zip(pos, rows, dist):
            for (cell_id, cell), dd in zip(ref.table.iloc[r].iterrows(), d):
                known = {c: (None if pd.isna(cell[c]) else str(cell[c])) for c in PROVENANCE}
                out[p].append({"id": cell_id, "distance": float(dd), "map_x": float(cell["map_x"]),
                               "map_y": float(cell["map_y"]), **known, "traces": ref.trace_urls(cell_id)})
    return out
