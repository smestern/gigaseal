"""
Batch runner for analysis modules.

Provides :func:`run_batch` to process a folder (or list) of ABF / NWB files
through any registered analysis module, with optional protocol filtering
and multiprocessing. NWB files can hold several protocols; each one is
analysed as its own recording.
"""

import os
import glob
import logging
from typing import List, Optional, Union
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .base import AnalysisBase
from .result import AnalysisResult

logger = logging.getLogger(__name__)


# ======================================================================
# Public API
# ======================================================================

def run_batch(
    module: AnalysisBase,
    files_or_folder: Union[str, List[str]],
    protocol_filter: Optional[str] = None,
    selected_sweeps: Optional[List[int]] = None,
    n_jobs: int = 1,
    progress_callback=None,
    **kwargs,
) -> AnalysisResult:
    """
    Run *module* over every ABF / NWB file in *files_or_folder*.

    An ABF file holds one protocol. An NWB file can hold several (e.g. a
    long-pulse and a short-pulse family): each protocol is analysed as its
    own recording, so the combined result holds one ``AnalysisResult`` per
    (file, protocol), raw rows carry a ``protocol`` column and the Summary
    sheet has one row per (file, protocol). Each NWB file is read once.
    A module with ``protocol_scope = "all"`` instead gets one run per file
    over every protocol matching *protocol_filter* (all of them by default),
    and picks its own sweeps.

    Parameters
    ----------
    module : AnalysisBase
        The analysis module to run.
    files_or_folder : str or list[str]
        A folder path (searched recursively for ``*.abf`` and ``*.nwb``),
        a glob pattern, or an explicit list of file paths.
    protocol_filter : str, optional
        Only analyse protocols whose name contains this substring
        (case-insensitive): whole ABF files, and the matching protocols
        inside NWB files.  ``None`` → every protocol of every file.
    selected_sweeps : list[int], optional
        Restrict to these sweep indices (within each protocol).
        ``None`` → all sweeps.
    n_jobs : int
        Number of parallel workers.  ``1`` → sequential (default).
    progress_callback : callable, optional
        ``callback(completed: int, total: int)`` invoked after each file.
        Useful for GUI progress bars.  ``None`` → no-op.

    Returns
    -------
    AnalysisResult
        A combined result whose ``.to_dataframe()`` contains rows from
        every processed recording.
    """
    # --- resolve file list ------------------------------------------------
    filelist = find_data_files(files_or_folder)

    if not filelist:
        return AnalysisResult(
            name=module.name, file_path="none", success=False,
            errors=[f"No files found in {files_or_folder}"]
        )

    logger.info(f"Batch run: {len(filelist)} files with module '{module.name}'")

    # --- optional protocol filter -----------------------------------------
    # ABF files are filtered here from their header; NWB files are filtered
    # per protocol by the worker, which has to open them anyway.
    if protocol_filter:
        filelist = _filter_by_protocol(filelist, protocol_filter)
        if not filelist:
            return _no_match(module, protocol_filter)
        logger.info(f"After protocol filter: {len(filelist)} files")

    # --- run analysis -----------------------------------------------------
    results: List[AnalysisResult] = []

    if n_jobs > 1 and len(filelist) > 1:
        # Parallel execution
        # Note: module.analyze must be picklable; for complex modules
        # that import heavy GUI deps this may need adjusting.
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = {
                pool.submit(_run_file, module, f, protocol_filter,
                            selected_sweeps, kwargs): f
                for f in filelist
            }
            for i, future in enumerate(futures):
                try:
                    results.extend(future.result())
                except Exception as exc:
                    fp = futures[future]
                    logger.error(f"Failed on {fp}: {exc}")
                    results.append(AnalysisResult(
                        name=module.name, file_path=fp, success=False,
                        errors=[str(exc)]
                    ))
                if progress_callback is not None:
                    progress_callback(i + 1, len(filelist))
    else:
        # Sequential execution
        for i, filepath in enumerate(filelist):
            try:
                results.extend(_run_file(module, filepath, protocol_filter,
                                         selected_sweeps, kwargs))
            except Exception as exc:
                logger.error(f"Failed on {filepath}: {exc}")
                results.append(AnalysisResult(
                    name=module.name, file_path=filepath, success=False,
                    errors=[str(exc)]
                ))
            if progress_callback is not None:
                progress_callback(i + 1, len(filelist))

    if not results:
        # only NWB files were left and none held a matching protocol
        return _no_match(module, protocol_filter)

    # --- combine results --------------------------------------------------
    combined = AnalysisResult.concatenate(results)
    logger.info(
        f"Batch complete: {sum(r.success for r in results)}/{len(results)} "
        f"recordings succeeded"
    )
    return combined


DATA_EXTENSIONS = (".abf", ".nwb")


def find_data_files(files_or_folder: Union[str, List[str]]) -> List[str]:
    """
    Resolve *files_or_folder* to a sorted list of data files.

    A folder is searched recursively for ``*.abf`` and ``*.nwb``; any other
    string is treated as a glob pattern; a list is returned as given.
    """
    if isinstance(files_or_folder, str):
        if os.path.isdir(files_or_folder):
            found = set()
            for ext in DATA_EXTENSIONS:
                found.update(glob.glob(os.path.join(files_or_folder, f"**/*{ext}"),
                                       recursive=True))
            return sorted(found)
        return sorted(glob.glob(files_or_folder))
    if isinstance(files_or_folder, list):
        return list(files_or_folder)
    raise TypeError(
        f"files_or_folder must be str or list, got {type(files_or_folder)}"
    )


def match_protocols(protocols: List[str], protocol_filter: Optional[str]) -> List[str]:
    """Protocols whose name contains *protocol_filter* (case-insensitive); all if no filter."""
    if not protocol_filter:
        return list(protocols)
    needle = protocol_filter.lower()
    return [p for p in protocols if needle in p.lower()]


# ======================================================================
# I/O helpers
# ======================================================================

def save_results(
    result: AnalysisResult,
    output_dir: str,
    tag: str = "",
    fmt: str = "csv",
) -> str:
    """
    Save an AnalysisResult's DataFrame to disk.

    Parameters
    ----------
    result : AnalysisResult
    output_dir : str
        Directory to write into (created if needed).
    tag : str
        Optional suffix appended to the filename.
    fmt : str
        ``"csv"`` or ``"xlsx"``.

    Returns
    -------
    str
        Path to the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)

    suffix = f"_{tag}" if tag else ""
    basename = f"{result.name}{suffix}"

    # Drop empty sheets so a result that only has a "Raw" table still
    # honours the requested ``fmt`` instead of being forced into a workbook.
    sheets = {k: v for k, v in result.to_sheets().items()
              if v is not None and not v.empty}

    # Multiple non-empty sheets can only be represented in a workbook --
    # promote a csv request to xlsx so no sheet is silently dropped.
    if len(sheets) > 1:
        path = os.path.join(output_dir, f"{basename}.xlsx")
        with pd.ExcelWriter(path) as writer:
            for name, sheet_df in sheets.items():
                # Excel sheet names are capped at 31 chars.
                safe_name = str(name)[:31]
                sheet_df.to_excel(writer, sheet_name=safe_name, index=False)
    elif fmt == "xlsx":
        path = os.path.join(output_dir, f"{basename}.xlsx")
        result.to_dataframe().to_excel(path, index=False)
    else:
        path = os.path.join(output_dir, f"{basename}.csv")
        result.to_dataframe().to_csv(path, index=False)

    logger.info(f"Saved results to {path}")
    return path


# ======================================================================
# Internal helpers
# ======================================================================

def _scope(module) -> str:
    """``"each"``: one run per (file, protocol); ``"all"``: one run per file."""
    return getattr(module, "protocol_scope", "each")


def _is_nwb(filepath) -> bool:
    return str(filepath).lower().endswith(".nwb")


def _no_match(module, protocol_filter):
    return AnalysisResult(
        name=module.name, file_path="none", success=False,
        errors=[f"No files matched protocol filter '{protocol_filter}'"]
    )


def _run_file(module, filepath, protocol_filter, selected_sweeps, extra_kwargs):
    """
    Analyse one file; top-level so ProcessPoolExecutor can pickle it.

    Returns a list of results: one for an ABF file, one per protocol
    matching *protocol_filter* for an NWB file (loaded once, then each
    protocol is selected in turn), so a failure in one protocol does not
    lose the others. A ``protocol_scope = "all"`` module gets one run over the
    sweeps of every matching protocol of the NWB file instead.
    """
    if not _is_nwb(filepath):
        return [module.run(file=filepath, selected_sweeps=selected_sweeps,
                           **extra_kwargs)]

    from ...dataset import cellData
    from ...loadFile import ALL_PROTOCOLS

    data = cellData(filepath, protocol=ALL_PROTOCOLS)
    if _scope(module) == "all":
        protocols = match_protocols(data.protocols, protocol_filter)
        if not protocols:
            return []
        if protocol_filter:
            data.setProtocol(protocols)
        return [module.run(celldata=data, selected_sweeps=selected_sweeps, **extra_kwargs)]
    results = []
    for protocol in match_protocols(data.protocols, protocol_filter):
        try:
            data.setProtocol(protocol)
            results.append(module.run(celldata=data, selected_sweeps=selected_sweeps,
                                      **extra_kwargs))
        except Exception as exc:
            logger.error(f"Failed on {filepath} [{protocol}]: {exc}")
            results.append(AnalysisResult(
                name=module.name, file_path=data.filePath, success=False,
                errors=[f"{protocol}: {exc}"], metadata={"protocol": protocol}
            ))
    return results


def _filter_by_protocol(filelist, protocol_filter):
    """Keep ABF files whose protocol matches the filter substring.

    NWB files are kept: they can hold several protocols and are filtered
    per protocol by :func:`_run_file`.
    """
    from ...loadFile import list_protocols

    filtered = []
    for fp in filelist:
        if _is_nwb(fp):
            filtered.append(fp)
            continue
        try:
            if match_protocols(list_protocols(fp), protocol_filter):
                filtered.append(fp)
        except Exception:
            logger.debug(f"Could not load {fp} for protocol check, skipping")
    return filtered
