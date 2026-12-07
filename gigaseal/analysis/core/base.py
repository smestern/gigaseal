"""
Base class for all analysis modules.

Subclass ``AnalysisBase`` and implement **one method** — ``analyze()`` — to
create a new analysis.  The framework handles input normalization, sweep
iteration, batching, and result packaging automatically.

Quickstart
----------
::

    from gigaseal.analysis import AnalysisBase, register
    import numpy as np

    class PeakDetector(AnalysisBase):
        \"\"\"Find the peak voltage in each sweep.\"\"\"
        name = "peak_detector"
        sweep_mode = "per_sweep"          # framework calls analyze() once per sweep

        # Parameters — just typed class attributes
        min_voltage: float = -20.0

        def analyze(self, x, y, c, **kwargs):
            peak_v = float(np.max(y))
            peak_t = float(x[np.argmax(y)])
            if peak_v < self.min_voltage:
                return {"peak_found": False}
            return {"peak_voltage": peak_v, "peak_time": peak_t, "peak_found": True}

    register(PeakDetector)
"""

import copy
import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .result import AnalysisResult

logger = logging.getLogger(__name__)

# Sentinel used to distinguish "user params" from "internal attrs"
_INTERNAL_ATTRS = frozenset({
    "name", "display_name", "sweep_mode", "hidden",
    # private / dunder attrs are filtered automatically
})


class AnalysisBase:
    """
    Base class for analysis modules.

    Subclasses **must** implement :meth:`analyze`.

    Class attributes
    ----------------
    name : str
        Short identifier used for registry look-up (e.g. ``"spike"``).
        Defaults to the lower-cased class name.
    display_name : str
        Human-readable label (e.g. ``"Spike Analysis"``).
        Defaults to *name*.
    sweep_mode : str
        ``"per_sweep"`` — framework iterates sweeps and calls *analyze()*
        with 1-D arrays for each sweep, then aggregates.
        ``"per_file"`` — *analyze()* receives 2-D arrays
        ``(sweeps × samples)`` and is responsible for its own iteration.
        Sweeps of different lengths come as a 1-D object array of sweeps.
    protocol_scope : str
        How :func:`run_batch` splits an NWB file that holds several protocols.
        ``"each"`` (default) — one run per (file, protocol).
        ``"all"`` — one run per file over every protocol (a ``protocol_filter``
        narrows it to the matching protocols).

    *analyze()* also receives ``sweeps_given``: True if the caller passed
    ``selected_sweeps`` (the user picked sweeps), False if every sweep of the
    view is analysed by default.

    Parameters
    ----------
    Define parameters as **typed class attributes** with defaults::

        dv_cutoff: float = 7.0
        min_peak: float = -10.0

    The framework discovers them via ``__annotations__`` and provides
    :meth:`get_parameters`, :meth:`set_parameters`,
    and :meth:`_collect_param_dict` automatically.
    """

    # ---- class-level configuration ----
    name: str = ""
    display_name: str = ""
    sweep_mode: str = "per_sweep"  # "per_sweep" or "per_file"
    hidden: bool = False  # if True, GUI module pickers should skip this module

    # ---- optional summary configuration -------------------------------
    # These are intentionally *unannotated* so they are not mistaken for
    # analysis parameters (parameter discovery only scans ``__annotations__``).
    # Override on a subclass to customise how the per-file Summary sheet is
    # built from per-sweep rows.  See :class:`gigaseal.analysis.result.SummarySpec`.
    summary_list_reducer = None          # e.g. "mean" -> collapse per-spike lists
    summary_aggregations = {}            # {col: reducer} overrides
    summary_default_reducer = "mean"     # reducer for numeric cols w/o override
    summary_per_sweep_columns = []       # list[str] or {col: label_template}
    summary_exclude = []                 # cols to drop from the summary
    summary_first_spike = None           # dict -> FirstSpikeSpec (rheobase cols)

    # How run_batch splits multi-protocol NWB files: "each" -> one run per
    # (file, protocol), "all" -> one run per file over every protocol.
    # Unannotated, so it is not picked up as a parameter.
    protocol_scope = "each"

    def __init__(self, **overrides):
        """
        Instantiate the module, optionally overriding parameter defaults.

        Parameters
        ----------
        **overrides
            Parameter values to override, e.g. ``SpikeAnalysis(dv_cutoff=10)``.
        """
        # Derive name / display_name if not set
        if not self.name:
            self.name = type(self).__name__.lower()
        if not self.display_name:
            self.display_name = self.name

        # Apply any overrides the user passed in
        for key, value in overrides.items():
            if key in self._param_names():
                setattr(self, key, value)
            else:
                logger.warning(
                    f"{self.name}: unknown parameter '{key}' ignored"
                )

    # ==================================================================
    # Abstract method — the only thing users MUST implement
    # ==================================================================

    def analyze(self, x, y, c, **kwargs) -> dict:
        """
        Run the analysis on one unit of data.

        Parameters
        ----------
        x : np.ndarray
            Time array.  1-D in *per_sweep* mode, 2-D in *per_file* mode.
        y : np.ndarray
            Voltage / response array (same shape as *x*).
        c : np.ndarray
            Current / command array (same shape as *x*).
        **kwargs
            Extra context injected by the framework:

            * ``sweep_number`` (int) — current sweep index (per_sweep only)
            * ``file_path`` (str)   — source file path, if available
            * ``celldata``          — the ``cellData`` object, if available

        Returns
        -------
        dict
            A flat dictionary of results.
            Keys become column names in the output DataFrame.

            The reserved key ``"_sheets"`` may hold a ``{sheet_name:
            DataFrame}`` mapping of extra tables (e.g. a running-bin frame).
            The framework pops it out of the dict, tags each frame with a
            ``file`` column (and ``sweep_number`` in per_sweep mode), and
            stores it on :attr:`AnalysisResult.sheets`, where it is merged
            across files by ``run_batch`` and exported as its own sheet.

            The reserved key ``"_warnings"`` may hold a message (or list of
            messages) for the user; the framework moves them onto
            :attr:`AnalysisResult.warnings`, which the web app shows with the
            job's results.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement analyze()"
        )

    # ==================================================================
    # Framework entry point — handles input, sweep loop, result wrapping
    # ==================================================================

    def run(
        self,
        x=None, y=None, c=None,
        file=None,
        celldata=None,
        selected_sweeps=None,
        **kwargs
    ) -> AnalysisResult:
        """
        Main entry point. Accepts raw arrays, a file path, or a cellData
        object.  The framework normalizes the input, iterates sweeps
        (if ``sweep_mode == "per_sweep"``), and wraps the output in an
        :class:`AnalysisResult`.

        Parameters
        ----------
        x, y, c : np.ndarray, optional
            Raw data arrays (1-D or 2-D).
        file : str, optional
            Path to an ABF file.
        celldata : cellData, optional
            Pre-loaded data container.
        selected_sweeps : list[int], optional
            Subset of sweeps to analyze.  ``None`` ⇒ all sweeps.

        Returns
        -------
        AnalysisResult
        """
        from ...patchUtils import parse_user_input  # lazy to avoid circular

        # --- resolve input to a cellData ----------------------------------
        if celldata is not None:
            data = celldata
        else:
            data = parse_user_input(x, y, c, file)

        file_path = getattr(data, "filePath", None) or \
                    getattr(data, "file", None) or \
                    (file if isinstance(file, str) else "array_input")

        result = AnalysisResult(
            name=self.name,
            file_path=file_path,
            success=True,
            summary_spec=self._summary_spec(),
        )

        # --- determine sweeps to process ----------------------------------
        kwargs["sweeps_given"] = selected_sweeps is not None
        if selected_sweeps is None:
            selected_sweeps = list(range(data.sweepCount))

        result.metadata["sweep_count"] = len(selected_sweeps)
        result.metadata["protocol"] = getattr(data, "protocol", "")

        # --- run analysis -------------------------------------------------
        try:
            if self.sweep_mode == "per_sweep":
                result = self._run_per_sweep(data, selected_sweeps, result, **kwargs)
            elif self.sweep_mode == "per_file":
                result = self._run_per_file(data, selected_sweeps, result, **kwargs)
            else:
                raise ValueError(
                    f"Unknown sweep_mode '{self.sweep_mode}'. "
                    f"Use 'per_sweep' or 'per_file'."
                )
        except Exception as exc:
            result.add_error(f"{type(exc).__name__}: {exc}")
            logger.exception("Analysis failed for %s", file_path)

        return result

    # ------------------------------------------------------------------
    # Internal sweep-dispatch helpers
    # ------------------------------------------------------------------

    def _run_per_sweep(self, data, sweeps, result, **kwargs) -> AnalysisResult:
        """Call analyze() once per sweep with 1-D arrays."""
        for sweep_idx in sweeps:
            data.setSweep(sweep_idx)
            sweep_x = np.asarray(data.sweepX, dtype=np.float64)
            sweep_y = np.asarray(data.sweepY, dtype=np.float64)
            sweep_c = np.asarray(data.sweepC, dtype=np.float64)

            try:
                out = self.analyze(
                    sweep_x, sweep_y, sweep_c,
                    sweep_number=sweep_idx,
                    file_path=result.file_path,
                    celldata=data,
                    **kwargs,
                )
            except Exception as exc:
                result.add_warning(
                    f"Sweep {sweep_idx} failed: {type(exc).__name__}: {exc}"
                )
                out = {"_error": str(exc)}

            if not isinstance(out, dict):
                # If the user returned a DataFrame, convert to dict
                if isinstance(out, pd.DataFrame):
                    out = out.to_dict(orient="list")
                else:
                    out = {"result": out}

            self._absorb_sheets(out, result, sweep_number=sweep_idx)
            self._absorb_warnings(out, result)
            out["sweep_number"] = sweep_idx
            result.sweep_results.append(out)

        return result

    def _run_per_file(self, data, sweeps, result, **kwargs) -> AnalysisResult:
        """Call analyze() once with full 2-D arrays."""
        from ...loadFile.loadNWB import _as_sweep_array  # lazy: keeps core import light

        # Build 2-D arrays for the selected sweeps (an object array of
        # sweeps if their lengths differ, e.g. a view over several protocols)
        xs, ys, cs = [], [], []
        for sweep_idx in sweeps:
            data.setSweep(sweep_idx)
            xs.append(np.asarray(data.sweepX, dtype=np.float64))
            ys.append(np.asarray(data.sweepY, dtype=np.float64))
            cs.append(np.asarray(data.sweepC, dtype=np.float64))

        x_2d = _as_sweep_array(xs)
        y_2d = _as_sweep_array(ys)
        c_2d = _as_sweep_array(cs)

        try:
            out = self.analyze(
                x_2d, y_2d, c_2d,
                file_path=result.file_path,
                celldata=data,
                selected_sweeps=sweeps,
                **kwargs,
            )
        except Exception as exc:
            result.add_error(f"{type(exc).__name__}: {exc}")
            return result

        if isinstance(out, dict):
            self._absorb_sheets(out, result)
            self._absorb_warnings(out, result)
            result.data = out
        elif isinstance(out, pd.DataFrame):
            result.data = out.to_dict(orient="list")
        else:
            result.data = {"result": out}

        return result

    @staticmethod
    def _absorb_warnings(out: dict, result: AnalysisResult) -> None:
        """Move the reserved ``"_warnings"`` entry of *out* onto ``result.warnings``."""
        messages = out.pop("_warnings", None)
        if not messages:
            return
        for message in [messages] if isinstance(messages, str) else messages:
            result.add_warning(str(message))

    @staticmethod
    def _absorb_sheets(out: dict, result: AnalysisResult, sweep_number=None) -> None:
        """
        Move the reserved ``"_sheets"`` entry of *out* onto ``result.sheets``.

        Each frame is tagged with the source ``file`` (and ``sweep_number``
        when called per sweep).  Frames sharing a sheet name are appended, so
        per-sweep modules accumulate one table per file.
        """
        extra = out.pop("_sheets", None)
        if extra is None:
            return
        if not isinstance(extra, dict):
            result.add_warning(
                f"'_sheets' must be a dict of DataFrames, got {type(extra).__name__}; ignored"
            )
            return
        for sheet_name, frame in extra.items():
            if not isinstance(frame, pd.DataFrame):
                frame = pd.DataFrame(frame)
            frame = frame.copy()
            if sweep_number is not None and "sweep_number" not in frame.columns:
                frame.insert(0, "sweep_number", sweep_number)
            if "file" not in frame.columns:
                frame.insert(0, "file", result.file_path)
            if sheet_name in result.sheets:
                frame = pd.concat([result.sheets[sheet_name], frame], ignore_index=True)
            result.sheets[sheet_name] = frame

    # ==================================================================
    # Parameter introspection
    # ==================================================================

    @classmethod
    def _param_names(cls) -> List[str]:
        """
        Discover user-defined parameter names by inspecting annotations
        on this class and all its bases (excluding AnalysisBase internals).
        """
        params = []
        # Walk MRO (most specific first) and collect annotated attrs
        for klass in cls.__mro__:
            if klass is object:
                continue
            for attr_name in getattr(klass, "__annotations__", {}):
                if attr_name.startswith("_"):
                    continue
                if attr_name in _INTERNAL_ATTRS:
                    continue
                if attr_name not in params:
                    params.append(attr_name)
        return params

    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """
        Return a dict describing all user-defined parameters.

        Returns
        -------
        dict
            ``{param_name: {"type": <type>, "default": <val>, "value": <val>}}``
        """
        info = {}
        for name in self._param_names():
            ann = self._get_annotation(name)
            default = self._get_class_default(name)
            info[name] = {
                "type": ann,
                "default": default,
                "value": getattr(self, name, default),
            }
        return info

    def set_parameters(self, **kwargs) -> None:
        """
        Update parameter values with basic type coercion.

        Parameters
        ----------
        **kwargs
            ``name=value`` pairs.
        """
        for key, value in kwargs.items():
            if key not in self._param_names():
                logger.warning(f"{self.name}: unknown parameter '{key}'")
                continue
            expected = self._get_annotation(key)
            if expected is not None and not isinstance(value, expected):
                try:
                    value = expected(value)
                except (ValueError, TypeError):
                    logger.warning(
                        f"{self.name}: cannot coerce '{key}' value "
                        f"{value!r} to {expected.__name__}"
                    )
                    continue
            setattr(self, key, value)

    def _collect_param_dict(self) -> dict:
        """
        Build a plain dict of current parameter values.

        Useful for passing to legacy functions that expect ``param_dict``.
        """
        return {
            name: getattr(self, name)
            for name in self._param_names()
        }

    # ------------------------------------------------------------------
    # Summary configuration
    # ------------------------------------------------------------------

    def _summary_spec(self):
        """
        Build the :class:`SummarySpec` describing how this module's per-file
        Summary sheet should be assembled from per-sweep rows.

        Reads the optional ``summary_*`` class attributes.  When they are all
        left at their defaults the returned spec reproduces the historic
        behaviour (mean numeric columns, drop list columns).
        """
        from .result import SummarySpec, FirstSpikeSpec

        first_spike = (
            FirstSpikeSpec(**self.summary_first_spike)
            if self.summary_first_spike else None
        )

        return SummarySpec(
            list_reducer=self.summary_list_reducer,
            aggregations=dict(self.summary_aggregations),
            default_reducer=self.summary_default_reducer,
            per_sweep_columns=(
                dict(self.summary_per_sweep_columns)
                if isinstance(self.summary_per_sweep_columns, dict)
                else list(self.summary_per_sweep_columns)
            ),
            summary_exclude=list(self.summary_exclude),
            first_spike=first_spike,
        )

    # ------------------------------------------------------------------
    # Annotation helpers
    # ------------------------------------------------------------------

    def _get_annotation(self, name: str):
        """Get the type annotation for a parameter, or None."""
        for klass in type(self).__mro__:
            anns = getattr(klass, "__annotations__", {})
            if name in anns:
                return anns[name]
        return None

    @classmethod
    def _get_class_default(cls, name: str):
        """Get the class-level default for a parameter."""
        for klass in cls.__mro__:
            if name in klass.__dict__:
                return klass.__dict__[name]
        return None

    # ==================================================================
    # Dunder helpers
    # ==================================================================

    def __str__(self):
        return f"{type(self).__name__}(name='{self.name}', mode='{self.sweep_mode}')"

    def __repr__(self):
        params = self._collect_param_dict()
        return (f"{type(self).__name__}(name='{self.name}', "
                f"mode='{self.sweep_mode}', params={params})")
