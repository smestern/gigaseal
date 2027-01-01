# Spec: featureExtractor as a functional interface to the analysis modules

Status: **proposed** (2026-12-30) · Builds on [ANALYSIS_CORE_PLACEMENT.md](ANALYSIS_CORE_PLACEMENT.md)

The analysis code moves into `gigaseal/analysis/`, by hand (author). `featureExtractor.py`
keeps its public functions and signatures, but only parses input, calls the analysis code and
returns the same DataFrames as today.

This changes one thing in ANALYSIS_CORE_PLACEMENT.md: `featureExtractor.py` stays as the
supported functional API instead of moving to `_legacy/`.

## Target design

```
today    analysis/spike.py  ->  featureExtractor.py  ->  patch_subthres.py  ->  analysis/subthreshold.py
target   featureExtractor.py  ->  analysis/*.py          (patch_subthres.py = re-exports only)
```

**Import rule:** nothing in `analysis/` imports `featureExtractor` or `patch_subthres`. Current
violations are in `spike.py` (2) and `subthreshold.py` (1).

Both interfaces call the same module-level functions:

```python
# analysis/spike.py
def analyze_sweep(x, y, c, param_dict, bessel_filter=None): ...   # -> spike_in_sweep, spike_train
def analyze_sweepset(data, param_dict, sweeplist=None): ...       # -> spike_count, full, running_bin

class SpikeAnalysis(AnalysisBase):        # analyze(): attributes -> param_dict -> analyze_sweep -> dict
class LegacySpikeAnalysis(AnalysisBase):  # analyze(): attributes -> param_dict -> analyze_sweepset -> dict

# featureExtractor.py
def analyze_sweepset(x=None, y=None, c=None, file=None, sweeplist=None, param_dict=DEFAULT_DICT):
    data = parse_user_input(x, y, c, file)
    return spike.analyze_sweepset(data, param_dict, sweeplist)
```

### Why the functions should not call `Module().run()`

- **Errors disappear.** `run()` turns exceptions into warnings. A per-sweep module that raised on
  all 15 sweeps of `demo_1.abf` still returned `success=True`. The functions raise today.
- **Values shift.** `run()` casts to float64, and ABF voltages are float32. On `demo_1.abf` this
  changes 39 of 421 spike-count columns, by 0.0007 mV at most (QC sweep drift; every other column by
  less than 0.00001). It is harmless, but it rules out an exact before/after comparison.
- **Tables are lost.** `AnalysisResult` has no place for the per-spike table that `analyze()` returns.

### Keep the defaults separate

| | `filter` | `stim_find` |
|---|---|---|
| `DEFAULT_DICT` | 0 | True |
| `LegacySpikeAnalysis` | 9.999 | not a parameter (off) |
| `SpikeAnalysis` | 10.0 | not a parameter (off) |

Turning `stim_find` off changes 40 columns on `demo_1.abf`, and the running-bin table goes from
309 to 1509 columns. `DEFAULT_DICT` therefore stays in `featureExtractor.py`, and the shared
functions take their parameters explicitly.

## What moves where

| Code | New home |
|---|---|
| `_lowpass_khz`, `_usable_filter_khz`, `lowpass_decision` | `analysis/spike.py` |
| `analyze_sweep`, body of `analyze_sweepset`, `determine_rejected_spikes` | `analysis/spike.py` |
| `_custom_sweepwise_features`, `_custom_full_features`, `_build_sweepwise_dataframe`, `_build_full_df`, `running_lab`, `ipfx_train_feature_labels` | `analysis/spike.py` |
| `_merge_current_injection_features`, the `_IC1` version, `IC1_SPECIFIC_FUNCTIONS` | `analysis/core/current_injection.py` (new; used by spike and membrane) |
| Body of `analyze_subthres` | `analysis/membrane_fit.py` (fills the `MembraneAnalysis` stub) |
| `exp_decay_factor`, `exp_decay_factor_alt`, `exp_rm_factor`, `compute_sag`, `membrane_resistance`, `mem_resist_alt`, `mem_cap`, `mem_cap_alt`, `determine_subt`, `ladder_rm` | `analysis/membrane_fit.py` |
| `exp_grow`, `exp_decay_1p`, `exp_decay_2p`, `rm_decay_2p`, `deriv` | Already in `analysis/subthreshold.py`; delete the `patch_subthres.py` copies |
| `exp_growth_factor` | `analysis/growth_factor.py`, from `patch_subthres.py`; delete the broken `subthreshold.py` copy |

**Stays in `featureExtractor.py`:** `DEFAULT_DICT`, `analyze`, `analyze_template` and its
`analyze_spike_times*` partials, `process_file`, `batch_feature_extract`,
`preprocess_abf_subthreshold`, `save_data_frames`, `save_subthres_data`, `organize_data_frames`,
thin `analyze_sweepset` and `analyze_subthres`, and re-exports of every moved name.

`batch_feature_extract` keeps its own loop over `process_file`. `run_batch` matches protocols
case-insensitively, splits NWB files by protocol, records failures instead of raising, and does not
return the per-spike table.

## Order of work

One commit per step. Steps 1 to 4 are pure moves with exactly the same output.

| Step | Work | Who |
|---|---|---|
| 0 | Exact-match snapshot test (below) | Agent (done) |
| 1 | Move the low-pass helpers and current-injection functions | Author |
| 2 | Move the spike code; point both spike classes at it | Author |
| 3 | Move the fitting functions from `patch_subthres.py` | Author |
| 4 | Move the `analyze_subthres` body | Author |
| 5 | After each move: re-exports, thin wrappers, test updates, import-rule test | Agent |
| 6 | Write `MembraneAnalysis.analyze()` on top of the moved code | Author |
| 7 | Behaviour changes (below), one commit each | Author decides |
| 8 | Update `AGENTS.md`, `.github/` instructions and the add-module skill, which call `featureExtractor` frozen and tell modules to wrap it | Agent |

**Step 0 (done).** The older regression tests allow 1% error, skip the curve-fit columns, and only
compare values in the spike-count table. `test_demo_exact` in `tests/test_feature_extractor.py` requires
identical output from `analyze`, `process_file`, `analyze_spike_times`, `analyze_subthres` and both
spike classes, on the three demo ABFs. After each move, run:

```
pytest tests/test_feature_extractor.py -k exact
```

Fit results vary by platform and scipy version, so the snapshots stay local (gitignored) and the test
skips where there are none, including CI. It does not cover `batch_feature_extract` as a whole or the
unused non-IC1 `_merge_current_injection_features`.

## Traps during the move

1. **`rmp_mode` has two defaults.** `patch_subthres` uses `method='mode'`; `analysis/rmp.py` uses
   `'hsm'`. The moved `analyze_subthres` code must pass `method='mode'`, or every RMP can change.
2. **A missing import looks like NaN.** `_custom_full_features` and parts of `analyze_subthres` use
   bare `except:`. This already happened to `subthreshold.exp_growth_factor`, which never imports
   `curve_fit` and always returns NaN.
3. **There are two `run_qc` versions.** `featureExtractor` uses `_legacy/QC.py`; `analysis/qc.py`
   differs slightly (mean RMS 1.76769 vs 1.76766 on `demo_1.abf`). Import the legacy one during the
   move and switch in step 7.
4. **Import ipfx inside the functions**, as the framework rules require. `subthreshold.py` already
   breaks this at module level.
5. **Two tests depend on the old location.** `test_subthres_holding.py` patches
   `featureExtractor.subthres_allen`, and `test_lowpass_reporting.py` filters on the
   `gigaseal.featureExtractor` logger. Both need the new module name.

## Existing bugs: keep during the move, fix in step 7

Confirmed by running:

- `analyze_sweepset(sweeplist=[...])` raises `UnboundLocalError`.
- `LegacySpikeAnalysis` numbers selected sweeps from 1: picking sweeps 4 and 5 gives columns
  `Sweep 001` and `Sweep 002`. A working `sweeplist` would fix both.
- `batch_feature_extract(param_dict=None)`, its own default, raises `TypeError`.
- `analyze_subthres(savfilter=51)` gives the same output as no filter: it filters `data.data`, but
  the sweeps are read from `data.dataY`.
- `analyze_subthres(subt_sweeps=[3, 4])` fits sweeps 3 and 4, but builds the resistance ladder from
  sweeps 1 and 2 and reports `SweepCount Measured = 1`.
- `analyze_subthres` replaces the data arrays on a `cellData` passed in by the caller.

Found by reading:

- `batch_feature_extract(n_jobs>1)` uses `pool.apply`, which waits for each file, so nothing runs
  in parallel.
- `analyze_template` ignores `bessel_filter` in `param_dict` unless `full_run=True`.
- The GUI's `_run_batch_legacy` passes the first two `save_data_frames` tables in the wrong order.

## Decisions for the author

1. **QC version.** Recommended: switch to `analysis/qc.py` in step 7. It allows for the membrane
   time constant after the step, and leaves one version. Exported QC values change slightly.
2. **IC1 switch.** Recommended: leave it as a module constant for the move, then consider a
   `LegacySpikeAnalysis` parameter. It is only read at import, so changing it at runtime does
   nothing today.
3. **`savfilter`.** Fix it or remove it. Fixing it changes results for anyone who sets it now.

## Done when

- [ ] Snapshots match exactly after each of steps 1 to 4
- [ ] The import-rule test passes
- [ ] `featureExtractor.py` has no ipfx import and no feature calculations
- [ ] `patch_subthres.py` contains only re-exports (and the `rmp_mode` shim)
- [ ] The full test suite has no new failures. Baseline on 2026-12-30: one existing failure,
      `test_tsDatabase.py::TestAddFeatures::test_same_name_in_two_folders_is_two_cells`
