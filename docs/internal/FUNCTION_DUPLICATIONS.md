# Function-duplication inventory - UPDATED 270101

Working checklist of duplicated function definitions across `gigaseal/`.
Tick items off as each duplication is consolidated. Entry-point `def main():`
launchers across `bin/` and `gui/` are intentionally excluded (expected, not
real duplication).

Legend: **canonical** = keep this one; delete/redirect the rest.
`[x]` = resolved (canonical, shimmed, deleted, or deliberately kept in `_legacy`);
`[ ]` = a duplicate that still needs a decision or a change.

---

## 1. QC metrics — `find_zero`, `find_baseline`, `compute_vm_drift`, `compute_rms`, `run_qc`


- [x] `gigaseal/QC.py` — original core module. **NOW A SHIM** (no importers left in the repo;
  does not export `find_zero`, which is `find_zero_qc` in the core module)
- [x] `gigaseal/_legacy/QC.py` — copy staged into `_legacy` **LEGACY preserved** (still used by
  `featureExtractor.py` and `bin/run_CM_CALC.py`)
- [x] `gigaseal/analysis/qc.py` — copy colocated with `QcAnalysis` **CORE MODULE**
- [x] `gigaseal/bin/run_QC.py` — local copies (all 5) **Deleted**
- [ ] `gigaseal/dev/epsp_analysis.py` — all 5 **TBD**
- [x] `gigaseal/_legacy/run_APisolation_ipfx_fv_ic1.py` — all except `find_baseline`; bodies differ
  from the core module (except `compute_rms`) **Moved from `dev/`, LEGACY preserved**

**Action:** decide what to do with the `epsp_analysis.py` copy.

Note: `_legacy` and core `run_qc` are not identical. The core version skips samples
after the current step, so values can differ slightly (mean RMS 0.8654 legacy vs
0.8653 core on `demo_data_1.abf`; `demo_data_2.abf` matches).

**COMPLETE except dev copy**

---

## 2. Spike cropping — `crop_ap`

- [x] `gigaseal/bin/run_QC.py` — `dv_cutoff=20` **Deleted**
- [x] `gigaseal/bin/run_rmp.py` — `dv_cutoff=20, thresh_frac=0.2` variant **Now a deprecated launcher**

Consolidated into `crop_spikes` in `gigaseal/patchUtils.py` (**canonical**).

**COMPLETE**

---

## 3. RMP per-file loop — `rmp_abf`

- [x] `gigaseal/bin/run_QC.py` — no running-bin **Deleted**
- [x] `gigaseal/bin/run_rmp.py` — with running-bin **Preserved in `_legacy/run_rmp.py`**

Folded into `RmpAnalysis.analyze()` (`gigaseal/analysis/rmp.py`).

**COMPLETE**


---

## 4. Running-bin helpers — `running_bin` / `build_running_bin`

- [x] `gigaseal/patchUtils.py` — `build_running_bin` (**canonical**)
- [x] `gigaseal/bin/run_rmp.py` — local `running_bin` **Preserved in `_legacy/run_rmp.py`**
- [x] `gigaseal/_legacy/run_APisolation_ipfx_fv_ic1.py` — local `build_running_bin`, identical to
  canonical **Moved from `dev/`, LEGACY preserved**

**COMPLETE**

---

## 5. Exponential growth/decay fitting

`analysis/subthreshold.py` is **canonical** for the curve models. The old scripts are resolved:
`bin/run_GROW_SPCA.py` moved to `_legacy/`; `dev/run_GROW_SPCA.py` and `dev/grow.py` were deleted
(git history only, last in `a093c5e`).

The growth fits live in `analysis/growth_factor.py`: `exp_growth_factor` (one-phase) and
`exp_growth_factor_2p` (two-phase). They share one calling convention:

- `end_index` is a **sample index** (the first spike), or `None` for the end of the sweep. In the old
  one-phase fit it was in seconds.
- The window stops `spike_offset` seconds before `end_index`. The default is 1 ms; the legacy
  two-phase script used 10 ms.
- An empty window gives NaN.

Differences from the legacy results are accepted. `tests/test_analysis_framework.py::TestGrowthFactor`
checks the fits against curves with known taus.

Equal fast and slow taus are expected, not a failed fit: the method separates cells with a large A-type
current (distinct taus) from those without. Don't replace them with NaN.

- [x] **Bug:** `analysis/subthreshold.exp_growth_factor` always returned NaN because `curve_fit`
  was never imported. **Fixed**; matches the old `patch_subthres` version on synthetic data. It now
  raises on a failed fit while `utils.DEBUG` is `True`, and no longer takes `plot`.

### Port of `run_GROW_SPCA.py`
- [x] Two-phase fit
- [x] Per-file steps of `process_upwards_growth`: first-spike detection, skipping sweeps without
  spikes, `div` and `ratio`, averaging across sweeps
- [x] Per-sweep `div_s_*` and `ratio_s_*` are plain numbers
- [x] File mean of the minimum dV/dt (legacy `max_dydt`) **Dropped**; the per-sweep values are kept
- [x] `growth_factor.py` docstrings describe the ported module

### `exp_grow`
- [x] `gigaseal/analysis/subthreshold.py` (**canonical**)
- [x] `gigaseal/patch_subthres.py` **Re-export**
- [x] `gigaseal/_legacy/run_APisolation_ipfx_fv_ic1.py` **LEGACY preserved**

### `exp_grow_2p`
- [x] `gigaseal/analysis/subthreshold.py` (**canonical**)
- [x] `gigaseal/_legacy/run_APisolation_ipfx_fv_ic1.py` **LEGACY preserved**

### `exp_growth_factor`
- [x] `gigaseal/analysis/growth_factor.py` (one- and two-phase, **canonical**)
- [x] `gigaseal/patch_subthres.py` **Re-export**
- [x] `gigaseal/_legacy/run_GROW_SPCA.py` (two-phase) **LEGACY preserved**
- [x] `gigaseal/_legacy/run_APisolation_ipfx_fv_ic1.py` (two-phase) **LEGACY preserved**

### `exp_decay_factor`
- [x] `gigaseal/patch_subthres.py` (only core copy; moves to `analysis/membrane_fit.py` per
  [FEATURE_EXTRACTOR_FACADE.md](FEATURE_EXTRACTOR_FACADE.md))
- [x] `gigaseal/_legacy/run_APisolation_ipfx_fv_ic1.py` **LEGACY preserved**

### `exp_decay_1p` / `exp_decay_2p`
- [x] `gigaseal/analysis/subthreshold.py` (**canonical**)
- [x] `gigaseal/patch_subthres.py` **Re-export**
- [x] `gigaseal/_legacy/run_APisolation_ipfx_fv_ic1.py` **LEGACY preserved**

### `rm_decay_2p`
- [x] `gigaseal/analysis/subthreshold.py` (**canonical**)
- [x] `gigaseal/patch_subthres.py` **Re-export**

### `deriv`
- [x] `gigaseal/analysis/subthreshold.py` (**canonical**)
- [x] `gigaseal/patch_subthres.py` **Re-export**

### `curvature`, `curvature_real`, `curvature_splines`, `derivative`, `curve_detrend`
- [x] **Dropped**, no callers. The originals are in `gigaseal/_legacy/run_GROW_SPCA.py`.

`_legacy/patch_subthres.py` also keeps the original copies **LEGACY preserved**.

**COMPLETE**

---

## 6. Small utilities duplicated between `patch_subthres.py` and `patchUtils.py`

### `df_select_by_col` — **COMPLETE**
- [x] `gigaseal/patch_subthres.py` **Removed**
- [x] `gigaseal/patchUtils.py` (**canonical**)

### `find_downward` — **COMPLETE**
- [x] `gigaseal/patch_subthres.py` **Re-export**
- [x] `gigaseal/patchUtils.py` (**canonical**)

### `rmp_mode`
- [x] `gigaseal/analysis/rmp.py` (**canonical**, defaults to `method='hsm'`)
- [x] `gigaseal/patch_subthres.py` **NOW A SHIM** (keeps the old `method='mode'` default)
- [ ] `gigaseal/dev/epsp_analysis.py` — older local copy

**Action:** decide what to do with the dev `rmp_mode`.

**COMPLETE except dev copy**

---

## 7. Whole-file near-duplicate

- [x] `gigaseal/bin/run_GROW_SPCA.py` **Moved to `_legacy/run_GROW_SPCA.py`** (unchanged)
- [x] `gigaseal/dev/run_GROW_SPCA.py` **Deleted** (older copy)

**COMPLETE**

---

## What's left

Only the local copies in `gigaseal/dev/epsp_analysis.py`: the five QC functions (§1) and `rmp_mode` (§6).
