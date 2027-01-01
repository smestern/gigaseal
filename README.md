# gigaseal

A Python package for batch electrophysiology feature extraction, analysis, and visualization of ABF files. Built for the Inoue Lab @ Western University.

## ** Currently strong floating API **

> **`gigaseal` is the continuation of [`pyAPisolation`](https://github.com/smestern/pyAPisolation).** The original `pyAPisolation` code is frozen for reproducibility of its associated publication. See [History & Citation](#history--citation).

![](PVN_CLAMP.PNG)

> **Authoring policy (soft target).** Core analysis code: spike detection, subthreshold fits, IPFX integration, lab-specific protocol logic, is written by a human. AI assistants are used for frameworking, generalization, plumbing, tests, and cleanup. See [COPILOT_PRIORITIES.md](COPILOT_PRIORITIES.md) for the current backlog and division of labor.

## Features

- **Spike Detection & Analysis**: Automated spike detection using IPFX with customizable parameters (dV/dt cutoff, height thresholds, etc.)
- **Subthreshold Analysis**: Membrane resistance, capacitance, sag, resting membrane potential, and more  
- **Batch Processing**: Process entire directories of ABF files with parallel execution support
- **Quality Control**: Automated QC metrics including RMS noise and Vm drift detection
- **Machine Learning**: UMAP/t-SNE dimensionality reduction, clustering, and outlier detection
- **Desktop GUI**: PySide6-based application for interactive analysis and visualization
- **Web Visualization**: Flask-based dashboard for data exploration and sharing
- **DANDI Atlas Map**: Place your cells among ~16,000 public DANDI recordings, and keep them in a database shared by the web app, the CLI and the desktop
- **Multiple Export Formats**: CSV, Excel, and Prism-compatible outputs

## Installation

### Requirements

- Python 3.11+
- Conda (recommended)

### Basic Installation

Create a dedicated conda environment:

```bash
conda create -n gigaseal python=3.11 -y
conda activate gigaseal
pip install git+https://github.com/smestern/gigaseal
```

### Installation Options

Install with optional dependencies based on your needs:

```bash
# GUI application (PySide6, pyqtgraph)
pip install "gigaseal[gui] @ git+https://github.com/smestern/gigaseal"

# Web visualization (Flask, anndata)
pip install "gigaseal[web] @ git+https://github.com/smestern/gigaseal"

# Machine learning features (scikit-learn, UMAP)
pip install "gigaseal[ml] @ git+https://github.com/smestern/gigaseal"

# Full installation (all features)
pip install "gigaseal[full] @ git+https://github.com/smestern/gigaseal"
```

### Troubleshooting

If IPFX installation fails due to strict requirements, run:

```bash
gigaseal_setup
```

### GUI Application

Launch the desktop GUI (requires `[gui]` installation):

```bash
spike_finder
```

### Web App

A browser version (upload ABF/NWB → choose what to extract → multi-sheet
Excel / CSV export) lives in `gigaseal/webViz/analysis_web`. Run it with
`docker build -t gigaseal-web . && docker run -p 8000:8000 gigaseal-web`, or
deploy to Railway / Fly / Render — see [deploy/public/README.md](deploy/public/README.md).
Besides uploads, it can import public icephys NWB files straight from the
[DANDI Archive](https://dandiarchive.org): paste a file or dandiset link
(e.g. `https://dandiarchive.org/dandiset/000020`) and pick files to analyse.

The "DANDI atlas features (long square)" preset also places each recording on
the DANDI atlas map, lists its nearest atlas cells, and can add it to a
database (the "database" and "DANDI atlas" tabs). Databases are temporary on a public server and persistent on a lab
server ([deploy/lab/README.md](deploy/lab/README.md)). The map does not correct
for differences between labs; [patchOTDA](https://github.com/smestern/pypatchOTDA)
does.

### Databases and the atlas map from the command line

```bash
# Analyse a folder of ABF/NWB files into a database (.xlsx, .csv or .h5ad)
gigaseal build-database FOLDER -o lab.xlsx

# Place an existing long square results table on the atlas map
gigaseal map-atlas results.csv -o mapped.csv
```

## Supported File Formats

- **ABF** (Axon Binary Format) - Primary format via pyABF
- **NWB** (Neurodata Without Borders) - Via IPFX

## Analysis Parameters

Key parameters for spike detection:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `dv_cutoff` | 7.0 | Minimum dV/dt to detect spike (mV/ms) |
| `min_height` | 2.0 | Minimum spike height (mV) |
| `min_peak` | -10.0 | Minimum voltage at spike peak (mV) |
| `max_interval` | 0.005 | Max time from threshold to peak (s) |
| `filter` | 0 (`spike` module: 10, `legacy_spike`: 9.999) | Low-pass cutoff for spike detection, **kHz** (0 = off), applied by ipfx to dV/dt; voltages are measured on the raw trace. Skipped unless the file is sampled faster than ~2.2× the cutoff |
| `bessel_filter` | -1 (desktop GUI: 9999) | Older name for `filter`, in **Hz** (-1 = not set). If both are set the lower cutoff is used |
| `thresh_frac` | 0.2 | Threshold: where dV/dt reaches this fraction of the average maximum rise rate |

### Spike-detection low-pass

Every recording reports the low-pass it was analysed with: one log line (a
warning when a requested filter had to be skipped), a note with the web app's
job results, and `sample_rate_khz` / `lowpass_khz` columns in the output
(`lowpass_khz` = 0 means unfiltered). The note also says which setting to
change.

The cutoff has to be below 90% of the file's Nyquist frequency, otherwise the
filter is skipped and the file is analysed unfiltered. With the default 10 kHz,
files sampled at 10 or 20 kHz run unfiltered and files sampled at 25 kHz or
faster are filtered.

| To… | Web app (`spike`, `legacy_spike`) | Desktop GUI |
|---|---|---|
| change the cutoff | set `filter` (kHz) | type it in the *Bessel Filter (Hz)* box |
| turn it off | `filter` = 0 | *Bessel Filter* = -1 |
| filter a slowly sampled file anyway | `filter` below 0.45 × the sample rate, e.g. < 4.5 kHz for 10 kHz data | same, in Hz (e.g. < 4500 Hz) |

Either way the filter is ipfx's own: the desktop box is just the same cutoff in
Hz. `bessel_filter` (Hz) still works as a parameter for older parameter sets;
if both it and `filter` are set, the lower cutoff is used, so turning the
filter off means setting both to off. From Python, pass the same names when
creating the module (`SpikeAnalysis(filter=0)`) or in `param_dict` for the
legacy `featureExtractor` functions.

## Project Structure

```
gigaseal/
├── featureExtractor.py  # Core spike analysis
├── patch_subthres.py    # Subthreshold analysis
├── patch_ml.py          # ML/clustering utilities
├── dataset.py           # Data container classes
├── QC.py                # Quality control metrics
├── cli.py               # Command line interface
├── database/            # Cell database (tsDatabase) and DANDI atlas map
├── gui/                 # PySide6 GUI application
└── webViz/              # Flask web visualization
```

## Dependencies

**Core**: numpy, pandas, scipy, matplotlib, pyabf, h5py, ipfx

**Optional**:
- GUI: PySide6, pyqtgraph, prismWriter, seaborn
- Web: Flask, beautifulsoup4, pyyaml, anndata
- ML: scikit-learn, umap-learn, joblib

## History & Citation

`gigaseal` was formerly developed under the name **`pyAPisolation`**. That original project is preserved, unchanged, at [smestern/pyAPisolation](https://github.com/smestern/pyAPisolation) to guarantee reproducibility of the results in its associated publication.

- **Replicating the paper?** Use the frozen `pyAPisolation` repository (tag `v1.0-paper`), not this one.
- **New analyses / active development?** Use `gigaseal` (this repository).

If you use this software, please cite the associated publication _(citation and DOI to follow)_.

## License

See [LICENSE](LICENSE) for details.

## Acknowledgments

This package builds on the excellent work of:
- [pyABF](https://github.com/swharden/pyABF) - ABF file reading
- [IPFX](https://github.com/AllenInstitute/ipfx) - Intrinsic Physiology Feature Extraction (Allen Institute)

