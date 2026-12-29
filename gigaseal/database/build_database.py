###########
# This script builds the database for the web visualization
# Here we we are going to take a folder of ABF or NWB files, and extract some features
# from each file. We will then save the features in a database file.
# The database file will be used by the web visualization to display the data.
# The database file is a JSON file, or csv
#
# Each recording goes through LongSquareAnalysis (the DANDI atlas features) into a tsDatabase, and
# is placed on the DANDI atlas map. The DANDI explorer's own pipeline (data_for_specimen_id,
# plot_data, build_dataset_traces) lives in intraSPCA_DANDI_explorer/dandi_scraper; the
# stimulus/sweep primitives it uses are in gigaseal.database.protocol_detect and re-exported here.
###########
import glob
import argparse
import logging
import os
from multiprocessing import freeze_support

from gigaseal.utils import arg_wrap
from gigaseal.database.protocol_detect import *
from gigaseal.database.protocol_detect import (
    _ONTOLOGY, _UNIT_ONTOLOGY, _holding_current, _longest_stim_epoch, _group_long_square_runs,
    _plausible_vm, _choose_volt_scale, _iter_current_clamp_traces,
)
from gigaseal.ipfxPatch import (  # noqa: F401 (re-exported, as before the patches moved)
    get_stim_characteristics, find_time_index, voltage_deflection, _step_stim_amp,
)

log = logging.getLogger(__name__)


def glob_files(folder, ext="nwb"):

    #this function will take a folder and a file extension, and return a list of files
    # with that extension in that folder
    return glob.glob(folder + "/**/*." + ext, recursive=True)


def recording_table(db):
    """One row per recording of a tsDatabase: cell, filename (no extension), foldername, file_path,
    the long square features and the atlas map columns. "Umap X" / "Umap Y" repeat the map position
    under the names the web viewer plots."""
    table = db.long_square_table()
    files = table.pop("file").astype(str)
    table.insert(1, "filename", files.map(lambda f: os.path.splitext(os.path.basename(f))[0]))
    table.insert(2, "foldername", files.map(os.path.dirname))
    table.insert(3, "file_path", files)
    mapped = [c for c in db.features.columns if str(c).startswith(db.ATLAS_PREFIX)]
    if mapped:
        table = table.join(db.features[mapped].rename(columns=lambda c: c[len(db.ATLAS_PREFIX):]))
        table["Umap X"], table["Umap Y"] = table["map_x"], table["map_y"]
    return table.reset_index(drop=True)


def run_analysis(folder, backend="ipfx", outfile='out.csv', ext=None, parallel=False, n_jobs=4,
                 map_atlas=True, progress_callback=None):
    """Extract the atlas long square features of every ABF / NWB file under folder and save them.

    outfile decides the format: .xlsx is a tsDatabase workbook (opens in the database builder and
    the web app), .csv one row per recording, .h5ad an AnnData feature table. ext ("abf" or "nwb")
    restricts the file type. map_atlas also places each recording on the DANDI atlas map. Files that
    fail keep a row that says why. Returns the tsDatabase."""
    from gigaseal.analysis import run_batch
    from gigaseal.analysis.long_square import LongSquareAnalysis
    from gigaseal.database.tsDatabase import tsDatabase

    if backend != "ipfx":
        raise ValueError(f"unknown backend {backend!r}: only 'ipfx' is available")
    fmt = os.path.splitext(outfile)[1].lower()
    if fmt not in (".xlsx", ".csv", ".h5ad"):
        raise ValueError(f"outfile must end in .xlsx, .csv or .h5ad, not {outfile!r}")
    files = sorted({os.path.abspath(f) for e in ([ext.lstrip(".")] if ext else ["abf", "nwb"])
                    for f in glob_files(folder, e)})
    if not files:
        raise FileNotFoundError(f"no {ext or 'ABF or NWB'} files in {folder}")

    result = run_batch(LongSquareAnalysis(), files, n_jobs=n_jobs if parallel else 1,
                       progress_callback=progress_callback)
    for message in [*result.errors, *result.warnings]:
        log.warning("%s", message)
    df = result.to_dataframe()
    if df.empty:
        raise RuntimeError(f"none of the {len(files)} files could be analysed: " + "; ".join(result.errors[:3]))
    db = tsDatabase(path=os.path.abspath(folder))
    db.add_long_square(df)
    if map_atlas:
        db.map_to_atlas()

    if fmt == ".xlsx":
        db.save_xlsx(outfile)
    elif fmt == ".h5ad":
        db.save_h5ad(outfile)
    else:
        recording_table(db).to_csv(outfile, index=False)
    return db


def main(argv=None):
    #main function to be called when running this script
    # Handle command line arguments
    parser = argparse.ArgumentParser(description='Build database for web visualization')
    parser.add_argument('folder', type=str, nargs='?', default=None, help='Folder containing ABF or NWB files')
    parser.add_argument('--data_folder', type=str, default=None, help='Folder containing ABF or NWB files, supersedes folder')
    parser.add_argument('--backend', type=str, default="ipfx", help='Backend to use for feature extraction')
    parser.add_argument('--outfile', type=str, default="out.csv", help='Output file name') 
    parser.add_argument('--ext', type=str, default=None, help='File extension to search for in the folder: abf or nwb (default: both)')
    parser.add_argument('--no-map', action='store_true', help='Do not place the recordings on the DANDI atlas map')

    if argv is not None: #called from code, e.g. run_web_viz, so don't prompt
        args = parser.parse_args(argv)
    else:
        args = arg_wrap(parser, cli_prompt=True).parse_args()  # Wrap the parser to catch exceptions
    #args should have folder or data_folder
    if args.folder is None and args.data_folder is None:
        raise ValueError("You must provide a folder with ABF or NWB files, either with the folder argument or the --data_folder argument")
    if args.data_folder is not None: #data_folder will supercede folder
        args.folder = args.data_folder
    # Run analysis
    return run_analysis(args.folder, args.backend, args.outfile, ext=args.ext, map_atlas=not args.no_map)


if __name__ == "__main__":
    freeze_support()
    #call main 
    main()
