import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
try:
    import h5py
    ##Does not import when using python-matlab interface on windows machines
except:
    print("h5py import fail, NWB loading will not work. If using python-matlab interface on windows machines this is expected and can be ignored.")

try:
    import pynwb
except:
    print("pynwb import fail, NWB loading will not work. If using python-matlab interface on windows machines this is expected and can be ignored.")
import pandas as pd

log = logging.getLogger(__name__)

#: Pass as ``protocol`` to load every sweep in the file, whatever its protocol.
ALL_PROTOCOLS = "*"
#: Protocol label given to sweeps whose series carry no usable ``stimulus_description``.
UNKNOWN_PROTOCOL = "unknown"
_MISSING_DESCRIPTIONS = {"", "N/A", "NA", "N//A", "NONE"}


def loadNWB(file_path, return_obj=False, old=False, load_into_mem=True, protocol=None, scale_units=False):
    """Loads the nwb object and returns three arrays dataX, dataY, dataC and optionally the object.
    same input / output as loadABF for easy pipeline inclusion

    A single NWB file can hold several protocols (e.g. a long-pulse family followed by a
    short-pulse family). Every sweep is tagged with its protocol (the series'
    ``stimulus_description``); ``protocol`` picks which sweeps are returned. The returned
    object always lists every protocol in the file in ``obj.protocols``.

    Args:
        file_path (str): path to the .nwb file
        return_obj (bool, optional): return the NWB object to access various properites. Defaults to False.
        old (bool, optional): use the old indexing method, uneeded in most cases. Defaults to False.
        load_into_mem (bool, optional): load the data into memory. If False only the sweep / protocol
            metadata is read and the data arrays are empty. Defaults to True.
        protocol (str | list[str] | None, optional): which sweeps to load.
            ``None`` (default) applies the legacy ``GLOBAL_STIM_NAMES`` long-square filter.
            ``ALL_PROTOCOLS`` ("*") loads every sweep.
            A name or list of names loads only sweeps of those protocols (case-insensitive exact
            match); raises ValueError if a name is not in the file.
        scale_units (bool, optional): convert the response / command to mV and pA (pA and mV in
            voltage clamp) using each series' ``unit`` attribute. Defaults to False, which returns
            the values in the file's units (usually volts and amperes).

    Returns:
        dataX: time (seconds, each sweep starts at 0)
        dataY: response (mV / pA if scale_units, otherwise the file's units)
        dataC: command (pA / mV if scale_units, otherwise the file's units)
        obj: the nwb object (optional)
    Sweeps are in recording order (NWB ``sweep_number``). If sweeps differ in length the arrays
    are 1-D object arrays of per-sweep arrays.
    """

    if old:
        if protocol not in (None, ALL_PROTOCOLS) or scale_units:
            raise ValueError("protocol selection and scale_units are not supported with old=True")
        nwb = old_nwbFile(file_path)
    else:
        nwb = nwbFile(file_path, load_into_mem=load_into_mem, protocol=protocol, scale_units=scale_units)

    if isinstance(nwb.dataX, np.ndarray)==False and load_into_mem==True:
        dataX = _as_sweep_array(nwb.dataX) ##Assumes if they are still lists its due to uneven size
        dataY = _as_sweep_array(nwb.dataY) #Casts them as numpy object types to deal with this
        dataC = _as_sweep_array(nwb.dataC)
    elif load_into_mem==True:
        dataX = nwb.dataX #If they are numpy arrays just pass them
        dataY = nwb.dataY
        dataC = nwb.dataC
    else:
        ##If not loading into memory just pass the lists
        dataX = []
        dataY = []
        dataC = []

    if return_obj == True:
        return dataX, dataY, dataC, nwb
    else:
        return dataX, dataY, dataC,

    ##Final return incase if statement fails somehow
    return dataX, dataY, dataC


def _as_sweep_array(sweeps):
    """Stack equal-length sweeps into a 2-D array, otherwise a 1-D object array of sweeps."""
    try:
        return np.vstack(sweeps)
    except ValueError:
        out = np.empty(len(sweeps), dtype=object)
        for k, s in enumerate(sweeps):
            out[k] = s
        return out


# ---------------------------------------------------------------------------
# Sweep discovery: pair response / stimulus series, label protocols, order sweeps
# ---------------------------------------------------------------------------

@dataclass
class _SweepRef:
    resp_key: str
    stim_key: str
    sweep_number: Optional[int]
    protocol: str


def _decode(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _decode(value.item())
    return value


def _natural_key(name):
    """'Sweep_10' sorts after 'Sweep_2'."""
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


#: NWB core icephys series types (PatchClampSeries and its subclasses). Either kind is accepted in
#: either group: some writers file a stimulus type under /acquisition or the reverse.
_ICEPHYS_TYPES = {"PatchClampSeries", "CurrentClampSeries", "IZeroClampSeries", "VoltageClampSeries",
                  "CurrentClampStimulusSeries", "VoltageClampStimulusSeries"}


def _series_keys(group):
    """Names of the TimeSeries groups (anything holding a 'data' dataset) in an HDF5 group."""
    return [k for k in group.keys() if isinstance(group[k], h5py.Group) and "data" in group[k]]


def _is_icephys_series(series):
    """True for an intracellular sweep: a PatchClampSeries type, or, if the series carries no
    neurodata_type, 1-D data. Anything else in /acquisition or /stimulus/presentation
    (ElectricalSeries, ImageSeries, TTL TimeSeries, ...) is not a sweep: it would break the
    sweep_number pairing and, for multi-channel extracellular data, cannot be held in memory."""
    ntype = _decode(series.attrs.get("neurodata_type"))
    if isinstance(ntype, str) and ntype:
        return ntype in _ICEPHYS_TYPES
    return series["data"].ndim == 1


def _icephys_keys(group, file_path=""):
    keys = _series_keys(group)
    kept = [k for k in keys if _is_icephys_series(group[k])]
    if len(kept) < len(keys):
        dropped = [k for k in keys if k not in set(kept)]
        log.info(f"{file_path}: ignoring {len(dropped)} non-icephys series in {group.name}: {dropped[:5]}")
    return kept


def _sweep_number(series):
    """NWB 2 stores sweep_number as an attribute of the series, some older writers as a dataset."""
    value = series.attrs.get("sweep_number")
    if value is None and "sweep_number" in series and isinstance(series["sweep_number"], h5py.Dataset):
        value = series["sweep_number"][()]
    value = _decode(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _protocol_label(resp, stim):
    for series in (resp, stim):
        desc = _decode(series.attrs.get("stimulus_description"))
        if isinstance(desc, str) and desc.strip().upper() not in _MISSING_DESCRIPTIONS:
            return desc.strip()
    return UNKNOWN_PROTOCOL


def _pair_sweeps(f, file_path=""):
    """Pair every acquisition (response) series with its stimulus series, in recording order.

    Pairs by sweep_number when it is present and unique on both sides (the NWB link between a
    response and its stimulus), otherwise by identical series name, otherwise (legacy) by
    position in the naturally sorted key lists. Unpaired series are skipped. Only icephys series
    take part (_is_icephys_series): e.g. the ElectricalSeries of an ecephys+icephys file are ignored.
    """
    if "acquisition" not in f or "stimulus" not in f or "presentation" not in f["stimulus"]:
        log.warning(f"{file_path}: no acquisition or stimulus/presentation group, no sweeps found")
        return []
    acq, stim = f["acquisition"], f["stimulus"]["presentation"]
    acq_keys = sorted(_icephys_keys(acq, file_path), key=_natural_key)
    stim_keys = sorted(_icephys_keys(stim, file_path), key=_natural_key)
    acq_sn = {k: _sweep_number(acq[k]) for k in acq_keys}
    stim_sn = {k: _sweep_number(stim[k]) for k in stim_keys}

    def unique_numbers(d):
        values = list(d.values())
        return len(values) > 0 and None not in values and len(set(values)) == len(values)

    if unique_numbers(acq_sn) and unique_numbers(stim_sn):
        stim_by_sn = {sn: k for k, sn in stim_sn.items()}
        pairs = [(k, stim_by_sn[sn]) for k, sn in acq_sn.items() if sn in stim_by_sn]
    elif set(acq_keys) & set(stim_keys):
        pairs = [(k, k) for k in acq_keys if k in stim]
    else:
        log.warning(f"{file_path}: response and stimulus series share neither sweep numbers nor names, "
                    "pairing them by position")
        pairs = list(zip(acq_keys, stim_keys))

    paired_resp = {r for r, _ in pairs}
    skipped = [k for k in acq_keys if k not in paired_resp]
    if skipped:
        log.info(f"{file_path}: skipping {len(skipped)} acquisition series with no matching stimulus: {skipped[:5]}")

    refs = [_SweepRef(r, s, acq_sn[r], _protocol_label(acq[r], stim[s])) for r, s in pairs]
    refs.sort(key=lambda ref: (ref.sweep_number is None,
                               ref.sweep_number if ref.sweep_number is not None else 0,
                               _natural_key(ref.resp_key)))
    return refs


def _unique_in_order(items):
    seen = {}
    for item in items:
        seen.setdefault(item, None)
    return list(seen)


def _select_sweeps(f, refs, protocol, protocols, file_path=""):
    if protocol is None:
        #legacy behaviour: keep only sweeps passing the GLOBAL_STIM_NAMES filter
        return [ref for ref in refs if check_stimulus(dict(f["acquisition"][ref.resp_key].attrs.items()), ref.resp_key)]
    if isinstance(protocol, str) and protocol == ALL_PROTOCOLS:
        return list(refs)
    wanted = [protocol] if isinstance(protocol, str) else list(protocol)
    available = {p.casefold() for p in protocols}
    missing = [w for w in wanted if w.strip().casefold() not in available]
    if missing:
        raise ValueError(f"Protocol(s) {missing} not found in {file_path}. Available protocols: {protocols}")
    keep = {w.strip().casefold() for w in wanted}
    return [ref for ref in refs if ref.protocol.casefold() in keep]


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

_UNIT_ALIASES = {
    "volt": "V", "volts": "V", "millivolt": "mV", "millivolts": "mV", "microvolt": "uV", "microvolts": "uV",
    "ampere": "A", "amperes": "A", "amp": "A", "amps": "A", "milliampere": "mA", "milliamperes": "mA",
    "microampere": "uA", "microamperes": "uA", "nanoampere": "nA", "nanoamperes": "nA",
    "picoampere": "pA", "picoamperes": "pA",
}
_TO_MV = {"V": 1e3, "mV": 1.0, "uV": 1e-3, "µV": 1e-3}
_TO_PA = {"A": 1e12, "mA": 1e9, "uA": 1e6, "µA": 1e6, "nA": 1e3, "pA": 1.0}
#unit families as the DANDI atlas matches them (match_unit)
_UNIT_ONTOLOGY = {'amp': ['amp', 'ampere', 'amps', 'amperes', 'A'],
                  'volt': ['volt', 'v', 'volts', 'V'],
                  'sec': ['sec', 's', 'second', 'seconds', 'secs', 'sec']}


def _canonical_unit(unit):
    unit = _decode(unit)
    if not isinstance(unit, str):
        return None
    unit = unit.strip()
    return _UNIT_ALIASES.get(unit.lower(), unit)


def _ephys_scale(unit):
    """(factor, unit) that converts values in ``unit`` to mV (voltages) or pA (currents)."""
    canonical = _canonical_unit(unit)
    if canonical in _TO_MV:
        return _TO_MV[canonical], "mV"
    if canonical in _TO_PA:
        return _TO_PA[canonical], "pA"
    return 1.0, canonical


def _plausible_vm(v):
    """True if v (mV) looks like a membrane potential trace: its floor (5th percentile, the resting/AHP
    level, robust to sweeps that sit depolarized for most of the step) is physiological, it is bounded,
    and not flat. Exact zeros are ignored, they are padding from aborted sweeps (QC handles those)."""
    v = v[v != 0]
    if v.size == 0:
        return False
    floor = np.percentile(v, 5)
    return -150 < floor < -10 and np.max(v) < 150 and np.min(v) > -250 and np.ptp(v) > 0.5


def _choose_volt_scale(v, conversion=None):
    """Scale a response logged as volts to mV, picking how to apply the NWB conversion by plausibility.
    The conversion attr is inconsistent across dandisets: sometimes a multiplier (per the NWB spec),
    sometimes a divisor, sometimes bogus. loadNWB has already multiplied by it, so we try each
    interpretation (with V, mV and uV units) and keep the first that looks like a membrane potential.
    Returns (v_mV, description) or (None, reason)."""
    try:
        c = float(conversion)
    except (TypeError, ValueError):
        c = 1.0
    if not np.isfinite(c) or c == 0:
        c = 1.0
    candidates = [("conversion as multiplier", 0)]
    if c != 1.0:
        candidates += [("conversion as divisor", -2), ("conversion ignored", -1)]
    for name, power in candidates:
        base = v * c**power
        for unit_factor in (1e3, 1.0, 1e-3):
            cand = base * unit_factor
            if _plausible_vm(cand[::10]): #subsample, stats only
                return cand, f"{name}, x{unit_factor:g}"
    return None, "implausible voltage scale"


def match_unit(unit, ontology=None):
    """Unit family ("amp", "volt", "sec") of an NWB unit attr, by the DANDI atlas's substring match,
    None if unrecognised. (Moved from protocol_detect, which re-exports it.)"""
    ontology = _UNIT_ONTOLOGY if ontology is None else ontology
    #unit should be a string, if its bytes or something else, convert it to a string
    if isinstance(unit, bytes) or isinstance(unit, np.bytes_):
        unit = unit.decode('utf-8')
    elif isinstance(unit, str) != True:
        unit = str(unit)
    #this function will take a unit and return the unit ontology
    for unit_name in ontology:
        check = [unit.upper() in x.upper() for x in ontology[unit_name]]
        if np.any(check):
            return unit_name
    return None


def clamp_mode_for_unit(stim_unit):
    """Clamp mode of an NWB sweep from its command's unit attr, as the DANDI atlas decides it:
    "CurrentClamp" for an amp unit, "VoltageClamp" for a volt unit, None otherwise."""
    return {"amp": "CurrentClamp", "volt": "VoltageClamp"}.get(match_unit(stim_unit))


def _atlas_current_clamp_scale(v, i, resp_dict):
    """mV / pA for a current clamp sweep, exactly as the DANDI atlas trace source does it
    (protocol_detect._iter_current_clamp_traces); v and i are data * conversion + offset in
    the file's units. A volt-unit response is scaled with _choose_volt_scale, a current that
    stays within +-0.1 is taken as amperes. Returns (v, i, how); v is None if no voltage
    scale is plausible (the atlas skips such sweeps)."""
    how = "as stored"
    if match_unit(resp_dict.get("unit")) == "volt":
        #the atlas picks the scale on the trace with NaNs zeroed; keep the NaNs in what we return
        nans = np.isnan(v)
        v, how = _choose_volt_scale(np.nan_to_num(v), resp_dict.get("conversion"))
        if v is not None and nans.any():
            v[nans] = np.nan
    #if the sweep i is in amps, convert to pA
    if np.nanmax(i, initial=0) < 0.1 and np.nanmin(i, initial=0) > -0.1:
        i = i*1000000000000
    return v, i, how


_SWEEP_LABELS = {"mV": "Membrane Potential (mV)", "pA": "Clamp Current (pA)"}
_COMMAND_LABELS = {"pA": "Applied Current (pA)", "mV": "Applied Voltage (mV)"}


# A simple class to load the nwb data quick and easy
##Call like nwb = nwbfile('test.nwb')
##Sweep data is then located at nwb.dataX, nwb.dataY, nwb.dataC (for stim)
class nwbFile(object):
    """Reads the sweeps of an NWB 2 file with h5py.

    Attributes (beyond the pyABF-like ones used by cellData):
        protocols: every protocol in the file, in recording order (independent of the selection)
        fileSweepProtocols / fileSweepNumbers: protocol / sweep_number of every sweep in the file
        sweepProtocols / sweepNumbers / sweepRates: per loaded sweep, parallel to dataY
        sweepClampModes: per loaded sweep, "CurrentClamp" / "VoltageClamp" from the command's
            unit as the DANDI atlas reads it (match_unit), None if it is neither
        sweepMetadata: per loaded sweep, dict(resp_dict, stim_dict, protocol, sweep_number,
            resp_key, stim_key, resp_unit, stim_unit, clamp_mode); with scale_units,
            current clamp sweeps also carry scaling, how the voltage was brought to mV ("implausible voltage scale" if
            no reading looked like a membrane potential: the atlas skips those sweeps)

    With scale_units, current clamp sweeps are scaled exactly as the DANDI atlas does it
    (_atlas_current_clamp_scale), which copes with dandisets that label mV / pA data as volts /
    amperes or carry a bogus conversion; other sweeps are scaled by their unit label.
    """

    def __init__(self, file_path, load_into_mem=True, protocol=None, scale_units=False):
        self.filePath = file_path
        self.abfFilePath = os.path.abspath(file_path)
        self.abfID = os.path.splitext(os.path.basename(file_path))[0]
        with h5py.File(file_path,  "r") as f:
            refs = _pair_sweeps(f, file_path)
            self.fileSweepProtocols = [ref.protocol for ref in refs]
            self.fileSweepNumbers = [ref.sweep_number for ref in refs]
            self.protocols = _unique_in_order(self.fileSweepProtocols)
            index_to_use = _select_sweeps(f, refs, protocol, self.protocols, file_path)

            acq, stim = (f["acquisition"], f["stimulus"]["presentation"]) if refs else (None, None)
            self.sweepCount = len(index_to_use)
            self.sweepProtocols = [ref.protocol for ref in index_to_use]
            self.sweepNumbers = [ref.sweep_number for ref in index_to_use]
            self.protocol = ", ".join(_unique_in_order(self.sweepProtocols))

            dataY = []
            dataX = []
            dataC = []
            self.sweepRates = []
            self.sweepMetadata = []
            self.sweepClampModes = []
            for ref in index_to_use:
                resp, stim_series = acq[ref.resp_key], stim[ref.stim_key]
                sweep_dict_resp = dict(resp.attrs.items())
                sweep_dict_resp.update(dict(resp['data'].attrs.items()))
                sweep_dict_stim = dict(stim_series.attrs.items())
                sweep_dict_stim.update(dict(stim_series['data'].attrs.items()))
                resp_factor, resp_unit = _ephys_scale(sweep_dict_resp.get("unit")) if scale_units else (1.0, _canonical_unit(sweep_dict_resp.get("unit")))
                stim_factor, stim_unit = _ephys_scale(sweep_dict_stim.get("unit")) if scale_units else (1.0, _canonical_unit(sweep_dict_stim.get("unit")))
                if scale_units and resp_unit not in ("mV", "pA"):
                    log.warning(f"{file_path} {ref.resp_key}: unknown response unit {resp_unit!r}, left unscaled")
                if scale_units and stim_unit not in ("mV", "pA"):
                    log.warning(f"{file_path} {ref.stim_key}: unknown stimulus unit {stim_unit!r}, left unscaled")
                rate = _sweep_rate(resp, stim_series)
                self.sweepRates.append(rate)
                clamp_mode = clamp_mode_for_unit(sweep_dict_stim.get("unit"))
                self.sweepClampModes.append(clamp_mode)
                meta = dict(resp_dict=sweep_dict_resp, stim_dict=sweep_dict_stim,
                            protocol=ref.protocol, sweep_number=ref.sweep_number,
                            resp_key=ref.resp_key, stim_key=ref.stim_key,
                            resp_unit=resp_unit, stim_unit=stim_unit, clamp_mode=clamp_mode)
                self.sweepMetadata.append(meta)
                if load_into_mem==True:
                    ##Load the response and stim, data * conversion + offset gives the value in the series' unit
                    temp_dataY = _read_series(resp)
                    temp_dataC = _read_series(stim_series)
                    if scale_units and clamp_mode == "CurrentClamp":
                        #the DANDI atlas's scaling, tuned across dandisets that mislabel units or conversions
                        v_mV, temp_dataC, meta["scaling"] = _atlas_current_clamp_scale(temp_dataY, temp_dataC, sweep_dict_resp)
                        if v_mV is None:
                            log.debug(f"{file_path} {ref.resp_key}: {meta['scaling']}, scaled by its unit label")
                            v_mV = temp_dataY * resp_factor
                        temp_dataY = v_mV
                    else:
                        temp_dataY = temp_dataY * resp_factor
                        temp_dataC = temp_dataC * stim_factor
                    temp_dataX = _time_axis(resp, temp_dataY.shape[0], rate)
                    dataY.append(temp_dataY)
                    dataX.append(temp_dataX)
                    dataC.append(temp_dataC)

            if len(index_to_use)==0:
                #set rate etc to nan
                self.rate = {'rate':np.nan}
                self.sweepYVars = np.nan
                self.sweepCVars = np.nan
                resp_unit, stim_unit = ("mV", "pA") if scale_units else (None, None)
            else:
                last_resp = acq[index_to_use[-1].resp_key]
                last_stim = stim[index_to_use[-1].stim_key]
                if "starting_time" in last_resp:
                    self.rate = dict(last_resp['starting_time'].attrs.items())
                elif "starting_time" in last_stim:
                    self.rate = dict(last_stim['starting_time'].attrs.items())
                else:
                    self.rate = {'rate': self.sweepRates[-1]}
                self.sweepYVars = dict(acq[index_to_use[0].resp_key]['data'].attrs.items())
                self.sweepCVars = dict(stim[index_to_use[0].stim_key]['data'].attrs.items())
                resp_unit = self.sweepMetadata[0]["resp_unit"]
                stim_unit = self.sweepMetadata[0]["stim_unit"]

            #pyABF-like attributes, read by cellData
            self.adcUnits = [resp_unit]
            self.dacUnits = [stim_unit]
            self.sweepLabelY = _SWEEP_LABELS.get(resp_unit, f"Response ({resp_unit})")
            self.sweepLabelC = _COMMAND_LABELS.get(stim_unit, f"Command ({stim_unit})")
            self.sweepLabelX = "Time (seconds)"

            ##Try to vstack assuming all sweeps are same length, otherwise leave as lists
            self.dataX = _stack_or_list(dataX)
            self.dataC = _stack_or_list(dataC)
            self.dataY = _stack_or_list(dataY)
        return


def _stack_or_list(sweeps):
    try:
        return np.vstack(sweeps)
    except ValueError:
        return sweeps


def _read_series(series):
    data = series["data"]
    conversion = float(_decode(data.attrs.get("conversion", 1.0)))
    offset = float(_decode(data.attrs.get("offset", 0.0)))
    return np.asarray(data[()], dtype=np.float64) * conversion + offset


def _sweep_rate(resp, stim):
    for series in (resp, stim):
        if "starting_time" in series and "rate" in series["starting_time"].attrs:
            return float(series["starting_time"].attrs["rate"])
    for series in (resp, stim):
        if "timestamps" in series:
            ts = np.asarray(series["timestamps"][()], dtype=np.float64)
            if ts.size > 1:
                return float(1.0 / np.median(np.diff(ts)))
    return np.nan


def _time_axis(resp, n, rate):
    """Sweep time in seconds starting at 0, from the sampling rate or the stored timestamps."""
    if "starting_time" not in resp and "timestamps" in resp:
        ts = np.asarray(resp["timestamps"][()], dtype=np.float64)
        if ts.size == n:
            return ts - ts[0]
    return np.arange(n, dtype=np.float64) / rate

class stim_names:
    stim_inc = ['long', '1000']
    stim_exc = ['rheo', 'Rf50_', 'stimulus_apwaveform', 'extracellular']
    stim_type = ['']
    def __init__(self):
        self.stim_inc = stim_names.stim_inc
        self.stim_exc = stim_names.stim_exc
        return

GLOBAL_STIM_NAMES = stim_names()

def check_stimulus(sweep_dict, name):
    if 'description' in sweep_dict.keys():
        desc_check1 = check_stimulus_desc(sweep_dict['description'])
    else:
        desc_check1 = False
    if 'stimulus_description' in sweep_dict.keys():
        desc_check2 = check_stimulus_desc(sweep_dict['stimulus_description'])
    else:
        desc_check2 = False
    desc_check = np.logical_or(desc_check1, desc_check2)
    type_check = check_stimulus_type(sweep_dict['neurodata_type']) or check_stimulus_type(name)
    return np.logical_and(desc_check, type_check)

def check_stimulus_type(sweep_type):
    try:
        sweep_type_str = sweep_type.decode()
    except:
        sweep_type_str = sweep_type
    return np.any([x.upper() in sweep_type_str.upper() for x in GLOBAL_STIM_NAMES.stim_type])

def check_stimulus_desc(stim_desc):
    try:
        stim_desc_str = stim_desc.decode() #sometimes its encoded... sometimes its not
    except:
        stim_desc_str = stim_desc
    #print(stim_desc_str)
    include_s = np.any([x.upper() in stim_desc_str.upper() for x in GLOBAL_STIM_NAMES.stim_inc])
    exclude_s = np.invert(np.any([x.upper() in stim_desc_str.upper() for x in GLOBAL_STIM_NAMES.stim_exc]))
    return np.logical_and(include_s, exclude_s)




class old_nwbFile(object):
    """
    A simple class to load the nwb data quick and easy. This handles older nwb files that do not have the same structure as the newer ones.
    """
    def __init__(self, file_path):
        with h5py.File(file_path,  "r") as f:
            ##Load some general properities
            sweeps = list(f['acquisition'].keys()) ##Sweeps are stored as keys
            self.sweepCount = len(sweeps)
            self.rate = dict(f['acquisition'][sweeps[0]]['starting_time'].attrs.items())
            self.sweepYVars = dict(f['acquisition'][sweeps[0]]['data'].attrs.items())
            self.sweepCVars = dict(f['stimulus']['presentation'][sweeps[0]]['data'].attrs.items())
            ##Load the response and stim
            data_space_s = 1/self.rate['rate']
            dataY = []
            dataX = []
            dataC = []
            for sweep in sweeps:
                ##Load the response and stim
                data_space_s = 1/(dict(f['acquisition'][sweeps[0]]['starting_time'].attrs.items())['rate'])
                temp_dataY = np.asarray(f['acquisition'][sweep]['data'][()])
                temp_dataX = np.cumsum(np.hstack((0, np.full(temp_dataY.shape[0]-1,data_space_s))))
                temp_dataC = np.asarray(f['stimulus']['presentation'][sweep]['data'][()])
                dataY.append(temp_dataY)
                dataX.append(temp_dataX)
                dataC.append(temp_dataC)
            try:
                ##Try to vstack assuming all sweeps are same length
                self.dataX = np.vstack(dataX)
                self.dataC = np.vstack(dataC)
                self.dataY = np.vstack(dataY)
            except:
                #Just leave as lists
                self.dataX = dataX
                self.dataC = dataC
                self.dataY = dataY
        return
