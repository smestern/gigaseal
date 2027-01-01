import pandas as pd
import numpy as np
import logging
from ipfx.sweep import Sweep, SweepSet
from .loadFile import loadFile, ALL_PROTOCOLS
from .loadFile.loadNWB import _as_sweep_array

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
import os
import uuid
try:
    from ipfx.dataset.ephys_data_set import EphysDataSet
    from ipfx.stimulus import StimulusOntology
    from ipfx.dataset.ephys_nwb_data import EphysNWBData, get_finite_or_none
except ImportError:
    logger.warning("Error importing from ipfx.dataset.ephys_data_set, ipfx.stimulus, ipfx.dataset.ephys_nwb_data")
    logger.warning("Likely not an issue, this message is for Sam")

try:
     from ipfx.dataset.hbg_nwb_data import HBGNWBData #this was the old import for HBG NWB data, 
     #I believe allen has removed it, but its here just in case
except ImportError:
    logger.info("HBGNWBData not available")
    logger.info("Likely not an issue, this message is for Sam")



def _clamp_mode_from_units(stim_units):
    """Clamp mode from a pyABF-style command unit ('pA' / 'mV', or a list of them per channel)."""
    if isinstance(stim_units, (list, tuple)):
        stim_units = stim_units[0] if stim_units else None
    return {"pA": "CurrentClamp", "mV": "VoltageClamp"}.get(str(stim_units).strip())


class cellData(object):
    """
    A celldata object, that stores the data for a single cell.This allows the data to be easily passed around and manipulated
    The data is stored in the dataX, dataY, and dataC arrays, which are the stimulus, response, and command arrays respectively.
    The object follows pyABF conventions, where the dataX array is the time array, the dataY array is the response array, and the dataC array is the command array.
    One of file, or (dataX, dataY, dataC) must be provided. 
    If file is provided, the data will be loaded from the file, otherwise the data will be loaded from the dataX, dataY, and dataC arrays
    Takes:
        file (optional): str, path to the file to load the data from
        dataX (optional): np.array, the time data
        dataY (optional): np.array, the response data
        dataC (optional): np.array, the command data
        name (optional): str, the name of the data  (default: generated from the dataY array)
        clampMode (optional): str, the clamp mode of the data (default: None)
        stimUnits (optional): str, the units of the stimulus data (default: 'pA')
        respUnits (optional): str, the units of the response data (default: 'mV')
        loadData (optional): bool, whether to load the data immediately (default: True). For NWB files
            False reads only the sweep / protocol metadata (fast protocol scans); the data arrays are empty.
        protocol (optional): str. NWB files can hold several protocols; a cellData object
            shows one protocol at a time (like an ABF file). Defaults to the first protocol recorded
            in the file. Pass ALL_PROTOCOLS ("*") to view every sweep. Switch with setProtocol().
            For an ABF file it may only name the file's own protocol (ValueError otherwise).
    returns:
        cellData object

    For NWB files dataX / dataY / dataC are in s / mV / pA, `protocols` lists every protocol in the
    file, and `sweepProtocols` / `sweepNumbers` / `sweepClampModes` give the protocol, NWB
    sweep_number and clamp mode of each sweep in the current view. A file can mix current and
    voltage clamp sweeps, so check `sweepClampModes` rather than the file-level units.
    `sweepScaling` says how each current clamp sweep was scaled to mV.
    """

    def __init__(self, file=None, dataX=None, dataY=None, dataC=None, name=None, protocolList=None, clampMode=None, stimUnits='pA', respUnits='mV', loadData=True, protocol=None):
        logger.info(f"Creating cellData object")
        # if the file is not none, then we are loading from a file
        self.protocolList = protocolList
        self._nwb = None #full-file sweep table for NWB files, None otherwise
        if file is not None:
            logger.info(f"Loading data from file: {file}")
            is_nwb = str(file).lower().endswith('.nwb')
            #NWB: load every sweep in mV / pA, the protocol view is selected below
            self.dataX, self.dataY, self.dataC, self._file_obj = loadFile(file, load_data=loadData, return_obj=True)
            self.data = [self.dataX, self.dataY, self.dataC]
            self.file = file
            self.fileName = file.split('/')[-1]
            self.filePath = os.path.abspath(file)
            self.name = '.'.join(os.path.basename(file).split('.')[:-1])
            self._load_from_file()
            self.protocol = self._file_obj.protocol
            if is_nwb:
                self._init_nwb_view(protocol, loaded=loadData)
                return
            #an ABF file holds one protocol: protocol= may only name that one (lets callers treat all files alike)
            if protocol not in (None, ALL_PROTOCOLS) and str(protocol).strip().casefold() != str(self.protocol).strip().casefold():
                raise ValueError(f"{self.name} holds protocol '{self.protocol}', not '{protocol}'")
        else:
            logger.info(f"Loading data from arrays")
            self.data = None
            self.file = None
            self.fileName = ''
            self.filePath = ''
            if name is not None:
                self.name = name
            else:
                logger.info(f"Generating name")
                # create a unique name by hashing the data
                self.name = "unamed_" + str(uuid.uuid4())

            self.dataX = dataX
            self.dataY = dataY
            self.dataC = dataC
            self.data = [self.dataX, self.dataY, self.dataC]
            #pyabf like attributes for consistency with pyABF library, even when loading from arrays
            self.clampMode = clampMode
            self.stimUnits = stimUnits
            self.respUnits = respUnits
            self.abfID = self.name
            self.sweepLabelY = 'Response (Y)'
            self.sweepLabelC = 'Command (C)'
            self.sweepLabelX = 'Time (X)'
            self.abfFilePath = ''
            self.protocol = ''

        #default values
        self.setSweep(0)


    def _load_from_file(self):
        self.dataX = self.data[0]
        self.dataY = self.data[1]
        self.dataC = self.data[2]
        #pyabf like attributes for consistency with pyABF library, even when loading from file
        self.stimUnits = self._file_obj.dacUnits
        self.sweepLabelY = self._file_obj.sweepLabelY
        self.respUnits = self._file_obj.adcUnits
        self.sweepLabelC = self._file_obj.sweepLabelC
        self.sweepLabelX = self._file_obj.sweepLabelX
        self.abfID = getattr(self._file_obj, 'abfID', self.name)
        self.abfFilePath = getattr(self._file_obj, 'abfFilePath', self.filePath)

    def _init_nwb_view(self, protocol, loaded=True):
        obj = self._file_obj
        self._nwb = dict(
            dataX=list(self.dataX) if loaded else None,
            dataY=list(self.dataY) if loaded else None,
            dataC=list(self.dataC) if loaded else None,
            protocols=list(obj.sweepProtocols),
            numbers=list(obj.sweepNumbers),
            clamp_modes=list(obj.sweepClampModes),
            scaling=[m.get("scaling") for m in obj.sweepMetadata],
            inventory=list(obj.protocols),
        )
        if protocol is None:
            if not obj.protocols:
                raise ValueError(f"No sweeps found in {self.filePath}")
            protocol = obj.protocols[0]
            if len(obj.protocols) > 1:
                logger.warning(f"{self.name} holds {len(obj.protocols)} protocols {obj.protocols}; "
                               f"using '{protocol}'. Pass protocol= or call setProtocol() to pick another.")
        self.setProtocol(protocol)

    def setProtocol(self, protocol):
        """
        Some files / datasets may have multiple protocols, this allows the user to set the protocol for the data.

        For NWB-backed data this selects the sweeps of that protocol (case-insensitive name, a list
        of names for the sweeps of several protocols in recording order, or ALL_PROTOCOLS for every
        sweep): dataX / dataY / dataC, sweepCount, sweepProtocols, sweepNumbers and sweepClampModes
        then describe only those sweeps, and the current sweep resets to 0.
        Raises ValueError if a protocol is not in the file.
        For ABF / array-backed data it only sets the protocol label (useful when it is not known).

        Parameters:
        protocol (str or list[str]): The protocol(s) to set for the dataset.
        """
        if self._nwb is None:
            self.protocol = ", ".join(protocol) if isinstance(protocol, (list, tuple)) else protocol
            return
        labels = self._nwb["protocols"]
        if protocol == ALL_PROTOCOLS:
            idx = list(range(len(labels)))
            self.protocol = ", ".join(self._nwb["inventory"])
        elif isinstance(protocol, (list, tuple)):
            keys = {str(p).strip().casefold() for p in protocol}
            missing = sorted(keys - {p.casefold() for p in labels})
            if missing or not keys:
                raise ValueError(f"Protocol(s) {missing or protocol} not found in {self.name}. "
                                 f"Available protocols: {self._nwb['inventory']}")
            idx = [k for k, p in enumerate(labels) if p.casefold() in keys]
            self.protocol = ", ".join(p for p in self._nwb["inventory"] if p.casefold() in keys)
        else:
            key = str(protocol).strip().casefold()
            idx = [k for k, p in enumerate(labels) if p.casefold() == key]
            if not idx:
                raise ValueError(f"Protocol '{protocol}' not found in {self.name}. "
                                 f"Available protocols: {self._nwb['inventory']}")
            self.protocol = labels[idx[0]]
        self._nwb_index = idx
        if self._nwb["dataY"] is None: #metadata only (loadData=False)
            self.dataX, self.dataY, self.dataC = [], [], []
        else:
            self.dataX = _as_sweep_array([self._nwb["dataX"][k] for k in idx])
            self.dataY = _as_sweep_array([self._nwb["dataY"][k] for k in idx])
            self.dataC = _as_sweep_array([self._nwb["dataC"][k] for k in idx])
        self.data = [self.dataX, self.dataY, self.dataC]
        if len(self.dataX):
            self.setSweep(0)

    @property
    def protocols(self):
        """Every protocol in the source file (NWB files can hold several)."""
        if self._nwb is not None:
            return list(self._nwb["inventory"])
        return [self.protocol] if self.protocol else []

    @property
    def sweepProtocols(self):
        """Protocol of each sweep in the current view."""
        if self._nwb is not None:
            return [self._nwb["protocols"][k] for k in self._nwb_index]
        return [self.protocol] * self.sweepCount

    @property
    def sweepNumbers(self):
        """NWB sweep_number of each sweep in the current view, None for non-NWB data."""
        if self._nwb is not None:
            return [self._nwb["numbers"][k] for k in self._nwb_index]
        return None

    @property
    def sweepClampModes(self):
        """Clamp mode of each sweep in the current view: "CurrentClamp", "VoltageClamp" or None
        (unknown). NWB files record it per sweep, from each command's unit; ABF files and arrays
        have one mode for the whole file (clampMode if given, otherwise from stimUnits)."""
        if self._nwb is not None:
            return [self._nwb["clamp_modes"][k] for k in self._nwb_index]
        mode = getattr(self, "clampMode", None) or _clamp_mode_from_units(self.stimUnits)
        return [mode] * self.sweepCount

    @property
    def sweepScaling(self):
        """How each sweep in the current view was brought to mV (NWB current clamp sweeps, see
        loadNWB.nwbFile), None otherwise. "implausible voltage scale" means no reading looked like
        a membrane potential: the DANDI atlas skips those sweeps. ABF units are trusted as recorded."""
        if self._nwb is not None:
            return [self._nwb["scaling"][k] for k in self._nwb_index]
        return [None] * self.sweepCount

    #pyABF.abf like properties
    def setSweep(self, sweep):
        """
        Set the current sweep for the dataset.

        Parameters:
        sweep (int): The index of the sweep to set as current.
        """
        self.sweep = sweep
        # index into the dataX, dataY, and dataC arrays to get the sweep data
        self.sweepX = self.dataX[sweep]
        self.sweepY = self.dataY[sweep]
        self.sweepC = self.dataC[sweep]
        
    @property
    def sweepList(self):
        return list(range(self.sweepCount))

    @property
    def sweepCount(self):
        if self._nwb is not None:
            return len(self._nwb_index)
        return len(self.dataX)
    
    @property
    def sweepNumber(self):
        return self.sweep
    
    @property
    def sweepLengthSec(self):
        return self.sweepX[-1]
    

    def __str__(self):
        return f"cellData object: {self.name}, loaded from {self.file}"
    
    def __repr__(self):
        return f"cellData object: {self.name}, loaded from {self.file}"
    
    def __getitem__(self, key):
        return self.data[key]
    
    
