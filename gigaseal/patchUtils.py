import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import logging
from numpy.char import zfill
import pyabf
from scipy import interpolate
from scipy.optimize import curve_fit
import scipy.signal as signal
from .dataset import cellData

logger = logging.getLogger(__name__)

def build_running_bin(array, time, start, end, bin=20, time_units='s', kind='nearest'):
    """ 
    Builds a running bin of the data. The data is binned into bins of size 'bin' and the mean of the data in each bin is calculated. 
    If there are any NaN values in the binned data, they are replaced with the mean of the data in that bin.
    If there are no NaN values, the binned data is returned as is.
    Parameters
    ----------
    array : np.ndarray
        The data to be binned.
    time : np.ndarray
        The time values corresponding to the data.
    start : float
        The start time of the binning.
    end : float
        The end time of the binning.
    bin : float, optional
        The size of the bins, by default 20
    time_units : str, optional
        The units of the time values, by default 's'
    kind : str, optional
        The kind of interpolation to use for filling NaN values, by default 'nearest'

    returns
    -------
    binned_ : np.ndarray
        The binned data.
    time_bins : np.ndarray
        The time values corresponding to the binned data.
    """
    if time_units == 's':
        start = start * 1000
        end = end* 1000
        time = time*1000
    time_bins = np.arange(start, end+bin, bin)
    binned_ = np.full(time_bins.shape[0], np.nan, dtype=np.float64)
    index_ = np.digitize(time, time_bins)
    uni_index_ = np.unique(index_)
    for time_ind in uni_index_:
        data = np.asarray(array[index_==time_ind])
        data = np.nanmean(data)
        binned_[time_ind] = data
    nans = np.isnan(binned_)
    if np.any(nans):
        if time.shape[0] > 1:
            f = interpolate.interp1d(time, array, kind=kind, fill_value="extrapolate")
            new_data = f(time_bins)
            binned_[nans] = new_data[nans]
        else:
            binned_[nans] = np.nanmean(array)
    return binned_, time_bins

def crop_spikes(dataT, dataV, dataI, dv_cutoff=20.0, thresh_frac=0.2, pad=500):
    """Mask out action potentials from a voltage trace.

    Shared replacement for the duplicated ``crop_ap`` helpers in the legacy
    ``run_rmp.py`` / ``run_QC.py`` scripts. Detects spikes with the ipfx
    feature extractor and returns a copy of ``dataV`` with the samples
    spanning each spike (threshold − ``pad`` to trough + ``pad``) set to
    ``np.nan`` so downstream ``np.nan*`` statistics ignore them.

    Parameters
    ----------
    dataT, dataV, dataI : np.ndarray
        1-D time, voltage, and current arrays for a single sweep.
    dv_cutoff : float
        Minimum dV/dt (mV/ms) for ipfx spike detection.
    thresh_frac : float
        Fraction of spike height used for the threshold.
    pad : int
        Number of samples to crop before threshold and after trough.

    Returns
    -------
    np.ndarray
        Copy of ``dataV`` with spike regions replaced by ``np.nan``. If no
        spikes are detected the array is returned unmodified.
    """
    
    logger.info("Finding Spikes to be Removed")
    
    from ipfx import feature_extractor
    spikext = feature_extractor.SpikeFeatureExtractor(filter=0, dv_cutoff=dv_cutoff, thresh_frac=thresh_frac)
    
    dt = dataT[1] - dataT[0]
    try:
        spike_in_sweep = spikext.process(dataT, dataV, dataI)
    except:
        spike_in_sweep = pd.DataFrame()
    sweep_indi = np.arange(0, dataV.shape[0])
    if spike_in_sweep.empty == False:
        #remove spikes
        logger.info(f" === Found {spike_in_sweep.shape[0]} spikes === ")
        ap_start_ = spike_in_sweep['threshold_index'].to_numpy() - pad #Take 500 samples before threshold, maybe make this DT dependent?
        ap_end_ = spike_in_sweep['trough_index'].to_numpy() + pad #take 500 samples after trough, maybe make this DT dependent?
        pairs = np.vstack((ap_start_, ap_end_)).T #pairs is a 2D array of start and end indices for each spike
        pairs = np.nan_to_num(pairs, nan=len(dataT)) #this is a hack to deal with the fact that some spikes are detected at the end of the sweep and have a NaN for the end index. This will set the end index to the length of the sweep, which will be clipped later.
        pairs = pairs.astype(np.int32) #casting for indexing

        pair_data = []
        for p in pairs:
            if (p[1] - p[0])*dt > 0.1: #somtimes the spike detection will detect a spike that is longer than 100 ms, which is probably not a real spike.
                # This is a hack to deal with that. If the spike is longer than 100 ms, we will clip the end index to be 100 ms after the start index.
                logger.info(f" === Found a long spike at {dataT[p[0]]} === ")
                p[1] = np.clip(p[1], p[0], p[0]+int(0.1/dt))
            
            #also enforce p[1] <= len()
            p[1] = np.clip(p[1], p[0], len(dataT)-1).astype(np.int32) #again, stop the end index from being longer than the length of the sweep, which can happen if the spike is detected at the end of the sweep.
            temp = np.arange(p[0], p[1]).astype(np.int32) #create an array of indices for the spike region
            pair_data.append(temp.tolist()) #weird merging
            logger.info(f" === cropping spike between {dataT[int(p[0])]} and {dataT[(p[1])]} === ")


        pair_data = np.hstack(pair_data) #for efficiency, we will flatten the list of lists into a single array of indices
        pair_data = pair_data[pair_data<dataV.shape[0]]
        dataV[pair_data] = np.nan #nan out the spike region, its up to the user to decide how to handle this later, but this will allow for np.nanmean and other functions to ignore these values.
        sweep_data = dataV

    else:
        sweep_data = dataV #no spikes found, return the original data  
    return sweep_data



def time_to_idx(dataX, time):
    if dataX.nDim > 1:
        dataX = dataX[0, :]
    
    idx = np.argmin(np.abs(time-dataX))
    return idx

def idx_to_time(dataX, idx):
    if dataX.nDim > 1:
        dataX = dataX[0, :]
    return dataX[idx] #probably?

def find_stim_changes(dataI):
    diff_I = np.diff(dataI)
    infl = np.nonzero(diff_I)[0]
    return infl

def find_downward(dataI):
    diff_I = np.diff(dataI)
    downwardinfl = np.nonzero(np.where(diff_I<0, diff_I, 0))[0][0]
    return downwardinfl

def find_non_zero_range(dataT, dataI):
    non_zero_points = np.nonzero(dataI)[0]
    if len(non_zero_points) == 0:
        return (0, 0)
    return (dataT[non_zero_points[0]], dataT[non_zero_points[-1]])


def find_hyperpolarization_segment(dataT, dataI, lowerlim, upperlim, min_duration=0.03):
    """Finds the hyperpolarizing step of a square pulse sweep, ignoring test pulses.

    As in the long square (atlas) code, the longest excursion of the command from its pre-stimulus level
    is the stimulus, and any shorter pulse is a test pulse. The step is the longest hyperpolarizing part of
    the stimulus, so a pre-step that runs straight into the main step (as in the IC1 protocol) is found.

    Args:
        dataT (array-like): Time points of the recording.
        dataI (array-like): Injected current data.
        lowerlim (float): Not used.
        upperlim (float): Not used.
        min_duration (float): Shortest step to accept, in s. The default is the window ipfx averages for the
            steady state of the sag: sag has no meaning on a shorter step.

    Returns:
        tuple[int, int]: Indices of the first and last sample of the step.

    Raises:
        ValueError: If the stimulus has no hyperpolarizing part of at least min_duration.
    """
    from .database.protocol_detect import find_step_transitions, _longest_stim_epoch #needs ipfx
    dataI = np.asarray(dataI, dtype=float)
    edges, thr = find_step_transitions(dataI)
    epoch = _longest_stim_epoch(dataI, edges, thr, allow_open=True) if len(edges) else None
    if epoch is None:
        raise ValueError("no stimulus found")

    #split the stimulus at its edges, and keep the longest run of segments below the pre-stimulus level
    baseline = np.median(dataI[:edges[0] + 1])
    bounds = [epoch[0], *(e + 1 for e in edges if epoch[0] <= e < epoch[1]), epoch[1] + 1]
    best, start = None, None
    for a, b in zip(bounds[:-1], bounds[1:]):
        if np.median(dataI[a:b]) < baseline - thr:
            start = a if start is None else start
            if best is None or b - 1 - start > best[1] - best[0]:
                best = (start, b - 1)
        else:
            start = None
    if best is None:
        raise ValueError("no hyperpolarizing step")

    #count the last sample, and allow half a sample for rounding
    dt = dataT[1] - dataT[0]
    duration = (best[1] - best[0] + 1) * dt
    if duration < min_duration - dt / 2:
        raise ValueError(f"hyperpolarizing step is too short ({duration * 1e3:.1f} ms)")
    return best


def sample_rate_hz(t):
    """Sampling rate (Hz) of an evenly sampled time array in seconds, or None."""
    if t is None or len(t) < 2:
        return None
    dt = float(t[1] - t[0])
    return 1.0 / dt if dt > 0 else None


# Low-pass cutoffs at or above this fraction of Nyquist are treated as "no filter".
# Such a filter barely changes the data (the acquisition hardware's anti-alias filter
# has already removed that band), and just below Nyquist the digital Bessel's poles
# sit on the unit circle: at 99.99% of Nyquist it rings, adding false dV/dt crossings
# (8 extra "spikes" on 15 sweeps of 20 kHz data with the desktop's 9999 Hz default).
LOWPASS_MAX_NYQUIST_FRACTION = 0.9


def lowpass_applies(cutoff_hz, fs):
    """True if a ``cutoff_hz`` low-pass should be applied to data sampled at ``fs`` Hz."""
    return (cutoff_hz is not None and cutoff_hz > 0
            and cutoff_hz < LOWPASS_MAX_NYQUIST_FRACTION * fs / 2)


def lowpass_bessel(v, cutoff_hz, *, fs=None, t=None, order=4, axis=-1):
    """Zero-phase low-pass Bessel filter (``norm='phase'``, run forward and backward).

    Give the sampling rate as ``fs`` (Hz) or as the time array ``t`` (s); both are
    keyword-only so a sample interval can't be passed where a rate is expected.
    Returns ``v`` unchanged when the filter is off (``cutoff_hz`` None or <= 0) or when
    the cutoff is at or above 90% of Nyquist (see ``LOWPASS_MAX_NYQUIST_FRACTION``):
    e.g. a 10 or 20 kHz recording with a 10 kHz cutoff, which the acquisition
    hardware has already band-limited.
    """
    if (fs is None) == (t is None):
        raise TypeError("lowpass_bessel: pass exactly one of fs= (Hz) or t= (s)")
    if cutoff_hz is None or cutoff_hz <= 0:
        return v
    if fs is None:
        fs = sample_rate_hz(t)
        if fs is None:
            raise ValueError("lowpass_bessel: cannot infer the sampling rate from t")
    if not np.isfinite(fs) or fs < 1:
        raise ValueError(f"lowpass_bessel: fs={fs!r} Hz looks like a sample interval, "
                         "not a sampling rate")
    if not lowpass_applies(cutoff_hz, fs):
        logger.warning("Bessel cutoff %.0f Hz is at or above 90%% of Nyquist (%.0f Hz) for "
                       "%.1f kHz data; leaving it unfiltered", cutoff_hz, fs / 2, fs / 1e3)
        return v
    sos = signal.bessel(order, cutoff_hz, 'low', norm='phase', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, v, axis=axis)


def filter_bessel(data_V, fs, cutoff):
    """4-pole zero-phase low-pass Bessel filter; see :func:`lowpass_bessel`.

    Parameters
    ----------
    data_V : np.ndarray
        The data to be filtered.
    fs : float
        The sampling rate of the data in Hz (not the sample interval).
    cutoff : float
        The cutoff frequency in Hz. The data is returned unfiltered if it is <= 0 or
        at or above 90% of Nyquist (``0.45 * fs``).
    """
    return lowpass_bessel(data_V, cutoff, fs=fs)

def parse_user_input(x=None, y=None, c=None, file=None):
    """ Try to parse the user input and return the parsed values. The user may pass in a single sweep, a list of sweeps, or a range of sweeps. or a file containing the sweeps. 
    The function will return the parsed input as a cellData object.
    Parameters
    ----------
    x : np.ndarray, optional
        The x values of the sweeps, by default None
    y : np.ndarray, optional
        The y values of the sweeps, by default None
    c : np.ndarray, optional
        The c values of the sweeps, by default None
    file : str, optional
        The file containing the sweeps, by default None
    
    Returns
    -------
    cellData
        The parsed input as a cellData object.
    """
    #check if any of the inputs are not None
    for val in [x, y, c, file]:
        if val is not None:
            if isinstance(val, cellData):
                return val
            
    if file is not None:
        #if file is a cellData object, return it
        if isinstance(file, cellData):
            return file
        logger.info(f"Loading data from file {file}")
        data = cellData(file)
        return data
    elif x is not None and y is not None and c is not None:
        #try to figure out if its a single sweep, a list of sweeps, or a range of sweeps
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and isinstance(c, np.ndarray):
            #check if its a single sweep
            if x.ndim == 1 and y.ndim == 1 and c.ndim == 1:
                logger.info("User passed in a single sweep")
                data = cellData(dataX=x.reshape(1, -1), dataY=y.reshape(1, -1), dataC=c.reshape(1, -1))
            else:
                logger.info("User passed in ndarray")
                data = cellData(dataX=x, dataY=y, dataC=c)
            return data
        elif isinstance(x, list) and isinstance(y, list) and isinstance(c, list):
            logger.info("User passed in a list of sweeps")
            data = cellData(dataX=x, dataY=y, dataC=c)
            return data
        else:
            raise ValueError("No valid input was passed to the function. Please pass in a file or the dataX, dataY, and dataC arrays")
    else:
        raise ValueError("No valid input was passed to the function. Please pass in a file or the dataX, dataY, and dataC arrays")

def sweepNumber_to_real_sweep_number(sweepNumber):
    """Convert a sweep number to a real sweep number. Internally the sweep number is zero indexed, but the real sweep number is one indexed. 
    This function converts the zero indexed sweep number to a one indexed sweep number. For users used to Clampex conventions
    The real sweep number is the sweep number + 1, and is zero padded to 3 digits.
    For example, sweep number 0 will be converted to 001, sweep number 1 will be converted to 002, etc.
    Parameters
    ----------
    sweepNumber : int
        The zero indexed sweep number.
    Returns
    -------
    str
        The one indexed sweep number, zero padded to 3 digits.
    """
    return str(zfill(str(sweepNumber + 1), 3))

####
# Some legacy functions that should be removed or replaced with the above functions. These are here for legacy reasons and should not be used in new code.


def plotabf(abf, spiketimes, lowerlim, upperlim, sweep_plots):
   """
   Very legacy function to plot sweeps from an abf file. 
   This function is used to plot the sweeps from an abf file. 
   The user can specify which sweeps to plot, and the time range to plot. The function will save the plot as a png file in the current working directory.
   Probably should not be used by anyone, but is here for legacy reasons.
   Parameters
    ----------
    abf : pyabf.ABF
          The abf file to plot.
   
   """
   try:
    if sweep_plots[0] == -1:
        pass
    else:
        plt.figure(num=2, figsize=(16,6))
        plt.clf()
        cm = plt.get_cmap("Set1") #Changes colour based on sweep number
        if sweep_plots[0] == 0:
            sweepList = abf.sweepList
        else:
            sweepList = sweep_plots - 1
        colors = [cm(x/np.asarray(sweepList).shape[0]) for x,_ in enumerate(sweepList)]
        
        plt.autoscale(True)
        plt.grid(alpha=0)

        plt.xlabel(abf.sweepLabelX)
        plt.ylabel(abf.sweepLabelY)
        plt.title(abf.abfID)

        for c, sweepNumber in enumerate(sweepList):
            abf.setSweep(sweepNumber)
            
            spike_in_sweep = (spiketimes[spiketimes[:,1]==int(sweepNumber+1)])[:,0]
            i1, i2 = int(abf.dataRate * lowerlim), int(abf.dataRate * upperlim) # plot part of the sweep
            dataX = abf.sweepX
            dataY = abf.sweepY
            colour = colors[c]
            sweepname = 'Sweep ' + str(sweepNumber)
            plt.plot(dataX, dataY, color=colour, alpha=1, lw=1, label=sweepname)
            
            plt.scatter(dataX[spike_in_sweep[:]], dataY[spike_in_sweep[:]], color=colour, marker='x')
           
        

        plt.xlim(abf.sweepX[i1], abf.sweepX[i2])
        plt.legend()
        
        plt.savefig(abf.abfID +'.png', dpi=600)
        plt.pause(0.05)
   except:
        print('plot failed')

def load_protocols(path):
    """Load all protocols from abf files in a given directory.
    Parameters
    ----------
    path : str
        The path to the directory containing the abf files.
    Returns
    -------
        np.ndarray
            Array of unique protocols found in the directory.
    """
    protocol = []
    for root,dir,fileList in os.walk(path):
        for filename in fileList:
            if filename.endswith(".abf"):
                try:
                    file_path = os.path.join(root,filename)
                    abf = pyabf.ABF(file_path, loadData=False)
                    protocol = np.hstack((protocol, abf.protocol))
                except:
                    print('error processing file ' + file_path)
    return np.unique(protocol)

## === Just regular functions ===
def create_dir(fp):
    if os.path.exists(fp):
        pass
    else:
        os.makedirs(fp)
    return fp


def df_select_by_col(df, string_to_find):
    def flatten_stf(lis):
        for item in lis:
            if isinstance(item, list):
                for subitem in flatten_stf(item):
                    yield subitem
            elif isinstance(item, dict):
                for subitem in flatten_stf(item.values()):
                    yield subitem
            else:
                yield item
    string_to_find = list(flatten_stf(string_to_find))
    #flatten the string to find (should be a lsit of strings, but some are dicts)
    columns = df.columns.values
    out = []
    for col in columns:
        string_found = [x in col for x in string_to_find]
        if np.any(string_found):
            out.append(col)
    return df[out]