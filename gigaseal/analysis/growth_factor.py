"""
Growth-factor analysis module (experimental).

Fits an exponential *growth* curve to the membrane charging between the
current step and the first spike. The two-phase fit separates cells with a
large A-type current, whose fast and slow time constants differ, from cells
without one, whose time constants come out equal.

Ported from the experimental script now kept in
``gigaseal/_legacy/run_GROW_SPCA.py``. Results differ from that script,
mainly because it ended the fit 10 ms before the spike rather than 1 ms. This
can change which sweeps have different time constants.
"""

import logging

import numpy as np
from scipy import signal

from gigaseal import utils
from gigaseal.analysis.subthreshold import exp_grow, exp_grow_2p, deriv
from .core.base import AnalysisBase

logger = logging.getLogger(__name__)


class GrowthFactorAnalysis(AnalysisBase):
    """
    Fit a two-phase exponential growth curve to each spiking sweep.

    In each sweep, :func:`exp_growth_factor_2p` fits the response from the
    current step to just before the first spike. Sweeps without a spike are
    skipped. Sweeps that spike too soon after the step to fit give NaN, which
    the file means ignore.

    Equal fast and slow time constants are a valid result, not a failed fit:
    they mean there is no large A-type current. The split between the fast and
    slow heights, and so ``ratio``, is then arbitrary.

    Parameters
    ----------
    end : float
        End (s) of the window searched for spikes. Sweeps must be at least
        this long.
    spike_offset : float
        How long before the spike threshold (s) the fit stops, to keep the
        spike upstroke out of it.

    Output keys
    -----------
    Mean over the fitted sweeps:

    * ``plateau`` -- voltage the curve levels off at (mV)
    * ``heightfast``, ``heightslow`` -- height of each phase (mV)
    * ``taufast``, ``tauslow`` -- time constant of each phase (s)
    * ``sum_height`` -- ``heightfast + heightslow`` (mV)
    * ``perfast``, ``perslow`` -- each phase's fraction of ``sum_height``
      (0 to 1). The legacy script used these names for the heights.
    * ``div_s`` -- ``taufast / tauslow``; 1 when they are equal
    * ``ratio_s`` -- ``(taufast / perfast) / (tauslow / perslow)``

    ``div`` and ``ratio`` are the same two ratios calculated from the mean time
    constants and heights, so they can differ from ``div_s`` and ``ratio_s``.

    Each fitted sweep also has its own values, e.g. ``taufast_0``, for every key
    above except ``sum_height``, ``div`` and ``ratio``. ``max_dydt_0`` is the
    *minimum* smoothed dV/dt (mV/ms); the name comes from the legacy script.
    The number counts the spiking sweeps from 0. It is not the sweep number.
    """

    name = "growth_factor"
    display_name = "Growth Factor (experimental)"
    sweep_mode = "per_file"
    hidden = False

    # Parameters — typed class attributes only
    end: float = 1.25 #in time (s)
    spike_offset: float = 0.001 #in time (s)

    def analyze(self, x, y, c, **kwargs) -> dict:
        """
        Fit growth kinetics for one file.

        Parameters
        ----------
        x, y, c : np.ndarray
            2-D ``(sweeps × samples)`` time, response, and command arrays.

        Returns
        -------
        dict
            Growth-fit features (see class docstring).
        """
        import ipfx.feature_extractor as feature_extractor
        temp_min = []
        temp_curves = {'plateau': [], 'heightfast': [], 'taufast': [], 'heightslow': [], 'tauslow': []}
        iterd = 0
        end = self.end if kwargs.get("end") is None else kwargs.get("end")
        spike_offset = self.spike_offset if kwargs.get("spike_offset") is None else kwargs.get("spike_offset")
        for sweepX, sweepY, sweepC in zip(x,y,c):
            #First find the spike threshold using the spike feature extractor
            spikext = feature_extractor.SpikeFeatureExtractor(filter=0, end=end) #TODO: replace with internal spike detector
            res = spikext.process(sweepX, sweepY, sweepC)
            
            if res.empty==False:
                iterd += 1
                spike_idx = res['threshold_index'].to_numpy()[0]
                logger.info(f"Growth Factor: Processing sweep {iterd}")
                curve = exp_growth_factor_2p(sweepX, sweepY, sweepC, spike_idx, spike_offset=spike_offset)
                temp_min.append(curve[-1])
                temp_curves['plateau'].append(curve[0])
                temp_curves['heightfast'].append(curve[1])
                temp_curves['taufast'].append(curve[2])
                temp_curves['heightslow'].append(curve[3])
                temp_curves['tauslow'].append(curve[4])
            else:
                logger.info(f"Growth Factor: No spikes detected in sweep {iterd}")
        temp_curves = {key: np.array(value) for key, value in temp_curves.items()} #cast to array for speed
        
        #several different ways to compute derived features from the curves
        # First just the ratio of the dim constants
        div = np.ravel((temp_curves['taufast']) / (temp_curves['tauslow']))
        temp_curves['div_s'] = div
        sum_height= (temp_curves['heightfast'] + temp_curves['heightslow']) 
        temp_curves['sum_height'] = sum_height
        #total height'
        #Ratio is the relative contribution of the fast and slow components to the overall growth, 
        #idea here is an a-type would have some what equal contributions from fast and slow components, 
        #while other types might be dominated by either fast or slow growth


        temp_curves['perfast'] = temp_curves['heightfast'] / sum_height
        temp_curves['perslow'] = temp_curves['heightslow'] / sum_height
        ratio = (temp_curves['taufast'] / temp_curves['perfast'] ) / (temp_curves['tauslow'] / temp_curves['perslow'])
        ratio = np.ravel(ratio)
        temp_curves['ratio_s'] = ratio
        #temp_curves = np.hstack([np.column_stack([temp_curves['plateau'], temp_curves['perfast'], temp_curves['taufast'], temp_curves['perslow'], temp_curves['tauslow'], temp_curves['div_s'], temp_curves['ratio_s']]), div, ratio])

        mean_dict = {key: np.nanmean(value) for key, value in temp_curves.items()}

        
        sweepwise_dict = {}
        for j in range(len(temp_curves['plateau'])):
            sweepwise_dict[f"plateau_{j}"] = temp_curves['plateau'][j]
            sweepwise_dict[f"perfast_{j}"] = temp_curves['perfast'][j]
            sweepwise_dict[f"taufast_{j}"] = temp_curves['taufast'][j]
            sweepwise_dict[f"heightfast_{j}"] = temp_curves['heightfast'][j]
            sweepwise_dict[f"heightslow_{j}"] = temp_curves['heightslow'][j]
            sweepwise_dict[f"perslow_{j}"] = temp_curves['perslow'][j]
            sweepwise_dict[f"tauslow_{j}"] = temp_curves['tauslow'][j]
            sweepwise_dict[f"div_s_{j}"] = temp_curves['div_s'][j]
            sweepwise_dict[f"ratio_s_{j}"] = temp_curves['ratio_s'][j]

            
            sweepwise_dict[f'max_dydt_{j}'] = temp_min[j]

        #compute the div and ratio on the means
        mean_div = mean_dict['taufast'] / mean_dict['tauslow']
        mean_sum_height = mean_dict['heightfast'] + mean_dict['heightslow']
        mean_ratio = (mean_dict['taufast'] / (mean_dict['heightfast'] / mean_sum_height)) / (mean_dict['tauslow'] / (mean_dict['heightslow'] / mean_sum_height))
        
        mean_dict['div'] = mean_div
        mean_dict['ratio'] = mean_ratio
        mean_dict.update(sweepwise_dict)
        return mean_dict


@utils.debug_wrap
def exp_growth_factor(dataT,dataV,dataI, alpha, end_index=None, spike_offset=0.001) -> tuple[float, float, float, float]:
    """Fit a one-phase exponential growth curve to the charging before a spike.

    Parameters
    ----------
    dataT : array-like
        Time (s).
    dataV : array-like
        Voltage response (mV).
    dataI : array-like
        Injected current. The fit starts at its largest upward step.
    alpha : float
        Growth rate (1/s), i.e. 1 / tau. The fit stays within 0.05 of it.
    end_index : int, optional
        Sample index of the first spike. Default: the end of the sweep.
    spike_offset : float, optional
        How long before ``end_index`` the fit stops (s). Default 0.001.

    Returns
    -------
    array-like of 4 floats
        ``[a, b, alpha, shift]``: the :func:`exp_grow` parameters, and minus the
        time (s) after the step at which the fitted slope is closest to 2 mV/s.
        All NaN if the fit would stop before it starts.
    """
    from scipy.optimize import curve_fit
    diff_I = np.diff(dataI) # DVDT, we will use this to find the point of maximum upward inflection, Maybe switch to a universal function #TODO
    upwardinfl = np.argmax(diff_I)
    if end_index is None:
        end_index = len(dataT)
    end_index = int(end_index - spike_offset/(dataT[1]-dataT[0]))

    # Ensure end_index is within the bounds of the data array
    end_index = min(end_index, len(dataT))
    # Ensure end_index is not before the point of maximum upward inflection
    if end_index <= upwardinfl:
        return (np.nan,) * 4


    t1 = dataT[upwardinfl:end_index] - dataT[upwardinfl] # Shift time array so that the point of maximum upward inflection is at t=0, for curve fitting
    curve = curve_fit(exp_grow, t1, dataV[upwardinfl:end_index], maxfev=50000,
                       bounds=([-np.inf, -np.inf, alpha-0.05],# Lower Bounds for the curve fitting parameters (a, b, alpha)
                                [np.inf, np.inf, alpha+0.05]), # Upper Bounds for the curve fitting parameters (a, b, alpha)
                                  xtol=None)[0] # xtol is the tolerance for termination, set to None for default
    
    _, deriv_ar = deriv(t1, exp_grow(t1, *curve)) #Approximate derivative of the fitted curve
    diff = np.abs(deriv_ar - 2) #@ np.ones_like(deriv_ar) # Compute the weighted difference from 2
    minpoint = np.argmin(diff) #The index of the point where the derivative is closest to 2. Essentially this is the "Hinge"
    return np.hstack((curve, (t1[0]-t1[minpoint]))) # Return the fitted curve parameters along with the time shift corresponding to the "Hinge" point

@utils.debug_wrap
def exp_growth_factor_2p(dataT,dataV,dataI, end_index=None, spike_offset=0.001) -> tuple[float, float, float, float, float, float]:
    """Fit a two-phase exponential growth curve to the charging before a spike.

    Parameters
    ----------
    dataT : array-like
        Time (s).
    dataV : array-like
        Voltage response (mV).
    dataI : array-like
        Injected current. The fit starts at its largest upward step.
    end_index : int, optional
        Sample index of the first spike. Default: the end of the sweep.
    spike_offset : float, optional
        How long before ``end_index`` the fit stops (s). Default 0.001.

    Returns
    -------
    tuple of 6 floats
        ``(plateau, height_fast, tau_fast, height_slow, tau_slow, min_dy)``, in
        mV and s. ``min_dy`` is the minimum smoothed dV/dt (mV/ms). Equal time
        constants are a valid result (see :class:`GrowthFactorAnalysis`).
        All NaN if the fit would stop before it starts.
    """
    from scipy.optimize import curve_fit
    diff_I = np.diff(dataI) # DVDT, we will use this to find the point of maximum upward inflection, Maybe switch to a universal function #TODO
    upwardinfl = np.argmax(diff_I)

    dt = dataT[1] - dataT[0]
    #step end_index back by spike_offset in terms of index
    if end_index is None:
        end_index = len(dataT)
    end_index = int(end_index - spike_offset/dt)

    # Ensure end_index is within the bounds of the data array
    end_index = min(end_index, len(dataT))
    # Ensure end_index is not before the point of maximum upward inflection
    if end_index <= upwardinfl:
        return (np.nan,) * 6


    t1 = dataT[upwardinfl:end_index] - dataT[upwardinfl]
    
    upperC = np.amax(dataV[upwardinfl:end_index])
    lowerC  = np.amin(dataV[upwardinfl:end_index])
    diffC = np.abs(lowerC - upperC)
    # Shift time array so that the point of maximum upward inflection is at t=0, for curve fitting
    curve2 = curve_fit(exp_grow_2p, t1, dataV[upwardinfl:end_index], maxfev=500,method='trf', 
                       bounds=([upperC-5,  0, 10,  0,  0], [upperC+5, diffC, np.inf, diffC,np.inf]),
                         xtol=None, gtol=None, ftol=1e-12, jac='3-point')[0]


    tau1 = 1/curve2[2]
    tau2 = 1/curve2[4]
    tau_idx = [2, 4]
    fast = tau_idx[np.argmin([tau1, tau2])]
    slow = tau_idx[np.argmax([tau1, tau2])]
    #out as an array of the form [C0, A_fast, tau_fast, A_slow, tau_slow], could be a dict but keeping it simple for now
    dy = signal.savgol_filter(np.diff(dataV[upwardinfl:end_index])/np.diff(t1*1000), 713, 2, mode='mirror')
    curve_out = [curve2[0], curve2[fast-1], 1/curve2[fast], curve2[slow-1], 1/curve2[slow], np.amin(dy)]

    return tuple(curve_out)