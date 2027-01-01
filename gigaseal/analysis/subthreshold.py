"""
Subthreshold analysis module — wraps legacy patch_subthres functions.

Extracts passive membrane properties (sag, time constant, voltage
deflection) from hyperpolarizing sweeps.
"""

import logging
import numpy as np

#ipfx
from ipfx import subthresh_features as subt

#local
from ..patchUtils import find_hyperpolarization_segment
from .core.base import AnalysisBase
from .. import utils


logger = logging.getLogger(__name__)


class SubthresholdAnalysis(AnalysisBase):
    """
    Compute subthreshold membrane features per sweep.

    Wraps :func:`subthres_allen` to extract sag ratio,
    membrane time constant (tau_m), and voltage deflection from
    hyperpolarizing current injections.

    Parameters
    ----------
    start : float
        Start time (s) of the analysis window.
    end : float
        End time (s) of the analysis window (0 = end of sweep).
    """


    name = "subthreshold"
    display_name = "Subthreshold Analysis"
    sweep_mode = "per_sweep"

    start: float = 0.0
    end: float = 0.0

    def analyze(self, x, y, c, **kwargs) -> dict:
        """
        Compute sag, tau_m, and voltage deflection for one sweep.

        Returns
        -------
        dict
            Keys: ``sag_ratio``, ``taum``, ``voltage_deflection``.
            Values are ``np.nan`` if the sweep has no hyperpolarizing
            current or the fit fails.
        """
        end = self.end if self.end > 0 else x[-1]
        result = subthres_allen(x, y, c, self.start, end)
        sag, taum, voltage_deflection = result if result is not None else (np.nan, np.nan, np.nan)

        return {
            "sag_ratio": sag,
            "taum": taum,
            "voltage_deflection": voltage_deflection,
        }


# Note: This module relies on the legacy ``gigaseal.patch_subthres`` functions. Which are now being ported here


@utils.debug_wrap
def subthres_allen(dataT, dataV, dataI, lowerlim, upperlim) -> tuple[float, float, tuple[float, float]]:
    """Analyze the subthreshold features of the voltage response using allen institute's method.

    Args:
        dataT (array-like): Time points of the recording.
        dataV (array-like): Voltage response data.
        dataI (array-like): Injected current data.
        lowerlim (float): Lower limit for the fitting window.
        upperlim (float): Upper limit for the fitting window.

    Returns:
        tuple[float, float, tuple[float, float]]: Sag ratio, time constant, and voltage deflection.
            None if the sweep has no hyperpolarizing step to measure.
    """
    #measure the step relative to the holding current, as the long square path does: otherwise a cell
    #held at a negative current looks like one long hyperpolarizing step
    from ..database.protocol_detect import find_step_transitions, _holding_current #slow to import, needs ipfx
    edges, _ = find_step_transitions(dataI)
    if len(edges):
        dataI = dataI - _holding_current(dataI, edges[0] + 1)

    if dataI[np.argmin(dataI)] < 0: #if the current is negative check, this is a hyperpolarizing current injection, we can compute the sag and the time constant of the decay
        #get only the hyperpor segments
        try:
            dwninf, upinf = find_hyperpolarization_segment(dataT, dataI, lowerlim, upperlim)
        except ValueError as e: #e.g. a depolarizing sweep with a noisy command
            logger.debug(f"no sag or tau: {e}")
            return None
        lowerlim_t, upperlim_t = dataT[dwninf], dataT[upinf]

        #ipfx takes the baseline from the interval before start (30 ms for the sag, 100 ms for tau), so start is
        #the step itself. Shorten the interval to the recording there is before the step: find_time_index
        #raises for times before the first sample.
        pre_step = lowerlim_t - dataT[0]
        if pre_step <= 0:
            raise ValueError("no recording before the step to measure the baseline from")
        sag = subt.sag(dataT,dataV,dataI, start=lowerlim_t, end=upperlim_t, baseline_interval=min(0.03, pre_step))
        taum = subt.time_constant(dataT,dataV,dataI, start=lowerlim_t, end=upperlim_t,
                                  baseline_interval=min(0.1, pre_step))
        
        voltage_deflection = subt.voltage_deflection(dataT,dataV,dataI, start=lowerlim_t, end=upperlim_t)
        return sag, taum, voltage_deflection
                        



## BUILTIN CURVES:
## Models for fitting exponential growth and decay to voltage responses
def exp_grow(t, a, b, alpha):
    """Exponential growth model function.

    Parameters
    ----------
    t : array-like
        Time points.
    a : float
        Baseline voltage.
    b : float
        Amplitude of the exponential growth.
    alpha : float
        Growth rate.

    Returns
    -------
    array-like
        Modeled voltage response.
    """
    return a - b * np.exp(-alpha * t) 

def exp_grow_2p(t, a, b1, alphaFast, b2, alphaSlow):
    """Double-exponential growth model function.

    Parameters
    ----------
    t : array-like
        Time points.
    a : float
        Baseline voltage.
    b1 : float
        Amplitude of the fast exponential component.
    alphaFast : float
        Growth rate of the fast component.
    b2 : float
        Amplitude of the slow exponential component.
    alphaSlow : float
        Growth rate of the slow component.

    Returns
    -------
    array-like
        Modeled voltage response.
    """
    return a - b1 * np.exp(-alphaFast * t) - b2*np.exp(-alphaSlow*t) 

def exp_grow_gp(t, Y0, Plateau, PercentFast, KFast, KSlow):
    """GraphPad-style two-phase exponential growth model function.

    Parameters
    ----------
    t : array-like
        Time points.
    Y0 : float
        Initial voltage.
    Plateau : float
        Plateau voltage.
    PercentFast : float
        Percentage of the fast component.
    KFast : float
        Growth rate of the fast component.
    KSlow : float
        Growth rate of the slow component.

    Returns
    -------
    array-like
        Modeled voltage response.
    """
    #graphpad style two phase decay
    SpanFast=(Y0-Plateau)*PercentFast*.01

    SpanSlow=(Y0-Plateau)*(100-PercentFast)*.01

    return Plateau + SpanFast*np.exp(-KFast*t) + SpanSlow*np.exp(-KSlow*t)

def exp_decay_2p(t, a, b1, alphaFast, b2, alphaSlow):
    """Double-exponential decay model function.

    Parameters
    ----------
    t : array-like
        Time points.
    a : float
        Baseline voltage.
    b1 : float
        Amplitude of the fast exponential component.
    alphaFast : float
        Decay rate of the fast component.
    b2 : float
        Amplitude of the slow exponential component.
    alphaSlow : float
        Decay rate of the slow component.

    Returns
    -------
    array-like
        Modeled voltage response.
    """
    return a + b1*np.exp(-alphaFast*t) + b2*np.exp(-alphaSlow*t)

def exp_decay_1p(t, a, b1, alphaFast):
    """Single-exponential decay model function.

    Parameters
    ----------
    t : array-like
        Time points.
    a : float
        Baseline voltage.
    b1 : float
        Amplitude of the exponential component.
    alphaFast : float
        Decay rate of the exponential component.

    Returns
    -------
    array-like
        Modeled voltage response.
    """
    return a + b1*np.exp(-alphaFast*t)

def rm_decay_2p(t, Iinj, Rm, alphaFast, Re, alphaSlow, a):
    """Double-exponential decay model for membrane potential with injected current.

    Parameters
    ----------
    t : array-like
        Time points.
    Iinj : array-like
        Injected current.
    Rm : float
        Membrane resistance for the fast component.
    alphaFast : float
        Time constant for the fast component.
    Re : float
        Membrane resistance for the slow component.
    alphaSlow : float
        Time constant for the slow component.
    a : float
        Baseline voltage.

    Returns
    -------
    array-like
        Modeled voltage response in mV.
    """
    v = a + (Iinj * (Rm * (1 - np.exp(-t/alphaFast)) + Re * (1 - np.exp(-t/alphaSlow))))
    v = v * 1000#in Volts to mV
    return v

def user_defined_curve(*args, **kwargs):
    """Placeholder for a user-defined curve fitting function.

    Parameters
    ----------
    *args : tuple
        Positional arguments for the curve function.
    **kwargs : dict
        Keyword arguments for the curve function.

    Returns
    -------
    array-like
        Modeled voltage response.
    """

    # TODO: Spec out how to do this safely, potentially by validating the user-provided function and its arguments before execution.

    raise NotImplementedError("User-defined curve function is not implemented.")


def deriv(x,y):
    """Compute the numerical derivative of y with respect to x.

    Parameters
    ----------
    x : array-like
        Independent variable.
    y : array-like
        Dependent variable.

    Returns
    -------
    xfirst : array-like
        Midpoints of x where the derivative is computed.
    yfirst : array-like
        Numerical derivative dy/dx at the midpoints.
    """
    dy=np.diff(y,1)
    dx=np.diff(x,1)
    yfirst=dy/dx
    xfirst=0.5*(x[:-1]+x[1:])
    return xfirst, yfirst
