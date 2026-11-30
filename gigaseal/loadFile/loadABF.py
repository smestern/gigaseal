import weakref

import numpy as np
import pyabf


def loadABF(file_path, return_obj=False, load_data=True):
    '''
    Employs pyABF to generate numpy arrays of the ABF data. Optionally returns abf object.
    Same I/O as loadNWB

    When every sweep shares the same time base (the normal case: pyABF's sweepX starts
    at 0 for each sweep), the returned time array is a read-only broadcast view of one
    sweep rather than a stacked copy per sweep. Copy it (``np.array(dataX)``) before
    modifying it in place.
    '''
    abf = pyabf.ABF(file_path, loadData=load_data)
    _weaken_stimulus_backrefs(abf)
    dataX = []
    dataY = []
    dataC = []
    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        tempX = abf.sweepX
        if dataX and np.array_equal(tempX, dataX[0]):
            tempX = dataX[0]  # same time base: reuse the first sweep's array
        elif not dataX:
            tempX = tempX.copy()  # own it, so the shared view never aliases pyabf state
        dataX.append(tempX)
        dataY.append(abf.sweepY)
        dataC.append(abf.sweepC)
    if dataX and all(x is dataX[0] for x in dataX):
        npdataX = np.broadcast_to(dataX[0], (len(dataX), dataX[0].shape[0]))
    else:
        npdataX = np.vstack(dataX)
    npdataY = np.vstack(dataY)
    npdataC = np.vstack(dataC)

    if return_obj == True:

        return npdataX, npdataY, npdataC, abf
    else:

        return npdataX, npdataY, npdataC

    ##Final return incase if statement fails somehow
    return npdataX, npdataY, npdataC


def _weaken_stimulus_backrefs(abf):
    '''
    pyABF (<= 2.3.8) stores a strong ``stimulus.abf = abf`` on every entry of
    ``abf.stimulusByChannel``, so each ABF sits in a reference cycle and is only freed by
    a full garbage-collection pass. Until then its buffers keep the allocator from
    returning the much larger arrays built from it to the OS (~100 MB per file held in
    the web server). Stimulus only reads ABF attributes, so a weak proxy keeps sweepC
    working for as long as the ABF itself is alive.
    '''
    for stimulus in getattr(abf, "stimulusByChannel", ()):
        if getattr(stimulus, "abf", None) is abf:
            stimulus.abf = weakref.proxy(abf)
