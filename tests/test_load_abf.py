"""loadABF: values match pyABF, the shared time base is a read-only view, and the
returned ABF is freed by reference counting alone (no pyABF reference cycle)."""

import gc
import weakref
from pathlib import Path

import numpy as np
import pyabf
import pytest

from gigaseal.dataset import cellData
from gigaseal.loadFile import loadABF, loadFile

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo_data_1.abf"


@pytest.fixture(scope="module")
def reference():
    abf = pyabf.ABF(str(DEMO))
    xs, ys, cs = [], [], []
    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        xs.append(abf.sweepX.copy())
        ys.append(abf.sweepY.copy())
        cs.append(abf.sweepC.copy())
    return np.vstack(xs), np.vstack(ys), np.vstack(cs)


def test_values_match_pyabf(reference):
    x, y, c = loadABF(str(DEMO))
    rx, ry, rc = reference
    assert x.shape == rx.shape and y.shape == ry.shape and c.shape == rc.shape
    np.testing.assert_array_equal(x, rx)
    np.testing.assert_array_equal(y, ry)
    np.testing.assert_array_equal(c, rc)
    assert x.dtype == rx.dtype and y.dtype == ry.dtype and c.dtype == rc.dtype


def test_shared_time_base_is_readonly_view():
    x, _, _ = loadFile(str(DEMO))
    assert x.shape[0] > 1
    assert x.strides[0] == 0, "every sweep should share one time array"
    assert not x.flags.writeable
    with pytest.raises(ValueError):
        x[0, 0] = 1.0
    # A copy is an ordinary writable 2-D array.
    owned = np.array(x)
    owned[0, 0] = 1.0
    assert owned.strides[0] != 0


def test_returned_abf_freed_without_gc():
    gc.collect()
    gc.disable()
    try:
        x, y, c, abf = loadABF(str(DEMO), return_obj=True)
        # The stimulus back-reference is weak, so sweepC still works while the ABF lives.
        abf.setSweep(1)
        np.testing.assert_array_equal(abf.sweepC, c[1])
        ref = weakref.ref(abf)
        del abf
        assert ref() is None, "ABF should be freed by refcount, not left in a cycle"
    finally:
        gc.enable()


def test_celldata_from_abf_file(reference):
    cell = cellData(str(DEMO))
    rx, ry, _ = reference
    cell.setSweep(2)
    np.testing.assert_array_equal(cell.sweepX, rx[2])
    np.testing.assert_array_equal(cell.sweepY, ry[2])
