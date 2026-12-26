"""Testing Gaussian fitting."""

import os
import numpy as np
import pytest
import xarray as xr

from wavespectra import read_swan
from wavespectra.construct.frequency import gaussian


FILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sample_files")


@pytest.fixture(scope="module")
def freq():
    filename = os.path.join(FILES_DIR, "swanfile.spec")
    _dset = read_swan(filename).interp({"freq": np.arange(0.04, 0.4, 0.001)})
    yield _dset.freq


def test_hs_tp(freq):
    """Test Hs, Tp values are conserved."""
    ds = gaussian(freq=freq, hs=2, fp=1 / 10, gw=0.07)
    assert float(ds.spec.hs()) == pytest.approx(2)
    assert float(ds.spec.tp()) == pytest.approx(10)


@pytest.mark.parametrize("hs", [1, 2, 8])
@pytest.mark.parametrize("gw", [0.01, 0.015])
def test_gw(freq, hs, gw):
    """Test the Gaussian width is recovered regardless of the wave height."""
    ds = gaussian(freq=freq, hs=hs, fp=1 / 10, gw=gw)
    assert float(ds.spec.gw()) == pytest.approx(gw, rel=1e-3)


def test_gw_single_frequency_bin(freq):
    """Test the width is zero, not nan, if one bin has all the energy."""
    for ifreq in range(freq.size):
        ds = xr.zeros_like(freq).rename("efth")
        ds[ifreq] = 1.0
        assert float(ds.spec.gw()) == pytest.approx(0, abs=1e-6)


def test_gamma(freq):
    """Test peak is higher when Tm and Tz are closer."""
    ds1 = gaussian(freq=freq, hs=2, fp=1 / 10, gw=0.05)
    ds2 = gaussian(freq=freq, hs=2, fp=1 / 10, gw=0.07)
    assert ds1.max() > ds2.max()


def test_freq_input_type(freq):
    """Test frequency input can also list, numpy or DataArray."""
    ds1 = gaussian(freq=freq, hs=2, fp=1 / 10, gw=0.07)
    ds2 = gaussian(freq=freq.values, hs=2, fp=1 / 10, gw=0.07)
    ds3 = gaussian(freq=list(freq.values), hs=2, fp=1 / 10, gw=0.07)
    assert ds1.identical(ds2)
    assert ds1.identical(ds3)
