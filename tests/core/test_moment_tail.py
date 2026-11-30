"""Testing the high-frequency tail in the frequency moments."""

import os
import inspect
import pytest
import numpy as np
import xarray as xr

from wavespectra import read_swan, SpecArray
from wavespectra.core.attributes import attrs


FILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sample_files")

FC = 0.1  # Frequency above which the analytic spectrum is exactly f^-n
QPOW = 3  # Power of the analytic spectrum below FC


def power_law_spectrum(freq, tail_power):
    """Spectrum growing as f^QPOW below FC and decaying as f^-tail_power above."""
    efth = np.where(freq < FC, (freq / FC) ** QPOW, (freq / FC) ** -tail_power)
    return xr.DataArray(
        efth, coords={attrs.FREQNAME: freq}, dims=(attrs.FREQNAME,), name="efth"
    )


def analytic_moment(mom, tail_power):
    """Moment of the untruncated power law spectrum integrated from 0 to inf."""
    return FC ** (mom + 1) * (1 / (QPOW + mom + 1) + 1 / (tail_power - mom - 1))


@pytest.fixture(scope="module")
def dset():
    return read_swan(os.path.join(FILES_DIR, "swanfile.spec"))


@pytest.mark.parametrize("tail_power", [4, 5])
@pytest.mark.parametrize("mom", [0, 1, 2])
def test_truncated_power_law_recovers_analytic_moment(mom, tail_power):
    """The tail recovers the moments of a spectrum truncated in its f^-n range."""
    df = 0.001
    freq = np.arange(0.5 * df, 0.3, df)
    dsf = power_law_spectrum(freq, tail_power)
    expected = analytic_moment(mom, tail_power)
    truncated = float(dsf.spec.momf(mom))
    with_tail = float(dsf.spec.momf(mom, tail=True, tail_power=tail_power))
    assert with_tail == pytest.approx(expected, rel=2e-4)
    assert truncated < expected * (1 - 5e-3)


@pytest.mark.parametrize("tail_power", [4, 5])
@pytest.mark.parametrize("mom", [0, 1, 2])
def test_truncated_power_law_recovers_extended_grid(mom, tail_power):
    """Model-like log grid with tail agrees with the same grid extended."""
    freq = 0.04 * 1.1 ** np.arange(150)
    extended = power_law_spectrum(freq, tail_power)
    truncated = extended.isel(freq=slice(None, 32))
    assert float(truncated.freq[-1]) < 1.0
    expected = float(extended.spec.momf(mom))
    with_tail = float(truncated.spec.momf(mom, tail=True, tail_power=tail_power))
    assert with_tail == pytest.approx(expected, rel=5e-4)


@pytest.mark.parametrize("tail_power", [4, 5])
def test_periods_of_truncated_power_law(tail_power):
    """Mean periods and spectral width of the untruncated spectrum are recovered."""
    df = 0.001
    dsf = power_law_spectrum(np.arange(0.5 * df, 0.3, df), tail_power)
    m0, m1, m2 = [analytic_moment(mom, tail_power) for mom in range(3)]
    kwargs = dict(tail=True, tail_power=tail_power)
    assert float(dsf.spec.tm01(**kwargs)) == pytest.approx(m0 / m1, rel=1e-3)
    assert float(dsf.spec.tm02(**kwargs)) == pytest.approx((m0 / m2) ** 0.5, rel=1e-3)
    assert float(dsf.spec.sw(**kwargs)) == pytest.approx(
        (m0 * m2 / m1**2 - 1) ** 0.5, rel=2e-3
    )
    # The truncated periods are longer since high-frequency energy is missing
    assert float(dsf.spec.tm01()) > m0 / m1
    assert float(dsf.spec.tm02()) > (m0 / m2) ** 0.5


def test_tail_contribution_formula(dset):
    """Tail is the power law integrated from the upper edge of the last bin."""
    freq = dset.freq.values
    e1d = dset.efth.spec.oned().isel(freq=-1, drop=True)
    fedge = freq[-1] + 0.5 * (freq[-1] - freq[-2])
    for mom, tail_power in [(0, 5), (1, 4), (2, 4.5)]:
        power = tail_power - 1 - mom
        expected = e1d * freq[-1] ** (mom + 1) * (fedge / freq[-1]) ** -power / power
        tail = dset.spec.momf(mom, tail=True, tail_power=tail_power) - dset.spec.momf(
            mom
        )
        np.testing.assert_allclose(tail.values, expected.values, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("stat", ["tm01", "tm02", "sw"])
def test_default_is_unchanged(dset, stat):
    """No tail by default and same results as integrating up to the last freq."""
    signature = inspect.signature(getattr(SpecArray, stat))
    assert signature.parameters["tail"].default is False
    efth = dset.efth.values
    freq = dset.freq.values
    axis = dset.efth.get_axis_num(attrs.FREQNAME)
    e1d = np.moveaxis(efth, axis, -2).sum(-1) * dset.spec.dd
    df = np.gradient(freq)
    m0, m1, m2 = [(e1d * df * freq**mom).sum(-1) for mom in range(3)]
    expected = {
        "tm01": m0 / m1,
        "tm02": np.sqrt(m0 / m2),
        "sw": np.sqrt(m0 * m2 / m1**2 - 1),
    }[stat]
    default = getattr(dset.spec, stat)()
    notail = getattr(dset.spec, stat)(tail=False, tail_power=4)
    np.testing.assert_allclose(default.values, expected, rtol=1e-6)
    xr.testing.assert_identical(default, notail)


def test_default_momf_is_unchanged(dset):
    assert inspect.signature(SpecArray.momf).parameters["tail"].default is False
    freq = dset.freq
    expected = (dset.efth.sum("dir") * dset.spec.dd * np.gradient(freq) * freq).sum(
        "freq"
    )
    np.testing.assert_allclose(dset.spec.momf(1).values, expected.values, rtol=1e-6)
    assert dset.spec.momf(1).name == "mom1"
    assert dset.spec.momf(1, tail=True).name == "mom1"


@pytest.mark.parametrize("stat", ["tm01", "tm02"])
def test_tail_shortens_periods(dset, stat):
    """Tail adds more to the higher moments, f^-4 more than f^-5."""
    notail = getattr(dset.spec, stat)()
    tail5 = getattr(dset.spec, stat)(tail=True, tail_power=5)
    tail4 = getattr(dset.spec, stat)(tail=True, tail_power=4)
    assert (tail5 <= notail).all()
    assert (tail4 <= tail5).all()
    assert (tail4 < notail).any()
    # The tail power is 4 by default, as in SWAN with the default physics
    xr.testing.assert_identical(getattr(dset.spec, stat)(tail=True), tail4)
    assert tail4.name == stat
    assert tail4.attrs == notail.attrs
    assert tail4.dims == notail.dims


def test_stats(dset):
    """Tail arguments are supported in the stats method."""
    kwargs = {"tail": True, "tail_power": 4}
    ds = dset.spec.stats({"hs": {}, "tm01": kwargs, "tm02": kwargs, "sw": kwargs})
    xr.testing.assert_identical(ds.tm01, dset.spec.tm01(**kwargs))
    xr.testing.assert_identical(ds.tm02, dset.spec.tm02(**kwargs))
    xr.testing.assert_identical(ds.sw, dset.spec.sw(**kwargs))
    ds0 = dset.spec.stats(["tm01", "tm02"])
    xr.testing.assert_identical(ds0.tm01, dset.spec.tm01())
    assert (ds.tm02 <= ds0.tm02).all()


@pytest.mark.parametrize("stat", ["tm01", "tm02", "sw"])
def test_dask(dset, stat):
    """Tail is evaluated lazily with dask and agrees with the numpy result."""
    pytest.importorskip("dask")
    kwargs = {"tail": True, "tail_power": 4}
    expected = getattr(dset.load().spec, stat)(**kwargs)
    lazy = getattr(dset.chunk({"time": 1, "freq": 5}).spec, stat)(**kwargs)
    assert lazy.chunks is not None
    xr.testing.assert_allclose(lazy.compute(), expected)
    ds = dset.chunk({"time": 1}).spec.stats({stat: kwargs})
    assert ds[stat].chunks is not None
    xr.testing.assert_allclose(ds[stat].compute(), expected)


@pytest.mark.parametrize("stat", ["tm01", "tm02", "sw"])
def test_frequency_spectra(dset, stat):
    """Same result from 2D spectra and from their 1D frequency spectra."""
    kwargs = {"tail": True, "tail_power": 4}
    oned = dset.efth.spec.oned()
    assert attrs.DIRNAME not in oned.dims
    xr.testing.assert_allclose(
        getattr(oned.spec, stat)(**kwargs), getattr(dset.spec, stat)(**kwargs)
    )


def test_tail_power_too_low(dset):
    """Tail must decay faster than the moment grows to be integrable."""
    with pytest.raises(ValueError, match="not finite"):
        dset.spec.momf(4, tail=True, tail_power=5)
    with pytest.raises(ValueError, match="not finite"):
        dset.spec.tm02(tail=True, tail_power=3)
    dset.spec.tm02(tail=False, tail_power=3)


def test_single_frequency(dset):
    with pytest.raises(ValueError, match="single frequency"):
        dset.isel(freq=[-1]).spec.tm01(tail=True)
