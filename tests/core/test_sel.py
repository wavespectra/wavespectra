"""Unit testing for SpecDataset wrapper around DataArray."""

import os
import pytest
import numpy as np

from wavespectra.core.attributes import attrs
from wavespectra import read_ww3, read_era5
from wavespectra.core.select import Coordinates

FILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sample_files")


class TestSel:
    """Test Selecting methods."""

    @classmethod
    def setup_class(self):
        """Read test spectra from file."""
        self.dset = read_ww3(os.path.join(FILES_DIR, "ww3file.nc"))
        # First two sites are exact matches, third site is in between
        self.lons = [92.00, 92.10, 92.05]
        self.lats = [19.80, 19.95, 19.88]
        self.lons_exact = [float(v) for v in self.dset.lon.values[::-1]]
        self.lats_exact = [float(v) for v in self.dset.lat.values[::-1]]
        self.lons_inexact = self.lons[-1:]
        self.lats_inexact = self.lats[-1:]

    def test_sel_gridded(self):
        """Test sel exception for gridded data."""
        dset = read_era5(os.path.join(FILES_DIR, "era5file.nc"))
        with pytest.raises(NotImplementedError):
            dset.spec.sel(lons=self.lons, lats=self.lats, method="idw")

    def test_dset_sel_scalars(self):
        """Assert that scalars for lons/lats is now supported."""
        dset1 = self.dset.spec.sel(
            lons=[self.lons[0]], lats=[self.lats[0]], method="idw", tolerance=1.0
        )
        dset2 = self.dset.spec.sel(
            lons=self.lons[0], lats=self.lats[0], method="idw", tolerance=1.0
        )
        assert dset1.equals(dset2)

    def test_dset_sel_idw(self):
        """Assert that sel/idw method runs."""
        dset = self.dset.spec.sel(
            lons=self.lons, lats=self.lats, method="idw", tolerance=1.0
        )
        assert dset[attrs.SITENAME].size == len(self.lons)

    def test_dset_sel_bbox(self):
        """Assert that sel/bbox method runs."""
        dset = self.dset.spec.sel(
            lons=self.dset.lon.values,
            lats=self.dset.lat.values,
            method="bbox",
            tolerance=0.0,
        )
        assert dset[attrs.SITENAME].size == self.dset[attrs.SITENAME].size

    def test_dset_sel_bbox_outside(self):
        """Assert that sel/bbox method raises for bbox outside dataset."""
        with pytest.raises(ValueError):
            self.dset.spec.sel(
                lons=[10, 20],
                lats=[-90, -85],
                method="bbox",
                tolerance=0.0,
            )

    def test_dset_sel_nearest(self):
        """Assert that sel/nearest method runs."""
        dset = self.dset.spec.sel(
            lons=self.lons, lats=self.lats, method="nearest", tolerance=1.0
        )
        assert dset[attrs.SITENAME].size == len(self.lons)

    def test_dset_sel_nearest_unique(self):
        """Assert duplicated sites with same neighbours are removed."""
        dset = self.dset.spec.sel(
            lons=self.lons, lats=self.lats, method="nearest", unique=True
        )
        assert dset[attrs.SITENAME].size == len(self.lons_exact)

    def test_dset_sel_nearest_dont_tolerate_missing(self):
        """Assert missing values raise by default."""
        with pytest.raises(AssertionError):
            self.dset.spec.sel(
                lons=self.lons,
                lats=self.lats,
                method="nearest",
                unique=True,
                tolerance=0.01,
            )

    def test_dset_sel_nearest_tolerate_missing(self):
        """Assert missing values are ignored if specified."""
        self.dset.spec.sel(
            lons=self.lons,
            lats=self.lats,
            method="nearest",
            unique=True,
            tolerance=0.01,
            missing="ignore",
        )

    def test_dset_sel_nearest_at_least_one(self):
        """Assert some site needs to be found even if missing=ignore."""
        with pytest.raises(ValueError):
            self.dset.spec.sel(
                lons=np.array(self.lons) + 10,
                lats=self.lats,
                method="nearest",
                unique=True,
                tolerance=0.01,
                missing="ignore",
            )

    def test_dset_sel_none(self):
        """Assert that sel/none method runs."""
        self.dset.spec.sel(lons=self.lons_exact, lats=self.lats_exact, method=None)
        with pytest.raises(AssertionError):
            self.dset.spec.sel(lons=self.lons, lats=self.lats, method=None)

    def test_tolerance(self):
        """Test tolerance is working as expected."""
        # With idw no sites within tolerance should result in masked output
        dset = self.dset.spec.sel(
            lons=self.lons_inexact, lats=self.lats_inexact, method="idw", tolerance=1.0
        )
        assert dset.spec.hs().values.all()
        dset = self.dset.spec.sel(
            lons=self.lons_inexact, lats=self.lats_inexact, method="idw", tolerance=0.01
        )
        assert np.isnan(dset.spec.hs().values).any()
        # With nearest no sites within tolerance should raise an exception
        with pytest.raises(AssertionError):
            dset = self.dset.spec.sel(
                lons=self.lons_inexact,
                lats=self.lats_inexact,
                method="nearest",
                tolerance=0.01,
            )

    def test_exact_matches(self):
        """Test that exact matches are the same regardless of method."""
        idw = self.dset.spec.sel(
            lons=self.lons_exact, lats=self.lats_exact, method="idw"
        )
        nearest = self.dset.spec.sel(
            lons=self.lons_exact, lats=self.lats_exact, method="nearest"
        )
        assert abs(idw.efth - nearest.efth).max() == 0

    def test_weighting(self):
        """Assert that stats in interpolated site are constrained within neighbours."""
        dset = self.dset.spec.sel(
            lons=self.lons_inexact, lats=self.lats_inexact, method="idw"
        )
        for stat in ["hs", "tp"]:
            idw = dset.spec.stats([stat])[stat].values
            site0 = self.dset.isel(site=[0]).spec.stats([stat])[stat].values
            site1 = self.dset.isel(site=[1]).spec.stats([stat])[stat].values
            lower = np.array([min(s1, s2) for s1, s2 in zip(site0, site1)])
            upper = np.array([max(s1, s2) for s1, s2 in zip(site0, site1)])
            assert (upper - idw > 0).all() and (idw - lower > 0).all()


class TestSelCoordinatesConventions:
    """Test Sel methods with different coordinates conventions."""

    @classmethod
    def setup_class(self):
        """Read test spectra from file."""
        self.dset = read_ww3(os.path.join(FILES_DIR, "ww3file.nc"))

    def test_coordinates(self):
        """Test initiation of Coordinates object."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [-10, 10]
        dset["lat"].values = [30, 30]
        lons = [0, 50]
        lats = [30, 30]
        coords = Coordinates(dset, lons=lons, lats=lats)
        assert dset.equals(coords.dset)
        assert np.array_equal(lons, coords.lons)
        assert np.array_equal(lats, coords.lats)
        assert np.array_equal(coords.dset_lons, dset.lon.values)
        assert np.array_equal(coords.dset_lats, dset.lat.values)
        assert coords.consistent is False
        # Distance from a dataset point to itself is zero
        assert coords.distance(dset.lon[0], dset.lat[0])[0] == 0

    def test_nearest_both_180(self):
        """Test nearest with both dataset and slice in [-180 <--> 180]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [-10, 10]
        dset["lat"].values = [30, 30]
        ds = dset.spec.sel(method="nearest", lons=[-9], lats=[31], tolerance=5.0)
        assert ds.lon == -10

    def test_nearest_dset_360_slice_180(self):
        """Test nearest with Dataset in [0 <--> 360] and slice in [-180 <--> 180]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [0, 350]
        dset["lat"].values = [30, 30]
        ds = dset.spec.sel(method="nearest", lons=[-9], lats=[31], tolerance=5.0)
        assert ds.lon == -10

    def test_nearest_across_prime_meridian(self):
        """Test nearest with dataset and slice on either side of the 0/360 meridian."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [359, 10]
        dset["lat"].values = [30, 30]
        coords = Coordinates(dset, lons=[1], lats=[30])
        assert coords.distance(1, 30) == pytest.approx([2, 9])
        ds = dset.spec.sel(method="nearest", lons=[1], lats=[30], tolerance=5.0)
        assert ds.lon == 359

    def test_nearest_dset_180_slice_360(self):
        """Test nearest with Dataset in [-180 <--> 180] and slice in [0 <--> 360]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [-10, 10]
        dset["lat"].values = [30, 30]

        ds = dset.spec.sel(
            method="nearest",
            lons=[351],
            lats=[31],
            tolerance=5.0,
        )
        assert ds.lon == 350

    def test_idw_both_180(self):
        """Test IDW with both dataset and slice in [-180 <--> 180]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [-10, 10]
        dset["lat"].values = [30, 30]
        lon = -9
        ds = dset.spec.sel(
            method="idw",
            lons=[lon],
            lats=[30],
            tolerance=10.0,
            max_sites=4,
        )
        assert ds.lon == lon

    def test_idw_dset_360_slice_180(self):
        """Test IDW with Dataset in [0 <--> 360] and slice in [-180 <--> 180]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [0, 350]
        dset["lat"].values = [30, 30]
        lon = -1
        ds = dset.spec.sel(
            method="idw",
            lons=[lon],
            lats=[30],
            tolerance=10.0,
            max_sites=4,
        )
        assert ds.lon == lon

    def test_idw_dset_180_slice_360(self):
        """Test IDW with Dataset in [-180 <--> 180] and slice in [0 <--> 360]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [-10, 10]
        dset["lat"].values = [30, 30]
        lon = 351
        ds = dset.spec.sel(
            method="idw",
            lons=[lon],
            lats=[30],
            tolerance=10.0,
            max_sites=4,
        )
        assert ds.lon == lon

    def test_bbox_both_180(self):
        """Test bbox with both dataset and slice in [-180 <--> 180]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [-10, 10]
        dset["lat"].values = [30, 30]

        ds = dset.spec.sel(
            method="bbox",
            lons=[-10, 10],
            lats=[-35, 35],
            tolerance=0.0,
        )
        assert np.array_equal(ds.lon.values, dset.lon.values)

    def test_bbox_dset_360_slice_180(self):
        """Test bbox with Dataset in [0 <--> 360] and slice in [-180 <--> 180]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [0, 350]
        dset["lat"].values = [30, 30]
        ds = dset.spec.sel(
            method="bbox",
            lons=[-11, 11],
            lats=[-35, 35],
            tolerance=0.0,
        )
        assert np.array_equal(
            sorted(ds.lon.values % 360), sorted(dset.lon.values % 360)
        )

    def test_bbox_dset_180_slice_360(self):
        """Test bbox with Dataset in [-180 <--> 180] and slice in [0 <--> 360]."""
        dset = self.dset.copy(deep=True)
        dset["lon"].values = [-10, 10]
        dset["lat"].values = [30, 30]
        ds = dset.spec.sel(
            method="bbox",
            lons=[345, 355],
            lats=[-35, 35],
            tolerance=0.0,
        )
        assert ds.lon.values[0] == 350
