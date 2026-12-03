import os
from pathlib import Path
import shutil
import pytest
from tempfile import mkdtemp

from wavespectra import read_ncswan, read_octopus
from wavespectra.core.attributes import attrs


FILES_DIR = Path(__file__).parent / "../sample_files"


class TestOctopus(object):
    """Test Octopus writer."""

    @classmethod
    def setup_class(self):
        """Setup class."""
        self.tmp_dir = mkdtemp()
        self.ncswanfile = os.path.join(FILES_DIR, "swanfile.nc")
        self.octopusfile = os.path.join(FILES_DIR, "octopusfile.oct")

    @classmethod
    def teardown_class(self):
        shutil.rmtree(self.tmp_dir)

    def test_read_octopus(self):
        read_octopus(self.octopusfile)

    def test_write_octopus(self):
        ds = read_ncswan(self.ncswanfile)
        ds.spec.to_octopus(os.path.join(self.tmp_dir, "spectra.oct"))

    def test_write_octopus_site_as_variable(self):
        ds = read_ncswan(self.ncswanfile).isel(site=0)
        ds.spec.to_octopus(os.path.join(self.tmp_dir, "spectra.oct"))

    def test_write_octopus_latlon_as_dims(self):
        ds = read_ncswan(self.ncswanfile).isel(site=0).set_coords(("lon", "lat"))
        ds.spec.to_octopus(os.path.join(self.tmp_dir, "spectra.oct"))

    def test_write_octopus_dims_ordering(self):
        ds = read_ncswan(self.ncswanfile).transpose("site", "time", ...)
        ds.spec.to_octopus(os.path.join(self.tmp_dir, "spectra.oct"))

    def test_write_octopus_no_latlon_specify(self):
        ds = read_ncswan(self.ncswanfile).drop_vars(("lon", "lat"))
        lons = [180.0]
        lats = [-30.0]
        filename = os.path.join(self.tmp_dir, "spectra.oct")
        ds.spec.to_octopus(filename, lons=lons, lats=lats)
        ds2 = read_octopus(filename)
        assert sorted(ds2.lon.values) == sorted(lons)
        assert sorted(ds2.lat.values) == sorted(lats)

    def test_write_octopus_no_latlon_do_not_specify(self):
        ds = read_ncswan(self.ncswanfile).drop_vars(("lon", "lat"))
        filename = os.path.join(self.tmp_dir, "spectra.oct")
        ds.spec.to_octopus(filename)
        ds2 = read_octopus(filename)
        assert list(ds2.lon.values) == list(ds2.lon.values * 0)
        assert list(ds2.lat.values) == list(ds2.lat.values * 0)

    def test_write_octopus_and_read(self):
        ds = read_ncswan(self.ncswanfile)
        file = os.path.join(self.tmp_dir, "spectra.oct")
        ds.spec.to_octopus(file)
        read_back = read_octopus(file)
        assert ds.spec.hs().values == pytest.approx(
            read_back.spec.hs().values, rel=1e-3
        )

    def test_write_octopus_missing_winds_depth(self):
        ds = read_ncswan(self.ncswanfile)
        ds = ds.drop_vars([attrs.WSPDNAME, attrs.WDIRNAME, attrs.DEPNAME])
        ds.spec.to_octopus(os.path.join(self.tmp_dir, "spec_no_winds_depth.oct"))

    def test_write_octopus_one_time(self):
        ds = read_ncswan(self.ncswanfile)
        ds = ds.isel(time=[0])
        ds.spec.to_octopus(os.path.join(self.tmp_dir, "spec_one_time.oct"))

    def test_write_octopus_ntime_not_divisor_of_times(self):
        ds = read_ncswan(self.ncswanfile)
        assert ds.time.size == 3
        filename = os.path.join(self.tmp_dir, "spec_ntime.oct")
        ds.spec.to_octopus(filename, ntime=2)
        with open(filename) as f:
            content = f.read()
        assert content.count("CCYYMM") == ds.time.size
        last_time = ds.time.to_index()[-1]
        assert f"spec_{last_time:%Y%m%d_%Hz}" in content

    @pytest.mark.parametrize("ntime", [1, 2])
    def test_write_octopus_ntime_and_read(self, ntime):
        ds = read_ncswan(self.ncswanfile)
        file_all = os.path.join(self.tmp_dir, "spec_all.oct")
        file_chunks = os.path.join(self.tmp_dir, f"spec_ntime{ntime}.oct")
        ds.spec.to_octopus(file_all)
        ds.spec.to_octopus(file_chunks, ntime=ntime)
        expected = read_octopus(file_all)
        read_back = read_octopus(file_chunks)
        assert list(read_back.time.values) == list(ds.time.values)
        assert read_back.efth.values == pytest.approx(expected.efth.values)

    def test_read_octopus_ignores_trailing_content(self):
        ds = read_ncswan(self.ncswanfile)
        filename = os.path.join(self.tmp_dir, "spec_trailing.oct")
        ds.spec.to_octopus(filename)
        with open(filename, "a") as f:
            f.write("exported by another tool\nend of file\n")
        assert read_octopus(filename).time.size == ds.time.size
