from xarray.backends import BackendEntrypoint
from pathlib import Path
import os
import gzip
from collections import OrderedDict
import numpy as np
import pandas as pd
import xarray as xr

from wavespectra.specdataset import SpecDataset
from wavespectra.core.utils import D2R
from wavespectra.core.attributes import attrs

IPI = 1.0 / np.pi


def read_file(filename, historical_scale=1.0, *, times=None):
    basename_parts = os.path.basename(filename).split(".")
    name = basename_parts[0]
    if basename_parts[-1] == "gz":
        f = gzip.open(filename)
    else:
        f = open(filename)
    header = f.readline()
    if isinstance(header, bytes):
        header = header.decode("utf-8")
    col5 = header.split()[4]
    if col5 == "mm":
        date_columns = {0: "year", 1: "month", 2: "day", 3: "hour", 4: "minute"}
    else:
        date_columns = {0: "year", 1: "month", 2: "day", 3: "hour"}
    # Look for header like this: #YY  MM DD hh mm Sep_Freq  < spec_1 (freq_1) spec_2 (freq_2) spec_3 (freq_3) ... >
    if header.strip()[-1] == ">":  # Realtime file
        df = pd.read_csv(f, delimiter=r"\s+", header=None)
        df.index = pd.to_datetime(df[date_columns.keys()].rename(columns=date_columns))
        df = df.iloc[:, list(date_columns.keys())[-1] + 1 :]
        try:
            # pandas 3+: "str" selects StringDtype columns; "object" selects legacy string columns
            freqcols = df.select_dtypes(include=["object", "str"])
        except TypeError:
            # pandas 2: "str" is not a recognised dtype — object covers string columns
            freqcols = df.select_dtypes(include=["object"])
        if not (freqcols.nunique() == 1).all():
            raise IOError("NDBC file has varying frequencies in same file")
        freqs = freqcols.iloc[0].apply(
            lambda x: float(x.lstrip("(").rstrip(")"))
        )  # convert to numeric values
        df.drop(columns=freqcols.columns, inplace=True)
        df.rename(
            columns={c: freqs.get(c + 1, "Sep_Freq") for c in df.columns}, inplace=True
        )
    else:
        df = pd.read_csv(f, delimiter=r"\s+", header=None)
        # Companion files normally have identical timestamps. Only reuse the
        # first index if every calendar field agrees, including absent minutes.
        if (
            times is not None
            and (len(date_columns) == 5 or not times.minute.any())
            and all(
                np.array_equal(df[col], getattr(times, key))
                for col, key in date_columns.items()
            )
        ):
            df.index = times
        else:
            df.index = pd.to_datetime(df[date_columns.keys()].rename(columns=date_columns))
        df.columns = header.split()
        df = df.iloc[:, list(date_columns.keys())[-1] + 1 :]
        if historical_scale != 1.0:
            df = df * historical_scale
    f.close()
    df.name = name
    return df


def construct_spectra(
    spden, swdir1, swdir2, swr1, swr2, dirs, weight_coeff: bool = False
):
    dirmat = dirs.reshape((1, 1, -1))
    if weight_coeff:
        D_fd = (
            IPI
            * (
                0.5
                + 2 / 3 * swr1 * np.cos(D2R * (dirmat - swdir1))
                + 1 / 6 * swr2 * np.cos(2 * D2R * (dirmat - swdir2))
            )
            * D2R
        )
    else:
        D_fd = (
            IPI
            * (
                0.5
                + swr1 * np.cos(D2R * (dirmat - swdir1))
                + swr2 * np.cos(2 * D2R * (dirmat - swdir2))
            )
            * D2R
        )
    S = spden * D_fd
    return S


def read_ndbc_ascii(filename, dirs=np.arange(0, 360, 10), weight_coeff: bool = False):
    """Read spectra from NDBC wave buoy ASCII files.

    Both the history and realtime formats are supported. Realtime formats are decribed
    at https://www.ndbc.noaa.gov/measdes.shtml.

    Args:
        - filename (str) or filenames (list): filename of 1D spectral density file or
          list of the five component files for directional spectra as
          [`spec`, `swdir`, `swdir2`, `swr1`, `swr2`].  There is no way to verify the
          component files for the historical directional spectra, so the order entered
          in the list is what is used. The history and realtime formats are
          automatically detected.
        - dirs (array): vector of directional bins for spectral reconstruction.
        - attrs (dict): additional global attributes.
        - weight_coef (bool): Weight the coefficient to avoid negative value
          in spectrum.

    Returns:
        - dset (SpecDataset): spectra dataset object read from NDBC buoy file(s).

    """

    if isinstance(filename, (str, Path)):
        filename = [filename]
    elif isinstance(filename, list):
        if not len(filename) == 5:
            raise ValueError(
                "filename argument for NDBC directional spectra must be "
                "a list with 5 files [spden, swdir, swdir2, swr1, swr2]"
            )
    else:
        raise TypeError("filename argument must be string, path or list")

    # Get the spectra density
    df_spden = read_file(filename[0])

    if "Sep_Freq" in df_spden.columns:
        sep_freq = df_spden["Sep_Freq"].values
        df_spden.drop(columns=["Sep_Freq"], inplace=True)
    else:
        sep_freq = None

    times = df_spden.index
    freqs = df_spden.columns.astype("f")
    spshape = (len(times), len(freqs), 1)
    specdens = df_spden.values.reshape(spshape)

    if len(filename) == 1:
        dirs = [0.0]
    else:
        df_swdir = read_file(filename[1], times=times)
        df_swdir2 = read_file(filename[2], times=times)
        # NDBC archives R1 and R2 in hundredths; real-time files use fractions.
        df_swr1 = read_file(filename[3], historical_scale=0.01, times=times)
        df_swr2 = read_file(filename[4], historical_scale=0.01, times=times)
        dirs = np.array(dirs)
        specdens = construct_spectra(
            specdens,
            df_swdir.values.reshape(spshape),
            df_swdir2.values.reshape(spshape),
            df_swr1.values.reshape(spshape),
            df_swr2.values.reshape(spshape),
            dirs,
            weight_coeff=weight_coeff,
        )
    coords = OrderedDict(
        ((attrs.TIMENAME, times), (attrs.FREQNAME, freqs), (attrs.DIRNAME, dirs))
    )
    dims = (attrs.TIMENAME, attrs.FREQNAME, attrs.DIRNAME)
    dset = xr.DataArray(
        data=specdens, coords=coords, dims=dims, name=attrs.SPECNAME
    ).to_dataset()
    if sep_freq is not None:
        sfreq = xr.DataArray(
            data=sep_freq,
            coords={attrs.TIMENAME: times},
            dims=(attrs.TIMENAME),
            name=attrs.SPECNAME,
        )
        dset["Sep_Freq"] = (
            sfreq  # Add the NDBC defined separation frequency for realtime diagnostics
        )
    dset = dset.sortby(
        "time", ascending=True
    )  # Realtime data is in reversed time order
    return dset


class NDBCASCIIBackendEntrypoint(BackendEntrypoint):
    """NDBC ASCII backend engine."""

    def open_dataset(
        self, filename_or_obj, *, drop_variables=None, dirs=np.arange(0, 360, 10)
    ):
        return read_ndbc_ascii(filename_or_obj, dirs=dirs)

    def guess_can_open(self, filename_or_obj):
        return False

    description = "Open NDBC ASCII spectra files as a wavespectra dataset."

    url = "https://github.com/wavespectra/wavespectra"
