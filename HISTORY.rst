=======
History
=======

Wavespectra is an open source project that was started at MetOcean Solutions and open
sourced in April 2018. In July 2019 it was moved into the wavespectra github open
source organisation and transitioned into a fully community developed project. This
changelog covers the release history since v3.0 when wavespectra was open-sourced.


********
Releases
********

5.0.0 (unreleased)
___________________

Breaking Changes
----------------
* The ``dataset_transforms`` behaviour introduced in 4.7.0 becomes the default:
  methods that transform the spectral variable (``interp``, ``interp_like``,
  ``smooth``, ``split``, ``oned``, ``rotate``, ``to_energy``, ``scale_by_hs`` and
  the partitioning methods in the ``spec.partition`` namespace) return a
  ``Dataset`` instead of a ``DataArray`` when called from the Dataset accessor,
  carrying the non-spectral variables (e.g. ``wspd``, ``wdir``, ``dpt``) from the
  source dataset which were previously silently dropped. The DataArray accessor
  is unchanged, e.g. ``dset.efth.spec.oned()`` still returns a DataArray.
  Variables that depend on the spectral dims other than the spectral variable
  itself are dropped from the output since their coordinates may no longer be
  consistent with the transformed spectra. Methods that reduce the spectra into
  parameters such as ``hs`` and ``tp`` are unaffected and still return a named
  DataArray from both accessors.
* The ``wspd``, ``wdir`` and ``dpt`` arguments of the ``hp01`` and ``track``
  partitioning methods now default to the variables with those names in the
  underlying dataset when partitioning from a Dataset.
* Support for Python 3.9 is removed, the minimum supported version is now
  Python 3.10. This was announced in 4.8.0.

4.10.2 (unreleased)
___________________

Bug Fixes
---------
* ``spec.to_octopus`` now writes the last times of the dataset when ``ntime`` is
  not a divisor of the number of times. Previously the remaining times were
  silently dropped, e.g. only 8 of 10 times were written with ``ntime=4``. By
  `kevincommits <https://github.com/kevincommits>`_
  (`#186 <https://github.com/wavespectra/wavespectra/pull/186>`_).
* ``spec.sel`` with ``method="nearest"`` or ``method="idw"`` now measures the
  longitude distance the short way around the globe, so sites on either side of
  the 0/360 meridian are found. Previously a site at 359 was 358 degrees away from
  a query at 1 instead of 2, raising an error or masking the site within
  ``tolerance``. By `kevincommits <https://github.com/kevincommits>`_
  (`#188 <https://github.com/wavespectra/wavespectra/pull/188>`_).

4.10.1 (2026-12-02)
___________________

Bug Fixes
---------
* ``spec.smooth`` (``wavespectra.core.utils.smooth_spec``) now returns the correct
  spectra when the directions are not sorted in ascending order, such as the
  descending and wrapped directions in WAVEWATCH III output. Previously the
  spectra were sorted by direction before smoothing but the original unsorted
  direction coordinate was assigned back onto them, so the smoothed energy ended
  up attached to the wrong directions and the edges of circular spectra were not
  wrapped. Spectra with ascending directions were not affected. The partitioning
  methods in the ``spec.partition`` namespace use the same function when called
  with ``smooth=True``, so the partitions of spectra with unsorted directions were
  defined from the wrong smoothed spectra and are also fixed. By
  `Chen-Yang Su <https://github.com/chenyangsu>`_
  (`#184 <https://github.com/wavespectra/wavespectra/pull/184>`_).
* ``spec.alpha`` no longer raises ``TypeError: 'int' object is not subscriptable``
  when exactly one frequency lies between 1.35 and 2 times the peak frequency, such
  as wind seas peaking near the upper end of buoy frequency grids. By
  `kevincommits <https://github.com/kevincommits>`_
  (`#185 <https://github.com/wavespectra/wavespectra/pull/185>`_).

4.10.0 (2026-11-30)
___________________

New Features
------------
* New ``log_parabola`` argument in ``spec.gamma`` to fit the parabola around the
  spectral peak to the logarithm of the energy density as a function of the
  logarithm of the frequency. The spectral peak is closer to a parabola in
  logarithmic space so this is less sensitive to the position of the peak
  relative to the frequency bins than the default parabolic fit, which follows
  the definition in WAVEWATCH III. In Jonswap spectra on a 10% frequency grid
  the largest error in gamma reduces from about 25% to 15% for a gamma of 3.3.
  Proposed by `rakuEquinor <https://github.com/rakuEquinor>`_
  (`#179 <https://github.com/wavespectra/wavespectra/issues/179>`_).
* New ``tail`` and ``tail_power`` arguments in the frequency moment ``SpecArray.momf``
  and in the ``tm01``, ``tm02`` and ``sw`` statistics built on it, to add the
  contribution of a diagnostic :math:`f^{-n}` high-frequency tail beyond the last
  frequency of the spectrum. The tail is fitted to the energy density at the last
  frequency and integrated analytically from the upper edge of the last frequency bin,
  as done in SWAN when integrating output parameters (SWAN uses ``n=4`` by default and
  ``n=5`` with the JANSSEN, GEN1 and GEN2 physics). The default ``tail_power`` is 4 as
  in SWAN. Mean periods calculated from spectra truncated at typical model cutoff
  frequencies are biased high since the higher moments are missing a significant
  contribution from the unresolved range; with ``tm01(tail=True)`` and
  ``tm02(tail=True)`` they become comparable to the SWAN integrated output. The tail is
  off by default so existing results are unchanged, and the arguments can be prescribed
  in ``spec.stats`` using the dictionary form, e.g.
  ``dset.spec.stats({"tm02": {"tail": True}})``
  (`#183 <https://github.com/wavespectra/wavespectra/pull/183>`_).

Bug Fixes
---------
* The Jonswap peak enhancement factor ``spec.gamma`` now defines the peak of the
  frequency spectrum consistently. With ``smooth=True`` (the default) the peak
  energy density is taken from the same parabolic fit around the largest
  frequency bin that defines the smooth peak frequency. Previously the smooth
  peak frequency was combined with the energy density of the largest bin, which
  reads the peak low if it lies between two bins so that gamma depended more
  strongly on the position of the peak relative to the frequency bins. **Values
  from the default** ``spec.gamma()`` **are now equal or higher than before**,
  by a few percent on average and by up to about 15% (gamma of 3.3) or 25%
  (gamma of 10) in Jonswap spectra on the 10% frequency grids typical of
  spectral wave models. Values with
  ``smooth=False``, which uses the frequency and energy density of the largest
  bin, are unchanged. The parabolic fit reduces but does not remove the
  dependency on the frequency discretisation, see the new ``log_parabola``
  argument, and ``spec.fit_jonswap`` is recommended to estimate gamma from
  coarsely resolved spectra. The peak energy
  density is available from ``wavespectra.core.xrstats.peak_energy``. Reported
  by `rakuEquinor <https://github.com/rakuEquinor>`_
  (`#179 <https://github.com/wavespectra/wavespectra/issues/179>`_).
* The sea and swell partitions from ``spec.partition.ptm5`` now add up to the
  spectra they are defined from. Previously the energy in the frequency bin at
  ``fcut`` was included in both partitions, which always happened with the default
  ``interpolate=True`` since the spectra are interpolated at ``fcut``, so that
  the partitions had more energy than the spectra, typically by a few percent.
  With ``interpolate=True`` the energy in the bin at ``fcut`` is now shared
  between the sea and the swell in proportion to the width of that bin above and
  below ``fcut``. With ``interpolate=False`` the bins at or below ``fcut`` are
  assigned to the swell and those above it to the sea as in WW3, so only the sea
  changes and only if ``fcut`` is one of the frequencies of the spectra. **The
  wave height of the partitions is therefore lower than before**. Spectra are
  also no longer interpolated if ``fcut`` is outside their frequency range, in
  which case all the energy is assigned to one partition. Reported by
  `rakuEquinor <https://github.com/rakuEquinor>`_
  (`#180 <https://github.com/wavespectra/wavespectra/issues/180>`_).

4.9.1 (2026-11-04)
___________________

Bug Fixes
---------
* Spectra built with the frequency constructors in ``wavespectra.construct.frequency``
  (``jonswap``, ``pierson_moskowitz``, ``tma``, ``gaussian`` and ``conditional``) now
  carry the canonical 1D spectrum attributes (``m2 s``). Previously, with recent
  xarray versions propagating attributes through arithmetic, the significant wave
  height attributes used for scaling leaked onto the output. ``construct_partition``
  now also names its output ``efth`` so the directional attributes are applied and
  the result can be converted to a Dataset. By `Ryan Coe <https://github.com/rgcoe>`_
  (`#178 <https://github.com/wavespectra/wavespectra/pull/178>`_).
* The mean wave direction ``dm`` now returns NaN for spectra with no energy,
  consistently with ``dspr``, ``tp`` and ``dpm``. Previously the zero first
  directional moments gave ``arctan2(0, 0) = 0`` and ``dm`` returned 270 degrees,
  which commonly showed up as spurious directions in empty partitions (e.g. a
  wind sea at light winds or an unused swell slot). The numpy implementation
  ``wavespectra.core.npstats.dm`` is fixed in the same way. Reported by
  `rakuEquinor <https://github.com/rakuEquinor>`_
  (`#176 <https://github.com/wavespectra/wavespectra/issues/176>`_).

4.9.0 (2026-09-04)
___________________

New Features
------------
* New ``steepness`` partitioning method in the ``spec.partition`` namespace,
  contributed by `Joris de Vroom <https://github.com/jdevroom>`_
  (`#173 <https://github.com/wavespectra/wavespectra/pull/173>`_). It works like
  ``ptm1`` but identifies the wind sea from the wave steepness Hm0 / L of each
  topographic partition, evaluated at the energy period Tm-1,0, rather than from
  the wave age criterion based on wind speed and direction, so it requires no
  wind input. Partitions with steepness at or above the ``scut`` cutoff are
  aggregated into the wind sea and the remaining partitions become the swells,
  merged down to the requested number of ``swells`` so that no swell energy is
  discarded. The default of one swell returns a single wind sea and a single
  swell. This method is useful when reliable wind data are not available, or
  when the misalignment between wave and wind direction is not a desired
  classification factor.
* New ``wavespectra.core.npstats.steepness`` function to calculate the wave
  steepness Hm0 / L of a frequency spectrum at the energy period Tm-1,0,
  optionally accounting for the water depth and for an f^-5 high-frequency tail
  beyond the last frequency.

Bug Fixes
---------
* The mean wave direction ``dm`` now weights the directional moments by the
  frequency resolution when integrating over frequency, consistently with
  ``dspr`` and with the standard definition used by wave models such as SWAN
  and WW3. Previously the frequency bins were summed with equal weights, which
  is only correct on uniformly spaced frequency grids. On the logarithmic grids
  commonly used by spectral wave models the high frequencies were underweighted,
  biasing ``dm`` by up to several degrees relative to the model output. Expect
  ``dm`` values to change slightly for existing datasets with non-uniform
  frequency grids. The numpy implementation ``wavespectra.core.npstats.dm`` now
  requires the ``freq`` array as an additional argument. Reported by
  `eddylr <https://github.com/eddylr>`_
  (`#174 <https://github.com/wavespectra/wavespectra/issues/174>`_).

Internal Changes
----------------
* The ruff lint rule set is now pinned explicitly in ``pyproject.toml`` so the
  lint job no longer depends on the default rules of the installed ruff version.

4.8.0 (2026-07-23)
___________________

Deprecations
------------
* Support for Python 3.9 is deprecated and will be removed in wavespectra 5.0,
  when the minimum supported version becomes Python 3.10. Python 3.9 reached
  its end of life in October 2025 and current releases of the core
  dependencies no longer support it. Environments running Python 3.9 will keep
  working: pip installs the latest wavespectra compatible with the running
  interpreter, so they will resolve to the 4.x series rather than fail.

Internal Changes
----------------
* Binary wheels are now built for Python 3.14.
* ``numpy`` is now declared explicitly as a runtime dependency. It was already
  required by the compiled ``specpart`` extension through the numpy C API and
  was being installed transitively by other dependencies.

4.7.0 (2026-07-09)
___________________

New Features
------------
* New ``wavespectra.set_options`` / ``wavespectra.get_options`` functions to set
  package-level options globally or within a context block. The first supported
  option is ``dataset_transforms`` which opts in to the future behaviour where
  methods that transform the spectral variable (``interp``, ``interp_like``,
  ``smooth``, ``split``, ``oned``, ``rotate``, ``to_energy``, ``scale_by_hs`` and
  the partitioning methods in the ``spec.partition`` namespace) return a
  ``Dataset`` preserving the non-spectral variables when called from the Dataset
  accessor. This will become the default behaviour in wavespectra 5.0; until
  then, calling these methods from the Dataset accessor without the option set
  emits a ``FutureWarning`` and returns the bare spectral DataArray as before.
* The ``wspd``, ``wdir`` and ``dpt`` arguments of the ``ptm1``, ``ptm2`` and
  ``ptm4`` partitioning methods now default to the variables with those names in
  the underlying dataset when partitioning from a Dataset, e.g.
  ``dset.spec.partition.ptm1()``. The same defaults apply to ``hp01`` and
  ``track`` only when the ``dataset_transforms`` option is set, since falling
  back on dataset wind would change the wind sea classification of existing code
  calling these methods without wind arguments.

Bug Fixes
---------
* ``read_triaxys`` now returns a Dataset as documented when reading with
  ``magnetic_variation`` and ``regrid_dir=True`` (previously it returned a
  DataArray in that case).
* ``read_swans`` now appends the winds and depth from tab files when the
  ``ntimes`` option is used, previously the tab data were dropped with a
  warning since they were not sliced consistently with the spectra
  (`#51 <https://github.com/wavespectra/wavespectra/issues/51>`_).

Internal Changes
----------------
* ``rmse`` now accepts a Dataset in the ``other`` argument.
* The ``ndays`` and ``ntimes`` options of ``read_swans`` now share a common
  early-stopping reading loop so ``ndays`` also stops parsing each file once
  the requested period is read, and the two options can be combined with
  whichever limit is reached first stopping the reading. The ``ndays`` cutoff
  now keeps records up to the exact end of the period instead of the record
  nearest to it.

4.6.0 (2026-07-08)
___________________

New Features
------------
* New ``track`` partitioning method replacing ``ptm1_track``, tracking wave systems
  in time from partitions produced by any of the ``ptm1``, ``ptm2``, ``ptm3`` or
  ``hp01`` methods (``method`` argument, default ``"ptm1"``). Wind-sea matching
  thresholds are applied to the leading wind sea partitions of each method (both wind
  seas in ``ptm2``) and swell thresholds to the remaining ones; ``ptm3`` partitions
  are unclassified so they are all matched with swell thresholds and wind inputs are
  not required.
* The partition tracker now evaluates the time step for each pair of consecutive
  spectra, so records with gaps or irregular sampling use matching thresholds
  consistent with the actual time elapsed.
* Candidate partition pairs are now matched globally in ascending order of their
  distance in frequency-direction space, making the tracking independent of
  partition ordering.
* New ``systems`` option in the ``track`` method to remap the tracked partitions
  onto a ``wave_system`` dimension in place of ``part``, so each tracked wave system
  occupies its own index and carries values along the entire time axis, null where
  the system does not exist. Systems spanning fewer time steps than ``min_duration``
  can be excluded. The remapping is lazy on dask datasets and is also available as
  the standalone ``wave_systems`` function.
* Rewritten ``hp01`` partitioning method implementing the swell combining criteria of
  `Hanson and Phillips (2001) <https://journals.ametsoc.org/view/journals/atot/18/2/1520-0426_2001_018_0277_aaoosd_2_0_co_2.xml>`_
  and `Hanson et al. (2009) <https://journals.ametsoc.org/view/journals/atot/26/8/2009jtecho650_1.xml>`_
  from scratch. Swell partitions belonging to the same wave system are combined based
  on the saddle point between adjacent partitions (``zeta``), the separation between
  partition peaks relative to their spectral spread (``kappa``, renamed from ``k``)
  and the angle between partition mean directions (``angle_max``). The criteria are
  evaluated on an adjacency graph of the watershed partitions with statistics
  recomputed after every merge and the strongest candidate pairs combined first, so
  results are independent of partition ordering; spectral variance is conserved
  throughout. Small partitions are merged onto their most connected neighbours based
  on the ``hs_min`` threshold or the optional Hanson and Phillips (2001) noise floor
  (``noise_a``, ``noise_b``). The method supports prescribing an exact number of
  output partitions, with extra swells either combined or dropped.
* Support ``swells=None`` (``parts=None`` in ``ptm3``) in all watershed partitioning
  methods, sizing the output ``part`` dimension from the largest number of partitions
  detected across all spectra by an extra counting pass over the data.
* New ``awac``, ``datawell`` and ``obscape`` engines for ``xr.open_dataset``,
  completing the xarray backend registration of all wavespectra readers.
* Binary wheels published for CPython 3.9-3.13 on Linux (x86_64, aarch64), macOS
  (x86_64, arm64) and Windows (amd64), so installing wavespectra no longer requires a
  C compiler.

Breaking Changes
----------------
* The ``ptm1_track`` method has been replaced by ``track`` (use ``method="ptm1"``
  for the previous behaviour). The output variables have been renamed for clarity:
  ``part_id`` is now ``track_id`` and ``npart_id`` is now ``ntracks``.
* ``match_consecutive_partitions`` now takes per-partition threshold arrays and
  ``np_track_partitions`` / ``track_partitions`` take an ``nsea`` argument defining
  the number of leading wind sea partitions; times must be strictly increasing and
  ``wspd`` is only required when ``nsea > 0``.
* The experimental ``wstype`` argument of ``hp01`` and the associated
  ``np_hp01_wseabins`` and ``np_hp01_wseafrac_wseabins`` variants have been removed;
  the wind sea is now always defined by the wind-sea fraction criterion as in
  ``ptm1``. The ``k`` argument of ``hp01`` has been renamed ``kappa`` and the
  internals of the ``hanson_and_phillips_2001`` module have been rewritten, removing
  the previous helper functions. These changes are confined to the ``hp01`` method,
  which was previously documented as under development.

Bug Fixes
---------
* Fix ``DatawellBackendEntrypoint`` passing an unsupported ``filetype`` argument to
  ``read_datawell``, which made ``xr.open_dataset(..., engine="datawell")`` unusable.
* Fix silent corruption of watershed partitions for spectra that are not C-contiguous
  in memory, e.g. datasets stored with dims ``(..., dir, freq)``. The ``specpart`` C
  extension wrapper now converts any input dtype and memory layout at the boundary,
  matching the behaviour of the f2py wrapper around the pre-v4 Fortran code. Reported
  by `daniel-caichac-DHI`_
  (`GH142 <https://github.com/wavespectra/wavespectra/issues/142>`_,
  `PR160 <https://github.com/wavespectra/wavespectra/pull/160>`_).
* Fix intermittent deadlock when writing dask-backed spectra to netCDF in ``to_ww3``
  and ``to_netcdf`` by forcing the single-threaded dask scheduler during the write,
  avoiding cross-thread contention on the netCDF4/HDF5 global lock.
* Fix ``as_site`` argument silently ignored when reading ERA5 spectra through the
  xarray backend entrypoint (``xr.open_dataset(..., engine="era5", as_site=True)``).
* Fix wrong default upper direction bound ``dmax`` in the ``bbox`` partition method.

Internal Changes
----------------
* Rewrite the ``specpart`` C extension without global state, making it reentrant and
  thread-safe under dask's threaded scheduler; release the GIL during computation,
  validate inputs, raise proper Python exceptions instead of exiting, and fix a memory
  leak. The rewritten kernel is verified to produce partition maps bit-identical to
  the pre-v4 Fortran implementation over 1420 comparison cases (see
  ``wavespectra/partition/specpart/ANALYSIS.md``).
* Run ruff linting and coverage reporting in CI; add pip caching and a per-test
  timeout so hanging tests fail fast with a traceback; remove the unused tox and
  flake8 configurations.
* Clean up lint findings across the source and test suite; restore disabled test
  assertions (HP01 Hs conservation, ``peak_directional_spread``) and fix
  Pierson-Moskowitz test tolerances that previously asserted nothing.
* Documentation fixes: correct JONSWAP ``sigma_a``/``sigma_b`` values in the Zieger
  reconstruction page, fix broken imports in the reconstruction examples, remove the
  orphaned library page and enable ``sphinx.ext.napoleon`` so Google-style docstrings
  render properly in the API reference.
* Report reader import failures with ``warnings.warn`` instead of printing to stdout,
  including the module name and the original error; new parity tests ensure every
  reader module keeps a top-level ``read_*`` function, a registered xarray engine and
  a backend signature consistent with its reader.
* Reconcile the reader listings in the API documentation with the available readers
  (add missing ``read_awac``, ``read_datawell``, ``read_obscape`` and
  ``read_wavespectra`` entries, remove a duplicate).

.. _`daniel-caichac-DHI`: https://github.com/daniel-caichac-DHI


4.5.1 (2026-06-27)
___________________

Bug Fixes
---------
* Clip energy to non-negative before the ``sqrt`` in the ``to_funwave`` and
  ``to_funwave_new`` writers so that tiny negative energy left by interpolation or
  rotation (float cancellation, ~1e-21) no longer produces ``NaN`` amplitudes.


4.5.0 (2026-06-16)
___________________

New Features
------------
* New ``to_funwave_new`` writer to save spectra as individual wave components in the
  format expected by the FUNWAVE-TVD ``WK_NEW_DATA2D`` wavemaker (`WaveCompFile`),
  supporting optional phases, direction clipping, 1D spectra and zip archives for
  multiple spectra.
* New ``read_funwave_new`` reader to reconstruct gridded spectra from FUNWAVE-TVD
  ``WK_NEW_DATA2D`` wave component files, also available as the ``funwave_new``
  engine in ``xr.open_dataset``.


4.4.3 (2026-06-02)
___________________

Bug Fixes
---------
* Fix ``ValueError`` when reading SWAN spectra files with optional location names in the
  ``LONLAT``/``LOCATIONS`` header block by `gaoflow`_
  (`PR156 <https://github.com/wavespectra/wavespectra/pull/156>`_)

Internal Changes
----------------
* Fix pandas 4 deprecation warning in NDBC ASCII reader by passing ``include=["object", "str"]``
  to ``select_dtypes`` instead of bare ``object``

.. _`gaoflow`: https://github.com/gaoflow


4.4.2 (2025-10-30)
___________________

Bug Fixes
---------
* Replace np.trapzoid with scipy's version in the awac reader to avoid issues with numpy 2.0
  (`PR152 <https://github.com/wavespectra/wavespectra/pull/152>`_)
* Fix broken cli tests

Internal Changes
----------------
* Add deepwiki badge
* Remove incompatible autodoc dependency to support Python 3.11+
* Address deprecation warnings
* Several improvements to the README file


4.4.1 (2025-04-18)
___________________

Bug Fixes
---------
* Fix issue with writing coordinates to swan ascii file by `Murex93`_
  (`PR150 <https://github.com/wavespectra/wavespectra/pull/150>`_)

Internal Changes
----------------
* Replace np.trapz with np.trapzoid to remove deprecation warning
* Set float64 dtype in time encoding when writing ww3 netcdf files to silence warning
* Support Python 3.13
* Drop support for Python 3.8

.. _`Murex93`: https://github.com/murex93


4.4.0 (2025-03-25)
___________________

New Features
------------
* Support ERA5 netcdf files from the new cds api which have different naming conventions.
* New utils function to calculate a logarithmic frequency array.
* Generalise the generation of the spectral coordinates in read_era5 to support different
  spectral grids, e.g., files from the operational ECMWF wave model.

Breaking Changes
----------------
* read_era5 no longer supports the `freqs` and `dirs` arguments. It now accepts `f0` and
  `df` arguments, defaulting to 0.03453 and 1.1, respectively.

Internal Changes
----------------
* Update documentation to include missing util functions.


4.3.0 (2024-12-20)
___________________

New Features
------------
* New `weight_coeff` option in the ndbc readers to avoid negative energy density in the
  2D spectra by `lubyant`_ (`PR143 <https://github.com/wavespectra/wavespectra/pull/143>`_).

.. _`lubyant`: https://github.com/lubyant


4.2.1 (2024-11-26)
___________________

Internal Changes
----------------
* Bug fixes to allow writing swan ascii files from spectra with no time or site dims.


4.2.0 (2024-11-13)
___________________

Breaking Changes
----------------
* Remove `dset_lons` / `dset_lats` variables from the select methods. These variables
  were not necessary and were only defined to support some legacy chunking issues.

Internal Changes
----------------
* Support datasets with different coordinate names in the select module.
* Support lons/lats specified as scalars in the `SpecDataset.sel` method.
* Add new github workflow to test the package on push on different OS with different python versions.


4.1.1 (2024-09-18)
___________________

Internal Changes
----------------
* Rename specpartc to specpart to try and fix inconsistencies in module definition.


4.1.0 (2024-09-09)
___________________

New Features
------------
* New reader for Nortec AWAC files by `Ruben de Bruin`_ (`PR137 <https://github.com/wavespectra/wavespectra/pull/137>`_).
* New reader for Datawell buoy files (`PR135 <https://github.com/wavespectra/wavespectra/pull/135>`_).
* Allow reading spotter buoy files as 2D spectra (`PR134 <https://github.com/wavespectra/wavespectra/pull/134>`_).

Internal Changes
----------------
* Changes to the csv and json spotter readers to optimise and standardise them.


4.0.3 (2024-06-19)
___________________

Internal Changes
----------------
* Declare integers in specpart.c to fix compilation on macOS.


4.0.2 (2024-06-18)
___________________

Internal Changes
----------------
* Changes to specpart.c to fix compilation on Windows by `Sebastien Dealaux`_
  (`PR130 <https://github.com/wavespectra/wavespectra/pull/130>`_)
* Fix sel tests that started to break after numpy 2.0 upgrade due to float precision.
* Fix ncswan test that started to break after numpy 2.0 upgrade due to f5py error.


4.0.1 (2024-06-14)
___________________

Bug Fixes
---------
* Fix path of specpart data files so they are packaged properly.


4.0.0 (2024-06-14)
___________________

This major release brings several new features and improvements including spectra
construction capability, a new partitioning api and replacement of the fortran
watershed algorithm with a new translated version in C freeing wavespectra from the
fortran dependency. The release also includes new methods for spectral statistics,
backend engines to open spectra files directly in xarray, and a new command line
interface to convert between spectra file formats and create netcdf files with
integrated spectral parameters from spectra files.

New Features
------------

Spectra construction
~~~~~~~~~~~~~~~~~~~~
* New functions to construct frequency spectra within the
  `wavespectra.construct.frequency` module:

  * pierson-moskowitz spectrum for fully developed seas (`Pierson and Moskowitz, 1964 <https://ui.adsabs.harvard.edu/abs/1964JGR....69.5181P/abstract>`_)
  * jonswap spectrum for developing seas (`Hasselmann et al., 1973 <https://www.researchgate.net/publication/256197895_Measurements_of_wind-wave_growth_and_swell_decay_during_the_Joint_North_Sea_Wave_Project_JONSWAP>`_)
  * tma spectrum for seas in finite depth (`Bouws et al., 1985 <https://www.researchgate.net/publication/256197895_Measurements_of_wind-wave_growth_and_swell_decay_during_the_Joint_North_Sea_Wave_Project_JONSWAP>`_)
  * gaussian spectrum for swells (`Bunney et al., 2014 <https://www.icevirtuallibrary.com/doi/abs/10.1680/fsts.59757.114#:~:text=The%20technique%20can%20be%20summarised,method%2C%20associate%20the%20surrounding%20energy>`_)

* Directional spreading functions within the `wavespectra.construct.direction` module:

  * cartwright cosine-square distribution (`Cartwright, 1963 <https://cir.nii.ac.jp/crid/1573387449115327232>`_)
  * asymmetric distribution for turning wind seas (`Bunney et al., 2014 <https://www.icevirtuallibrary.com/doi/abs/10.1680/fsts.59757.114#:~:text=The%20technique%20can%20be%20summarised,method%2C%20associate%20the%20surrounding%20energy>`_)

* Methods for fitting Jonswap and Gaussian in SpecArray from existing spectra by
  `Paul Branson`_ (`PR4 <https://github.com/oceanum/wavespectra/pull/4>`_).

Partitioning
~~~~~~~~~~~~
* New partition api with several new methods:

  * ptm1
  * ptm2
  * ptm3
  * ptm4
  * ptm5
  * bbox
  * hp01

* New method to track watershed partitions `ptm1_track` by `Sebastien Dealaux`_
  (`PR5 <https://github.com/oceanum/wavespectra/pull/5>`_).

Stats
~~~~~
* Method for non-linear gaussian fit in SpecArray by `Paul Branson`_
  (`PR3 <https://github.com/oceanum/wavespectra/pull/3>`_).
* Methods to calculate stokes drift and the mean squared slope by `Paul Branson`_
  (`PR1 <https://github.com/oceanum/wavespectra/pull/1>`_).
* Gaussian frequency width method `gw` in SpecArray.
* Jonswap peak enhancement factor method `gamma` in SpecArray.
* Jonswap fetch scaling coefficient method `alpha` in SpecArray.
* Peak directional spread method `dpspr` in SpecArray.
* Peak frequency method `fp` in SpecArray.
* Root-mean-square wave height method `hrms` in SpecArray.
* Root-mean-square error method `rmse` in SpecArray.

IO
~~~
* New xarray backend entrypoints for reading wavespectra datasets with xr.open_dataset.
* New input function to read xwaves mat format.
* New input function to read obscape buoy spectra by `Ruben de Bruin`_.
  (`PR116 <https://github.com/wavespectra/wavespectra/pull/116>`_).

Command line interface
~~~~~~~~~~~~~~~~~~~~~~
* New CLI to convert between spectra file formats.
* New CLI to create netcdf file with integrated spectral parameters from spectra file.
* New CLI to Partition and reconstruct spectra from file

Other
~~~~~
* New Spectra smoothing capability.
* New method in SpecArray to rotate spectra.

Bug Fixes
---------
* Fix reading of ndbc-type dataset in read_dataset.
* Fix bug in the `spec.split()` method where direction slicing was not working correctly.

Internal Changes
----------------
* Watershed partitioning algorithm translated from fortran to C by `Sebastien Dealaux`_
  (`PR121 <https://github.com/wavespectra/wavespectra/pull/121>`_). **Fortran is no
  longer required to install wavespectra**. This also fixes a problem with trying to
  install wavespectra in development mode.
* SpecArray.partition now longer is a method but a namespace to access the different
  partitioning options.
* Change `ihmax` default from 200 to 100 in specpart (in line with WAVEWATCHIII),
  options to redefine `ihmax` in the partition methods.
* Allow reading WW3 and SWAN files without winds and depth available.
* Optimised and simplified calculations in frequency and directional moments methods.
* Rename `SpecArray.dfarr` as `SpecArray.df`.
* wavenuma function now takes the cyclic frequency (Hz) instead of the angular
  frequency omega.
* Ensure spectral attributes are defined in the interp method of SpecArray.
* Make `read_ndbc` return 1D spectra if any of the directional variables are missing.
* Support arbitrary kwargs in the `read_dataset` reader.

Deprecation
-----------
* Removed  `wavespectra.SpecArray.dfarr` method, replaced by `wavespectra.SpecArray.df`.
* Removed the unused `wavespectra.core.utils.GAMMA` lambda function.
* Removed the deprecated `SpecArray.partition()` method; `SpecArray.partition` is now
  a new namespace to access the different partitioning options. The legacy `partition`
  method is now equivalent to `spec.partition.ptm1()` with the `ihmax` argument set to 200.

.. _`Sebastien Dealaux`: https://github.com/seboceanum


3.19.0 (2024-05-02)
___________________

Internal Changes
----------------
* Remove numba dependency (`PR122 <https://github.com/wavespectra/wavespectra/pull/122>`_)
* Remove other dependencies already installed by xarray.


3.18.0 (2024-02-01)
___________________

New Features
------------
* Support gzip writing in octopus writer and reader (`PR110 <https://github.com/wavespectra/wavespectra/pull/110>`_).
* New option to set compression level when writing gzipped swan ascii file.

Internal Changes
----------------
* Gzipped swan ascii files are written with compresslevel=6 by default instead of 9.
* Explicitly set text mode when reading / writing swan ascii files.


3.17.0 (2024-01-09)
___________________

New Features
------------
* Support ERA5 and NDBC netcdf file types in `read_dataset` reader.
* Support datasets with no lat / lon variables when writing octopus and swan ascii.
  There is now an option to specify the coordinates manually or skip specifying them.

Internal Changes
----------------
* Stop relying on lon/lat coordinates in order to identify file types in read_dataset.
* Ensure octopus writer can handle lon/lat defined as coordinates in dataset rather
  than data_vars.
* Fix octopus writer to support datasets without site as a dimension.
* Fix swan ascii writer for bug in cases where lon/lat are dimensions and site is not.


3.16.0 (2023-12-14)
___________________

New Features
------------
* Allow ignoring missing sites within tolerance in the `nearest` method
  (`PR102 <https://github.com/wavespectra/wavespectra/pull/102>`_).

Internal Changes
----------------
* Ensure at least one site is found in `nearest` method.
* Ensure sites are returned in the same order as the input dataset in `nearest` method
  when the `unique` option is selected.


3.15.2 (2023-12-01)
___________________

New Features
------------
* Docker image based on ubuntu:22.04 built and push to github packages (`PR100 <https://github.com/wavespectra/wavespectra/pull/100>`_).

Internal Changes
----------------
* Stop pinning netcdf4, opendap issue seems to be fixed.
* Remove numpy from pyproject.toml since numba installs specific versions (Fixes `GH95 <https://github.com/wavespectra/wavespectra/issues/95>`_)
* Move content of tox.ini into pyproject.toml.


3.15.1 (2023-08-29)
___________________

New Features
------------
* New reader `read_ww3_station`_ for WW3 stations spectral files from GFS / NOAA by
  `Matthew Iannucci`_ (`PR92 <https://github.com/wavespectra/wavespectra/pull/92>`_).

Internal Changes
----------------
* Changes to all netcdf- and zarr-based, and some ascii-based reader functions to allow
  providing file objects. This allows reading from remote files without downloading
  them first, e.g. from Google Cloud Storage or AWS S3 by providing a fsspec file
  object. By `Matthew Iannucci`_ (`PR92 <https://github.com/wavespectra/wavespectra/pull/92>`_).
* Replace deprecated `date_parser` argument in pandas.read_csv calls by `date_format`
  (`GH90 <https://github.com/wavespectra/wavespectra/issues/90>`_).

.. _`Matthew Iannucci`: https://github.com/mpiannucci
.. _`read_ww3_station`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/input/ww3_station.py


3.15.0 (2023-08-14)
___________________

This release adds deprecation warnings to functions and modules that will be removed or
redesigned in the next major release.

Bug Fixes
---------
* Fix reading of gzipped swan ascii files.

Internal Changes
----------------
* Add deprecation warnings to prepare for the next major release.


3.14.0 (2023-07-03)
___________________

Internal Changes
----------------
* Redefine packaging via pyproject.toml to conform to PEP517/518 (`PR87 <https://github.com/wavespectra/wavespectra/pull/87>`_).
* All packaging metadata removed from setup.py and moved to pyproject.toml. The
  setup.py file is now only used to build the Fortran module.
* Removed the MANIFEST.in file, package data now handled in pyproject.toml.
* Removed the requirements folder, requirements now handled in pyproject.toml.
* Removed some packaging attributes from `wavespectra.__init__.py`, now handled in
  pyproject.toml.
* Replace docs the RTD by the PYDATA docs theme, this fixes issue with rtd not working with sphinx>=7.0.
* Add readthedocs config.


3.13.0 (2023-01-09)
___________________

New Features
------------
* Support for CSV Spotter files in `read_spotter`_ by by `ryancoe`_  (`PR77 <https://github.com/wavespectra/wavespectra/pull/77>`_).
* New reader `read_ndbc` for NDBC netcdf datasets (`PR80 <https://github.com/wavespectra/wavespectra/pull/80>`_).

Bug Fixes
---------
* Fix bug in 2D spectra construction in `read_ndbc_ascii`_ due to wrong scaling (`GH70 <https://github.com/wavespectra/wavespectra/issues/70>`_).
* Ensure directions are continuous when reading from Funwave file with split directions.

Internal Changes
----------------
* New github action to test and publish package on new releases.

Deprecation
-----------
* Replace previous NDBC ASCII reader `read_ndbc` by `read_ndbc_ascii`.

.. _`ryancoe`: https://github.com/ryancoe
.. _`read_spotter`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/input/spotter.py
.. _`read_ndbc_ascii`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/input/ndbc_ascii.py


3.12.1 (2022-10-27)
___________________

Internal Changes
-----------------
* Fix numpy pre-install requirement by `cmichelenstrofer`_ (`PR75 <https://github.com/wavespectra/wavespectra/pull/75>`_).

.. _`cmichelenstrofer`: https://github.com/cmichelenstrofer


3.12.0 (2022-08-19)
___________________

New Features
------------
* Improve installation section in the docs to mention pre-install requirements of numpy and Fortran compiler.

Bug Fixes
---------
* Fix bug caused by fixed numpy version (`PR72 <https://github.com/wavespectra/wavespectra/pull/72>`_).

Internal Changes
----------------
* Import Fortran partition code inside function so the library can still be imported if the module does not build.
* Remove Hypothesis from requirements.


3.11.0 (2022-05-04)
___________________

New Features
------------
* New reader for Octopus file format by `Ruben de Bruin`_ (`PR65 <https://github.com/wavespectra/wavespectra/pull/65>`_).

Bug Fixes
---------
* Fix bug in direction calculation caused by changes in xr ufuncs (`PR59 <https://github.com/wavespectra/wavespectra/pull/59>`_).
* Fix nrecs in test octopus file.
* Fix to zarr testing by `Ruben de Bruin`_ (`PR55 <https://github.com/wavespectra/wavespectra/pull/55>`_).

Internal Changes
----------------
* Only interpolate with inverse distance weighting if 2 or more neighbour sites are found within tolerance (`PR62 <https://github.com/wavespectra/wavespectra/pull/62>`_).
* Allow pathlib objects in read_swan (`PR64 <https://github.com/wavespectra/wavespectra/pull/64>`_).
* Increase float precision in Octopus writer.
* Make zarr, fsspec and gcsfs extra dependencies instead of default.
* Remove `get_mapper` call from zarr opener.


3.10.0 (2021-08-21)
___________________

New Features
------------
* New option in `read_triaxys` to allow providing the magnitic declination to correct.
* New spectral regridding capability by `Ruben de Bruin`_. The function is wrapped in `SpecArray.interp`
  and `SpecArray.interp_by` which mimic the behaviour in the respective counterparts from xarray.
* Replace plot api by a simple wrapper around xarray plotting capability. The new wrapper
  no longer duplicate internal functions from xarray and should better integrate any upstream
  changes. The new api also handles logarithmic axes and masking in a more natural way 
  (`PR48 <https://github.com/wavespectra/wavespectra/pull/48>`_).
* New Orcaflex export function by `Ruben de Bruin`_ (`PR37 <https://github.com/wavespectra/wavespectra/pull/37>`_).
* New `wavespectra.core.utils.unique_indices` function (unique_times will be deprecated in future releases.


Bug Fixes
---------
* Fix plot bug with the new plot api (`GH44 <https://github.com/wavespectra/wavespectra/issues/44>`_).
* Fix bug in `scale_by_hs` when run on dask datasets.


Internal Changes
----------------
* Fixed sphinx-gallery dependency by by `Ruben de Bruin`_ (`PR41 <https://github.com/wavespectra/wavespectra/pull/41>`_).
* Add new funwave functiont to docs.
* Update authors list.
* Allow pathlib objects in read_triaxys.


Deprecation
-----------
* Calling the plot kind as a method from `SpecArray.plot`, e.g. `SpecArray.plot.contourf`
  is deprecated with the new plotting api. Now `kind` needs to be provided as an argument.
* Arguments `show_radius_label` and `show_direction_label` are deprecated from `SpecArray.plot`.
  Labels are no longer drawn as they fall on top of ticks. In order to show it the axes
  properties now must be manually defined from the axis.
* Argument `as_log10` from the old plot api to plot the log10(efth) is deprecated in the new
  api. Similar result can be achieved in the new api by manually converting efth before plotting.
* Remove deprecated methods `_strictly_increasing` and `_collapse_array` and `_twod`.
* Remove `dfarr` attribute from SpecArray, replaced by `df`.
* Remove unused functions `to_datetime` and `dnum_to_datetime`.
* The "mask" argument has been removed from `SpecArray.sw` method.

.. _`Paul Branson`: https://github.com/pbranson


3.9.0 (2021-05-29)
__________________

New Features
------------
* Funwave spectra reader `read_funwave`_ (`PR36 <https://github.com/wavespectra/wavespectra/pull/36>`_).
* Funwave spectra writer `to_funwave`_ (`PR36 <https://github.com/wavespectra/wavespectra/pull/36>`_).

.. _`read_funwave`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/input/funwave.py
.. _`to_funwave`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/output/funwave.py


3.8.1 (2021-04-06)
__________________

Bug Fixes
---------
* Add numba to setup.py, not installed properly from requirements/default.txt for some reason.


3.8.0 (2021-03-30)
__________________

New Features
------------
* Watershed partitioning now supports dask (`PR27 <https://github.com/wavespectra/wavespectra/pull/27>`_).
* Spectral splitting now supports dask.
* The following spectral parameters now support dask (`PR11 <https://github.com/wavespectra/wavespectra/pull/11>`_):
    * tp
    * dp
    * dpm
    * dspr
* Wavespectra conda recipe by `Ruben de Bruin`_.

Internal Changes
----------------
* Core watershed partitioning code organised into watershed module.
* `max_swells` replaced by `swells` in watershed partition to return fixed number of swells.
* Renamed module `wavespectra.core.misc` by `wavespectra.core.utils`.
* Removed deprecated method `_same_dims`, `_inflection` and `_product` from `SpecArray`.
* Get rid of simpy dependency.
* New daskable stats defined as ufuncs using numba.
* SpecArray attributes redefined as property methods.

Bug Fixes
---------

deprecation
-----------
* Drop support for python < 3.7
* Dropped args `hs_min` and `nearest` in `SpecArray.partition`.


.. _`Ruben de Bruin`: https://github.com/RubendeBruin


3.7.2 (2021-01-12)
__________________


New Features
------------
* Handle ndbc spectra files with no minutes column (`PR25 <https://github.com/wavespectra/wavespectra/pull/25>`_).
* Writers `to_swan`_ and `to_octopus`_ now deal with extra non-supported dimensions.

Internal Changes
----------------
* Stop fixing pandas and xarray versions.
* Remove attrdict dependency.
* Define `_FillValue` in `to_netcdf`_.

Bug Fixes
---------
* Fix bug in sel with `"nearest"` option.
* Ensure last time chunk is written in `to_swan`_ when the dataset time size is not divisible by ntime (`GH24 <https://github.com/wavespectra/wavespectra/issues/24>`_).


.. _`to_netcdf`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/output/netcdf.py


3.7.1 (2020-08-26)
__________________


Internal Changes
----------------
* Optimise `to_swan`_ (over 100x improvements when writing very large spectra).
* Optimise `to_octopus`_ (over 10x improvements when writing very large spectra).
* Allow loading time chunks when writing swan and octopus files.

.. _`to_swan`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/output/swan.py
.. _`to_octopus`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/output/octopus.py


3.7.0 (2020-07-16)
__________________


New Features
------------
* New json reader and writer (`PR21 <https://github.com/wavespectra/wavespectra/pull/21>`_).

Internal Changes
----------------
* Raise exception when trying to compute directional methods on 1d, frequency spectra.


3.6.5 (2020-07-10)
__________________


Bug Fixes
---------
* Fix bug in sel methods.


3.6.4 (2020-06-29)
__________________


Bug Fixes
---------
* Ensure yml config is shipped with distribution.


3.6.3 (2020-06-28)
__________________


Internal Changes
----------------
* Increase time resolution in netcdf outptu from to_netcdf.


3.6.2 (2020-06-28)
__________________


Internal Changes
----------------
* Make netcdf packing work for datasets in zarr format.


3.6.1 (2020-06-28)
__________________


Internal Changes
----------------
* Packing output netcdf files as int32 dtype by default.


3.6.0 (2020-06-27)
__________________


New Features
------------
* New method to construct spectra from NDBC buoy data (`PR17 <https://github.com/wavespectra/wavespectra/pull/17>`_).
* New method to output spectra in native WW3 format.

Bug Fixes
---------
* Fix bug with selecting circular longitudes in different conventions (`GH20 <https://github.com/wavespectra/wavespectra/issues/20>`_).
* Ensure directions in coming-from convention in read_era5 (`PR18 <https://github.com/wavespectra/wavespectra/pull/18>`_).
* Fix radian convertions in read_era5 (`PR19 <https://github.com/wavespectra/wavespectra/pull/19>`_).
* Fix coordinate values assignment errors with xarray>=0.15.1 (`GH16 <https://github.com/wavespectra/wavespectra/issues/16>`_).
* Ensure coordinates attributes are kept with certain readers.

deprecation
-----------
* Deprecated legacy `read_ww3_msl` reader.
* Deprecated `read_dictionary` in favour of using xarray's `to_dict`_ and `from_dict`_ methods.

.. _`to_dict`: http://xarray.pydata.org/en/stable/generated/xarray.DataArray.to_dict.html
.. _`from_dict`: http://xarray.pydata.org/en/stable/generated/xarray.DataArray.from_dict.html


Internal Changes
----------------
* Remove curly brackets from units.
* Remove original variable attributes from files hidden with underscores (`_units` and `_variable_name`).
* Remove xarray version limitation to <0.15.0.


3.5.3 (2020-04-14)
__________________

Fix xarray version until breaking changes with 0.15.1 are taken care of.

Bug Fixes
---------
* Avoid index duplication when merging datasets in to_octopus function.

Internal Changes
----------------
* Fix xarray at 0.15.0 for now as 0.15.1 introduces many breaking changes.


3.5.2 (2020-03-09)
__________________


New Features
------------
* New method `read_era5`_ to read spectra in ERA5 format by `John Harrington`_.
* New method `read_wavespectra`_ to read files already in wavespectra convention.

.. _`read_era5`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/input/era5.py
.. _`read_wavespectra`: https://github.com/wavespectra/wavespectra/blob/master/wavespectra/input/wavespectra.py
.. _`John Harrington`: https://github.com/JohnCHarrington


3.5.1 (2019-12-12)
__________________


Bug Fixes
---------
* Import accessors within try block in __init__.py so install won't break.

Internal Changes
----------------
* Implemented coveralls.
* Added some more tests.


3.5.0 (2019-12-09)
__________________

**The first PyPI release from new** `wavespectra`_ **github organisation.**

Breaking Changes
----------------
* Drop support for Python 2.
* Drop support for Python < 3.6.

New Features
------------
* Add method in SpecDataset accessor to plot polar wave spectra, api borrowed from `xarray`_.
* New `sel` method in SpecDataset accessor to select sites using different methods.
* Support for `zarr`_ wave spectra datasets from either local or remote sources.
* New `read_spotter` function to read spectra from Spotter file format, currently only reading as 1D.
* Add `read_dataset` function to convert existing dataset from unknown file into SpecDataset.
* Python Notebooks split into a new `notebooks`_ repository within the `wavespectra`_ organisation.
* New branch `pure-python`_ with fortran watershed algorithm replaced by python. This code is ~3x slower
  than the fortran one but it is easier to install particularly if the system does not have fortran
  compiler. We will make an effort to keep this branch in sync with Master.
* Redefined autodocs.

.. _`pure-python`: https://github.com/wavespectra/wavespectra/tree/pure-python

Bug Fixes
---------
* Consolidate history to link to github commits from all contributors.
* Fix error in `partition` with dask array not supportting item assignment.
* Fix docs building, currently working from `pure-python` branch due to gfortran dependency.

Internal Changes
----------------
* Decouple file reading from accessor definition in input functions so existing datasets can be converted.
* Compute method `_twod` lazily.
* Replace drop calls to fix deprecation warnings.
* Consolidate changelog in history file.
* Building with travis and tox.
* Adopt `black`_ code formatting.
* Set up flake8.


3.4.0 (2019-03-28)
__________________

**The last PyPI release from old metocean github organisation.**

New Features
------------
* Add support to Python 3.


3.3.1 (2019-03-19)
__________________


New Features
------------
* Support SWAN Cartesian locations.
* Support energy unit in SWAN ASCII spectra.


3.3.0 (2019-02-21)
__________________


New Features
------------
* Add `dircap_270` option in `read_swan`.

Bug Fixes
---------
* Ensure lazy computations in `swe` method.

Internal Changes
----------------
* Remove `inplace` calls that will deprecate in xarray.


3.2.5 (2019-01-25)
__________________


Bug Fixes
---------
* Ensure datasets are loaded lazily in `read_swan` and `read_wwm`.


3.2.4 (2019-01-23)
__________________


Bug Fixes
---------
* Fix tp-smooth bug caused by float32 dtype.


3.2.3 (2019-01-08)
__________________


New Features
------------
* Function `read_triaxys` to read spectra from TRIAXYS file format.

Bug Fixes
---------
* Fix bug with frequency and energy units in `read_wwm`.


3.2.2 (2018-12-04)
__________________


Bug Fixes
---------
* Ensure dataset from swan netcdf has site coordinate.


3.2.1 (2018-11-14)
__________________


New Features
------------
* Function `read_wwm` to read spectra from WWM model format.

Bug Fixes
---------
* Convert direction to degree in `read_ncswan`.


3.2.0 (2018-11-04)
__________________


New Features
------------
* Function `read_ncswan` to read spectra from SWAN netcdf model format.

Bug Fixes
---------
* Ensure lazy computation in `uv_to_spddir`.

Internal changes
----------------
* Unify library PyPI release versions. 


3.1.4 (2018-08-29)
__________________


Bug Fixes
---------
* Fix bug in `read_swans` when handling swan bnd files with `ntimes` argument.


3.1.3 (2018-07-27)
__________________


Changes
-------
* Use 10m convention in default wind standard names.


3.1.2 (2018-07-05)
__________________


Changes
-------
* Adjust default standard name for `dm`.

Bug Fixes
---------
* Fix renaming option in `stats` method.


3.1.1 (2018-05-17)
__________________


Bug Fixes
---------

New Features
------------
* Allow choosing maximum number of partitions in `partition` method.


3.1.0 (2018-05-09)
__________________


New Features
------------
* Function to read spectra in cf-json formatting.

Bug Fixes
---------
* Fix but in `read_swan` when files have no timestamp.


3.0.2 (2018-05-03)
__________________


Bug Fixes
---------
* Ensure data is not loaded into memory in `read_ww3`.


3.0.1 (2018-04-28)
__________________


New Features
------------
* Sphinx autodoc.
* Method `read_dictionary` to define SpecDataset from python dictionary.
* Set pytest as the testing framework and add several new testings.
* Add notebooks.

Bug Fixes
---------
* Get rid of left over `freq` coordinate in `hs` method.
* Fix calculation in `_peak` method.
* Stop misleading warning in `tp` method.
* Fix to `hs` method.

Internal Changes
----------------
* Replace obsolete sort method by `xarray`_'s sortby.
* Falster calculation in `tp`.
* Improvements to SpecDataset wrapper.


3.0 (2018-03-05)
__________________

**This major release marks the migration from the predecessor pyspectra library,
as well as the open-sourcing of wavespectra and first PyPI release.**

New Features
------------
* Library restructured with plugins input / output modules .
* New `_peak` method to return the true peak instead of the maxima.
* Making reading functions available at module level.

Bug Fixes
---------
* Ensure slicing won't break due to precision (xarray bug).

Internal Changes
----------------
* Rename package.



.. _`MetOcean Solutions`: https://www.metocean.co.nz/
.. _`metocean`: https://github.com/metocean/wavespectra
.. _`wavespectra`: https://github.com/wavespectra
.. _`notebooks`: https://github.com/wavespectra/notebooks
.. _`xarray`: https://xarray.pydata.org/en/latest/
.. _`black`: https://black.readthedocs.io/en/stable/
.. _`zarr`: https://zarr.readthedocs.io/en/stable/