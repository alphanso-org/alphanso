# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.2.0] - 2026-12-25

### Added

- `results.yaml` files now begin with a comment block listing the units of every result for the calculation type. YAML loaders ignore the comments, so the data reads back unchanged.
- Doppler-broadened gamma spectrum (`alphanso/gamma_doppler.py`), on by default and available for all four calculation types. New results: `gamma_energy_bins`, `gamma_spectrum`, `gamma_spectrum_absolute` and the density used for recoil slowing, plus `gamma_spectrum_target` and `gamma_spectrum_layers` for sandwich problems. Recoil speeds come from the reaction kinematics, emission times from RIPL-3 level lifetimes through the cascade, and recoil slowing from Lindhard-Scharff and ZBL stopping.
- New options: `gamma_doppler` (default `true`), `gamma_energy_bins` (default 1 keV bins over 0-15 MeV), `density` for beam and homogeneous problems and `target_density` for interface and sandwich problems. Without a density, 8e22 atoms/cm^3 is assumed and a warning is logged.
- Optional Legendre angular distributions for discrete-level (alpha,n) neutron emission (`use_legendre_angular`, default `false`). When enabled, each level's emission is weighted by the centre-of-mass Legendre coefficients tabulated in the (alpha,n) data files, which reshapes the spectrum within each level's kinematic band; the total neutron yield is unchanged. Levels without tabulated coefficients stay isotropic.

### Changed

- Because the gamma spectrum is on by default, results contain the new keys and a default `results.yaml` is larger, by roughly 0.3-1 MB and more for sandwich problems with several layers. Set `gamma_doppler: false` to restore the previous output. `gamma_lines` and `gamma_yield` are unchanged and remain rest-frame values.

### Fixed

- Natural elements given by mass fraction are now split among their isotopes by mass (atom abundance weighted by isotopic mass), previously it was only by atom abundance.
- MT=91 continuum neutron spectra are transformed from the center-of-mass frame to the lab frame. Kalbach-Mann distributions use their tabulated precompound fraction `r` and the Kalbach systematics for the slope and uncorrelated distributions are emitted isotropically.
- MT=91 distributions marked `unitbase` are interpolated between incident energies on a unit base so that the outgoing energy range grows smoothly with alpha energy.
- MT=91 distributions stored as `uncorrelated` (F-19, Na-23 in JENDL) are now read.
- The kinematic box fallback for continua without a tabulated distribution (Li-7, B-10 and JENDL O-18) now uses the Q-value at the start of the continuum (ENDF QI) instead of the ground-state Q-value that GNDS stores in `<Q>` for MT=91, which put neutrons above the kinematic limit.
- Multi-particle (alpha,n) channels get their own neutron spectra (like the MT=91 continuum). Total yields are unchanged. Channels are only read from evaluations with discrete levels and a total neutron production cross section (ENDF and JENDL).
- Channel cross sections are capped so that with the discrete levels they do not exceed the total neutron production.

### Documentation

- Corrected the interface `an_spectrum_absolute` unit in the README: absolute spectra are per energy bin (n/s/cm^2 per bin), not per MeV.
- Documented units for every result key of all four calculation types, including the gamma, delayed neutron, average energy, and `sf_contributors` outputs.

## [1.1.1] - 2026-09-24

### Fixed

- Custom neutron energy grids now return ascending bin edges with spectra in the matching order, consistent with the default grid.
- Three-element Python lists retain the linear `[start, stop, num_points]` shorthand; all NumPy arrays and lists of other lengths specify explicit bin edges.
- Calculations no longer replace the caller's neutron energy grid, so the same configuration can be reused safely.

### Documentation

- Clarified neutron energy bin inputs for all four calculation types.
- Added attribution for bundled nuclear data sources and completed the citation author list.

## [1.1.0] - 2026-07-08

### Added

- MT=91 continuum (alpha,n) channel support: cross sections and tabulated neutron energy distributions are parsed from GNDS XML files and folded into yield and spectrum calculations
- Kinematic box fallback for continuum channel when no tabulated neutron energy distribution is available
- New alpha-induced gamma source-term calculation (`alphanso/gamma_production.py`), a
  deterministic re-implementation of the Geant4 ParticleHP final-state sampling used by
  SaG4n on the JENDL/AN-2005 based JENDLTENDL01 library, with energy-conservation
  guards. Gamma production is evaluated on the same alpha slowing-down grid as the
  (alpha,n) calculation and covers discrete (alpha,n_i) residual de-excitation, the
  lumped MT=91 continuum, multi-particle channels ((alpha,2n), (alpha,n+p),
  (alpha,n+alpha), ...) and explicit TENDL photon-production products
- New `gamma/` nuclear-data subtree (data-v1.3.0): JENDL/AN-2005 exit-channel files in
  Geant4 ParticleHP format, TENDL-2017 channel files, and G4NDL 4.7 residual level
  schemes (`Gammas/z{Z}.a{A}`). Gamma coverage matches the (alpha,n) cross-section
  coverage exactly (every target with an_xs data has gamma data), rather than an
  arbitrary Z cut
- Gamma outputs validated against SaG4n (Geant4 11.2.2, JENDLTENDL01): the discrete
  (alpha,n) light targets (Li-6..O-18, 1-10 MeV) agree to ~5% in gamma-per-neutron;
  the medium/heavy targets that go through the lumped inclusive (F02) channel (Mg, Na,
  Cl, Ca, ...) are order-of-magnitude estimates, since neither code resolves the
  individual physical sub-channels there and SaG4n itself produces convention/energy-
  non-conserving artifacts for them
- `gamma_yield`/`gamma_lines` are now asserted by the integration test suite, and a
  dedicated test module covers the level-scheme cascade math, channel parsing, the
  F02 inclusive-channel residual convention, and per-channel energy conservation

### Changed

- `calculate_gammas` now defaults to `True` in `Transport.beam_problem` and
  `Transport.homogeneous_problem` (already the default in `Transport.calculate`)
- The RIPL-3/ENDF gamma-cascade pipeline in `transport.py` has been replaced by the
  new data-driven source term (known defects of the old path: JENDL level-scheme
  ceiling, zero yield for particle-unbound residuals, unphysical E0/K-forbidden
  branches)
- Nuclear data version bumped to 1.3.0 (adds the `gamma/` subtree). The release
  tarball (`alphanso-data-v1.3.0.tar.gz`) must be uploaded to the `data-v1.3.0`
  GitHub release; its SHA-256 is pinned in `data_manager._EXPECTED_SHA256`

## [1.0.1] - 2026-03-27

### Changed

- Removed `numba` dependency; replaced `@njit`-decorated loops with vectorized NumPy operations
- Unified CLI and Python file output around `results.yaml`
- Removed the duplicate `output.yaml` artifact
- Removed binned gamma spectrum output (`gamma_spectrum`, `gamma_energy_bins`, `gamma_spectrum_layers`); gamma results now use discrete line pairs only
- Updated citation with arXiv preprint link ([arXiv:2603.17719](https://arxiv.org/abs/2603.17719))

## [1.0.0] - 2026-03-11

### Added

- Initial open-source release of ALPHANSO
- Four geometry types: beam, homogeneous, interface, and sandwich configurations
- Command-line interface (`alphanso` CLI) with YAML configuration files
- Python API via `Transport.calculate()`
- Support for multiple nuclear data libraries (cross-sections, stopping powers, decay data) in GNDS format
- Bundled default nuclear data for all naturally occurring target nuclides
- Polyenergetic beam support
- Custom neutron energy binning
- YAML output files (`output.yaml`, `results.yaml`) for reproducibility and downstream parsing
- Example configurations in `example_usage/`
