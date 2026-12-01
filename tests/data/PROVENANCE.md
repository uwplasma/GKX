# Provenance of the reference data

Every file under `tests/data` is named here with its source, how it was made, its units, its licence and its date.
`tests/unit/reference/test_reference_tables.py` fails when a file under `tests/data` is not named in this file.
Units follow section 6.7 of the plan: reference numbers are stored in the units of their source and a conversion
factor is applied in the test, not in the stored file, so that a unit slip fails.

## Files in `tests/data`

### `four_code_linear.json`

- Source: `docs/figures/four_code_comparison.json` (sha256 `4ca25ad5be9fea56e0f9b8659934674faa9ffc6edcb2feda8d651aad5d59b4e7`,
  added in commit `e6265f41f`, pull request #457, 2026-11-10). Runs of the repository owner with GKX `c4e33e8b7`, GX
  `3865a537`, GS2 8.2.1 (`4d8c94bc`) and stella `2b8e269f` (versions in `meta.versions`).
- Made by: copying the keys `meta.units`, `meta.problem`, `meta.versions`, `meta.date`, `linear` and `em` of the figure
  JSON, unchanged, with `json.dump(indent=1)`. No script is kept; `test_four_code_extract_equals_the_figure_json`
  compares the two while both exist. The sections `convergence`, `timing` and `nonlinear` are not copied.
- Units: `meta.units`: GX and GKX use v_th = sqrt(T/m) and lengths in a; the GS2 and stella values are already
  converted (gamma and omega times sqrt(2), k_y divided by sqrt(2)). Normalised growth rate and frequency in a/v_ti,
  k_y in 1/rho_i.
- Licence: MIT (the licence of this repository); the numbers are the owner's own runs.
- Date: runs 2026-11-09/10, copied 2026-12-01.

### `gx_kaw_betahat10_kp0.01.json`

- Source: the GX output `benchmarks/linear/KAW/kaw_betahat10.0_kp0.01_correct.out.nc` of the GX repository (the file
  listed in `tools/comparison/fixtures/gx_goldens/README.md`, sha256 `4c98bdc4ef63b2a388f800c473f19568caf9f29f3bf68e144d8b2a7726be8238`,
  checked on the owner's workstation, in the evidence folder `half/ref/KAW`, 411 samples, GX single precision). The output
  is not copied into the repository.
- Made by: fitting `A exp(2 gamma t) cos^2(omega t + phase)` to the variable `Diagnostics/Phi2_kyt[:, 1]` (the ky = 0.01
  mode) over the whole record with `scipy.optimize.curve_fit`; the file stores the fitted `omega` and `gamma`, their formal
  errors, and the spread of `gamma` over the windows t >= 0, 0.1 and 0.3. The shipped GX check (`check.py`) compares
  `Phi2_kyt` in time, not these numbers, so the two numbers are this fit, not a GX print-out. No script is kept.
- Units: GX units, the same as GKX (plan 6.1); `omega` is the magnitude (a standing wave has both signs).
- Licence: the GX repository is MIT licensed; the file holds two derived numbers.
- Date: file dated 2026-10-19 on the workstation, numbers extracted 2026-12-01.

## Data requested, not present

### `gonzalez_jerez_2022.json` (not added)

Planned source: `Bench_data/data.h5` of the supplementary material of Gonzalez-Jerez et al., J. Plasma Phys. 88,
905880310 (2022), doi:10.1017/S0022377822000393 (sha256 of the 356,008-byte file
`8560015e04a44819d1fdf596b7597f1d7f32254f494c3daa04e0f701bc6f9d4a`; extraction script
`read_w7x_benchmark.py`, sha256 `c299f9e9c4015fcbfbbb0f7483f5599897cbb4959fcac4b8290337db50a039a1`, which only prints).
Not added because no licence for the supplement is stated: the article page shows "Copyright (c) The Author(s), 2022.
Published by Cambridge University Press", the PDF has no Creative Commons or data-availability statement, and the
supplement carries no terms of use. The owner decides (open point in the pull request). When added, the file stores the
data in the paper's units (v_th = sqrt(2T/m)) with a `units` field, and the test applies the factors of section 6.2.
`test_gonzalez_jerez_file_has_units` skips while the file is absent.

## Reference data outside `tests/data` today

These files are not moved by this change (the move is step F.3). Their provenance is recorded here so that F.3 can
move them with the record.

| File | Source and origin | Units | Licence | Date |
|---|---|---|---|---|
| `src/gkx/data/cyclone_reference_adiabatic.csv` | added as `cyclone_gx_adiabatic_ref.csv` in `6a6ae36fc`, renamed in `63bb47124`, extended in `7977bd0d7`; no source recorded; does not match the GX rows of the four-code record (see pull request) | GX units | unknown | 2026-02-14 |
| `src/gkx/data/cyclone_reference_kinetic.csv` | added in `7977bd0d7`; no source recorded; matches the four-code GX rows to 0.2-3% | GX units | unknown | 2026-02-16 |
| `src/gkx/data/etg_reference.csv` | added in `7977bd0d7`, re-digitized in `5053bfe7a`; docstring at the time: "digitized from the GX paper"; no figure or page named | k_y in 1/rho_e as digitized | unknown | 2026-02-16, 2026-02-21 |
| `src/gkx/data/tem_reference.csv` | added in `7977bd0d7`, sign changed in `146405f0d`; docstring: "digitized from the literature"; no source named | not recorded | unknown | 2026-02-16, 2026-02-18 |
| `src/gkx/data/kbm_reference.csv` | added in `7977bd0d7`; no source recorded | not recorded | unknown | 2026-02-16 |
| `src/gkx/data/finite_wavelength_coulomb{,_18}.{json,npz}` | generated by GKX (`gkx_finite_wavelength_coulomb_coefficients`), equations 3.47-3.50 of the cited collision paper | GKX | MIT | before 2026-11-12 |
| `src/gkx/data/common_input.toml` | symlink to `examples/common_input.toml` | GKX deck | MIT | n/a |
| `tests/support/data/advanced_collision_six_moment.{json,npy}` | generated by GKX, commit `b54b94e85` (pull request #464) | GKX | MIT | 2026-11-12 |
| `tests/support/data/stellarator_equilibria/*` | small equilibria of a QA configuration for the VMEC, DESC and GVEC readers; origin not recorded here | each code's own | unknown | not recorded |

sha256 of the CSV files: adiabatic `58a2a0fb...`, kinetic `a1b54080...`, ETG `d6c15e1a...`, TEM `7aa37532...`,
KBM `69844003...`.

## Literature constants

`tests/support/literature.py` holds published scalars. Each carries its citation (paper, table or equation, page) and
was read from the page image of the paper in `gkx_handoff/papers/`. Nothing in it comes from a figure.
