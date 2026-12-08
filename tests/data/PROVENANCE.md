# Provenance of the reference data

Every file under `tests/data` is named here with its source, how it was made, its units, its licence and its date.
`tests/unit/reference/test_reference_tables.py` fails when a file under `tests/data` is not named in this file.
Units follow section 6.7 of the plan: reference numbers are stored in the units of their source and a conversion
factor is applied in the test, not in the stored file, so that a unit slip fails.

## Files in `tests/data`

### `four_code_linear.json`

- Source: `docs/figures/four_code_comparison.json` (sha256 `b678f5af52220f0c430478b8bbc59a8dcaa593ae8674af893be9a5cde5545c4a`;
  added in commit `e6265f41f`, pull request #457, 2026-11-10; the kinetic-electron and `em` GKX columns rerun at
  5 turns with the end layer on g, pull request #628). Runs of the repository owner with GKX `c4e33e8b7` (and the
  #628 branch for those columns), GX `3865a537`, GS2 8.2.1 (`4d8c94bc`) and stella `2b8e269f` (versions in
  `meta.versions`).
- Made by: copying the keys `meta.units`, `meta.problem`, `meta.versions`, `meta.date`, `linear` and `em` of the figure
  JSON, unchanged, with `json.dump(indent=1)`. No script is kept; `test_four_code_extract_equals_the_figure_json`
  compares the two while both exist. The sections `convergence`, `timing` and `nonlinear` are not copied.
- Units: `meta.units`: GX and GKX use v_th = sqrt(T/m) and lengths in a; the GS2 and stella values are already
  converted (gamma and omega times sqrt(2), k_y divided by sqrt(2)). Normalised growth rate and frequency in a/v_ti,
  k_y in 1/rho_i.
- Licence: MIT (the licence of this repository); the numbers are the owner's own runs.
- Date: runs 2026-11-09/10, copied 2026-12-01.

### `four_code/*.in`

Inputs of the runs behind the `cyclone_ad` and `cyclone_ke` rows of `four_code_linear.json`; text only, no equilibrium,
output or NetCDF file. Copied unchanged on 2026-12-01 from the run folders of the repository owner on the workstation
(the `runs/gx`, `runs/gs2` and `runs/stella` folders of the four-code comparison, and the folder of its
kinetic-electron runs); no machine path or user name occurs in them, so nothing was stripped. Licence:
MIT (own inputs). Units: each code's own input units (GS2 and stella `aky` is sqrt(2) times the GKX k_y).

| File | Run | Row of `four_code_linear.json` |
|---|---|---|
| `gx_ad_ky0.3.in` | `gx_ad_L12M48_ky0.300_t150_nt32` (the other k_y differ only in `y0`, `1/y0` = k_y) | `cyclone_ad.GX`, (12, 48), Nz = 96 |
| `gx_ke.in` | `gx_ke_L12M48_t60.0` (one run, `y0 = 10`, `nky = 9`: k_y = 0.1 to 0.8 in one box; electron mass written as 2.7e-4, not 1/3670) | `cyclone_ke.GX` |
| `gs2_ad_ky0.3.in` | `gs2_ad_ky0.300_g4_nperiod2` (`ntheta = 64`, `nperiod = 2`, `ngauss = 12`, `negrid = 24`) | `cyclone_ad.GS2`, dof 528048; `meta` says "theta 32 per 2pi", the input says 64 |
| `gs2_ke_ky0.3.in` | `gs2_ke_ky0.300_k2` (`ntheta = 48`, `nperiod = 3`, `ngauss = 8`, `negrid = 16`) | `cyclone_ke.GS2` |
| `stella_ad_ky0.3.in` | `stella_ad_ky0.300_s3_nperiod2` (`nzed = 64`, `nvgrid = 32`, `nmu = 16`) | `cyclone_ad.stella` |
| `stella_ke_ky0.3.in` | `stella_ke_ky0.300_s2_delt0.005_nperiod3` (`nzed = 48`, `nvgrid = 24`, `nmu = 12`) | `cyclone_ke.stella` |

The GS2 and stella inputs are those of k_y = 0.3 (`aky = 0.4243`); the other k_y of each scan differ in that number
only, checked by `diff` on k_y = 0.1 and 0.6 (the adiabatic GS2 and stella inputs also in `nstep` and `nwrite`).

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

### `wout_w7x_m8n8s16.nc` (not added)

- Source: a local VMEC solve of `input.w7x_m8n8s16` (`MPOL = 8`, `NTOR = 8`, `NFP = 5`, `NS_ARRAY = 16`, `FTOL_ARRAY = 1e-14`,
  fixed boundary, `PHIEDGE = 2`, `AM = 179370.0 -179370.0`). The file is 352,176 bytes (sha256
  `c5373b7a063d0a3725ae8a1b16b3b8846fd54aad095671d0c4c4e447344cfa2f`); the input is 2,066 bytes (sha256
  `48bda7ca5deaacfaedf9ba043d093c8139818f23f2e5a108ec5ed3bda9989d98`). Neither is stored in the repository.
- Boundary: its 82 `RBC` and `ZBS` coefficients are equal, value by value, to those of `examples/vmec/input.W7X_high_mirror`,
  the high-mirror `<beta> ~ 3%` equilibrium of Gonzalez-Jerez et al., J. Plasma Phys. 88, 905880310 (2022),
  doi:10.1017/S0022377822000393, Appendix A. Only the resolution differs (`MPOL = NTOR = 8` and one radial grid of 16
  surfaces here, `MPOL = NTOR = 12` and 9, 28, 99 surfaces there).
- Check against GX: the `wout_w7x.nc` that GX ships for this benchmark (`benchmarks/nonlinear/w7x/`, MIT licence of GX)
  has the same iota and beta to the digits recorded (iota 0.8531 on the axis and 0.9397 at the edge; beta 0.029981 here
  and 0.029982 there). For the W7-X ITG flux tube (adiabatic electrons, `a/L_T = 3`, `a/L_n = 1`, torflux 0.64), GKX on the
  GX file reproduces the GX growth rates to 0.01% for `k_y >= 1.0`, and on this 352 kB file to within 0.64% for the same
  `k_y`. The branches at `k_y = 0.3` and `0.6` are near-degenerate and are not used as a gate.
- Licence: MIT for the solve and the input (the numbers are the owner's own run). The boundary coefficients are the
  published ones; the article itself is copyrighted by its authors and Cambridge University Press and is cited, not copied.
- Date: recorded 2026-12-06.
- Use: the W7-X rows test cannot run in CI while the equilibrium is absent (issue #656). A file this size fits the
  limit of 1 MB per equilibrium; adding it is the owner's decision.

## Reference data outside `tests/data` today

These files are not moved by this change (the move is step F.3). Their provenance is recorded here so that F.3 can
move them with the record.

| File | Source and origin | Units | Licence | Date |
|---|---|---|---|---|
| `src/gkx/data/cyclone_reference_adiabatic.csv` | GX's shipped output `benchmarks/linear/ITG_cyclone/itg_salpha_adiabatic_electrons_correct.out.nc` at GX commit `ef71ae6c` (2024-01-11): mean of `omega_kxkyt` over the second half of the run, as GX's `check.py` takes it; equal to 5e-9. The s-alpha case (eps = 0.18), hence not the circular Miller GX rows of the four-code record. Added as `cyclone_gx_adiabatic_ref.csv` in `6a6ae36fc` | GX units (v_t = sqrt(T/m), a) | MIT (GX) | 2026-02-14 |
| `src/gkx/data/cyclone_reference_kinetic.csv` | GX's shipped output `benchmarks/linear/ITG_cyclone/itg_miller_kinetic_electrons_correct.out.nc` at GX commit `ef71ae6c` (2024-01-11): mean of `omega_kxkyt` over the second half of the run, as GX's `check.py` takes it; equal to 5e-9. Circular Miller, kinetic electrons, beta = 1e-5. Added in `7977bd0d7` | GX units (v_t = sqrt(T/m), a) | MIT (GX) | 2026-02-16 |
| `src/gkx/data/etg_reference.csv` | added in `7977bd0d7`, re-digitized in `5053bfe7a`; docstring at the time: "digitized from the GX paper"; no figure or page named | k_y in 1/rho_e as digitized | unknown | 2026-02-16, 2026-02-21 |
| `src/gkx/data/kbm_reference.csv` | GX's shipped output `benchmarks/linear/KBM/kbm_miller_correct.out.nc` at GX commit `ef71ae6c` (2024-01-11): mean of `omega_kxkyt` over the second half of the run, as GX's `check.py` takes it; equal to 5e-9. Circular Miller, kinetic electrons, beta = 0.015 (the input `examples/06_electromagnetic/case_full.toml` follows). Added in `7977bd0d7` | GX units (v_t = sqrt(T/m), a) | MIT (GX) | 2026-02-16 |
| `src/gkx/data/finite_wavelength_coulomb{,_18}.{json,npz}` | generated by GKX (`gkx_finite_wavelength_coulomb_coefficients`), equations 3.47-3.50 of the cited collision paper | GKX | MIT | before 2026-11-12 |
| `src/gkx/data/common_input.toml` | symlink to `examples/common_input.toml` | GKX deck | MIT | n/a |
| `tests/support/data/advanced_collision_six_moment.{json,npy}` | generated by GKX, commit `b54b94e85` (pull request #464) | GKX | MIT | 2026-11-12 |
| `tests/support/data/stellarator_equilibria/*` | small equilibria of a QA configuration for the VMEC, DESC and GVEC readers; origin not recorded here | each code's own | unknown | not recorded |

sha256 of the CSV files: adiabatic `58a2a0fb...`, kinetic `a1b54080...`, ETG `d6c15e1a...`,
KBM `69844003...`.

## Literature constants

`tests/support/literature.py` holds published scalars. Each carries its citation (paper, table or equation, page) and
was read from the page image of the paper's PDF. Nothing in it comes from a figure.
