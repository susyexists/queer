# Generator PythTB driver goldens

Each directory holds the Generator PythTB driver's results on one analytic case
of `tests/numerical/generator_golden_cases.py`: its `pythtb_results.json` and the
`Out/*.json` data files the parity comparator reads. The inputs are not stored;
the case module rebuilds them byte for byte, so their SHA-256 digests equal the
ones each document records in `provenance.inputs`.

| Case | Step | Model | What it pins |
|---|---|---|---|
| `haldane_bands` | `PYTHTB_BANDS` | Haldane, E_F = 0.8 eV (a metal) | bands, DOS and PDOS, Fermi-surface contours |
| `haldane_topology` | `PYTHTB_TOPOLOGY` | Haldane, E_F = 0 | Wilson loops, Chern number |
| `haldane_berry` | `PYTHTB_BERRY` | Haldane, E_F = 0 (bands mode) | curvature and metric maps, Kubo Chern number, quantum weight, path curvature |
| `haldane_berry_fermi` | `PYTHTB_BERRY` | Haldane, E_F = 0.8 eV (fermi mode) | Fermi-sea curvature and its integral |
| `haldane_slab` | `PYTHTB_SLAB` | Haldane ribbon, E_F = 0 | ragged levels, edge and half-ribbon weights, the bulk check (gap, mesh, Chern number, how far the gap's edges and the closest band pair can lie beyond the samples), edge crossings (weighted flow: status, checks, flows across the bulk gap) |
| `kane_mele_topology` | `PYTHTB_TOPOLOGY` | Kane-Mele with Rashba coupling | Kramers check, Z2 |
| `qgeom_full_metal` | `PYTHTB_QGEOM` | generic three-band layer, E_F = -0.35 eV (a metal), `_tb.dat`, `.eig` | the full position level, converged and confirmed integration with the gap rule capped, response curves, path data, dipole sources, the skipped `.eig` check |
| `qgeom_full_insulator` | `PYTHTB_QGEOM` | the same layer, E_F = 0.55 eV (an insulator), `_tb.dat`, Omega_I | the occupied manifold (C, K_in, K_diag, K_upper_loose), mu_CNP inside the gap, both levels |
| `qgeom_diagonal_budget` | `PYTHTB_QGEOM` | the same layer without `_tb.dat`, `.eig` | the diagonal level with its warning, an integration stopped on its vertex budget |
| `qgeom_position_unavailable` | `PYTHTB_QGEOM` | the same layer, `position_operator = full` without `_tb.dat` | the failure document `pythtb_position_unavailable` |
| `displaced_berry` | `PYTHTB_BERRY` | the same layer, E_F = 0.55 eV, its atoms up to 0.21 Å off its functions | images and orbitals placed by the atoms: curvature on a map and a path, and its integral |
| `displaced_qgeom` | `PYTHTB_QGEOM` | the same displaced layer, E_F = -0.35 eV, `_tb.dat` | the same placement in the diagonal level, the full level and the check of r_ii(0) against the functions' centres |

- **Producer.** The vendored driver `tests/oracles/generator_pythtb_core.py` with its
  occupation, images and quantum-geometry modules, PythTB 2.0.2, SciPy and Matplotlib,
  run by `scripts/validation/generate_generator_goldens.py` exactly as the Generator
  runs it. The provenance host name is replaced by `golden`. Every document names the
  cores it came from. The Haldane and Kane-Mele functions sit on their atoms and the
  `qgeom_*` cases ask for the table as written, so their numbers are those of the cores
  before the images went by the atoms. `Out/qgeom_vertices.json` is the golden script's
  record of the kernel's final vertex count and the SHA-256 of its sorted vertex keys
  (the driver itself records only counts).
- **Use.** `tests/numerical/test_generator_goldens.py` runs QUEER on every case and
  requires `queer.compat.generator.parity.compare` to pass against these documents
  with every input digest equal (for the `qgeom_*` cases also the vertex sets, the
  only documented difference being the `.eig` check the driver skips).
- **Updating.** Regenerate them only after the vendored driver or a case changes,
  with the script above, and review the comparator's report on the new files.
