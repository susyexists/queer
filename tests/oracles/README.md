# Generator test oracles

The Python files here are verbatim copies of the Generator's PythTB engine
sources. QUEER ports several of their functions; each port is tested against the
original function on randomized and structured inputs. The files are reference
data for those tests: they contain no tests, pytest never collects them, Ruff and
mypy skip them, and they are not part of the installed package.

| File | Generator source | SHA-256 |
|---|---|---|
| `generator_pythtb_core.py` | `generator-backend/engines/pythtb_core.py` | `0828d14e1a5809ed72242f74162afa90abc2ad0bc84d246ae3e137c8b50abc50` |
| `generator_pythtb_images.py` | `generator-backend/engines/pythtb_images.py` | `305a0a7428e67bef0ff267087d01f885628c2d12e851f8e6254b69d3ae6ee4e8` |
| `generator_pythtb_occupation.py` | `generator-backend/engines/pythtb_occupation.py` | `f2e72384d4fa865a6247c32684f128c09f74357d18e120a386742feef27c01a8` |
| `generator_pythtb_qgeom.py` | `generator-backend/engines/pythtb_qgeom.py` | `4fb51a38691931f2b687d731619a21ae2caa094b1dd4681d1d97073041f23ee3` |

- **Source.** `generator_pythtb_core.py` and `generator_pythtb_images.py`: copied on
  2026-12-20 from generator-backend branch `feat/atom-placed-images`, which places the
  images of the long hops by the atoms and moves those rules into the images module, on
  top of core `5a69b834…`. `generator_pythtb_occupation.py` and that core: copied
  on 2026-12-02 from generator-backend branch `fix/small-gap-warning-per-step`, whose
  small-gap note names only what the step computes, on top of core `b3d03bd6…` (copied
  on 2026-12-01 from generator-backend branch `fix/geometry-occupation-lz-hall`, which
  fills the model from the DFT run's electron count, refines its gaps and Wilson loops
  and moves those rules into the occupation module, on top of core `1f6a6301…` (`main`,
  a one-line import change) and core `f2a8330f…` (copied on 2026-11-08 from
  branch `feat/round13-backend` at commit `dc9b3d0`, which draws a path the user chose
  and the reference band run's own k-path labels (`display_labels`) on top of core
  `497beb4c…` (copied on 2026-10-19 from branch `feat/queer-r2` at commit `b49118b`,
  which records the driver's numeric
  environment (`provenance.numeric_environment`, QUEER's record field for field) on
  top of core `0efcc4b3…` (`c59f3b68cbc40a6eee8634de894bbe0593bfea8a`, rebased as
  `8b48e93`: edge crossings as a weighted spectral flow of half-ribbon weight across the bulk gap,
  certified only where the bulk k mesh resolves the gap and checked against the bulk
  Chern number, never from absence, with a hopping resolved only from 8 points per
  period; core `f4a73779…` at `f236e92` also certified an empty gap on a bulk Chern
  number of 0 and resolved a hopping from 2 points per period; core `d75fb8fc…` at `184d1d2` took the sampled bulk gap and trusted
  its Chern number on the Berry-phase step alone, core `dbdf34d1…` at `56b1254` took
  the gap from the ribbon's own bulk-like levels, core `93167386…` at `d055065`
  counted by rank continuity, core `56fda912…` from `dcdc104` through `c1c973b` on
  `main` by nearest energy)))). `generator_pythtb_qgeom.py`:
  copied on 2026-10-15 from `origin/main` at commit
  `a2168e9b6d8b050418f7a860f7b74687088063a5`, unchanged through `c59f3b6`. The
  Generator's commit `62e4f9b` (2026-10-28) later deleted the unused `kcart` and
  `B_G_S` from it (`20586ac3…`). The copy keeps them, because
  `tests/numerical/test_qgeom_ports.py` checks QUEER's port against `kcart`, and the
  comparator accepts both kernels (`QGEOM_KERNELS`).
- **License.** The owner of the Generator publishes these files under the MIT
  License, the terms of QUEER's own `LICENSE`, for use as test oracles.
- **Loading.** `tests/conftest.py` imports each file by path with
  `importlib.util.spec_from_file_location`. At module level they import only the
  standard library, NumPy and (the core) the occupation and images copies, which the
  loader names `_pythtb_occupation` and `_pythtb_images` while the core loads. PythTB,
  SciPy and matplotlib are imported inside the driver functions, which the tests never
  call, so PythTB need not be installed.
- **Updating.** Replace a file only with a verbatim copy from a recorded Generator
  commit, then update the table and the source line above.
  `tests/unit/test_generator_oracles.py` checks every hash against this table.
