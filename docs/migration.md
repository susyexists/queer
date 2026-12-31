# Migration notes

## QUEER 1.13.0: Python 3.13 only, faster small solves

- QUEER installs on Python 3.13 and on no other version: `requires-python` is `==3.13.*`. 1.12.1 is the
  last release for Python 3.11, 3.12 and 3.14.
- Results are those of 1.12.1. A calculation of many small solves, such as `chern_cells` on a model of a
  few bands, no longer searches the mapped libraries at each of them to limit their threads
  (`queer.execution.native_thread_limit`). On a two-band model that search was about 80 % of the time.

## QUEER 1.12.1: Z2 beside a small gap

- The Z2 of `QUEER_TOPOLOGY` came from Wilson loops in every earlier release. Beside a gap of a few meV
  it could be wrong with `z2_ambiguous` false, on a plane whose Chern number was rightly 0: check an
  earlier Z2 there. It now comes from `queer.observables.topology.chern_cells` with `z2=True`.
- `planes[].z2` and `z2_ambiguous` are the cells'. `wilson_loops` gains `z2` beside its `z2_ambiguous`:
  what the loops give. `z2_crossings` stays the loops' count, so its parity can differ from `z2`.
- `z2_ambiguous` is false where the loops alone left a Z2 open and the cells tell it, and true where
  none exists: the plane has a Chern number or no Kramers pairs (a Z2 forced on without time reversal).
- `chern_cells` gains `z2`, `line_points` and `kramers_split`. The warning `wilson_flow_unresolved` also
  says when the Wannier-centre flow misses the plane's Z2. The parity comparator documents the
  difference to a run whose Z2 comes from loops.

## QUEER 1.12.0: a field added to a layer's finished model, as an alternative

- `QUEER_WANNIER_PHOTOCURRENT` takes the four parameters of 1.10.0 again:
  `photocurrent_film_field_mV_A`, `photocurrent_field_range_mV_A`, `photocurrent_field_step_mV_A` and
  `photocurrent_field_level_meV`. They add a field to the model of a DFT run without one. The default
  stays a model whose own run had the field, and a model that has one is refused a second.
- The `photocurrent` block gains `film_field_mV_A` and `field_source` (`added`, `dft_run` or null), and
  with a sweep `field_sweep`. The approximation text says when a field was added.
- Against 1.10.0: `Out/photocurrent_bands.json` keeps the form of 1.11.0, and the bands of every field
  are in `Out/photocurrent_field_bands.json`, from K through Gamma to -K. The curvature beyond a
  transition is in `Out/photocurrent_field_berry.npz`. `transitions` gains `closing_mV_A`. Fields that
  have not settled on the sweep's mesh run on the finer one too, and each lists its `mesh`. With
  `occupation` `fermi` the step's gaps are those in the added field.
- The Chern number of a layer comes from the new `queer.observables.topology.chern_cells`. In 1.10.0
  and 1.11.0 it came from Wilson loops with a fixed number of points, and next to a gap closing (a gap
  of a few meV) it could be wrong and still be reported as converged. `integral_over_2pi` of the
  curvature map tells: it was right.
- `QUEER_TOPOLOGY` and `QUEER_BERRY` had the same fault in every release so far, and take their Chern
  number from `chern_cells` too. Check an earlier result where the smallest direct gap
  (`isolation_meV`) is a few meV. `planes[].chern` and `converged` are now the cells'; `chern_raw` and
  the new `wilson_loops` hold what the loops give, and `chern_cells` how far the cells went. A plane
  whose loops never settled now has a Chern number, and its Z2 is ambiguous. `berry.chern_wilson` and
  `chern_wilson_raw` are the cells'. New warning `wilson_flow_unresolved`: the Wannier-centre flow
  misses curvature beside a small gap. The parity comparator documents the difference to a run that
  has loops alone, and compares BERRY's `chern_wilson`, which it did not.
- Otherwise the results of a step without these parameters are unchanged.

## QUEER 1.11.0: a layer's electric field comes with its model

- `QUEER_WANNIER_PHOTOCURRENT` no longer adds an electric field to a model. The parameters
  `photocurrent_film_field_mV_A`, `photocurrent_field_range_mV_A`, `photocurrent_field_step_mV_A`
  and `photocurrent_field_level_meV` are gone and are refused as unknown. A layer in a field is the
  Wannier model of a DFT run in that field: run the step once per field's model.
- New parameter `dft_field_eV_A`: the field of the model's own DFT run along the layer's normal. The
  step reports it and excludes the operations that turn the layer over; no level changes.
- In the `photocurrent` block `dft_field_eV_A` replaces `film_field_mV_A`, and `topology` (the gaps,
  the Chern number and, where it is not zero, the Berry curvature of the given model) replaces
  `field_sweep`. `Out/photocurrent_bands.json` holds the model's own bands, one list per band, for
  every layer. `Out/photocurrent_field.json`, `.npz` and their figures are no longer written, and
  the warning codes `photocurrent_sweep_incomplete`, `photocurrent_sweep_unconverged` and
  `photocurrent_level_unused` are gone.
- The results of a model without an added field are unchanged.

## QUEER 1.10.0: the photocurrents of a layer against field, gap and spin

- `QUEER_WANNIER_PHOTOCURRENT` for a layer also writes the direct gap over the zone and, with a
  field inside it, the bands without and with the field. Four new parameters, off by default, add
  a field sweep with the spectra, gap and Chern number at each field and the Berry curvature beyond
  a transition (`photocurrent_field_range_mV_A`, `photocurrent_field_step_mV_A`), at a held Fermi
  level when asked (`photocurrent_field_level_meV`), and the spin of the states at one energy
  (`photocurrent_spin_energy_eV`)
  ([generator_services.md](generator_services.md)).
- `photocurrent_use_symmetry` (default off) computes one k-point per orbit of the model's magnetic
  group from the second mesh on. `photocurrent_map_transitions` `edges` limits the maps to the
  lines between the band edges. The spectra without these parameters are unchanged.
- `integration.levels` of the step gain `computed_points`, and `photocurrent.symmetry` gains
  `reduced`. New warning codes `photocurrent_symmetry_unused`, `photocurrent_sweep_incomplete`,
  `photocurrent_sweep_unconverged`, `photocurrent_level_unused` and `photocurrent_spin_skipped`.
- `photocurrent` gains `kmap_band_pairs`. New in `queer.physics.tensor_symmetry`: `mesh_images`,
  `mesh_orbits` and `component_image`.

## QUEER 1.9.0: shift and injection photocurrents, Fermi arcs beside the Weyl nodes

**Normal and magnetic photocurrents in one pass.**

- New `queer.observables.photocurrent`, also a registered workflow: the shift current, the
  magnetic shift current (circular light, time-odd), the circular injection current and the
  magnetic injection current (linear light, time-odd) from one pass over the k-points. Its
  `shift_current` and `cpge` without the antiresonant line are those of `shift_current` and
  `cpge`. It adds `degeneracy_tol="auto"`, binned accumulation, the half-mesh estimate of
  every tensor, sheet values for films and per-k-point maps.
- New `queer.physics.tensor_symmetry`: the components a magnetic point group allows each
  tensor, and how far a computed one lies outside them. New
  `queer.physics.model_symmetry.magnetic_operations`: the group `symmetrize` would average
  over, without averaging.
- New `queer.models.transforms`: `time_reversal_matrix` and `time_reversed`, a model's exact
  time reverse.
- New Generator step `QUEER_WANNIER_PHOTOCURRENT`: the four photocurrents of a Wannier model on
  nested meshes refined until they settle, with sheet values, a field inside the film and
  k-resolved maps for layers, and the components the magnetic group of the run's own levels
  allows ([generator_services.md](generator_services.md)).
- `QUEER_WANNIER_AHC` run with the position matrices now says so in the `approximation` of
  `queer_results.json`; it named the diagonal approximation there, while `model.approximation`
  was right. Its numbers are unchanged.
- With `scissors`, a degenerate block keeps its whole velocity matrix; only its diagonal was
  kept. `cpge`, `shg`, `pockels` and `second_order_static` with scissors therefore change where
  degenerate bands carry transitions (the Kramers pairs of a PT-symmetric antiferromagnet, for
  example), as does `optical_conductivity` for degenerate bands at the chemical potential. Each
  is now the same in any basis of the block.
- `derivatives(..., position_moments=False)` and `WannierModel.derivatives` skip the second
  position moments, which no kernel reads; `shift_current` also computes the first derivatives
  once per k-point. Its numbers are unchanged.

**Fermi arcs beside the Weyl nodes.**

- `QUEER_WEYL` gains `weyl_arc_surface` (Miller indices of the model's own reciprocal basis; off
  when unset), `weyl_arc_energy_eV`, `weyl_arc_mesh` and `weyl_arc_eta_meV`. With a surface it
  writes `Out/weyl_arcs.json`, `Out/weyl_arcs.png` and the `weyl.arcs` block after the search; the
  nodes and everything else are unchanged, and nothing changes without the parameter.
- New `queer.physics.surface_cell` (`surface_basis`, `surface_translations`, `surface_kpoints`,
  `rehome`, `cleave_fraction`) and `queer.observables.arcs` (`surface_cell`, `surface_spectra`,
  `principal_blocks`, `project_nodes`). New warning code `weyl_arcs_skipped`.

## QUEER 1.8.12: Weyl models that keep their run's symmetries, band lines through the nodes

**A model that keeps its run's symmetries exactly.**

- `QUEER_WEYL` gains `symmetrize_model` (default off). It averages the hop table over the
  operations the Wannier run's own levels keep, each acting through a representation fitted to
  the model, so that a node a symmetry pins stays where the symmetry puts it. The `weyl` results
  are unchanged when it is off.
- New `queer.physics.model_symmetry`: `space_operations`, `fit_blocks`, `average`,
  `exact_representation`, `multiplication`, `symmetric_positions`, `symmetrize` and their helpers.
- New warning code `model_not_symmetrized`.

**Band lines through the Weyl nodes.**

- `Out/weyl_nodes.json` of `QUEER_WEYL` gains `cuts`: for one node of each family (orbit of counted
  nodes; per pair the 8 whose mean energy is nearest E_F) the bands N-1..N+2 along kx, ky and kz,
  `energies_eV[band][point]` against E_F at `offsets_invA` from the node. A line spans twice the
  node's `nearest_node_invA`, within 0.01-0.1 1/A, and its middle sample sits on the node. The
  lines are solved on the search's own workers after it ends; nothing else in the file changes.

## QUEER 1.8.11: Hall meshes refined where the error is

- `QUEER_WANNIER_AHC` splits the cells of each mesh that hold the largest errors, by the new
  `queer.observables.hall_refinement.refined_hall`. The meshes, the tolerances and the energies
  that decide are the ones it had; a mesh now costs up to as many points as the next one, and
  fewer meshes are needed. `ahc_local_refinement` `false` gives the uniform meshes of 1.8.9
  and 1.8.10.
- `converged` also asks for an estimated error below the tolerance. Until now two uniform meshes
  that agreed were enough, and both could miss a narrow curvature peak between their points: a
  gapped layer of conductance 1 e^2/h with a 4 meV gap could end `converged` at 0.6.
- The `ahc` block gains `error_estimate`, and the levels of `integration` gain `error_estimate`,
  `refined_cells` and `refinement_depth`; `points` counts the points of the splits too.
- A film whose middle sits half-way up the cell no longer stops with `queer_position_mismatch`:
  the positions of `wannier90_tb.dat` are held to the centres along the periodic directions only.
  Across the film Wannier90 leaves them undefined there, and the Hall conductivity never reads them.
- `queer.physics.hall.table_bands` returns the band velocities with the energies and curvatures.

## QUEER 1.8.10: hop images by the atoms, Landau-Zener readouts per band

**Every Wannier step gives other numbers between the k-points of its run.** The default
`ws_correction: auto` now places the supercell images of the long hops by the atoms (the
new option `atoms`). It used to follow wannier90, which measures from each function's own
centre ([Images of the long hops](generator_services.md#images-of-the-long-hops)).

- On the run's own k-points nothing changes. Between them the model keeps the crystal's
  symmetry and no longer depends on how the orbital axes were drawn. That is the reason for
  the change. It does not stand in for a denser k-mesh: against DFT bands between the mesh
  points, five of seven stored models came closer, one stayed and one went 9 % farther.
- `QUEER_WANNIER_AHC` is the exception: its `auto` stays wannier90's own rule, so that its values
  remain postw90's.
- A saved workflow or preset that names `auto` changes too. The mode an earlier run recorded
  in `model.ws_correction.mode` gives its numbers back: `recompute`, `file` or `off`.
- Compare like with like: wannier90, postw90 and WannierBerri use the functions' centres
  (`recompute`, or `file` with a staged `_wsvec.dat`), WannierTools no images (`off`).
  `QUEER_WEYL` moves its nodes by the same few meV.
- Orbitals sit where the images are counted from, so without position matrices the Berry
  curvature and the quantum metric change as well.
- `model.ws_correction` counts the functions on atoms. `validation` gains `symmetry`, how
  far the model breaks the run's own symmetries between its k-points, and
  `image_placement`. `ws_no_atoms`, `ws_image_placement_shift` and `model_breaks_symmetry`
  are new warnings.
- The parity comparator judges `ws_correction` by the mode a run used. A reference whose
  `auto` meant `recompute` needs a candidate run with `recompute`.
- In the library, `interpolation="sites"` is the same rule for `WannierModel.from_directory`,
  workflow configurations and finite-field family manifests, which accept `win` files and
  an `interpolation` key. `queer.io.wannier.site_positions` assigns functions to atoms. The
  library's own defaults stay.

`QUEER_LZ_HALL` feels the images most, because it reads the curvature of one small avoided
crossing. In a threefold film driven along a mirror line, and against each order's largest
value in the sweep, the DC current and the second harmonic were up to a third off, weaker
even harmonics up to 44 % and odd ones up to 4 %. The step keeps its settings, writes one
more file and has one new setting and one new option:

- `Out/lz_hall_readouts.json` stores the Berry readout of band c, of band v and their
  difference from the one preparation. It is listed after the earlier outputs. The band
  the preset does not read costs one more field scan and harmonic projection.
- `hall_metric_dipole` (default false) adds the metric-dipole readout of the same
  tunnelled population: its total, the quantum-metric-dipole term and the additional
  interband contribution, for c, v and their difference. It about doubles the line
  preparation, adds four passes, and is refused with `hall_preset: physical`.
  `lz_metric_dipole_not_perturbative` warns when the field admixes the pair partner or
  another band beyond first order, `lz_metric_dipole_cancels` when the field lines
  cancel and the stored readout is a null result.
- `hall_preset` accepts `physical_eq8`: the electron's conventions on the populations
  of Eqs. 7, 8, 10 and 11.
- The step reads the hops from `wannier90_tb.dat` when it is staged beside `_hr.dat`
  (`model.hopping_file`), which keeps the digits `_hr.dat` rounds away.
- `conventions` in `Out/lz_hall.json` keeps its three texts (`Ec` names the branch-point
  exponent for `physical`) and gains `charge_sign`, `prefactor`, `figure_scale`,
  `spin_degeneracy`, `kubo_factor`, `berry_band`, `metric`, `ec_method`, `drift`,
  `transverse_axis`, `berry_curvature`, `dc`, `electron_relation` and `readouts`. The
  result block gains `readouts_file` and `metric_dipole`.
- `valleys[].flags` now holds the flags of the valley's lines, layout and field scans.
  It was always empty: the step read a key the calculator does not write.
- `hall_preset: physical` no longer ends in an internal error on its first line with a
  crossing: each line's `Ec_V_m` is its branch-point exponent.
- A `hall_field_max_V_m` at which no k-point tunnels gives a zero response and the warning
  `lz_no_tunnelling`. It was a `queer_bad_params` error, so the far-from-critical members of
  a field sweep ended failed.
- A model or setting the response has no formulation for is `queer_bad_params` (it was
  `queer_numerical_error`, or an internal error when found before the lines).
- `queer.finite_field`: `J`, `hall` and `harmonics` take `readout=` and `band=`;
  `conventions.metric_dipole` and `quadrature.dk_induced` are new options. Default
  calls are unchanged. Preparation caches of earlier versions are not reused, as after
  any change of the engine's sources.


## QUEER 1.8.9: the anomalous Hall conductivity of a Wannier model as a Generator step

- `QUEER_WANNIER_AHC` (new, QUEER only) integrates `ahc` on the model of a WANNIER run over
  energies around E_F, on meshes refined until the result settles, with the position matrices
  of `wannier90_tb.dat` when they are staged and the hops placed by Wannier90's own rule, so
  that its values are those of postw90 on the same mesh. It adds the settings `ahc_energy_range_eV`,
  `ahc_energy_step_meV`, `ahc_temperature_K`, `ahc_mesh_spacing_invA`, `ahc_max_refinements`
  and the `ahc_tolerance_*` keys, the result blocks `ahc` and `integration`, and the warnings
  `ahc_unconverged` and `ahc_without_spin_orbit`. No existing step changes.
- A run that did not settle ends `ok` with `ahc.status` `not_converged`: read the status
  before using the value.

## QUEER 1.8.8: the anomalous Hall conductivity in batches of k-points

- `WannierModel.from_directory` accepts the positions of a Wannier90 `_tb.dat` as they are
  written: it takes the Hermitian part of their Fourier sum, as postw90 does. Every such
  file used to load and then stop at the first k-point with `Non-Hermitian Hamiltonian`.
  Positions that were already Hermitian keep their values.
- `ahc` with the direct or Kubo engine sums Wannier and OpenMX models in batches of k-points,
  and so do `QUEER_AHC` and the direct and Kubo engines of `QUEER_CHERN_NUMBER`. Values agree
  with the point-by-point evaluation to rounding, no longer to the last bit, and a mesh no
  longer keeps one tensor per k-point in memory. A subclass that replaces an operator method
  (`hamiltonian`, `overlap`, `position`, `derivatives`, `eigenstates`), and a model whose
  operators are not Hermitian, are still evaluated point by point.
- Every observable that maps k-points over processes hands them out in chunks instead of
  one by one. Values and their order are unchanged.
- `read_tb` and `read_wsvec` read plainly written records at once. Any other record, and
  every error message, still comes from the line-by-line reader. A wrong image line of a
  `_wsvec.dat` is now named by its own line number, not by that of its record's first image.

## QUEER 1.8.7 Weyl search: the same nodes, sooner

`QUEER_WEYL` and `weyl_points` keep their settings, defaults and results. A model of 270
Wannier functions searched in 17 band pairs on 64 cores took 75 minutes instead of 454.

- The search reads the table once per batch of k-points. Each worker sums its own range
  of matrix elements for the whole batch, then diagonalises its range of the points; it
  used to read the whole table for its few points. A table that fits in a core's cache is
  still split by points.
- Every mesh is summed one axis after the other and scanned once for all band pairs. The
  band selection's mesh is the first pair's scan.
- The charge of a node always comes from all of bands 1..N. A surface finer than 12 cells
  per edge used to take a block of the top occupied bands, checked for separation on the
  surface only, when a large model's states did not fit in 512 MB.
- `queer.observables.nodes.node_table(model, execution)` opens the workers and meshes that
  several `weyl_points` and `pairs_near_fermi` calls can share through their new `table`
  argument.
- `queer.physics.nodes` loses `pair_scan`, `linearize_points` and `bloch_derivatives`
  (`queer.physics.packed` replaces them), and `linearize` takes the pair's energies and
  projected velocity.
- The run log has one `evaluations` line per pair: the time, calls and k-points of each
  kind of evaluation.

## QUEER 1.8.6 Weyl range from a gapped model's band edges

`QUEER_WEYL` keeps its settings; two defaults change. A run with no pair named may
search other pairs than before.

- `weyl_fermi_range_eV` defaults to 0.5 eV (it was 0.2) and `weyl_max_pairs` to 32 (it
  was 8): published Weyl points lie up to about 0.4 eV from the Fermi level, and a large
  model has more than eight pairs in that range. A run that sets them is unchanged.
- `time_budget_s` is shared nearest pair first: a pair may use half of what is left and
  never less than an equal share (the split was equal). Far pairs are the ones cut short.

- When `nelect` and the staged `.eig` give the charge-neutral filling and the model is
  gapped there, `weyl_fermi_range_eV` runs from the valence top minus the range to the
  conduction bottom plus it, instead of E_F +- range. A metal, or a model without a
  verified count, keeps E_F. `occupation` records `anchor`, `window_eV`, `band_edges` and
  `charge_neutral_eV`; `fermi_outside_model_gap` warns when E_F lies outside the gap.
- `charge_neutral` is the level at the electron count (it was the first searched
  pair's), and every node's `energy_cnp_eV` is against it.
- `pairs_near_fermi` takes `occupied_bands` for this anchor. `weyl_points` adds
  `near_operations` and `symmetry_breaking_eV`, and each node gains
  `position_sensitivity_invA`, `nearest_node_invA` and `position_unsettled`;
  `weyl_near_symmetry` warns for a pair with unsettled nodes. Status rules are unchanged.
- A touching point with a flat direction (a velocity under a thousandth of the stiffest) is
  tested for a line first: a quarter of a coarse mesh step along that direction, with moves
  only across it, the gap must stay under what that same threshold calls flat. Points of one
  line are then `nodal_line` whatever their spacing, where some read `unresolved` before, and
  a line a fit gaps by micro-eV is a line, not a row of Weyl points.
- `queer.io.wannier.write_hr` writes a table as a plain `_hr.dat` with every degeneracy 1.
  Written from a model loaded with the Wigner-Seitz correction, it lets WannierTools or
  Z2Pack diagonalise the Hamiltonian QUEER searched.

## QUEER 1.8.5 Landau-Zener defaults follow HHH's published figures

`QUEER_LZ_HALL` keeps its settings; four defaults change, and a run that sets them
explicitly is unchanged.

- `relaxation_T2_ps` defaults to 0, an infinite T2 (it was 2 ps). The published maps
  (Fig. 5c, Ext. Data Fig. 7a) need T2 = infinity, although the text prints 2 ps.
- `hall_preset` defaults to `paper_figures`, the published figures' 1/(4 pi) scale
  (it was `paper`). Every amplitude in A/m is 1/(4 pi) of the earlier default's.
- `quadrature_du` defaults to 0.15 (it was 0.3). With two crossings per line and no
  dephasing, 0.3 leaves 1-5 % in the high harmonics; 0.15 is converged.
- `hall_field_points` defaults to 301 (it was 41), so the drive grid resolves the
  high-harmonic fringes.
- The drive range keeps its automatic default. A figure that compares several models
  on one axis sets `hall_field_max_V_m` for all of them.

## QUEER 1.8.4 Landau-Zener default drive held inside the windows; Weyl Fermi range on by default

`QUEER_LZ_HALL` keeps its settings; a default drive may be lower than before.
`QUEER_WEYL` searches the band pairs near E_F unless told otherwise.

- With no `hall_field_max_V_m`, the drive is lowered until every valley's window
  holds the injected population to 1e-2, and the valleys are laid out again at that
  drive. The record's drive source is then `relaxation_window`. A drive the windows
  already held is unchanged.
- A run whose windows leave more than 1e-2 outside (a drive set by hand, or a zone
  too small to lower into) warns `lz_window_not_converged` with the weight left out.
- `QUEER_WEYL`: `weyl_fermi_range_eV` defaults to 0.2 eV (it was unset), so a run with
  no pair named searches every pair within that range of E_F and keeps the nodes inside
  it; 0 turns the range off. When no pair lies inside the range (a gapped model), the
  pair at the charge-neutral filling is searched as before, and `occupation` records
  `pairs_in_fermi_range: 0`. `weyl_points` itself is unchanged.

## QUEER 1.8.3 Weyl band pairs from a Fermi range, mesh refined until converged

`weyl_points` and `QUEER_WEYL` keep their settings and defaults; three settings are new.

- `weyl_fermi_range_eV` (unset by default) searches every band pair whose two bands both
  come within the range of E_F on the scan mesh, the pair the Fermi level cuts first, at most
  `weyl_max_pairs` (8); the nodes kept lie within the range unless
  `weyl_energy_window_eV` is set. `occupied_bands` still names one pair and wins.
  Unset or 0, the pair is the one at the charge-neutral filling, as before.
- The block gains `pairs` (one summary per pair searched); `n_nodes`, `counts` and
  `net_chirality` sum over them, and `band_pair` is the first pair. Each node of
  `Out/weyl_nodes.json` carries its `band_pair`; `index` and `orbit` are unique across
  pairs.
- When the offset pass finds a node the primary mesh missed, the scan repeats on a mesh
  halved up to `mesh_refinements` (`weyl_mesh_refinements`, default 2) times. The search
  is `complete` when the last pass adds no node, where 1.8.2 reported `incomplete` as
  soon as the offset pass added one. `mesh_levels` and `mesh_converged` record it.
  A finer mesh that finds no fewer new points than the pass before ends the refinement:
  touching points that are not isolated do not converge, and their symmetry images are
  not searched.
- `pairs_near_fermi(model, fermi_range=...)` is public in `queer.observables`.

## QUEER 1.8.2 Landau-Zener valleys and windows from the model

`QUEER_LZ_HALL` keeps its settings; its automatic layout changes, so results change.

- Each valley is resolved on a grid of its own after the zone scan, so a valley
  narrower than a scan step is centred on itself and not on a grid point.
- A valley's window grows along the field to where the population injected at a
  crossing has decayed to 1e-2 at the strongest drive (the relaxation length
  e E_max T1 / hbar), up to the zone's cap and short of the next valley on its lines.
  The curvature crossed after tunnelling was cut at the valley's edge before.
- Each valley records `relaxation_length_invA`, `window_tail_weight` (the weight left
  outside the window) and `window_limit` (`relaxation`, `zone`, `next_valley` or
  `valley`).
- A valley set by hand (`lz_origin_frac`, `lz_window_invA`) is unchanged.

## QUEER 1.8.1 Weyl points of nearly degenerate band pairs

`weyl_points` and `QUEER_WEYL` keep their settings; results gain fields.

- A spent time budget no longer discards found nodes: once touching points are known the
  remaining stages are skipped and named in `skipped_stages`. The step writes
  `Out/weyl_nodes_checkpoint.json` before any chirality.
- The flux surface is the cube in the node's own metric and halves until its half-size
  copy agrees, so flat cones and close neighbours resolve. `chirality_source` says
  `flux`, `local_model` (sign det J, where no flux was had) or `none`.
- A lattice operation must also hold within a tenth of the pair's median splitting
  (`sym_tol_used_eV`).
- An `energy_window` search is not asked for a zero chirality sum (`net_chirality_scope`).
- Avoided minima are listed once each; the search reuses one worker pool, which makes the
  refinement and the flux of a large model many times faster.

## QUEER 1.8.0 Weyl points of a Wannier model

New, nothing else changes:

- **`queer.observables.nodes.weyl_points`** finds the nodes of the band pair (N, N+1) of a
  3D model. It scans the gap with cone-aware subdivision and an offset pass, refines with
  two-band Gauss-Newton steps, completes orbits under the lattice operations the spectrum
  keeps, and gives each node an integer chirality from the FHS Berry flux through a cube
  (sign: H = +k.sigma has +1), a class and a type. `status` is `complete` only with zero
  net chirality, closed orbits and nothing new on the offset mesh.
- **`QUEER_WEYL`**, a QUEER-only Generator step on the Wannier steps' model, with the
  `weyl_*` settings. Its filling is `occupied_bands` or the charge-neutral count from
  `nelect` and the `.eig`; it writes the `weyl` block, `Out/weyl_nodes.json` and
  `Out/weyl_nodes_bz.png`.
- `queer_time_budget` joins `ERROR_CODES`.
- `find_nodes` and `chirality` keep their behaviour.

## QUEER 1.7.2 The small-gap note names what the step computes

The `small_gap` warning (an isolated set whose refined gap is under 5 meV) now names
only what the step computes from that set: BERRY keeps both the Wilson loop and the
Kubo mesh, TOPOLOGY names the Wilson loop, and QUEER_LZ_HALL states the gap alone. The
code and the message's opening words are unchanged. The vendored driver core is
`5a69b834…`, which moved the same note into its occupation module; QGEOM parity accepts
it, since its quantum-geometry code is unchanged.

## QUEER 1.7.1 Generator BANDS filling and the Landau-Zener T2

Two fixes to 1.7.0's Generator steps; nothing else changes.

- **QUEER_BANDS** now classifies its gap through the same rules as the other Wannier
  steps: the filling from the electron count (with `nelect` and the staged `.eig`) and
  the refined band edges. 1.7.0's BANDS kept the E_F rule and the sampled gap, so on a
  WANNIER job whose E_F lies in a band it read a metal, and its `electronic` block
  disagreed with the driver's.
- **QUEER_LZ_HALL** reads `relaxation_T2_ps = 0` as an infinite T2 (no pure dephasing,
  the published figures' setting). 1.7.0 turned that 0 into the 2 ps default. Lines that
  cross the gap once do not feel T2; on lines with two crossings the 1.7.0 response was
  the T2 = 2 ps one.

## QUEER 1.7.0 Generator fillings from the electron count, and the Landau-Zener Hall step

The Generator's PythTB driver moved its occupation rules into their own module
(`pythtb_occupation`, vendored with the new core `b3d03bd6…`), and
`queer.compat.generator.occupation` is their port. Every Wannier step changes in the
same way:

- **The filling.** With the new `nelect` context parameter (NELECT of the WANNIER
  job's own DFT run), the filled band count is NELECT per band (one electron for a
  spinor band, two otherwise) less the DFT bands below the model, counted from the
  staged `.eig` and the `.win`'s `exclude_bands` and `dis_win_min`. It is used when
  the model holds that many bands below the DFT gap at every clear DFT k-point and its
  gap is open, before the E_F rule; `occupation_info.electron_count` records it, and a
  warning says when E_F (a smeared or doped run's) lies in a band at that filling.
- **The gaps.** Band edges and the smallest direct gap are refined past the sampled
  mesh; two bands touch below `gap_floor_meV` (default 1 ueV) instead of the old 1 meV
  skip. `isolation_threshold_meV` is unset by default: any refined open gap isolates
  the set, with a `small_gap` warning below 5 meV.
- **Wilson loops.** `wilson_plane(refinement="adaptive")` adds loops only where the
  Berry phase jumps, so a meV gap's winding converges; TOPOLOGY uses it, an
  unresolved plane reports `chern` null, and `max_refinements` now defaults to 12.
- **BERRY** in bands mode winds the same loops and reports `chern_wilson`,
  `chern_kubo_converged` and `resolving_mesh`; the old `chern_kubo_not_integer`
  warning is replaced by `chern_kubo_unconverged`, and `fermi` mode says when one
  mesh cell carries the integral.
- **QGEOM** takes the charge-neutral filling too.

The parity comparator compares the new record and reads a driver result without
`provenance.occupation_sha256` under its earlier rule (E_F, sampled edges, doubling):
those differences are documented, not unexplained. It also accepts the Generator's
cores `1f6a6301…` and `b3d03bd6…` for QGEOM, which 1.6.2 called `not_comparable`.

`QUEER_LZ_HALL` is a new runner step with no PythTB counterpart: the Landau-Zener
Hall response (HHH, Eqs. 7-13) of a 2D Wannier model from `queer.finite_field`, with
its valleys and drive range found from the model (see the services guide).

## QUEER 1.6.2 Generator k-path labels and a chosen path

wannier90 keeps only alphanumeric k-point labels, so a model's
`wannier90_band.labelinfo.dat` reads `K2` where the DFT path it was copied from says
`K'/2` (and `K/2`). The Generator now sends that run's own labels as the
`display_labels` context parameter. A path that is not the user's carries them as
`display_labels` when each one filters to the label shown (or to nothing, a label the
.win writer replaced), and the plots draw them. The results' `tick_labels` stay the
filtered ones, which parity compares; `display_labels` is never a parity difference.

A `kpath` with `"source": "user"` (a path chosen in the Generator's wizard) is now the
plotted path even when the model has its own labelled samples, which still validate
the model against `wannier90_band.dat`.

The quantum-geometry comparator accepts the Generator's PythTB core `f2a8330f…`, which
changes nothing in quantum-geometry code. It also accepts the kernel the Generator has
staged since 2026-10-28 (`qgeom_sha256` `20586ac3…`), which only drops the unused `kcart`
and `B_G_S`. With 1.6.0 and 1.6.1 those runs were `not_comparable`; compare them again.
No values change, and the algorithm identity stays `1.6.0-histogram-rows-v1`.

## QUEER 1.6.1 Generator driver environment

The Generator's PythTB driver records `provenance.numeric_environment` from core
`497beb4c…` on, field for field as QUEER does. The quantum-geometry comparator accepts
that core, so a mesh difference between a driver reference and a QUEER candidate of
one numeric environment fails instead of being not comparable. No values change, and
the algorithm identity stays `1.6.0-histogram-rows-v1`.

1.6.1 also carries the 1.5.1 Wigner-Seitz certification, which 1.6.0 lacks: on 1.6.0,
`io.wannier_ws.recompute_wsvec` still refuses a correct image search in a supercell much
longer along one axis than the others.

## QUEER 1.6.0 Generator OpenMX and quantum-geometry runners

QUEER now also runs the Generator's PyATB steps and its quantum-geometry step:

- `QUEER_AHC` and `QUEER_CHERN_NUMBER` read the OpenMX `scf.scfout` through
  `OpenMXModel` and integrate the anomalous Hall conductivity and the Chern number
  with QUEER's own engines (direct, Kubo, FHS). `export_run` writes PyATB's layouts:
  the one-line AHC vector, the FHS table and `Out/Chern_Num/chern_number.dat`.
- `QUEER_SHIFT_CURRENT` computes the physical shift current (both spin channels of a
  collinear run, with the spin-up channel reported beside it as PyATB's legacy single
  channel) and writes PyATB's `shift_current.dat` layout.
- `QUEER_QGEOM` is a port of the Generator's quantum-geometry driver: the layer
  geometry, the triangle rules and the adaptive integrator (`physics.qgeom`,
  `observables.qgeom`), with the `_tb.dat` full position level and the `.eig` check.
  `qgeom_replay_vertices` and `qgeom_time_stop` make a run replay a reference's
  sampling. The run also writes QUEER-only comparison records: `Out/qgeom_vertices.json`
  (the mesh's vertex keys), `Out/qgeom_response_full.json` (the unrounded curves) and
  `qgeom.integration.decision_ties`.

Every Generator run records `provenance.numeric_environment`: the Python, NumPy and
SciPy versions, the machine, NumPy's SIMD targets and each BLAS library's build and
core type.

The comparator (`python -m queer generator compare`) covers the new steps:

- PyATB's AHC and Chern runs, in their Grid and refined-Grid tiers;
- the shift current, by a full independent recomputation from the scfout (it needs
  `--scfout`);
- the quantum geometry, by deterministic replay. A mesh difference fails between runs
  of one numeric environment and is not comparable between different ones.

`docs/generator_services.md` gives each rule, its tolerances and its measured
outcomes.

Corrections that change values:

- `translate_pyatb`: the Hall export sign was inverted, and the default convention is
  now `auto`, resolved per package. `adaptive_grid_threshold` is in square angstroms
  and is no longer converted from Bohr^2. Explicit Fermi energies move from PyATB's
  Hartree (27.211324570273 eV) to QUEER's.
- `shift_current_spectrum` without smearing places each transition in one histogram
  row by an integer index. Before, a transition exactly on a bin edge could land in no
  row or in two. Away from the edges, and with every smearing, the values are
  bit-identical. `ShiftCurrentSettings` gains `bin_rows`.
- The Generator SLAB edge count follows the driver's rewritten rule: the weighted
  flow of half-ribbon weight with rank alignment, counted only where the bulk k mesh
  resolves the gap. A gap without edge levels is never certified.

Algorithm identity is `1.6.0-histogram-rows-v1`: older partial runs require a fresh
run; completed artifacts remain renderable.

## QUEER 1.5.1 Wigner-Seitz certification in long supercells

`io.wannier_ws.recompute_wsvec` no longer refuses a correct image search in a
supercell much longer along one axis than the others, such as a 6x6x6 mesh on a
54 Å cell. The per-axis plane bound that proves no image outside the
`[-search_size, search_size]` cube can tie or beat the selected one could not
decide such cells. Pairs it leaves open now go through an exact lattice walk over
the images within that distance. The selected images are unchanged, so models that
certified before give identical tables, and a search that is genuinely too small
still raises `increase search_size`.

Existing workflows keep their values. Checkpoints keep the `1.4.1-refactor-v1`
algorithm identity.

## QUEER 1.5.0 Generator parity runner

QUEER now runs the Generator's PythTB steps itself. `python -m queer generator run
--step QUEER_BANDS|QUEER_TOPOLOGY|QUEER_BERRY|QUEER_SLAB --params ... --workspace ...`
reads the same Wannier90 inputs and parameter file as the Generator PythTB driver and
writes `queer_results.json` in the driver's `pythtb_results.json` schema, with the
same `Out/` files. Where PythTB was called, QUEER's own models and observables are
used instead:

- `WannierModel.from_table`, with averaging hermitization and PythTB's cutoff rules;
- eigensystems;
- `wilson_loop` with exact diagonal links;
- `band_geometry` Kubo curvature and the finite-basis metric;
- `velocities` for the Fermi sea.

The driver's own numerical rules moved into QUEER:

- Wigner-Seitz images and vacuum folding (`io.wannier_ws`);
- Chern windings and the Z2 largest-gap rule (`physics.topology`, `observables.topology`);
- Fermi-sea curvature (`physics.geometry`);
- block-Toeplitz slabs with cluster-summed edge weights (`observables.surface`).

The historical estimators stay in `compat.generator`. Every port is checked against
the driver's original functions, which are vendored as test oracles.

The command starts from a standard-library boot, so a host without NumPy or SciPy
gets a `queer_env_missing` result instead of a traceback. It also reads `.win`,
`.eig` and the `wannier90_band.*` files. The comparator
(`queer.compat.generator.parity`, `python -m queer generator compare`) judges a QUEER
run against the run it reproduces. Its report records:

- preconditions;
- a semantics profile for older driver revisions;
- data-driven tolerances;
- classes per quantity.

Other changes:

- `compat.generator` is now a package. Its historical names import lazily and are
  unchanged.
- TOML configurations accept `win`, `tb`, `centres` and `wout` inputs,
  `interpolation = "auto"` and a `position` mode.
- `QUEER_RUNSTORE_LOCK=none` disables advisory locking where a file system lacks
  `flock`. Run manifests are written in batches.

Existing workflows keep their values. Checkpoints keep the `1.4.1-refactor-v1`
algorithm identity.

## QUEER 1.4.1 shared-kernel and workflow refactor

Repeated occupation, broadening, Green-function, Lindhard, EPW, covariant geometry
and length-gauge response arithmetic now have native owners in `queer.physics`.
Models and observable adapters retain their existing public signatures, shapes,
defaults and scientific metadata. Legacy top-level imports remain available in 1.x.
The [equation registry](equations.toml) records specialized backends separately.

Thermal-energy occupations retain the half-filled zero-energy limit; native Kelvin
occupations retain an unoccupied state exactly at the chemical potential. EPW keeps
its negative imaginary regulator and documented reduced-coupling normalization.
Paper/physical finite-field choices and historical conversion constants remain
explicit. This reorganization does not select new scientific defaults.

Structure readers share one POSCAR record parser. Tuple readers continue returning
fractional coordinates and species group IDs, including VASP4 records without
element labels; native structures still require chemical species. Simulation
expansion preserves unwrapped positions, image-major atom order and restart metadata,
while structure preprocessing wraps periodic coordinates and records provenance.

Workflow registration, input discovery, domain handlers and result reduction now
have separate owners. Execution and artifact APIs retain their existing contracts.
Algorithm identity is `1.4.1-refactor-v1`: older partial runs require a fresh run;
completed historical runs remain renderable from their saved artifacts. Preparation
identities include shared numerical source owners. The packaged finite-field
`SOURCE_MANIFEST.json` continues to record the original HHH donor snapshot; it is
distinct from the current QUEER engine fingerprint.

## Finite-field parity with current HHH

Omitted finite-field options now select `paper`, matching HHH, instead of
`physical`. This applies to library options, direct calculations, workflows,
and canonical examples. Request `preset="physical"` explicitly to retain the
corrected physical convention. `physical_eq8` remains available for the
physical charge/curvature normalization with metric exponents.

`fig5c` and `ext7a` now use T1=2 ps and T2=∞. `fig4d` defaults to V_L=1.6 meV
and diabatic crossings. These corrections change interference fringes and
some high-harmonic signs. The default Laplace-table density is eight per decade.
Critical inversion uses the printed asymptotic constant by default; specify
`finite_N=True` for the exact finite-order inversion. Physical inversion also
undoes the conduction-minus-valence factor, and critical diagnostics include
`C_paper=-C_s`.

HHH's fitted DDP/Eq8 and unavailable-diabatic fallback paths now carry the same
explicit source and validity flags. Missing wavefunctions and unsupported
native operators still fail rather than supplying fabricated corrections.
`vlc_reference="paper"` is rejected: construct
`FourBandParams.paper_vlc_matched()` instead.

New polar grids retain Γ anchors; old grids remain readable with core
extrapolation diagnostics. Changed scientific settings and source fingerprints
invalidate preparation caches. Completed older artifacts keep their resolved
settings and remain renderable; start a fresh calculation to use these fixes.
Split family jobs preserve each member's interpolation, plane, and band selection.

## QUEER 1.2 migration

Native OpenMX support adds `OpenMXModel`, `read_scfout`, `read_pao` and typed
`ObservableResult` APIs, plus electronic, surface, unfolding, geometry, transport
and optical workflows. Select `inputs.model="openmx"` and `inputs.scfout`.
File EF is the default; `parameters.ef` overrides the band reference. OpenMX
does not use Wannier interpolation modes. Existing `energies()` axes and energy
zero are preserved; `eigenstates().energies` and `eig()` use absolute eV.

New response chemical potentials use absolute eV and new temperatures use
`temperature_kelvin`; older `temperature` parameters retain thermal-energy eV.
Nonmagnetic states carry occupation degeneracy two; explicit spin channels carry
one. Collinear bands remain channel-major and SOC orbitals are all-up followed
by all-down. Signed Mulliken weights are not clipped. These conventions correct
upstream spin-channel loss and interleaved-basis assumptions.

Generalized Green functions use `(omega+EF+i eta)S-H` and `Tr(SG)` spectra.
Derivatives include overlap and position connections. Full direct curvature
and projected velocity-Kubo curvature are distinct; quantum metric uses the
retained-basis interband definition. SciPy constants replace legacy rounded
conversions. Optical response follows retarded absorption signs. See
[native workflows](openmx_workflows.md) and scientific conventions for details.

Algorithm identity is `1.2.0-native-services-v2`; older checkpoints require fresh runs.
Completed older artifacts remain renderable. Slurm accepts every workflow's
complete configuration, including repeated `--config` arguments for case arrays;
the original momentum/V0 array remains supported.

Existing supported model/module calls and script arguments remain available in 1.x.
Use `WannierModel`, `EPWModel`, validated TOML workflows, and installed `queer` commands
for new consumers. Legacy adapters are scheduled for removal in 2.0; undeclared
third-party objects accidentally exported by wildcard imports are no longer public.

Numerical corrections intentionally change historical outputs. Conventional Wannier
interpolation now parses orbital indices, divides degeneracies, and uses the positive
Fourier phase. Hamiltonian and eigenvalue methods share one implementation. Invalid
Hamiltonians fail instead of being silently symmetrized or reduced to real eigenvalues.
Named paths use the input reciprocal basis rather than an unrelated standardized cell.
Spectral ARPES uses signed omega = E-EF and kinetic energy photon_energy + omega,
so occupied states lower kinetic energy consistently with positive binding-energy meshes.

Specify the interpolation mode explicitly in production configuration. `standard`
uses conventional HR weights; `ws_distance` requires complete pair-specific shift
mappings; `ndegen_applied` handles expanded, already-weighted exports and does not
apply shifts again. Unit degeneracies alone cannot establish export provenance.

First-band selection and empty arrays now behave consistently. ARPES inaccessible
points use NaNs/masks; positive broadening is required. EPW metadata overrides,
file/branch ordering, and self-energy execution are corrected. Legacy temperature
arguments remain thermal energy in eV. Susceptibility and nesting are distinct outputs.

Local execution now defaults to one worker, with explicit CPU/native-thread limits.
Data/results helpers use working-directory defaults with environment overrides.
Install extras for named paths, plotting/tabular compatibility, animation, and notebooks.
Supported scripts require an installed package and no longer modify `sys.path`.
Legacy V0 script outputs now include isolated run manifests/raw arrays and a `figures/`
directory; explicit output directories must be new. Historical scientific defaults
remain confined to compatibility scripts.

CI validates clean installations, supported notebooks, and synthetic workflows. Release
artifacts are built after acceptance gates and attached to CI runs; remote publication
is configured separately when a distribution destination is chosen.
## Native generator scientific services

Generator provider integration remains a separate project. Queer now supplies
native structures and format I/O, symmetry paths, phonons, force-callback NVT
and FIRE, recorded-step frame selection, dataset export, imported band analysis
and OpenMX Hamiltonian graph preprocessing. Existing `read_poscar` tuples and
model energy-array conventions remain available.

Use [the service migration guide](generator_services.md) to translate legacy
parameters and export completed runs with `queer export RUN_DIR --profile generator`.
Scientific arrays use explicit native units; historical units, signs and display
recipes live in `queer.compat.generator`. Optional model bridges continue using
external trained architectures. Core/plot/symmetry installations no longer
require ASE or SeekPath.
