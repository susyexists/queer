"""A layer in a field added to its finished Wannier model, beside :mod:`.wannier_photocurrent`'s default.

By default a layer in a field is the model of a DFT run in that field. The alternative here takes the
model of the run WITHOUT a field and adds the potential energy |e| E z of a uniform field at the
Wannier centres. One model then gives every field, but the potential inside the layer is a straight
line: how its atoms screen the field from layer to layer is not in it. E is the field inside the layer,
which is what is left of an applied one (a DFT run's ``EFIELD``) after screening.

- ``photocurrent_film_field_mV_A``: the field of the step's own spectra, maps, bands and spin.
- ``photocurrent_field_range_mV_A``: at each field of a sweep the four spectra, the smallest gaps and
  the Chern number of the occupied bands. Every field runs on the mesh before the spectra's last one,
  from the ends of the range inwards, so a job that stops early still spans it. Fields that have not
  settled there, as next to a gap closing, then run on the last one. ``Out/photocurrent_field.json``
  and ``.npz`` are rewritten after every field; ``Out/photocurrent_field_bands.json`` has the bands of
  every field, and ``Out/photocurrent_field_berry.npz`` the Berry curvature beyond the first change of
  the Chern number.
- ``photocurrent_field_level_meV``: the film keeps its electrons at every field, or with this its
  Fermi level. Gaps and Chern number are then still those of its own electrons.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from ...models.wannier import WannierModel
from ...observables.nonlinear import photocurrent
from . import wannier_film as film
from . import wannier_photocurrent as step
from .estimators import k_distance, uniform_mesh
from .plots import LINE_PALETTE, tick_marks
from .pythtb_params import WannierStepParameters
from .results import (
    ERR_BAD_PARAMS,
    ERR_NUMERICAL,
    OUT_DIR,
    WARN_PHOTOCURRENT_COARSE,
    WARN_PHOTOCURRENT_LEVEL,
    WARN_PHOTOCURRENT_SWEEP,
    RunnerError,
    write_json_atomic,
)
from .wannier_hall import first_mesh
from .wannier_steps import WannierStepContext

FIELD_FILE = f"{OUT_DIR}/photocurrent_field.json"
FIELD_ARRAYS = f"{OUT_DIR}/photocurrent_field.npz"
FIELD_BANDS_FILE = f"{OUT_DIR}/photocurrent_field_bands.json"
FIELD_BERRY_FILE = f"{OUT_DIR}/photocurrent_field_berry.npz"
FIELD_NOTE = (
    "; the electric field was added to the model (|e| E z at the Wannier centres), not taken from its DFT run"
)
MAX_FIELDS = 101
# A field is called unsettled where a tensor's estimated error is above this share of its largest value.
SWEEP_TOLERANCE = 0.1
# The mesh that fixes a metallic layer's level in a field: its point spacing (1/Angstrom).
LEVEL_SPACING_INVA = 0.01
# Points of the line through Gamma on which the bands of every field are drawn.
LINE_POINTS = 401


def added_fields(params) -> tuple[float, list[float]]:
    """The step's own added field and the fields of its sweep, rising with both ends (V/Angstrom)."""
    own = 1e-3 * float(params.get("photocurrent_film_field_mV_A") or 0.0)
    limits = params.get("photocurrent_field_range_mV_A")
    if not limits:
        return own, []
    low, high = (float(x) for x in limits)
    spacing = float(params.driver_value("photocurrent_field_step_mV_A", 1.0))
    count = math.floor((high - low) / spacing + 1e-9) + 1
    if count > MAX_FIELDS:
        raise RunnerError(ERR_BAD_PARAMS, f"the field sweep has {count} fields (at most {MAX_FIELDS})")
    return own, [1e-3 * round(low + spacing * i, 9) for i in range(count)]


def refuse_second_field(params, normal: int | None, own: float, fields: list[float]) -> None:
    """A field is added only to a layer whose model has none yet."""
    if not own and not fields:
        return
    if normal is None:
        raise RunnerError(
            ERR_BAD_PARAMS,
            "photocurrent_film_field_mV_A and photocurrent_field_range_mV_A need a model periodic in two "
            "directions",
        )
    run_field = params.get("dft_field_eV_A")
    if run_field:
        raise RunnerError(
            ERR_BAD_PARAMS,
            f"the model comes from a DFT run in a field already (EFIELD {float(run_field):g} eV/Angstrom): add "
            "a field only to the model of a run without one",
        )


def in_field(model: WannierModel, normal: int, field: float) -> WannierModel:
    """``model`` of :func:`~.wannier_photocurrent.step_model` with ``field`` (V/Angstrom) inside the layer.

    A positive field points along the positive normal and raises an electron at the top. z counts from
    the middle of the layer.
    """
    if not field:
        return model
    height = np.asarray(model.centres, dtype=float)[:, normal]
    home = int(np.flatnonzero(~model.translations.any(axis=1))[0])
    diagonal = np.arange(model.nbnd)
    hopping = np.array(model.hopping_matrices)
    hopping[home, diagonal, diagonal] += field * (height - 0.5 * (height.min() + height.max()))
    return WannierModel(
        model.translations,
        hopping,
        lattice=model.lattice,
        centres=model.centres,
        position=model.position_matrices,
        fermi_energy=model.fermi_energy,
    )


# --- filling -----------------------------------------------------------------------------------------


def neutral_level(model: WannierModel, electrons: float, points: np.ndarray, execution) -> float:
    """The level (eV, against the model's E_F) below which ``points`` hold ``electrons`` per cell."""
    levels = np.sort(np.ravel(model.energies(points, execution=execution)))
    count = min(max(round(electrons * len(points)), 1), len(levels) - 1)
    return float(0.5 * (levels[count - 1] + levels[count]))


def filling_in_field(
    context: WannierStepContext, model: WannierModel, held: float | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """:func:`~.wannier_photocurrent.filling` of ``model``, the run's own in an added field.

    The field moves the levels, not the electrons: their number is that of the layer without it.
    ``held`` (eV) keeps the Fermi level there instead, whatever the settings say; the report's
    ``info`` is then still that of the layer's own electrons. ``held`` counts from the model's E_F.
    """
    requested = str(context.params.driver_value("occupation", "auto")).lower()
    if held is None and requested == "fermi":
        held = 0.0
    without_field = context.resolve_occupation()
    count, user = without_field.get("n_occ"), without_field.get("n_occ_source") == "user"
    mesh = uniform_mesh(list(first_mesh(context, LEVEL_SPACING_INVA)), context.periodic)
    options = context.parallel("neutral level", 2, len(mesh))
    if count is None:
        levels = context.model.energies(mesh, execution=options)
        electrons = float(np.count_nonzero(levels < 0.0)) / len(mesh)
    else:
        electrons = float(count)
    level = neutral_level(model, electrons, mesh, options)
    given, without = context.params, context.model
    try:
        if count is not None:
            values = MappingProxyType({**given.values, "occupied_bands": int(count)})
            context.params = WannierStepParameters(given.step, given.counterpart, values)
        context.model = model
        info = context.resolve_occupation()
    finally:
        context.params, context.model = given, without
    if held is not None:
        report = {"requested": "fermi", "info": info, "mode": "fermi", "level_eV": held, "electrons": None}
        return {"chemical_potential": model.fermi_energy + held}, report
    return step.chosen_filling(requested, info, user, model.fermi_energy, level, electrons)


# --- the fields of a step ----------------------------------------------------------------------------


@dataclass
class FieldRun:
    """The step's own field and what its spectra settled on, for the other fields."""

    own: film.FilmRun
    field: float
    zero: WannierModel
    omega: np.ndarray
    eta: float
    group: Any
    reduce: bool
    allowed: dict[str, list[str]] | None
    meshes: list[tuple[int, int, int]]
    error_share: float
    deadline: float | None

    @property
    def context(self) -> WannierStepContext:
        return self.own.context

    def model_at(self, value: float) -> WannierModel:
        return self.own.model if value == self.field else in_field(self.zero, self.own.normal, value)

    def at(self, value: float, occupation=None, info=None) -> film.FilmRun:
        """The layer in the field ``value``, for the results :mod:`.wannier_film` makes of one model."""
        if occupation is None or info is None:
            occupation, info = self.own.occupation, self.own.info
        return replace(self.own, model=self.model_at(value), occupation=occupation, info=info)


def error_per_change(levels: list[dict[str, Any]], reports: dict[str, dict[str, Any]]) -> float:
    """The error a mesh keeps, as a share of what the halving that led to it changed.

    Measured on the last two halvings, for the tensor that settles slowest. With fewer it is that of
    an error in the spacing squared, 1/3.
    """
    if len(levels) < 3:
        return 1 / 3
    last, before = levels[-1]["change"], levels[-2]["change"]
    shares = [
        last[name] / before[name]
        for name, report in reports.items()
        if not report["zero_by_symmetry"] and before[name] > step.FLOORS[name]
    ]
    return min(1.0, max(shares, default=1 / 3))


def held_level(run: FieldRun) -> float | None:
    """The Fermi level (eV from the model's) a sweep holds; None for a layer that keeps its electrons."""
    params = run.context.params
    above = params.get("photocurrent_field_level_meV")
    fixed = str(params.driver_value("occupation", "auto")).lower() == "fermi"
    if above is None:
        return 0.0 if fixed else None
    info = run.own.info
    if not info.get("n_occ"):
        run.context.record.warn(
            WARN_PHOTOCURRENT_LEVEL,
            "photocurrent_field_level_meV counts from the valence top in the step's own field, where the "
            "filled bands are unknown: the sweep "
            f"{'holds fermi_energy' if fixed else 'keeps the electrons'} instead (set occupied_bands)",
        )
        return 0.0 if fixed else None
    return float(info["vbm_eV"]) + 1e-3 * float(above)


def from_the_ends(count: int) -> list[int]:
    """0 .. count - 1 with the ends first, then midpoints: every prefix spans the range."""
    order = [0, count - 1] if count > 1 else [0]
    gaps = [(0, count - 1)]
    while gaps:
        low, high = gaps.pop(0)
        if high - low > 1:
            middle = (low + high) // 2
            order.append(middle)
            gaps += [(low, middle), (middle, high)]
    return order


def field_figures(run: FieldRun, fields: list[float]) -> None:
    """The bands of every field, and the sweep if there is one."""
    field_bands(run, fields)
    if fields:
        run.context.record.results["photocurrent"]["field_sweep"] = field_sweep(run, fields)


# --- bands -------------------------------------------------------------------------------------------


def line_through_gamma(context: WannierStepContext) -> dict[str, Any]:
    """The line from K through Gamma to -K, with K the path's first corner that is not its own opposite.

    A field breaks what makes the levels at k and -k equal, and many a path has one of the two. Without
    such a corner the line is the path itself.
    """
    path = context.band_path()
    points = np.asarray(path["kpoints"], dtype=float)
    corners = [points[min(int(tick), len(points) - 1)] for tick in path["tick_indices"]]
    labels = [str(label) for label in path.get("display_labels") or path["tick_labels"]]
    for corner, label in zip(corners, labels):
        twice = 2.0 * corner[list(context.periodic)]
        if np.abs(twice - np.round(twice)).max() < 1e-6:
            continue
        opposite = (name for k, name in zip(corners, labels) if np.abs(k + corner).max() < 1e-6)
        return {
            "kpoints": np.linspace(corner, -corner, LINE_POINTS),
            "tick_indices": [0, LINE_POINTS // 2, LINE_POINTS - 1],
            "tick_labels": [label, "G", next(opposite, f"−{label}")],
            "break_indices": [],
        }
    return path


def field_bands(run: FieldRun, fields: list[float]) -> None:
    """The bands at every field, zero included, on one line through Gamma."""
    context = run.context
    try:
        path = line_through_gamma(context)
    except RunnerError as error:
        context.log(f"no bands in the added field: {error}")
        return
    low, high, filled = film.path_window(run.own)
    points = np.asarray(path["kpoints"], dtype=float)
    values = sorted({0.0, run.field, *fields})
    options = context.parallel("bands in the added field", 2, len(points))
    bands = np.array(
        [run.model_at(v).energies(points, bands=range(low, high), execution=options) for v in values]
    )
    distance = k_distance(points, context.lattice, path["break_indices"])
    positions, labels = tick_marks(path, distance.tolist())
    write_json_atomic(
        context.workspace / FIELD_BANDS_FILE,
        {
            "k_distance": [round(float(x), 6) for x in distance],
            "tick_positions": positions,
            "tick_labels": labels,
            "fields_mV_A": [round(1e3 * v, 6) for v in values],
            "first_band": low + 1,
            "filled_shown": filled,
            "energies_eV": np.round(bands, 5).tolist(),
        },
    )
    context.record.add_output(FIELD_BANDS_FILE, "Bands in the added field (data)", "data")

    def draw(figure) -> None:
        wide, near = figure.subplots(1, 2)
        shown = [v for v in values if v] if len(values) > 2 else values
        colours = _field_colours(shown)
        for value, levels in zip(values, bands):
            if value not in shown:
                continue
            style = {"color": colours[value], "linewidth": 0.8, "zorder": 2 if value else 1}
            for axis in (wide, near):
                axis.plot(distance, levels[0], label=f"{1e3 * value:g} mV/Å", **style)
                axis.plot(distance, levels[1:].T, **style)
        for axis in (wide, near):
            for position in positions:
                axis.axvline(position, color="#cccccc", linewidth=0.6, zorder=0)
            axis.axhline(0.0, color="#888888", linewidth=0.6, zorder=0)
            axis.set_xticks(positions, labels)
            axis.set_xlim(distance[0], distance[-1])
        wide.set(ylim=(-0.5, 0.5), ylabel="E − E$_F$ (eV)")
        if 0 < filled < bands.shape[1]:
            film.zoom(near, distance, bands[:, filled - 1 : filled + 1])
        if len(shown) <= 6:
            wide.legend(frameon=False, fontsize=7)
        else:
            _field_bar(figure, near, shown)

    film.drawn(run.own, "photocurrent_field_bands.png", "Bands in the added field", (10, 4.4), draw)


def _field_colours(values) -> dict[float, Any]:
    if len(values) <= 6:
        named = dict(zip([v for v in values if v], LINE_PALETTE))
        return {v: named.get(v, "#999999") for v in values}
    from matplotlib import colormaps

    low, high = min(values), max(values)
    return {v: colormaps["viridis"]((v - low) / (high - low)) for v in values}


def _field_bar(figure, axis, values) -> None:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    scale = ScalarMappable(Normalize(1e3 * min(values), 1e3 * max(values)), "viridis")
    figure.colorbar(scale, ax=axis, label="field inside the layer (mV/Å)")


# --- sweep -------------------------------------------------------------------------------------------


def sweep_points(mesh: tuple[int, int, int]) -> list[np.ndarray]:
    """The integer points of ``mesh``: those of the mesh of half as many first, where there is one."""
    if any(n % 2 for n in mesh if n > 1):
        return [step.new_points(mesh, True)]
    first, second, third = (n // 2 if n > 1 else 1 for n in mesh)
    return [2 * step.new_points((first, second, third), True), step.new_points(mesh, False)]


class _Field:
    """The spectra of one field of a sweep, which a finer mesh can join later."""

    def __init__(self, sweep: _Sweep, value: float):
        self.sweep, self.value = sweep, value
        run = sweep.run
        self.model = run.model_at(value)
        self.occupation, self.filled = filling_in_field(run.context, self.model, sweep.held)
        self.spectra = step._Spectra(run.own.normal)
        self.mesh: tuple[int, int, int] | None = None
        self.computed = 0
        self.row: dict[str, Any] = {}

    def add(self, mesh: tuple[int, int, int], passes) -> None:
        """Join the points of ``passes``, which with those before make up ``mesh``."""
        run, reduction = self.sweep.run, self.sweep.reduction
        context = run.context
        total = 0 if self.mesh is None else math.prod(self.mesh)
        tolerance = step.block_tolerance(run.own.widest_block, self.occupation, self.filled["info"])
        for index, orbits in passes:
            points, weights = index, None
            if orbits is not None:
                kept, weights = orbits[:2]
                points = index[kept]
            name = f"field sweep {'x'.join(map(str, mesh))}"
            result = photocurrent(
                self.model,
                run.omega,
                eta=run.eta,
                kpoints=points / np.asarray(mesh),
                weights=weights,
                degeneracy_tol=tolerance,
                accumulation="binned",
                sheet_axis=context.folded_axes[0],
                execution=context.parallel(name, step.MATRICES_PER_K, len(points)),
                **self.occupation,
            )
            self.computed += len(points)
            total += len(index)
            self.spectra.add(result, len(index) / total, None if reduction is None else reduction.projectors)
        self.mesh = mesh
        change, settled = self.sweep.last_change(self.spectra)
        self.row.update(
            mesh=list(mesh),
            computed_points=self.computed,
            change_last_halving=change,
            settled=settled,
        )

    def describe(self) -> None:
        """The gaps and the Chern number of the layer's own electrons in this field."""
        found = film.gaps(self.sweep.run.at(self.value, self.occupation, self.filled["info"]))
        self.row = {
            "field_mV_A": round(1e3 * self.value, 6),
            **{key: found[key] for key in ("direct_gap_meV", "indirect_gap_meV", "metal", "chern")},
            "chern_converged": found["chern_converged"],
            "filling": self.filled["mode"],
        }


class _Sweep:
    """The fields of one sweep: their common meshes, the symmetry that thins them, and the files."""

    def __init__(self, run: FieldRun, fields: list[float]):
        self.run, self.fields = run, fields
        self.held = held_level(run)
        self.meshes = run.meshes[-2:]
        self.allowed = run.allowed
        group = run.group
        strongest = max(fields, key=abs)
        if bool(run.field) != bool(strongest):
            symmetry, group = step.symmetry_block(run.context, run.model_at(strongest), strongest)
            self.allowed = symmetry.get("allowed")
        self.reduction = None
        if run.reduce:
            self.reduction = step.usable_reduction(
                run.context, group, {"reason": "the symmetry in the field is unknown"}, self.meshes[0]
            )
        normal = run.own.normal
        self.components = {
            name: [
                text
                for text in step.component_names(spec["light"], normal)
                if step.CARTESIAN[normal] not in text
            ]
            for name, spec in step.TENSORS.items()
        }
        self.done: dict[int, _Field] = {}
        self.passes: dict[tuple[int, int, int], list] = {}
        self.chosen: dict[str, int] = {}

    def passes_of(self, mesh: tuple[int, int, int], first: bool) -> list:
        """The points that take a field to ``mesh``, with their orbits; found once for all fields."""
        if mesh not in self.passes:
            points = sweep_points(mesh) if first else [step.new_points(mesh, False)]
            thin = self.reduction
            self.passes[mesh] = [
                (index, None if thin is None else thin.orbits(index, mesh)) for index in points
            ]
        return self.passes[mesh]

    def last_change(self, spectra) -> tuple[dict[str, float] | None, bool | None]:
        """What the last halving did to each tensor in the plane, and whether the error it leaves is small."""
        if spectra.change is None:
            return None, None
        resolved = self.run.omega >= self.run.eta - 1e-12
        change: dict[str, float] = {}
        settled = True
        for name, names in self.components.items():
            at = [spectra.names[name].index(text) for text in names]
            largest, moved = (
                float(np.abs(spectra.columns(name, source)[resolved][:, at]).max(initial=0.0))
                for source in (None, spectra.change)
            )
            change[name] = float(f"{moved:.4g}")
            error = self.run.error_share * moved
            settled = settled and error <= max(SWEEP_TOLERANCE * largest, step.FLOORS[name])
        return change, settled

    def compute(self, number: int, mesh: tuple[int, int, int], first: bool) -> float:
        """Take field ``number`` to ``mesh`` and rewrite the files; returns the seconds it took."""
        begun = time.time()
        value = self.fields[number]
        try:
            field = self.done.get(number) or _Field(self, value)
            if first:
                field.describe()
            field.add(mesh, self.passes_of(mesh, first))
        except (ValueError, np.linalg.LinAlgError) as failure:
            raise RunnerError(
                ERR_NUMERICAL, f"the field sweep failed at {1e3 * value:g} mV/A: {failure}"
            ) from failure
        self.done[number] = field
        self.write()
        seconds = time.time() - begun
        row = field.row
        self.run.context.log(
            f"field {row['field_mV_A']:g} mV/A on {'x'.join(map(str, mesh))}: direct gap "
            f"{row['direct_gap_meV'] or 0:.2f} meV, Chern {row['chern']} ({seconds:.1f}s)"
        )
        return seconds

    def rows(self) -> list[dict[str, Any]]:
        return [self.done[number].row for number in sorted(self.done)]

    def arrays(self) -> dict[str, np.ndarray]:
        """Per tensor every in-plane component, (field, energy, component)."""
        return {
            name: np.array(
                [
                    np.stack(
                        [
                            self.done[number].spectra.values[name][(slice(None), *step._index(text))]
                            for text in names
                        ],
                        axis=1,
                    )
                    for number in sorted(self.done)
                ]
            )
            for name, names in self.components.items()
        }

    def write(self) -> None:
        """The leading component of every tensor as JSON, every in-plane one as arrays."""
        run, rows, arrays = self.run, self.rows(), self.arrays()
        flat = {name: values.reshape(1, 1, -1, values.shape[-1]) for name, values in arrays.items()}
        self.chosen = step.map_components(flat, self.components, self.allowed)
        unit = step._Spectra(run.own.normal).unit
        write_json_atomic(
            run.context.workspace / FIELD_FILE,
            {
                "omega_eV": [round(float(x), 9) for x in run.omega],
                "fields": rows,
                "tensors": {
                    name: {
                        "label": step.TENSORS[name]["label"],
                        "component": self.components[name][at],
                        "unit": unit(name),
                        "values": [step._significant(line) for line in arrays[name][..., at]],
                    }
                    for name, at in self.chosen.items()
                },
            },
        )
        every: dict[str, Any] = {name: values.astype(np.float32) for name, values in arrays.items()}
        every.update({f"{name}_components": np.asarray(names) for name, names in self.components.items()})
        np.savez_compressed(
            run.context.workspace / FIELD_ARRAYS,
            omega_eV=run.omega,
            fields_mV_A=np.array([row["field_mV_A"] for row in rows]),
            **every,
        )


def field_sweep(run: FieldRun, fields: list[float]) -> dict[str, Any]:
    """The spectra, gaps and Chern number at every field, and the curvature beyond a transition."""
    record = run.context.record
    sweep = _Sweep(run, fields)
    base = sweep.meshes[0]
    slowest = 0.0

    def fits(seconds: float) -> bool:
        return not run.deadline or time.time() + step.TIME_MARGIN * seconds <= run.deadline

    for number in from_the_ends(len(fields)):
        if not fits(slowest):
            record.warn(
                WARN_PHOTOCURRENT_SWEEP,
                f"the field sweep stopped after {len(sweep.done)} of {len(fields)} fields: the next does not "
                "fit in the time budget",
            )
            break
        slowest = max(slowest, sweep.compute(number, base, True))
    if len(sweep.meshes) > 1:
        # The finer mesh adds three times the points the coarser one has.
        ahead = 3.0 * slowest
        for number in sorted(sweep.done):
            if sweep.done[number].row["settled"] is not True and fits(ahead):
                ahead = sweep.compute(number, sweep.meshes[1], False)
    rows = sweep.rows()
    coarse = [row["field_mV_A"] for row in rows if row["settled"] is False]
    if coarse:
        record.warn(
            WARN_PHOTOCURRENT_COARSE,
            f"the sweep's mesh is coarse at {', '.join(f'{value:g}' for value in coarse)} mV/A: a tensor is "
            f"off by an estimated {SWEEP_TOLERANCE:.0%} of its largest value or more. Raise "
            "photocurrent_max_refinements, or compute such a field on its own",
        )
    report: dict[str, Any] = {
        "mesh": list(base),
        "error_per_change": round(run.error_share, 4),
        "requested": len(fields),
        "complete": len(rows) == len(fields),
        "fields": rows,
        "transitions": transitions(rows),
        "components": {name: sweep.components[name][at] for name, at in sweep.chosen.items()},
        "data_file": FIELD_FILE,
        "arrays_file": FIELD_ARRAYS,
    }
    if sweep.held is not None:
        report["level_eV"] = sweep.held
    if rows:
        record.add_output(FIELD_FILE, "Photocurrents against the added field (data)", "data")
        record.add_output(FIELD_ARRAYS, "Photocurrents against the added field, every component", "data")
        plot_sweep(run, rows, sweep.arrays(), sweep.components, sweep.chosen)
        plot_gaps(run, rows)
    if report["transitions"] and run.own.occupied:
        beyond = report["transitions"][0]["to_field_mV_A"]
        curvature = film.berry_map(
            run.at(1e-3 * beyond),
            FIELD_BERRY_FILE,
            "photocurrent_field_berry.png",
            f"Berry curvature of the filled bands at {beyond:g} mV/Å",
        )
        report["berry"] = {"field_mV_A": beyond, **curvature}
    return report


def transitions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neighbouring fields between which the Chern number changes, nearest zero field first.

    ``closing_mV_A`` is where the direct gap closes between them, taken as linear on both sides.
    """
    known = [row for row in rows if row["chern"] is not None and row["chern_converged"]]
    found = []
    for lower, upper in zip(known, known[1:]):
        if lower["chern"] == upper["chern"]:
            continue
        start, width = lower["field_mV_A"], upper["field_mV_A"] - lower["field_mV_A"]
        share = lower["direct_gap_meV"] / (lower["direct_gap_meV"] + upper["direct_gap_meV"])
        near, far = sorted((lower, upper), key=lambda row: abs(row["field_mV_A"]))
        found.append(
            {
                "from_field_mV_A": near["field_mV_A"],
                "to_field_mV_A": far["field_mV_A"],
                "closing_mV_A": round(start + share * width, 3),
                "from_chern": near["chern"],
                "to_chern": far["chern"],
            }
        )
    return sorted(found, key=lambda entry: abs(entry["to_field_mV_A"]))


def plot_sweep(run: FieldRun, rows, arrays, components, chosen: dict[str, int]) -> None:
    fields = np.array([row["field_mV_A"] for row in rows])
    if len(fields) < 2 or len(run.omega) < 2 or not chosen:
        return

    def draw(figure) -> None:
        axes = figure.subplots(1, len(chosen), squeeze=False)[0]
        unit = step._Spectra(run.own.normal).unit
        for axis, (name, at) in zip(axes, chosen.items()):
            values = arrays[name][..., at]
            limit = float(np.quantile(np.abs(values), 0.995)) or 1.0
            image = axis.pcolormesh(
                run.omega,
                fields,
                values,
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                shading="nearest",
                rasterized=True,
            )
            figure.colorbar(image, ax=axis, label=step.unit_text(unit(name)))
            axis.set_xlabel("Photon energy (eV)")
            axis.set_title(f"{step.TENSORS[name]['label']} {components[name][at]}", fontsize=9)
        axes[0].set_ylabel("Field inside the layer (mV/Å)")
        figure.tight_layout()

    film.drawn(
        run.own,
        "photocurrent_field.png",
        "Photocurrents against the added field",
        (5.2 * len(chosen), 4.2),
        draw,
    )


def plot_gaps(run: FieldRun, rows) -> None:
    shown = [row for row in rows if row["direct_gap_meV"] is not None]
    if len(shown) < 2:
        return

    def draw(figure) -> None:
        axis = figure.subplots()
        x = [row["field_mV_A"] for row in shown]
        axis.plot(
            x,
            [row["direct_gap_meV"] for row in shown],
            color=LINE_PALETTE[0],
            marker="o",
            ms=3,
            label="direct",
        )
        if all(row["indirect_gap_meV"] is not None for row in shown):
            indirect = [row["indirect_gap_meV"] for row in shown]
            axis.plot(x, indirect, color=LINE_PALETTE[1], marker="s", ms=3, linewidth=1.0, label="indirect")
        axis.axhline(0.0, color="#888888", linewidth=0.8)
        for row in shown:
            text = "" if row["chern"] is None else f"{row['chern']}"
            axis.annotate(
                text,
                (row["field_mV_A"], row["direct_gap_meV"]),
                (0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        axis.set(xlabel="Field inside the layer (mV/Å)", ylabel="Gap (meV); Chern number at each point")
        axis.legend(frameon=False, fontsize=8)

    film.drawn(
        run.own,
        "photocurrent_field_gap.png",
        "Gap and Chern number against the added field",
        (5.6, 4.0),
        draw,
    )
