"""The QUEER_WANNIER_PHOTOCURRENT step: shift and injection currents of a Wannier model.

:func:`~queer.observables.nonlinear.photocurrent` on the model of
:class:`~queer.compat.generator.wannier_steps.WannierStepContext`. One pass over the k-points
gives four real tensors chi^abc, which the step reports in one convention, for
E(t) = E e^{-i omega t} + c.c. and carriers of charge -e:

- linear light: J^a = 2 chi^abc Re(E^b E^c*), the ``shift`` current and, as a rate dJ/dt, the
  ``magnetic_injection`` current;
- circular light: J^a = 2 chi^abc Im(E^b E^c*), the ``magnetic_shift`` current and, as a rate,
  the ``injection`` current.

The magnetic pair needs broken time reversal and survives where inversion times time reversal
forbids the normal pair. In Wang and Qian's convention (npj Comput. Mater. 6, 199) the four are
sigma_NSC, eta_MIC, i sigma_MSC and i eta_NIC.

- **Positions and hops.** As in the Hall step (:func:`~.wannier_hall.hall_model`), but the hops
  are placed by the atoms, which keeps the symmetry the tensors are judged by. ``_tb.dat`` gives H
  its digits.
- **Films.** Current flows in the plane, and values are sheet values. Along the normal the position
  is the Wannier centre alone: Wannier90's finite difference over the whole cell height gives no
  off-diagonal element there. Components with light along the normal are marked ``approximate``.
  ``photocurrent_film_field_mV_A`` adds |e| E z on those centres: a field inside the film, not the
  outside one it screens.
- **Filling.** ``occupation`` ``auto`` fills the bands below a gap and uses E_F in a metal. A field
  keeps the electrons of the film without it. ``fermi`` holds the level at ``fermi_energy``.
- **Lines.** Lorentzians of half width ``photocurrent_broadening_meV``, with the antiresonant ones.
  Levels closer than ``photocurrent_degeneracy_tol_meV`` (half the broadening when unset) are one
  block, never across the gap.
- **Meshes.** The first Gamma-origin mesh has the spacing ``photocurrent_mesh_spacing_invA``; each
  refinement halves it and computes the new points only. The step is ``converged`` when the last
  halving moved every tensor by at most ``photocurrent_tolerance_rel`` of its largest value, or by
  :data:`FLOORS`, at every photon energy above the broadening. Otherwise the status is
  ``not_converged`` with the reason, and the warning ``photocurrent_unconverged``.
- **Symmetry.** The magnetic operations the run's own levels keep say which components may be
  nonzero; ``forbidden`` is the largest value the model puts outside them.

The step writes the ``photocurrent`` and ``integration`` blocks of ``queer_results.json``,
``Out/photocurrent.json`` with every spectrum, one ``Out/photocurrent_<tensor>.dat`` each (all
rewritten after every mesh, so a killed job keeps the last one), ``Out/photocurrent.png`` and, for
a film with ``photocurrent_map_energies_eV``, the k-resolved ``Out/photocurrent_maps.npz`` and
``.png``.
"""

from __future__ import annotations

import math
import time
from types import MappingProxyType
from typing import Any

import numpy as np

from ...io.wannier import site_positions
from ...models.wannier import WannierModel
from ...observables.nonlinear import photocurrent
from ...physics.constants import E2_H
from ...physics.model_symmetry import function_cells, magnetic_operations, shift_hops, space_operations
from ...physics.tensor_symmetry import (
    cartesian_operations,
    component_image,
    forbidden_residual,
    magnetic_group,
    magnetic_tensor_mask,
    mesh_images,
    mesh_orbits,
    tensor_projector,
)
from ...physics.validation import NumericalError
from .estimators import band_deviation, comparison_window, uniform_mesh, unwrap_centres
from .mesh_symmetry import MESH_TOLERANCE_MEV
from .plots import LINE_PALETTE, new_figure, save_figure
from .pythtb_params import WannierStepParameters
from .results import (
    ERR_BAD_PARAMS,
    ERR_NUMERICAL,
    OUT_DIR,
    WARN_PHOTOCURRENT_NO_SOC,
    WARN_PHOTOCURRENT_SYMMETRY,
    WARN_PHOTOCURRENT_UNCONVERGED,
    WARN_PHOTOCURRENT_WINDOW,
    WARN_PLOT_SKIPPED,
    RunnerError,
    write_json_atomic,
)
from .wannier_hall import first_mesh, hall_model, refined
from .wannier_steps import WannierStepContext

DATA_FILE = f"{OUT_DIR}/photocurrent.json"
MAPS_FILE = f"{OUT_DIR}/photocurrent_maps.npz"
SMOOTH_MAP_POINTS = 250_000  # a map of more k-points is drawn point by point
CARTESIAN = "xyz"
MAX_ENERGIES = 4001
# The points of one refinement are held at once, and so are the k-resolved maps.
MAX_MESH_POINTS = 20_000_000
MAX_MAP_POINTS = 4_000_000
# Matrices of n_orb^2 a k-point holds at once: H, positions and their first and second derivatives.
MATRICES_PER_K = 48
TIME_MARGIN = 1.2
# The mesh that fixes a metallic film's level in a field, as many points per Angstrom^-1.
LEVEL_SPACING_INVA = 0.01
# The mesh that tells whether a band edge is a pair of bands throughout the zone.
EDGE_SPACING_INVA = 0.05
# A peak below this share of its tensor's largest value is not listed.
PEAK_SHARE = 0.01
CONVENTION = (
    "E(t) = E exp(-i omega t) + c.c., carrier charge -e, b and c summed over: J^a (dJ^a/dt for the injection "
    "currents) = 2 chi^abc Re(E^b E^c*) for linear light, 2 chi^abc Im(E^b E^c*) for circular light"
)
FULL_NOTE = (
    "independent electrons, with the position matrices of the WANNIER run (wannier90_tb.dat): complete to "
    "their finite-difference accuracy"
)
FILM_NOTE = "; across the layer the Wannier centres alone, so light polarised along its normal is approximate"
# What each tensor is called, the light that drives it, its library tensor and the factor to it.
TENSORS: MappingProxyType[str, dict[str, Any]] = MappingProxyType(
    {
        "shift": {"label": "Shift current", "light": "linear", "source": "shift_current", "factor": 1.0},
        "magnetic_shift": {
            "label": "Magnetic shift current",
            "light": "circular",
            "source": "magnetic_shift_current",
            "factor": 1.0,
        },
        # cpge is imaginary, dJ/dt = cpge E^b E^c* = -Im(cpge) Im(E^b E^c*).
        "injection": {"label": "Injection current", "light": "circular", "source": "cpge", "factor": -0.5},
        "magnetic_injection": {
            "label": "Magnetic injection current",
            "light": "linear",
            "source": "magnetic_injection_current",
            "factor": 0.5,
        },
    }
)
RATES = ("injection", "magnetic_injection")
# Changes below a thousandth of the natural scale are no failure to settle: e^3/(h eV) for a shift
# current (microA/V^2), e^3/h^2 for an injection current (A/(V^2 s)); the same numbers times 1 nm in a film.
FLOORS: MappingProxyType[str, float] = MappingProxyType(
    {name: 1e-3 * (E2_H * E2_H / 1.602176634e-19 if name in RATES else E2_H * 1e6) for name in TENSORS}
)


def photon_energies(params: WannierStepParameters) -> np.ndarray:
    """The photon energies (eV): ``photocurrent_energy_range_eV`` in whole steps, both ends included."""
    low, high = (float(x) for x in params.driver_value("photocurrent_energy_range_eV", (0.0, 2.0)))
    step = float(params.driver_value("photocurrent_energy_step_meV", 2.0)) * 1e-3
    count = math.floor((high - low) / step + 1e-9) + 1
    if count > MAX_ENERGIES:
        raise RunnerError(
            ERR_BAD_PARAMS, f"the spectrum has {count} photon energies (at most {MAX_ENERGIES})"
        )
    return low + step * np.arange(count)


def film_normal(context: WannierStepContext) -> int | None:
    """The Cartesian axis across a layer, None for a bulk model."""
    if len(context.periodic) == 3:
        return None
    if len(context.periodic) != 2:
        raise RunnerError(
            ERR_BAD_PARAMS, "the photocurrents need a model periodic in two or three directions"
        )
    first, second = (context.lattice[axis] for axis in context.periodic)
    normal = np.cross(first, second)
    normal = np.abs(normal / np.linalg.norm(normal))
    axis = int(np.argmax(normal))
    if normal[axis] < 1 - 1e-9:
        raise RunnerError(
            ERR_BAD_PARAMS, "the normal of the layer must lie along a Cartesian axis: rotate the structure"
        )
    return axis


def step_model(
    context: WannierStepContext, normal: int | None, field: float
) -> tuple[WannierModel, dict[str, Any]]:
    """The model the step integrates, its functions at their Wannier centres, and the position report.

    Across a layer the position is the centre alone, unwrapped over the vacuum, and ``field``
    (V/Angstrom along the normal) adds |e| E z on it, z counted from the middle of the layer.
    """
    model, report = hall_model(context)
    centres = np.array(context.centres, dtype=float)
    positions = model.position_matrices
    hopping = model.hopping_matrices
    if normal is None and model.centres is not None and np.array_equal(centres, model.centres):
        return model, report
    positions = None if positions is None else np.array(positions)
    hopping = np.array(hopping)
    if normal is not None:
        centres[:, normal] = unwrap_centres(centres, context.lattice, context.folded_axes)[:, normal]
        height = centres[:, normal]
        home = int(np.flatnonzero(~model.translations.any(axis=1))[0])
        diagonal = np.arange(model.nbnd)
        if positions is not None:
            positions[..., normal] = 0.0
            positions[home, diagonal, diagonal, normal] = height
        if field:
            hopping[home, diagonal, diagonal] += field * (height - 0.5 * (height.min() + height.max()))
        report = {**report, "along_normal": "wannier90_centres"}
    moved = WannierModel(
        model.translations,
        hopping,
        lattice=model.lattice,
        centres=centres,
        position=positions,
        fermi_energy=model.fermi_energy,
    )
    return moved, report


def in_field(model: WannierModel, normal: int, field: float) -> WannierModel:
    """``model`` of :func:`step_model` without a field, with ``field`` (V/Angstrom) inside the layer."""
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


def neutral_level(model: WannierModel, electrons: float, points: np.ndarray, execution) -> float:
    """The level (eV, against the model's E_F) below which ``points`` hold ``electrons`` per cell."""
    levels = np.sort(np.ravel(model.energies(points, execution=execution)))
    count = min(max(round(electrons * len(points)), 1), len(levels) - 1)
    return float(0.5 * (levels[count - 1] + levels[count]))


def filling(
    context: WannierStepContext, model: WannierModel, field: float, held: float | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The occupation arguments of :func:`photocurrent` and their report.

    ``held`` (eV) keeps the Fermi level there whatever the settings say; the report's ``info`` is then
    still that of the film's own electrons in the field. :func:`photocurrent` takes an absolute
    chemical potential; ``held`` and the model's energies count from its E_F.
    """
    requested = "auto" if held is not None else str(context.params.driver_value("occupation", "auto")).lower()
    report: dict[str, Any]
    info = context.resolve_occupation()
    user = info.get("n_occ_source") == "user"
    level, electrons = 0.0, None
    if field and requested != "fermi":
        # The field moves the levels, not the electrons: their number is that of the film without it.
        count = info.get("n_occ")
        mesh = uniform_mesh(list(first_mesh(context, LEVEL_SPACING_INVA)), context.periodic)
        options = context.parallel("neutral level", 2, len(mesh))
        if count is None:
            levels = context.model.energies(mesh, execution=options)
            electrons = float(np.count_nonzero(levels < 0.0)) / len(mesh)
        else:
            electrons = float(count)
        level = neutral_level(model, electrons, mesh, options)
        given, without = context.params, context.model
        if count is not None:
            values = MappingProxyType({**given.values, "occupied_bands": int(count)})
            context.params = WannierStepParameters(given.step, given.counterpart, values)
        context.model = model
        info = context.resolve_occupation()
        context.params, context.model = given, without
    if held is not None:
        report = {"requested": "fermi", "info": info, "mode": "fermi", "level_eV": held, "electrons": None}
        return {"chemical_potential": model.fermi_energy + held}, report
    occupied = info.get("n_occ")
    if requested == "bands" and not occupied:
        raise RunnerError(ERR_BAD_PARAMS, "occupation='bands' needs a gapped model or occupied_bands")
    report = {"requested": requested, "info": info}
    if requested == "bands" or (requested == "auto" and occupied and (user or not info.get("metal"))):
        assert occupied is not None
        report.update(mode="bands", occupied_bands=int(occupied))
        return {"occupied_bands": int(occupied)}, report
    report.update(mode="fermi", level_eV=level, electrons=electrons)
    return {"chemical_potential": model.fermi_energy + level}, report


def symmetry_block(
    context: WannierStepContext, model: WannierModel, field: float
) -> tuple[dict[str, Any], list[tuple[np.ndarray, bool]] | None]:
    """The magnetic operations of ``model``'s levels at the run's own k-points, or why they are unknown."""

    def unknown(reason: str) -> tuple[dict[str, Any], None]:
        return {"operations": None, "reason": reason}, None

    if not context.win.mp_grid:
        return unknown("the .win file gives no mp_grid")
    if not len(context.atoms):
        return unknown("neither the centres file nor the structure lists the atoms")
    lattice = np.asarray(context.lattice, float)
    places, atom_of = site_positions(context.centres, context.atoms, lattice)
    if np.any(atom_of < 0):
        return unknown(f"{int(np.count_nonzero(atom_of < 0))} Wannier functions sit between atoms")
    cells = function_cells(places, atom_of, context.atoms, lattice)
    shifts = cells[None, :, :] - cells[:, None, :]
    shifts[..., context.folded_axes] = 0
    vectors, matrices = shift_hops(model.translations, model.hopping_matrices, shifts)
    atoms = np.asarray(context.atoms, float) @ np.linalg.inv(lattice)
    window = comparison_window(context.windows, context.fermi)
    mesh = [n if axis in context.periodic else 1 for axis, n in enumerate(context.win.mp_grid)]

    def judge(moved, own) -> float:
        deviation = band_deviation(moved, own, window)
        return float(deviation.get("in_window_rms_meV", deviation["rms_meV"]))

    def possible(operation) -> bool:
        # A layer's operations keep its normal, up to a sign that a field along it forbids.
        for axis in context.folded_axes:
            image = np.abs(operation.rotation[axis])
            if image.sum() != image[axis] or (field and operation.rotation[axis, axis] < 0):
                return False
        return True

    try:
        candidates = [op for op in space_operations(lattice, atoms, context.atom_species) if possible(op)]
        operations, _ = magnetic_operations(
            vectors,
            matrices,
            atoms[atom_of],
            [np.flatnonzero(atom_of == a) for a in range(len(atoms))],
            candidates,
            mesh,
            lambda stack: np.linalg.eigvalsh(stack) - context.fermi,
            judge,
            MESH_TOLERANCE_MEV,
        )
    except ValueError as error:
        return unknown(str(error))
    group = cartesian_operations(operations, lattice)
    masks = {name: magnetic_tensor_mask(group, spec["source"]) for name, spec in TENSORS.items()}
    block = {
        "operations": len(group),
        "time_reversing": sum(antiunitary for _, antiunitary in group),
        "point_group_order": masks["shift"]["group_order"],
        "tolerance_meV": MESH_TOLERANCE_MEV,
        "independent": {name: mask["independent"] for name, mask in masks.items()},
        "allowed": {
            name: [text for text in component_names(spec["light"]) if mask["allowed"][_index(text)]]
            for (name, spec), mask in zip(TENSORS.items(), masks.values(), strict=True)
        },
    }
    return block, group


def _index(component: str) -> tuple[int, int, int]:
    a, b, c = (CARTESIAN.index(letter) for letter in component)
    return a, b, c


def component_names(light: str, normal: int | None = None) -> list[str]:
    """The independent components: b <= c for linear light, b < c for circular; no current along ``normal``."""
    return [
        CARTESIAN[a] + CARTESIAN[b] + CARTESIAN[c]
        for a in range(3)
        if a != normal
        for b in range(3)
        for c in range(b if light == "linear" else b + 1, 3)
    ]


def project(values: np.ndarray, projector: np.ndarray) -> np.ndarray:
    """``values`` (..., 3, 3, 3) through a projector of :func:`tensor_projector`."""
    return (values.reshape(-1, 27) @ projector.T).reshape(values.shape)


class Reduction:
    """The meshes of a model whose magnetic ``group`` leaves one k-point per orbit to compute."""

    def __init__(self, group, lattice):
        self.group = magnetic_group(group)
        self.lattice = lattice
        self.projectors = {
            name: tensor_projector(self.group, spec["source"]) for name, spec in TENSORS.items()
        }

    def fits(self, mesh) -> bool:
        return mesh_images(self.group, self.lattice, mesh) is not None

    def orbits(self, index: np.ndarray, mesh) -> tuple[np.ndarray, ...]:
        """:func:`mesh_orbits` of ``index``."""
        return mesh_orbits(index, mesh, mesh_images(self.group, self.lattice, mesh))

    def unfold(self, values: dict[str, np.ndarray], components, orbit, through) -> dict[str, np.ndarray]:
        """k-resolved ``values[name]`` (representative, energy, component) at every point of their orbits."""
        full = {}
        for name, kept in values.items():
            grid = np.empty((len(orbit), *kept.shape[1:]), dtype=kept.dtype)
            for number, (matrix, antiunitary) in enumerate(self.group):
                rows = np.flatnonzero(through == number)
                # The operation takes the point to its representative: its inverse brings the tensor back.
                back = component_image((matrix.T, antiunitary), TENSORS[name]["source"], components[name])
                grid[rows] = kept[orbit[rows]] @ back.T
            full[name] = grid
        return full


class _Spectra:
    """The four tensors on the mesh so far, ``values[name]`` (omega, 3, 3, 3) in the step's convention."""

    def __init__(self, normal: int | None):
        self.normal = normal
        self.names = {name: component_names(spec["light"], normal) for name, spec in TENSORS.items()}
        self.values: dict[str, np.ndarray] = {}
        self.change: dict[str, np.ndarray] | None = None

    def unit(self, name: str) -> str:
        unit = "A/(V^2 s)" if name in RATES else "microA/V^2"
        return unit if self.normal is None else f"nm {unit}"

    def approximate(self, component: str) -> bool:
        return self.normal is not None and CARTESIAN[self.normal] in component[1:]

    def add(self, result, share: float, projectors: dict[str, np.ndarray] | None = None) -> None:
        """Join a pass over new points that make up ``share`` of the mesh with what was there.

        ``projectors`` turn a sum over one point per orbit into the sum over the orbits.
        """
        prefix = "" if self.normal is None else "sheet_"
        previous = self.values
        self.values = {}
        for name, spec in TENSORS.items():
            raw = np.asarray(result[prefix + spec["source"]])
            new = spec["factor"] * (raw.imag if np.iscomplexobj(raw) else raw)
            if projectors is not None:
                new = project(new, projectors[name])
            self.values[name] = share * new + (1.0 - share) * previous[name] if previous else new
        if previous:
            self.change = {name: np.abs(self.values[name] - previous[name]) for name in TENSORS}

    def symmetrize(self, projectors: dict[str, np.ndarray]) -> None:
        """Keep the part of the spectra so far that the group allows."""
        self.values = {name: project(values, projectors[name]) for name, values in self.values.items()}

    def columns(self, name: str, source: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """(omega, component) of the reported components."""
        values = (self.values if source is None else source)[name]
        return np.stack([values[(slice(None), *_index(text))] for text in self.names[name]], axis=1)


def _significant(values: np.ndarray) -> list[float]:
    """Six significant digits: the spectra's files stay small, far below any mesh error."""
    return [float(f"{value:.6g}") for value in values]


def write_spectra(context: WannierStepContext, omega: np.ndarray, spectra: _Spectra, mesh) -> None:
    """``Out/photocurrent.json`` and the four data files."""
    size = " x ".join(str(n) for n in mesh)
    tensors = {}
    for name, spec in TENSORS.items():
        columns, components = spectra.columns(name), spectra.names[name]
        tensors[name] = {
            "label": spec["label"],
            "light": spec["light"],
            "rate": name in RATES,
            "unit": spectra.unit(name),
            "approximate": [text for text in components if spectra.approximate(text)],
            "components": {text: _significant(columns[:, i]) for i, text in enumerate(components)},
        }
        lines = [
            f"# {spec['label']} under {spec['light']} light in {spectra.unit(name)}, k-mesh {size}",
            f"# {CONVENTION}",
            f"# {'omega (eV)':>12s}" + "".join(f"{text:>16s}" for text in components),
        ]
        for energy, row in zip(omega, columns, strict=True):
            lines.append(f"{energy:14.6f}" + "".join(f"{value:16.7e}" for value in row))
        target = context.workspace / OUT_DIR / f"photocurrent_{name}.dat"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json_atomic(
        context.workspace / DATA_FILE,
        {
            "omega_eV": [round(float(x), 9) for x in omega],
            "mesh": list(mesh),
            "convention": CONVENTION,
            "tensors": tensors,
        },
    )


def new_points(mesh: tuple[int, int, int], first: bool) -> np.ndarray:
    """Integer points of a Gamma-origin mesh; without ``first``, those the mesh of half as many lacks."""
    index = np.stack(np.meshgrid(*[np.arange(n) for n in mesh], indexing="ij"), axis=-1).reshape(-1, 3)
    if first:
        return index
    halved = [axis for axis in range(3) if mesh[axis] > 1]
    return index[np.any(index[:, halved] % 2, axis=1)]


def tensor_reports(
    spectra: _Spectra, omega: np.ndarray, resolved: np.ndarray, relative: float, symmetry: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Each tensor's largest values, peaks and what the last halving did to it."""
    allowed = symmetry.get("allowed")
    reports: dict[str, dict[str, Any]] = {}
    for name, spec in TENSORS.items():
        columns, components = spectra.columns(name)[resolved], spectra.names[name]
        size = np.abs(columns)
        largest = float(size.max(initial=0.0))
        at = size.argmax(axis=0)
        peaks: list[dict[str, Any]] = [
            {
                "component": text,
                "energy_eV": round(float(omega[resolved][at[i]]), 9),
                "value": float(columns[at[i], i]),
                "approximate": spectra.approximate(text),
            }
            for i, text in enumerate(components)
            if size[at[i], i] > PEAK_SHARE * largest
        ]
        peaks.sort(key=lambda row: -abs(row["value"]))
        # A tensor the crystal forbids holds the model's own noise, which no mesh settles.
        forbidden = allowed is not None and not any(text in allowed[name] for text in components)
        report: dict[str, Any] = {
            "label": spec["label"],
            "light": spec["light"],
            "unit": spectra.unit(name),
            "components": components,
            "largest": largest,
            "peaks": peaks,
            "zero_by_symmetry": forbidden,
            "tolerance": max(relative * largest, FLOORS[name]),
            "change_last_halving": None,
            "settled": forbidden,
        }
        if spectra.change is not None:
            change = float(spectra.columns(name, spectra.change)[resolved].max(initial=0.0))
            report["change_last_halving"] = change
            report["settled"] = forbidden or change <= report["tolerance"]
        reports[name] = report
    return reports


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
        if not report["zero_by_symmetry"] and before[name] > FLOORS[name]
    ]
    return min(1.0, max(shares, default=1 / 3))


def block_tolerance(widest: float, occupation: dict[str, Any], info: dict[str, Any]) -> float:
    """The degeneracy tolerance (eV): ``widest``, but never enough to join bands across the gap."""
    if "occupied_bands" not in occupation:
        return widest
    return min(widest, 0.5 * max(float(info.get("direct_gap_eV") or 0.0), 2e-9))


def edge_pairs(
    context: WannierStepContext, model: WannierModel, occupied: int, tolerance: float
) -> np.ndarray:
    """The zero-based (occupied, empty) pairs between the highest valence and the lowest conduction level.

    A level counts both its bands where they stay together over the whole zone, as inversion times
    time reversal keeps them.
    """
    low, high = max(occupied - 2, 0), min(occupied + 2, model.nbnd)
    mesh = uniform_mesh(list(first_mesh(context, EDGE_SPACING_INVA)), context.periodic)
    options = context.parallel("band edges", 2, len(mesh))
    levels = model.energies(mesh, bands=range(low, high), execution=options)
    middle = occupied - low
    valence, conduction = [occupied - 1], [occupied]
    if middle == 2 and np.max(levels[1] - levels[0]) <= tolerance:
        valence.append(occupied - 2)
    if len(levels) == middle + 2 and np.max(levels[-1] - levels[-2]) <= tolerance:
        conduction.append(occupied + 1)
    return np.array([(n, m) for n in valence for m in conduction])


def window_limit(context: WannierStepContext, info: dict[str, Any]) -> float | None:
    """The photon energy (eV) that takes the highest electron to the top of the frozen window."""
    top = context.win.dis_froz_max
    if top is None:
        return None
    highest = info.get("vbm_eV") if info.get("n_occ") and not info.get("metal") else None
    return float(top) - context.fermi - float(highest or 0.0)


def usable_reduction(context: WannierStepContext, group, symmetry: dict[str, Any], mesh) -> Reduction | None:
    """The :class:`Reduction` of ``group``, or None with a warning that says why the meshes run in full."""
    if group is None:
        reason = str(symmetry.get("reason") or "the symmetry is unknown")
    else:
        try:
            reduction = Reduction(group, context.lattice)
        except ValueError as error:
            reason = str(error)
        else:
            if reduction.fits(mesh):
                return reduction
            reason = "its operations do not map the k-mesh onto itself"
    context.record.warn(
        WARN_PHOTOCURRENT_SYMMETRY, f"the model's symmetry was not used to save k-points: {reason}"
    )
    return None


def run_wannier_photocurrent(context: WannierStepContext) -> None:
    """Integrate the four photocurrents on finer and finer meshes until they settle."""
    params, record = context.params, context.record
    started = time.time()
    budget = float(params.driver_value("time_budget_s", 0) or 0)
    omega = photon_energies(params)
    eta = 1e-3 * float(params.driver_value("photocurrent_broadening_meV", 10.0))
    # Below the broadening no photon energy is resolved.
    resolved = omega >= eta - 1e-12
    if not resolved.any():
        raise RunnerError(ERR_BAD_PARAMS, "every photon energy lies below photocurrent_broadening_meV")
    normal = film_normal(context)
    field = 1e-3 * float(params.get("photocurrent_film_field_mV_A", 0.0))
    map_energies = params.get("photocurrent_map_energies_eV")
    if normal is None and (field or map_energies):
        raise RunnerError(
            ERR_BAD_PARAMS,
            "photocurrent_film_field_mV_A and photocurrent_map_energies_eV need a model periodic in two "
            "directions",
        )
    if not context.spinors:
        record.warn(
            WARN_PHOTOCURRENT_NO_SOC,
            "the Wannier functions are not spinors: without spin-orbit coupling each spin channel of a "
            "collinear crystal keeps time reversal, so its magnetic shift and injection currents vanish, and "
            "the values are those of one spin channel",
        )
    model, position = step_model(context, normal, field)
    if position["mode"] == "full":
        note = FULL_NOTE + ("" if normal is None else FILM_NOTE)
        context.results["model"]["approximation"] = note
        record.results["approximation"] = note
    symmetry, group = symmetry_block(context, model, field)
    occupation, filled = filling(context, model, field)
    info = filled["info"]
    limit = window_limit(context, info)
    if limit is not None and omega[-1] > limit + 1e-9:
        record.warn(
            WARN_PHOTOCURRENT_WINDOW,
            f"above a photon energy of {max(limit, 0.0):.2f} eV transitions end outside the frozen window, where "
            "the model need not follow the DFT bands; raise the frozen window of the WANNIER run to go higher",
        )
    given = params.get("photocurrent_degeneracy_tol_meV")
    widest_block = 0.5 * eta if given is None else 1e-3 * float(given)
    tolerance = block_tolerance(widest_block, occupation, info)
    relative = float(params.driver_value("photocurrent_tolerance_rel", 0.02))
    refinements = int(params.get("photocurrent_max_refinements", 4))
    mesh = first_mesh(context, float(params.driver_value("photocurrent_mesh_spacing_invA", 0.06)))
    if math.prod(mesh) > MAX_MESH_POINTS:
        raise RunnerError(
            ERR_BAD_PARAMS,
            f"photocurrent_mesh_spacing_invA starts with {math.prod(mesh)} k-points (at most {MAX_MESH_POINTS})",
        )
    growth = 2 ** len(context.periodic)
    spectra = _Spectra(normal)
    maps: list[tuple[tuple[int, int, int], np.ndarray, dict[str, np.ndarray]]] = []
    options: dict[str, Any] = {}
    if map_energies:
        in_plane = {
            spec["source"]: [text for text in spectra.names[name] if not spectra.approximate(text)]
            for name, spec in TENSORS.items()
        }
        options = {"kmap_omegas": list(map_energies), "kmap_components": in_plane}
        if str(params.driver_value("photocurrent_map_transitions", "all")) == "edges":
            if "occupied_bands" not in occupation:
                raise RunnerError(
                    ERR_BAD_PARAMS, "photocurrent_map_transitions='edges' needs a gap at the filling"
                )
            pairs = edge_pairs(context, model, occupation["occupied_bands"], tolerance)
            options["kmap_band_pairs"] = pairs
    reduction = None
    if params.get("photocurrent_use_symmetry"):
        reduction = usable_reduction(context, group, symmetry, mesh)
    levels: list[dict[str, Any]] = []
    widest = 0.0
    reason = None
    while True:
        index = new_points(mesh, not levels)
        # The first mesh runs in full: what it puts where symmetry allows nothing is the model's own noise.
        thinned = reduction if levels else None
        points, weights, orbit, through = index, None, None, None
        if thinned is not None:
            kept, weights, orbit, through = thinned.orbits(index, mesh)
            points = index[kept]
        begun = time.time()
        execution = context.parallel(f"photocurrent {'x'.join(map(str, mesh))}", MATRICES_PER_K, len(points))
        try:
            result = photocurrent(
                model,
                omega,
                eta=eta,
                kpoints=points / np.asarray(mesh),
                weights=weights,
                degeneracy_tol=tolerance,
                accumulation="binned",
                sheet_axis=None if normal is None else context.folded_axes[0],
                execution=execution,
                **occupation,
                **options,
            )
        except (NumericalError, ValueError, np.linalg.LinAlgError) as failure:
            raise RunnerError(ERR_NUMERICAL, f"the photocurrent sum failed: {failure}") from failure
        spectra.add(result, len(index) / math.prod(mesh), None if thinned is None else thinned.projectors)
        widest = max(widest, float(np.max(result["max_block_splitting"])))
        if options:
            thickness = float(result.metadata["sheet_thickness_nm"])
            values = _map_values(result, thickness)
            if thinned is not None:
                components = {name: in_plane[spec["source"]] for name, spec in TENSORS.items()}
                values = thinned.unfold(values, components, orbit, through)
            maps.append((mesh, index, values))
        if not levels and group is not None:
            symmetry["forbidden"] = _forbidden(spectra, resolved, group)
            if reduction is not None:
                spectra.symmetrize(reduction.projectors)
        seconds = time.time() - begun
        reports = tensor_reports(spectra, omega, resolved, relative, symmetry)
        level: dict[str, Any] = {
            "mesh": list(mesh),
            "points": math.prod(mesh),
            "new_points": len(index),
            "computed_points": len(points),
            "seconds": round(seconds, 2),
            "largest": {name: report["largest"] for name, report in reports.items()},
        }
        if spectra.change is not None:
            level["change"] = {name: report["change_last_halving"] for name, report in reports.items()}
        levels.append(level)
        write_spectra(context, omega, spectra, mesh)
        context.log(
            f"photocurrent {'x'.join(map(str, mesh))}: "
            + ", ".join(
                f"{name} {report['largest']:.4g}"
                + (
                    ""
                    if report["change_last_halving"] is None
                    else f" (changed {report['change_last_halving']:.2g})"
                )
                for name, report in reports.items()
            )
            + f" ({seconds:.1f}s)"
        )
        if spectra.change is not None and all(report["settled"] for report in reports.values()):
            break
        upcoming = (growth - 1) * math.prod(mesh)
        # Points on the symmetry lines cost a little more than an equal share.
        ahead = upcoming if reduction is None else 1.1 * upcoming / len(reduction.group)
        if len(levels) > refinements:
            reason = f"the mesh limit was reached (photocurrent_max_refinements = {refinements})"
        elif upcoming > MAX_MESH_POINTS:
            reason = f"the next mesh adds more than {MAX_MESH_POINTS} k-points"
        elif budget and time.time() - started + TIME_MARGIN * seconds * ahead / len(points) > budget:
            reason = f"the next mesh does not fit in the time budget ({budget:.0f} s)"
        if reason is not None:
            break
        mesh = refined(mesh, context.periodic)
        if math.prod(mesh) > MAX_MAP_POINTS:
            options = {}
    if reason is not None:
        loose = [report["label"].lower() for report in reports.values() if not report["settled"]]
        record.warn(
            WARN_PHOTOCURRENT_UNCONVERGED,
            f"the spectra have not settled on the k-mesh ({', '.join(loose)}): {reason}",
        )
    if group is not None and reduction is None:
        symmetry["forbidden"] = _forbidden(spectra, resolved, group)
    symmetry["reduced"] = reduction is not None
    record.results["photocurrent"] = {
        "status": "converged" if reason is None else "not_converged",
        "reason": reason,
        "dimension": len(context.periodic),
        "film_normal": None if normal is None else CARTESIAN[normal],
        "film_field_mV_A": 1e3 * field,
        "photon_range_eV": [float(omega[0]), float(omega[-1])],
        "photon_step_eV": float(omega[1] - omega[0]) if len(omega) > 1 else None,
        "broadening_meV": 1e3 * eta,
        "line": "lorentzian, half width",
        "frozen_window_limit_eV": limit,
        "degeneracy_tol_meV": 1e3 * tolerance,
        "widest_joined_splitting_meV": 1e3 * widest,
        "filling": filled,
        "tensors": reports,
        "symmetry": symmetry,
        "position": position,
        "convention": CONVENTION,
        "data_file": DATA_FILE,
    }
    record.results["integration"] = {
        "mode": "nested_meshes",
        "points": math.prod(mesh),
        "mesh": list(mesh),
        "refinement": f"{len(levels) - 1} halvings of the first mesh",
        "levels": levels,
        "tolerance_relative": relative,
        "tolerance_floor": dict(FLOORS),
    }
    record.add_output(DATA_FILE, "Photocurrent spectra (data)", "data")
    for name, spec in TENSORS.items():
        record.add_output(
            f"{OUT_DIR}/photocurrent_{name}.dat", f"{spec['label']} ({spectra.unit(name)})", "data"
        )
    plot_spectra(context, omega, spectra, reports)
    if maps:
        write_maps(context, maps, list(map_energies or ()), spectra, symmetry.get("allowed"))
    if normal is not None:
        from .wannier_film import FilmRun, film_figures

        run = FilmRun(
            context=context,
            model=model,
            normal=normal,
            field=field,
            omega=omega,
            eta=eta,
            widest_block=widest_block,
            occupation=occupation,
            info=info,
            group=group,
            reduce=reduction is not None,
            allowed=symmetry.get("allowed"),
            meshes=[tuple(level["mesh"]) for level in levels],
            error_share=error_per_change(levels, reports),
            deadline=started + budget if budget else None,
        )
        film_figures(run)


def _forbidden(spectra: _Spectra, resolved: np.ndarray, group) -> dict[str, float]:
    """Per tensor, its largest value outside what the group allows, in its unit; in the plane for a film."""
    keep = np.ones((3, 3, 3))
    if spectra.normal is not None:
        for axis in range(3):
            np.moveaxis(keep, axis, 0)[spectra.normal] = 0.0
    return {
        name: forbidden_residual(spectra.values[name][resolved] * keep, group, spec["source"], 1.0) or 0.0
        for name, spec in TENSORS.items()
    }


def _map_values(result, thickness: float) -> dict[str, np.ndarray]:
    """``(k, energy, component)`` in the step's convention; the mean over the zone is the sheet value."""
    return {
        name: TENSORS[name]["factor"] * thickness * np.asarray(result[f"kmap_{TENSORS[name]['source']}"])
        for name in TENSORS
    }


def map_components(
    data, components: dict[str, list[str]], allowed: dict[str, list[str]] | None
) -> dict[str, int]:
    """Per tensor, the in-plane component that carries the largest current at the mapped energies.

    One that symmetry forbids can have the largest values in k, which cancel over the zone. Of those
    symmetry makes equal, the figure draws the one along a single axis, else the first.
    """
    chosen = {}
    for name, names in components.items():
        carried = np.abs(data[name].mean(axis=(0, 1), dtype=float)).max(axis=0)
        if allowed is not None:
            carried = np.where([text in allowed[name] for text in names], carried, 0.0)
        if carried.max(initial=0.0) > 0:
            equal = np.flatnonzero(carried >= 0.95 * carried.max()).tolist()
            chosen[name] = min(equal, key=lambda index: (len(set(names[index])), index))
    return chosen


def write_maps(
    context: WannierStepContext,
    maps,
    energies: list[float],
    spectra: _Spectra,
    allowed: dict[str, list[str]] | None,
) -> None:
    """``Out/photocurrent_maps.npz``: every in-plane component on the last mesh, and its figure."""
    a, b = context.periodic
    mesh = maps[-1][0]
    shape = (mesh[a], mesh[b])
    data: dict[str, Any] = {"energies_eV": np.asarray(energies), "mesh": np.asarray(shape)}
    components = {
        name: [text for text in spectra.names[name] if not spectra.approximate(text)] for name in TENSORS
    }
    for name in TENSORS:
        grid = np.zeros((*shape, len(energies), len(components[name])), dtype=np.float32)
        for size, index, values in maps:
            rows, columns = index[:, a] * (mesh[a] // size[a]), index[:, b] * (mesh[b] // size[b])
            grid[rows, columns] = values[name]
        data[name] = grid
        data[f"{name}_components"] = np.asarray(components[name])
    target = context.workspace / MAPS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **data)
    context.record.add_output(MAPS_FILE, "k-resolved photocurrents (data)", "data")
    units = {name: spectra.unit(name) for name in TENSORS}
    plot_maps(
        context, data, components, map_components(data, components, allowed), energies, spectra.normal, units
    )


def unit_text(unit: str) -> str:
    """``unit`` as a figure writes it."""
    return unit.replace("microA", "µA").replace("^2", "²").replace("nm ", "nm·")


def plot_spectra(context: WannierStepContext, omega, spectra: _Spectra, reports) -> None:
    """``Out/photocurrent.png``: the largest components of the four tensors."""
    figure = new_figure((9.0, 6.4))
    if figure is None or len(omega) < 2:
        return
    try:
        axes = figure.subplots(2, 2, sharex=True)
        order = ("shift", "magnetic_shift", "injection", "magnetic_injection")
        for axis, name in zip(axes.ravel(), order, strict=True):
            report = reports[name]
            shown = [row["component"] for row in report["peaks"][: len(LINE_PALETTE)]]
            columns = spectra.columns(name)
            for color, text in zip(LINE_PALETTE, shown):
                axis.plot(
                    omega, columns[:, spectra.names[name].index(text)], color=color, linewidth=1.2, label=text
                )
            axis.axhline(0.0, color="#888888", linewidth=0.8)
            axis.set_xlim(omega[0], omega[-1])
            axis.set_ylabel(f"{report['label']}\n({unit_text(report['unit'])})", fontsize=9)
            if report["zero_by_symmetry"]:
                axis.text(
                    0.97, 0.95, "zero by symmetry", transform=axis.transAxes, ha="right", va="top", fontsize=8
                )
            elif shown:
                axis.legend(frameon=False, fontsize=8, ncols=2)
        for axis in axes[1]:
            axis.set_xlabel("Photon energy (eV)")
        figure.tight_layout()
        save_figure(context.record, figure, "photocurrent.png", "Shift and injection currents")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"photocurrent.png skipped: {error}")


def plot_maps(
    context: WannierStepContext, data, components, chosen: dict[str, int], energies, normal, units
) -> None:
    """``Out/photocurrent_maps.png``: each tensor's ``chosen`` component, where its weight in the zone is."""
    figure = new_figure((4.0 * len(energies) + 0.8, 3.0 * max(len(chosen), 1)))
    if figure is None or not chosen:
        return
    try:
        a, b = context.periodic
        reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(context.lattice, float)).T
        plane = [axis for axis in range(3) if axis != normal]
        size = data["mesh"]
        rows, columns = np.meshgrid(*(np.arange(-(n // 2), n - n // 2) for n in size), indexing="ij")
        k = rows[..., None] / size[0] * reciprocal[a] + columns[..., None] / size[1] * reciprocal[b]
        axes = figure.subplots(len(chosen), len(energies), squeeze=False, subplot_kw={"aspect": "equal"})
        for row, (name, best) in enumerate(chosen.items()):
            grid = np.roll(data[name], (size[0] // 2, size[1] // 2), axis=(0, 1))
            for column, energy in enumerate(energies):
                axis, values = axes[row, column], grid[..., column, best]
                weight = np.abs(values)
                far = np.maximum(np.abs(k[..., plane[0]]), np.abs(k[..., plane[1]]))
                ranked = np.argsort(far, axis=None)
                inside = np.cumsum(weight.ravel()[ranked]) <= 0.95 * weight.sum()
                reach = 1.2 * float(far.ravel()[ranked][inside].max(initial=0.0)) or float(far.max())
                limit = float(np.quantile(weight[far <= reach], 0.98)) or 1.0
                shown = np.ix_(*(np.flatnonzero((far <= reach).any(axis=other)) for other in (1, 0)))
                smooth = values[shown].size <= SMOOTH_MAP_POINTS
                mesh = axis.pcolormesh(
                    k[..., plane[0]][shown],
                    k[..., plane[1]][shown],
                    values[shown],
                    cmap="RdBu_r",
                    vmin=-limit,
                    vmax=limit,
                    shading="gouraud" if smooth else "nearest",
                    rasterized=True,
                )
                bar = figure.colorbar(mesh, ax=axis, extend="both", shrink=0.85)
                bar.ax.tick_params(labelsize=7)
                bar.set_label(unit_text(units[name]), fontsize=7)
                axis.set(xlim=(-reach, reach), ylim=(-reach, reach))
                axis.set_title(
                    f"{TENSORS[name]['label']} {components[name][best]}, {energy:g} eV", fontsize=8
                )
                axis.set_xlabel(f"k$_{CARTESIAN[plane[0]]}$ (1/Å)", fontsize=8)
                axis.set_ylabel(f"k$_{CARTESIAN[plane[1]]}$ (1/Å)", fontsize=8)
                axis.tick_params(labelsize=7)
        figure.tight_layout()
        save_figure(context.record, figure, "photocurrent_maps.png", "k-resolved photocurrents")
    except Exception as error:  # a plot never fails a run
        context.record.warn(WARN_PLOT_SKIPPED, f"photocurrent_maps.png skipped: {error}")
