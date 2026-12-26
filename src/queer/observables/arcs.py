"""Surface spectra and Fermi arcs of a semi-infinite crystal cut along any lattice plane.

:func:`surface_cell` re-expresses an orthogonal hopping table in a cell whose first two vectors
span the plane (h, k, l) and whose third, t, leaves it (:mod:`queer.physics.surface_cell`), and
cuts it at a plane between atomic layers. :func:`surface_spectra` gives, at in-plane k and
energy, the spectral weight of the outermost principal layer of each of the two crystals that
cut leaves, by Sancho-Rubio decimation: ``surface`` is the face whose outward normal is the
plane's reciprocal vector h b1 + k b2 + l b3 (the (hkl) surface), ``opposite`` the other one,
``bulk`` a principal layer deep inside. A Fermi arc is a line of surface weight at fixed energy
that ends where Weyl nodes project (:func:`project_nodes`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from ..physics.surface_cell import (
    cleave_fraction,
    rehome,
    surface_basis,
    surface_kpoints,
    surface_translations,
)
from ._sampling import map_points
from .result import ObservableResult
from .surface import _decimate


@dataclass(frozen=True)
class SurfaceCell:
    """An orthogonal hopping table in a cell stacked along ``t``, cut at ``cut``.

    ``translations``/``hopping`` are the table in that cell's units after the cut; a principal
    layer is ``layers`` cells, enough to hold the longest hop along t.
    """

    miller: tuple[int, int, int]
    basis: np.ndarray
    lattice: np.ndarray
    cut: float
    translations: np.ndarray
    hopping: np.ndarray
    fermi_energy: float
    layers: int

    def __post_init__(self) -> None:
        if np.any(np.diff(self.translations[:, 2]) < 0):
            raise ValueError("the table's rows must be ordered by R3, as rehome returns them")

    @property
    def nbnd(self) -> int:
        """Orbitals of one principal layer, which sizes every matrix a k-point solves."""
        return self.layers * int(self.hopping.shape[1])

    @property
    def plane_frame(self) -> np.ndarray:
        """Orthonormal in-plane axes (rows, Cartesian): e1 along the first cell vector."""
        first = self.lattice[0] / np.linalg.norm(self.lattice[0])
        normal = np.cross(self.lattice[0], self.lattice[1])
        normal /= np.linalg.norm(normal)
        return np.array([first, np.cross(normal, first)])

    @property
    def plane_reciprocal(self) -> np.ndarray:
        """The surface zone's reciprocal vectors (rows, 1/Angstrom with 2 pi) in ``plane_frame``."""
        plane = self.lattice[:2] @ self.plane_frame.T
        return 2 * np.pi * np.linalg.inv(plane).T

    def cartesian(self, kpoints) -> np.ndarray:
        """In-plane fractional k (rows of two) in ``plane_frame`` coordinates, 1/Angstrom with 2 pi."""
        return np.asarray(kpoints, float)[:, :2] @ self.plane_reciprocal


def surface_cell(model, miller, *, positions=None, cut=None, planes=None) -> SurfaceCell:
    """``model``'s table in the cell of the plane ``miller``, cut between atomic layers.

    ``positions`` (Cartesian, one row per orbital; default the model's centres) say which side
    of the cut each orbital lies on. Without ``cut`` the crystal is cleaved at the middle of the
    widest gap between the heights of ``planes`` (Cartesian rows, e.g. the atoms; default
    ``positions``).
    """
    lattice = np.asarray(model.lattice, float)
    basis = surface_basis(miller, lattice)
    new_lattice = basis @ lattice
    if positions is None and getattr(model, "centres", None) is None:
        raise ValueError("positions are needed when the model carries no centres")
    positions = np.asarray(model.centres if positions is None else positions, float)
    if positions.shape != (model.nbnd, 3):
        raise ValueError("positions must hold one Cartesian row per orbital")
    heights = (positions @ np.linalg.inv(new_lattice))[:, 2]
    if cut is None:
        reference = positions if planes is None else np.asarray(planes, float)
        cut = cleave_fraction((reference @ np.linalg.inv(new_lattice))[:, 2])
    translations = surface_translations(model.translations, basis)
    translations, hopping, _ = rehome(translations, model.hopping_matrices, heights, float(cut))
    layers = max(1, int(np.max(np.abs(translations[:, 2]))))
    return SurfaceCell(
        miller=tuple(int(x) for x in np.asarray(miller)),
        basis=basis,
        lattice=new_lattice,
        cut=float(cut),
        translations=translations,
        hopping=hopping,
        fermi_energy=float(model.fermi_energy),
        layers=layers,
    )


def principal_blocks(cell: SurfaceCell, k_par) -> tuple[np.ndarray, np.ndarray]:
    """The principal layer's own block h0 and its coupling h1 to the next layer along t, at ``k_par``."""
    k = np.asarray(k_par, float)[:2]
    n = int(cell.hopping.shape[1])
    size = cell.layers * n
    phases = np.exp(2j * np.pi * (cell.translations[:, :2] @ k))
    shifts = cell.translations[:, 2]
    by_shift = {}
    # Rows are ordered by R3, so each shift is a view of the table, never a per-k copy of it.
    for d in range(-cell.layers, cell.layers + 1):
        rows = slice(*np.searchsorted(shifts, [d, d + 1]))
        if rows.start < rows.stop:
            by_shift[d] = np.tensordot(phases[rows], cell.hopping[rows], axes=(0, 0))
    onsite = np.zeros((size, size), complex)
    forward = np.zeros((size, size), complex)
    for source in range(cell.layers):
        for target in range(cell.layers):
            rows, columns = slice(source * n, (source + 1) * n), slice(target * n, (target + 1) * n)
            if target - source in by_shift:
                onsite[rows, columns] = by_shift[target - source]
            if cell.layers + target - source in by_shift:
                forward[rows, columns] = by_shift[cell.layers + target - source]
    return onsite, forward


def _spectra_at(cell: SurfaceCell, energies, eta, max_iterations, tolerance, k_par):
    onsite, forward = principal_blocks(cell, k_par)
    identity = np.eye(len(onsite))
    zero = np.zeros_like(onsite)
    values = np.empty((3, len(energies)))
    iterations = np.empty(len(energies), dtype=int)
    for index, energy in enumerate(energies):
        z = energy + cell.fermi_energy + 1j * eta
        # Decimation's first Green function is the layer with the crystal beyond it along +t.
        minus, plus, bulk, count = _decimate(z, onsite, forward, identity, zero, max_iterations, tolerance)
        values[:, index] = [-np.trace(green).imag / np.pi for green in (plus, minus, bulk)]
        iterations[index] = count
    return values, iterations


def surface_spectra(
    cell: SurfaceCell,
    kpoints,
    energies,
    *,
    eta: float = 0.005,
    max_iterations: int = 200,
    tolerance: float = 1e-12,
    execution=None,
) -> ObservableResult:
    """Spectral weight (states/eV per principal layer) of each face and of the bulk.

    ``kpoints`` are in-plane fractional (k1, k2) of the cell's reciprocal basis, one row per
    point; ``energies`` are relative to the model's E_F (eV); ``eta`` is the broadening (eV).
    """
    points = np.asarray(kpoints, float)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("kpoints must be rows of at least two in-plane fractional coordinates")
    energies = np.atleast_1d(np.asarray(energies, float))
    if eta <= 0:
        raise ValueError("eta must be positive")
    function = functools.partial(
        _spectra_at, cell, energies, float(eta), int(max_iterations), float(tolerance)
    )
    rows = map_points(cell, points[:, :2], function, execution)
    weights = np.stack([row[0] for row in rows], axis=-1)
    iterations = np.stack([row[1] for row in rows], axis=-1)
    return ObservableResult(
        {
            "kpoints": points[:, :2],
            "energies": energies,
            "surface": weights[0],
            "opposite": weights[1],
            "bulk": weights[2],
            "iterations": iterations,
        },
        {
            "kpoints": ("k", "plane"),
            "energies": ("energy",),
            "surface": ("energy", "k"),
            "opposite": ("energy", "k"),
            "bulk": ("energy", "k"),
            "iterations": ("energy", "k"),
        },
        {
            "kpoints": "fractional_reciprocal",
            "energies": "eV",
            "surface": "states/eV/principal_layer",
            "opposite": "states/eV/principal_layer",
            "bulk": "states/eV/principal_layer",
            "iterations": "1",
        },
        {
            "miller": list(cell.miller),
            "basis": cell.basis.tolist(),
            "cut": cell.cut,
            "principal_layer_cells": cell.layers,
            "eta_eV": float(eta),
            "faces": {
                "surface": "outward normal along h b1 + k b2 + l b3",
                "opposite": "outward normal against it",
            },
        },
    )


def project_nodes(cell: SurfaceCell, kpoints, chirality, *, tolerance_invA: float = 1e-3) -> list[dict]:
    """Nodes (fractional k of the bulk cell, rows) projected into the surface zone, coincident ones merged.

    Each entry gives the in-plane fractional k in [-1/2, 1/2), its Cartesian position in
    ``plane_frame`` (1/Angstrom with 2 pi), the members and their net chirality: the net number
    of Fermi arcs that end there.
    """
    plane = surface_kpoints(kpoints, cell.basis)[:, :2]
    plane = plane - np.floor(plane + 0.5)
    reciprocal = cell.plane_reciprocal
    groups: list[dict] = []
    for index, (point, charge) in enumerate(zip(plane, chirality, strict=True)):
        for group in groups:
            delta = point - group["k_plane"]
            delta -= np.rint(delta)
            if np.linalg.norm(delta @ reciprocal) <= tolerance_invA:
                group["members"].append(index)
                group["net_chirality"] += int(charge)
                break
        else:
            groups.append({"k_plane": point, "members": [index], "net_chirality": int(charge)})
    for group in groups:
        group["k_cart_invA"] = (group["k_plane"] @ reciprocal).tolist()
        group["k_plane"] = group["k_plane"].tolist()
    return groups
