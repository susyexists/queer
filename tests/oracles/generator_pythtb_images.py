"""Where the images of a Wannier model's long hops go.

Part of the PythTB driver (``engines/pythtb_core.py``): imported in-cluster as
``engines.pythtb_images`` and staged next to the driver as
``_pythtb_images.py``. Numpy only.

A Wannier run on a k-mesh fixes a hop only up to a multiple of its supercell,
and images that are equally near share it. At the run's own k-points every
choice gives the same levels; between them the choice is the interpolation.

* ``atoms``: a function takes its images from the atom it sits on. The
  functions of one atom then share their hops alike, which is what keeps the
  crystal's symmetry and makes the result independent of how the orbital axes
  of an atom are drawn. A function's own centre cannot decide that: it is one
  diagonal element of the atom's position matrix, and other axes move it.
* ``recompute``: wannier90's own rule, from each function's own centre.
* ``wsvec_file``: the images wannier90 wrote to ``_wsvec.dat``.
* ``off``: every hop stays where ``_hr.dat`` lists it.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Table = Tuple[np.ndarray, np.ndarray]

# wannier90's tie tolerance (A), and the one for atoms: they sit where the .win
# puts them, rounded, so a tie between two of them is exact only to that.
DEFAULT_TIE_TOLERANCE_A = 1e-5
SITE_TIE_TOLERANCE_A = 1e-2
SCORE_KEYS = ("in_window_max_meV", "in_window_rms_meV", "max_meV")


def hermiticity_error(R: np.ndarray, H: np.ndarray) -> float:
    """max |H(-R) - H(R)^dagger| over the table (a partner missing counts fully)."""
    index = {tuple(int(x) for x in r): i for i, r in enumerate(R)}
    worst = 0.0
    for r, i in index.items():
        j = index.get(tuple(-x for x in r))
        if j is None:
            worst = max(worst, float(np.abs(H[i]).max()))
            continue
        worst = max(worst, float(np.abs(H[j] - H[i].conj().T).max()))
    return worst


def ws_unfold(
    R: np.ndarray,
    H: np.ndarray,
    centres_cart: np.ndarray,
    lattice: Sequence[Sequence[float]],
    mp_grid: Sequence[int],
    *,
    search_size: int = 2,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply wannier90's ``use_ws_distance`` correction to a hopping table.

    wannier90 3.x (ws_distance.F90) moves each hopping (R, i, j) to the
    supercell images R + T (T a multiple of mp_grid) that put Wannier function j
    nearest to Wannier function i, splitting it evenly when several images tie
    within ``tol``. The distances use the centres exactly as ``_centres.xyz``
    holds them (``translate_home_cell = false``): on wannier90 3.1's silicon
    example this reproduces its own ``_wsvec.dat`` table entry for entry, while
    folding the centres into the home cell first is off by 1.7 eV.
    Returns the unfolded table. ``H`` may carry trailing axes (nR, N, N, ...),
    e.g. H stacked with the position matrices, which then share each hop's
    images exactly.
    """
    lat = np.asarray(lattice, float)
    taus = np.asarray(centres_cart, float).reshape(-1, 3)
    n = np.arange(-int(search_size), int(search_size) + 1)
    grid = np.stack(np.meshgrid(n, n, n, indexing="ij"), axis=-1).reshape(-1, 3)
    shifts = grid * np.asarray(mp_grid, dtype=int)[None, :]
    shifts_cart = shifts @ lat
    shift_sq = np.einsum("tk,tk->t", shifts_cart, shifts_cart)
    diff0 = taus[None, :, :] - taus[:, None, :]  # [i, j] = tau_j - tau_i
    out: Dict[Tuple[int, int, int], np.ndarray] = {}
    trailing = (None,) * (np.ndim(H) - 3)
    for r, h in zip(np.asarray(R, int), H):
        vec = diff0 + (r @ lat)[None, None, :]
        d2 = (
            np.einsum("ijk,ijk->ij", vec, vec)[None, :, :]
            + 2.0 * np.einsum("ijk,tk->tij", vec, shifts_cart)
            + shift_sq[:, None, None]
        )
        dist = np.sqrt(np.maximum(d2, 0.0))
        nearest = dist.min(axis=0)
        mask = np.abs(dist - nearest[None]) < tol
        ndeg = mask.sum(axis=0)
        weight = np.asarray(h, complex) / ndeg[(Ellipsis,) + trailing]
        for t in np.nonzero(mask.any(axis=(1, 2)))[0]:
            key = tuple(int(x) for x in (r + shifts[t]))
            contrib = np.where(mask[t][(Ellipsis,) + trailing], weight, 0.0)
            if key in out:
                out[key] += contrib
            else:
                out[key] = contrib.astype(complex)
    keys = sorted(out)
    return np.asarray(keys, dtype=int).reshape(-1, 3), np.stack([out[k] for k in keys])


def parse_wsvec(text: str) -> Dict[Tuple[int, int, int, int, int], np.ndarray]:
    """``wannier90_wsvec.dat`` -> {(R1, R2, R3, i, j) (0-based i, j): shifts (ndeg, 3)}."""
    lines = (text or "").splitlines()
    out: Dict[Tuple[int, int, int, int, int], np.ndarray] = {}
    pos = 1 if lines and lines[0].lstrip().startswith("#") else 0
    while pos < len(lines):
        head = lines[pos].split()
        if len(head) < 5:
            pos += 1
            continue
        r1, r2, r3, i, j = (int(x) for x in head[:5])
        ndeg = int(lines[pos + 1].split()[0])
        shifts = [[int(x) for x in lines[pos + 2 + d].split()[:3]] for d in range(ndeg)]
        out[(r1, r2, r3, i - 1, j - 1)] = np.asarray(shifts, dtype=int).reshape(-1, 3)
        pos += 2 + ndeg
    return out


def ws_unfold_from_wsvec(
    R: np.ndarray,
    H: np.ndarray,
    wsvec: Dict[Tuple[int, int, int, int, int], np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """``ws_unfold`` driven by wannier90's own wsvec file instead of a recompute.

    Like ``ws_unfold``, ``H`` may carry trailing axes (nR, N, N, ...).
    """
    out: Dict[Tuple[int, int, int], np.ndarray] = {}
    n = H.shape[1]
    tail = tuple(np.shape(H)[3:])
    for r, h in zip(np.asarray(R, int), H):
        for i in range(n):
            for j in range(n):
                shifts = wsvec.get((int(r[0]), int(r[1]), int(r[2]), i, j))
                if shifts is None or not len(shifts):
                    shifts = np.zeros((1, 3), dtype=int)
                share = h[i, j] / len(shifts)
                for s in shifts:
                    key = (int(r[0] + s[0]), int(r[1] + s[1]), int(r[2] + s[2]))
                    block = out.get(key)
                    if block is None:
                        block = out[key] = np.zeros((n, n) + tail, complex)
                    block[i, j] += share
    keys = sorted(out)
    return np.asarray(keys, dtype=int).reshape(-1, 3), np.stack([out[k] for k in keys])


def read_centres(text: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """``_centres.xyz`` -> the functions' centres (the ``X`` rows), the atoms' species and their positions."""
    centres: List[List[float]] = []
    species: List[str] = []
    atoms: List[List[float]] = []
    for line in (text or "").splitlines()[2:]:
        fields = line.split()
        if len(fields) < 4:
            continue
        point = [float(x) for x in fields[1:4]]
        if fields[0] == "X":
            centres.append(point)
        else:
            species.append(fields[0])
            atoms.append(point)
    return (
        np.asarray(centres, float).reshape(-1, 3),
        species,
        np.asarray(atoms, float).reshape(-1, 3),
    )


def structure_atoms(structure: Any) -> np.ndarray:
    """The atoms of the step's ``structure`` (Cartesian A), or none."""
    try:
        atoms = np.asarray(structure["cart"], float).reshape(-1, 3)
        if len(structure["species"]) == len(atoms):
            return atoms
    except (TypeError, KeyError, ValueError):
        pass
    return np.zeros((0, 3))


def site_positions(
    centres: np.ndarray, atoms: np.ndarray, lattice: Sequence[Sequence[float]]
) -> Tuple[np.ndarray, np.ndarray]:
    """One position per function for the image search: the atom it sits on.

    A function takes the nearest periodic image of its nearest atom when every
    other atom image is more than twice as far; any other function, such as a
    bond-centred one, keeps its own centre. Returns the positions and each
    function's atom, -1 for its own centre.
    """
    cell = np.asarray(lattice, float)
    taus = np.asarray(centres, float).reshape(-1, 3)
    sites = np.asarray(atoms, float).reshape(-1, 3)
    positions, index = taus.copy(), np.full(len(taus), -1)
    if not len(sites):
        return positions, index
    inverse = np.linalg.inv(cell)
    near = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), axis=-1)
    near = near.reshape(-1, 3)
    for orbital, tau in enumerate(taus):
        home = np.round((tau - sites) @ inverse)
        images = sites[:, None, :] + (home[:, None, :] + near[None, :, :]) @ cell
        distances = np.linalg.norm(images - tau, axis=-1).reshape(-1)
        nearest, second = np.argpartition(distances, 1)[:2]
        if 2 * distances[nearest] < distances[second]:
            positions[orbital] = images.reshape(-1, 3)[nearest]
            index[orbital] = nearest // len(near)
    return positions, index


class HopImages:
    """The image rule of one model: chosen once, applied to every table on its R set."""

    def __init__(
        self,
        win: Dict[str, Any],
        lattice: Sequence[Sequence[float]],
        centres: np.ndarray,
        atoms: np.ndarray,
        wsvec_path: str,
        requested: Any = None,
        hint: Any = None,
    ):
        self.win = win
        self.lattice = np.asarray(lattice, float)
        self.centres = np.asarray(centres, float)
        self.requested = str(requested or "auto").lower()
        self.wsvec_path = wsvec_path
        # Whether the WANNIER run left a wsvec record, so used wannier90's own rule.
        self.hint = hint
        self.mode = "off"
        self.warnings: List[str] = []
        # The closest of wannier90's own rules to its bands, when the atoms place
        # the images: whether the staged files belong together.
        self.file_deviation: Optional[Dict[str, Any]] = None
        self.positions, self.atom = self.centres, np.full(len(self.centres), -1)
        self.by_atoms = self.requested in ("auto", "atoms") and bool(win.get("mp_grid"))
        if self.by_atoms and not len(atoms):
            self.by_atoms = False
            self.warnings.append(
                "The centres file lists no atoms and the step has no structure: the "
                "images of the hops follow wannier90's own rule, which can break the "
                "crystal's symmetry between its k-points."
            )
        if self.by_atoms:
            self.positions, self.atom = site_positions(
                self.centres, atoms, self.lattice
            )

    @classmethod
    def read(
        cls,
        win: Dict[str, Any],
        lattice: Sequence[Sequence[float]],
        centres_path: str,
        wsvec_path: str,
        params: Dict[str, Any],
    ) -> "HopImages":
        """From the staged files; the atoms are those the centres file lists, else
        those of the step's ``structure``."""
        with open(centres_path) as handle:
            centres, _, atoms = read_centres(handle.read())
        if not len(atoms):
            atoms = structure_atoms(params.get("structure"))
        requested, hint = params.get("ws_correction"), params.get("ws_hint")
        return cls(win, lattice, centres, atoms, wsvec_path, requested, hint)

    def centres_text(self) -> str:
        """The ``_centres.xyz`` that puts PythTB's orbitals where the images are counted from."""
        rows = [f"X {x!r} {y!r} {z!r}" for x, y, z in self.positions.tolist()]
        return "\n".join([str(len(rows)), "orbital positions", *rows]) + "\n"

    def unfold(self, mode: str, R: np.ndarray, H: np.ndarray) -> Table:
        """``H`` (nR, N, N, ...) with the images of one rule."""
        if mode == "off":
            return R, H
        if mode == "wsvec_file":
            with open(self.wsvec_path) as handle:
                return ws_unfold_from_wsvec(R, H, parse_wsvec(handle.read()))
        tol = float(self.win.get("ws_distance_tol") or DEFAULT_TIE_TOLERANCE_A)
        where = self.centres
        if mode == "atoms":
            where, tol = self.positions, max(tol, SITE_TIE_TOLERANCE_A)
        return ws_unfold(
            R,
            H,
            where,
            self.lattice,
            self.win["mp_grid"],
            search_size=int(self.win.get("ws_search_size") or 2),
            tol=tol,
        )

    def apply(self, R: np.ndarray, stack: np.ndarray) -> Table:
        """The chosen rule on another table of the same R set."""
        return self.unfold(self.mode, R, stack)

    def choose(
        self,
        R: np.ndarray,
        H: np.ndarray,
        score: Optional[Callable[[np.ndarray, np.ndarray], Dict[str, Any]]],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """The corrected table and its report. ``score`` judges a table against
        wannier90's own bands (None when they were not staged)."""
        report: Dict[str, Any] = {"requested": self.requested}
        if self.by_atoms:
            table = self._by_atoms(R, H, score, report)
        else:
            table = self._by_wannier90(R, H, score, report)
        self.mode = report["mode"]
        if self.mode != "off":
            report["hermiticity_error"] = hermiticity_error(*table)
        return table[0], table[1], report

    def _by_atoms(self, R, H, score, report: Dict[str, Any]) -> Table:
        offsets = np.linalg.norm(self.positions - self.centres, axis=1)
        report.update(
            mode="atoms",
            functions_on_atoms=int(np.count_nonzero(self.atom >= 0)),
            functions_on_own_centres=int(np.count_nonzero(self.atom < 0)),
            largest_centre_offset_A=float(offsets.max()),
        )
        if self.requested == "auto":
            report["selected_by"] = "atoms_known"
        table = self.unfold("atoms", R, H)
        if score is not None:
            scores = {
                name: score(*self.unfold(name, R, H)) for name in ("off", "recompute")
            }
            best = closest(scores)
            self.file_deviation = dict(scores[best], rule=best)
            scores["atoms"] = score(*table)
            report["scores"] = _shown(scores)
        return table

    def _by_wannier90(self, R, H, score, report: Dict[str, Any]) -> Table:
        mode = self.requested
        if mode in ("auto", "file") and os.path.exists(self.wsvec_path):
            report["mode"] = "wsvec_file"
            return self.unfold("wsvec_file", R, H)
        has_mesh = bool(self.win.get("mp_grid"))
        if not has_mesh and mode != "off":
            self.warnings.append(
                "The .win has neither mp_grid nor a kpoints block: the Wigner-Seitz "
                "correction cannot be recomputed and is off."
            )
        if mode == "off" or not has_mesh:
            report["mode"] = "off"
            return R, H
        if mode == "recompute":
            report["mode"] = "recompute"
            return self.unfold("recompute", R, H)
        # auto without atoms: whichever of wannier90's rules gives its own bands.
        if score is not None:
            tables = {name: self.unfold(name, R, H) for name in ("off", "recompute")}
            scores = {name: score(*table) for name, table in tables.items()}
            best = closest(scores)
            report.update(mode=best, selected_by="band_dat", scores=_shown(scores))
            return tables[best]
        use = self.hint is not False and self.win.get("use_ws_distance") is not False
        name = "recompute" if use else "off"
        report.update(
            mode=name,
            selected_by="ws_hint" if self.hint is not None else "wannier90_3_default",
        )
        if name != "off":
            self.warnings.append(
                "No wannier90_band.dat to check the Wigner-Seitz correction against; "
                "it was recomputed assuming wannier90 3.x defaults."
            )
        return self.unfold(name, R, H)


def closest(scores: Dict[str, Dict[str, Any]]) -> str:
    """The rule nearest wannier90's own bands, its default when two tie."""
    return min(
        scores,
        key=lambda n: (scores[n]["in_window_max_meV"] or 0.0, n != "recompute"),
    )


def _shown(scores: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {name: {key: s[key] for key in SCORE_KEYS} for name, s in scores.items()}
