"""Orbital-resolved Wannier Wigner--Seitz images, without producer packages."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import permutations
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from ..geometry.lattice import validated_lattice

if TYPE_CHECKING:
    from .wannier import WannierData, WignerSeitzData

WSKey = tuple[int, int, int, int, int]

# Images of a hop between two sites tie within this distance (Å): above the rounding of a
# relaxed structure's coordinates, far below the extent of a Wannier function.
SITE_TIE_TOLERANCE_A = 1e-2


def _row_keys(rows) -> tuple[np.ndarray, np.ndarray, list[int]] | None:
    """One int64 per row of integers, in the rows' lexicographic order, with the lower bounds and
    spans of the columns; None where int64 cannot hold it."""
    if not len(rows):
        return None
    low, high = rows.min(axis=0), rows.max(axis=0)
    spans = [int(b) - int(a) + 1 for a, b in zip(low, high, strict=True)]
    if prod(spans) >= 2**62:
        return None
    keys = np.zeros(len(rows), np.int64)
    for column, (start, span) in enumerate(zip(low, spans, strict=True)):
        keys *= span
        keys += rows[:, column] - start
    return keys, low, spans


def _unique_rows(rows) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(rows, axis=0, return_inverse=True)`` of integer rows, without sorting rows."""
    packed = _row_keys(rows)
    if packed is None:
        vectors, inverse = np.unique(rows, axis=0, return_inverse=True)
        return vectors, inverse.reshape(-1)
    keys, low, spans = packed
    if prod(spans) <= max(1024, 4 * len(keys)):
        present = np.zeros(prod(spans), bool)
        present[keys] = True
        found = np.flatnonzero(present)
        inverse = (np.cumsum(present) - 1)[keys]
    else:
        found, inverse = np.unique(keys, return_inverse=True)
    vectors = np.empty((len(found), len(spans)), np.int64)
    for column in range(len(spans) - 1, -1, -1):
        found, vectors[:, column] = np.divmod(found, spans[column])
    return vectors + low, inverse.reshape(-1)


class PackedWignerSeitzShifts(Mapping[WSKey, np.ndarray]):
    """File images stored as integer arrays with the native one-based keys.

    Iteration and normalization do not materialize a Python dictionary of the
    millions of orbital pairs in a production Wannier file.
    """

    def __init__(self, entries, shifts, *, source="wsvec", chunk_size=65536):
        entries = np.asarray(entries, dtype=np.int64).reshape(-1, 6)
        shifts = np.asarray(shifts, dtype=np.int64).reshape(-1, 3)
        self.entries = entries
        self.offsets = np.r_[0, np.cumsum(entries[:, 5], dtype=np.int64)]
        self.images = shifts
        self.chunk_size = int(chunk_size)
        if np.any(entries[:, 5] < 1) or self.offsets[-1] != len(shifts):
            raise ValueError(f"{source}: truncated wsvec entry or nonpositive shift count")
        self._order = self._sorted_entries(source)
        self._check_images(source)
        for array in (entries, self.offsets, shifts, self._order):
            array.setflags(write=False)

    def _sorted_entries(self, source):
        """The lexicographic order of the keys, which must be distinct."""
        packed = _row_keys(self.entries[:, :5])
        if packed is None:
            order = np.lexsort(tuple(self.entries[:, column] for column in range(4, -1, -1)))
            ordered = self.entries[order, :5]
            repeated = np.any(np.all(ordered[1:] == ordered[:-1], axis=1))
        else:
            keys = packed[0]
            if np.all(keys[1:] > keys[:-1]):  # the order wannier90 writes
                return np.arange(len(keys))
            order = np.argsort(keys, kind="stable")
            keys = keys[order]
            repeated = np.any(keys[1:] == keys[:-1])
        if repeated:
            raise ValueError(f"{source}: duplicate wsvec entry")
        return order

    def _check_images(self, source):
        """The images of one entry must be distinct."""
        counts = self.entries[:, 5]
        several = np.flatnonzero(counts > 1)
        if not len(several):
            return
        rows = np.empty((int(counts[several].sum()), 4), np.int64)
        rows[:, 0] = np.repeat(several, counts[several])
        rows[:, 1:] = self.images[np.repeat(counts > 1, counts)]
        packed = _row_keys(rows)
        if packed is None:
            order = np.lexsort(tuple(rows[:, column] for column in range(3, -1, -1)))
            ordered = rows[order]
            repeated = ordered[1:][np.all(ordered[1:] == ordered[:-1], axis=1), 0]
        else:
            order = np.argsort(packed[0], kind="stable")
            keys = packed[0][order]
            repeated = rows[order[1:][keys[1:] == keys[:-1]], 0]
        if len(repeated):
            raise ValueError(f"{source}: duplicate equivalent shifts at entry {int(repeated.min()) + 1}")

    def __len__(self):
        return len(self.entries)

    @classmethod
    def from_mapping(cls, mapping):
        if isinstance(mapping, cls):
            return mapping
        entries = np.empty((len(mapping), 6), dtype=np.int64)
        blocks = []
        for index, (key, values) in enumerate(mapping.items()):
            raw = np.asarray(values)
            if (
                not isinstance(key, tuple)
                or len(key) != 5
                or any(not isinstance(value, (int, np.integer)) for value in key)
                or raw.ndim != 2
                or raw.shape[1] != 3
                or raw.dtype.kind not in "iu"
            ):
                raise ValueError("wsvec shifts require integer translation/orbital keys and image vectors")
            entries[index, :5], entries[index, 5] = key, len(raw)
            blocks.append(raw)
        return cls(entries, np.concatenate(blocks) if blocks else np.empty((0, 3), np.int64))

    def __iter__(self):
        for row in self.entries:
            yield tuple(int(value) for value in row[:5])

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 5:
            raise KeyError(key)
        if any(not isinstance(value, (int, np.integer)) for value in key):
            raise KeyError(key)
        key = tuple(int(value) for value in key)
        lo, hi = 0, len(self._order)
        while lo < hi:
            mid = (lo + hi) // 2
            candidate = tuple(int(value) for value in self.entries[self._order[mid], :5])
            if candidate < key:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(self._order):
            raise KeyError(key)
        index = int(self._order[lo])
        if tuple(int(value) for value in self.entries[index, :5]) != key:
            raise KeyError(key)
        return self.images[self.offsets[index] : self.offsets[index + 1]]

    def _source_rows(self, data):
        expected = len(data.translations) * data.nbnd**2
        if len(self) != expected:
            raise ValueError("wsvec translation/orbital keys do not match the HR file")
        lookup = {tuple(row): index for index, row in enumerate(data.translations)}
        if len(lookup) != len(data.translations):
            raise ValueError("wsvec translation/orbital keys do not match the HR file")
        for start in range(0, len(self), self.chunk_size):
            rows = self.entries[start : start + self.chunk_size]
            if np.any(rows[:, 3:5] < 1) or np.any(rows[:, 3:5] > data.nbnd):
                raise ValueError("wsvec translation/orbital keys do not match the HR file")
            vectors, _ = _unique_rows(rows[:, :3])
            if any(tuple(row) not in lookup for row in vectors):
                raise ValueError("wsvec translation/orbital keys do not match the HR file")
        # Distinct entries, the expected count and valid indices certify coverage.
        return lookup

    def _image_chunks(self):
        """Entries and images, one row per image, in bounded pieces."""
        for start in range(0, len(self.images), self.chunk_size):
            stop = min(start + self.chunk_size, len(self.images))
            first = int(np.searchsorted(self.offsets, start, side="right")) - 1
            last = int(np.searchsorted(self.offsets, stop, side="left"))
            counts = np.diff(np.clip(self.offsets[first : last + 1], start, stop))
            yield np.repeat(self.entries[first:last], counts, axis=0), self.images[start:stop]

    def normalized_operator_arrays(self, data, arrays):
        """Scatter shared image weights into separately allocated operators."""
        source_lookup = self._source_rows(data)
        output_keys = set()
        for rows, images in self._image_chunks():
            output_keys.update(map(tuple, _unique_rows(rows[:, :3] + images)[0]))
        ordered = sorted(output_keys)
        lookup = {key: index for index, key in enumerate(ordered)}
        outputs = [np.zeros((len(ordered),) + values.shape[1:], complex) for values in arrays]
        # (translation, m, n) as one index: a scatter over flat arrays avoids the generic loop.
        pairs = data.nbnd**2
        flat_arrays = [values.reshape(len(values) * pairs, -1) for values in arrays]
        flat_outputs = [output.reshape(len(ordered) * pairs, -1) for output in outputs]
        for rows, images in self._image_chunks():
            vectors, inverse = _unique_rows(rows[:, :3])
            source = np.array([source_lookup[tuple(row)] for row in vectors], dtype=np.int64)[inverse]
            vectors, inverse = _unique_rows(rows[:, :3] + images)
            destination = np.array([lookup[tuple(row)] for row in vectors], dtype=np.int64)[inverse]
            pair = (rows[:, 3] - 1) * data.nbnd + rows[:, 4] - 1
            weight = 1.0 / (data.degeneracies[source] * rows[:, 5])
            for values, output in zip(flat_arrays, flat_outputs, strict=True):
                scaled = values[source * pairs + pair] * weight[:, None]
                for column in range(output.shape[1]):
                    np.add.at(output[:, column], destination * pairs + pair, scaled[:, column])
        return np.asarray(ordered, dtype=np.int64), outputs

    def normalized_matrices(self, data, matrices):
        translations, outputs = self.normalized_operator_arrays(data, (matrices,))
        return translations, outputs[0]


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        integer = int(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if integer < 1 or integer != value:
        raise ValueError(f"{name} must be a positive integer")
    return integer


class ComputedWignerSeitzShifts(Mapping[WSKey, np.ndarray]):
    """Compact read-only equivalent of a complete ``_wsvec.dat`` mapping.

    Offsets index candidate image IDs for each translation/orbital pair. This
    avoids one Python array and tuple per pair in large Wannier models. Orbital
    keys remain one-based, matching the native file reader.
    """

    def __init__(self, translations, nbnd, candidates, offsets, image_ids, pair_chunk):
        self.translations = translations
        self.nbnd = nbnd
        self.candidates = candidates
        self.offsets = offsets
        self.image_ids = image_ids
        self.pair_chunk = pair_chunk
        self._translation_index = {tuple(row): i for i, row in enumerate(translations)}
        for array in (translations, candidates, offsets, image_ids):
            array.setflags(write=False)

    def __len__(self) -> int:
        return len(self.translations) * self.nbnd**2

    def __iter__(self) -> Iterator[WSKey]:
        for row in self.translations:
            for m in range(1, self.nbnd + 1):
                for n in range(1, self.nbnd + 1):
                    yield int(row[0]), int(row[1]), int(row[2]), m, n

    def __getitem__(self, key: WSKey) -> np.ndarray:
        if not isinstance(key, tuple) or len(key) != 5:
            raise KeyError(key)
        index = self._translation_index.get(key[:3])
        m, n = key[3:]
        if index is None or not 1 <= m <= self.nbnd or not 1 <= n <= self.nbnd:
            raise KeyError(key)
        if int(m) != m or int(n) != n:
            raise KeyError(key)
        pair = index * self.nbnd**2 + (int(m) - 1) * self.nbnd + int(n) - 1
        result = self.candidates[self.image_ids[self.offsets[pair] : self.offsets[pair + 1]]]
        result.setflags(write=False)
        return result

    def normalized_matrices(self, data: WannierData, matrices):
        """Apply image and HR weights without expanding millions of keys."""
        translations = np.asarray(data.translations)
        if data.nbnd != self.nbnd or len(translations) != len(self.translations):
            raise ValueError("wsvec translation/orbital keys do not match the HR file")
        keys = [tuple(row) for row in translations]
        if len(set(keys)) != len(keys) or set(keys) != set(self._translation_index):
            raise ValueError("wsvec translation/orbital keys do not match the HR file")
        pair_count = self.nbnd**2
        output_keys = set()
        for translation, key in zip(translations, keys, strict=True):
            index = self._translation_index[key]
            a, b = self.offsets[[index * pair_count, (index + 1) * pair_count]]
            for candidate in np.unique(self.image_ids[a:b]):
                output_keys.add(tuple(translation + self.candidates[candidate]))
        ordered = sorted(output_keys)
        lookup = {key: index for index, key in enumerate(ordered)}
        # Allocate the returned Fourier table once; a dictionary of full blocks
        # followed by stacking would temporarily double the largest allocation.
        output = np.zeros((len(ordered),) + matrices.shape[1:], dtype=np.complex128)
        for input_index, (translation, key) in enumerate(zip(translations, keys, strict=True)):
            index = self._translation_index[key]
            values = matrices[input_index].reshape((pair_count,) + matrices.shape[3:])
            for start in range(0, pair_count, self.pair_chunk):
                stop = min(start + self.pair_chunk, pair_count)
                a = index * pair_count + start
                b = index * pair_count + stop
                counts = np.diff(self.offsets[a : b + 1])
                image_ids = self.image_ids[self.offsets[a] : self.offsets[b]]
                pair_ids = np.repeat(np.arange(start, stop), counts)
                divisor = data.degeneracies[input_index] * counts
                weighted = values[start:stop] / divisor.reshape((-1,) + (1,) * (matrices.ndim - 3))
                for candidate in np.unique(image_ids):
                    selected = pair_ids[image_ids == candidate]
                    destination = lookup[tuple(translation + self.candidates[candidate])]
                    block = output[destination].reshape(values.shape)
                    # Each orbital pair occurs once per distinct candidate.
                    block[selected] += weighted[selected - start]
        return np.asarray(ordered, dtype=np.int64), output


def _search_walks(supercell) -> list[tuple[list[int], np.ndarray]]:
    """Axis orders (inner, middle, outer) with the Cholesky factor of each, longest plane spacing outermost first.

    In an order's factor ``u`` (upper triangular, ``G = u.T @ u``), the squared
    length of ``x @ basis`` is ``sum_i (sum_{j>=i} u[i, j] x_j)**2``.
    """
    spacing = 1 / np.linalg.norm(np.linalg.inv(supercell), axis=0)
    walks = []
    for order in sorted(permutations(range(3)), key=lambda axes: tuple(-spacing[list(axes)])):
        axes = list(order[::-1])
        basis = supercell[axes]
        walks.append((axes, np.linalg.cholesky(basis @ basis.T).T))
    return walks


def _integers_outside(low, high, search):
    """Whether ``[low, high]``, widened against rounding, holds an integer outside ``[-search, search]``."""
    first = np.ceil(low - 1e-9)
    last = np.floor(high + 1e-9)
    return (first <= last) & ((first < -search) | (last > search))


def _images_within_search(fractional, radius, walks, search) -> bool:
    """Whether every supercell image within ``radius`` of each pair lies in the searched cube.

    Image ``n`` of a pair sits at ``(n + fractional) @ supercell``. A
    Fincke--Pohst walk bounds one coordinate at a time from the integer values
    of the coordinates outside it. That decides a supercell much longer along
    one axis than the others, where the per-axis plane bound lets the short
    axes run out to half the long axis. A pair is certified by the first axis
    order whose intervals all stay within ``[-search, search]``. The radii and
    intervals are widened, so rounding can refuse a pair but never certify one.
    """
    levels = np.arange(-search, search + 1, dtype=float)
    radius_sq = np.asarray(radius, float) ** 2 * (1 + 1e-9)
    pending = np.ones(len(radius_sq), dtype=bool)
    for axes, u in walks:
        f = fractional[pending][:, axes]
        r2 = radius_sq[pending]
        # Outer coordinate x2 = n2 + f2: |u22 x2| <= r.
        half = np.sqrt(r2) / u[2, 2]
        escapes = _integers_outside(-f[:, 2] - half, -f[:, 2] + half, search)
        x2 = levels + f[:, 2:3]
        rest = r2[:, None] - (u[2, 2] * x2) ** 2
        # Middle, for each n2 in the cube: |u11 x1 + u12 x2| <= sqrt(rest).
        centre = -u[1, 2] * x2 / u[1, 1] - f[:, 1:2]
        half = np.sqrt(np.maximum(rest, 0)) / u[1, 1]
        escapes |= np.any((rest >= 0) & _integers_outside(centre - half, centre + half, search), axis=1)
        x1 = levels + f[:, 1:2]
        rest = rest[:, :, None] - (u[1, 1] * x1[:, None, :] + u[1, 2] * x2[:, :, None]) ** 2
        # Inner, for each (n2, n1) in the cube: |u00 x0 + u01 x1 + u02 x2| <= sqrt(rest).
        centre = -(u[0, 1] * x1[:, None, :] + u[0, 2] * x2[:, :, None]) / u[0, 0] - f[:, 0, None, None]
        half = np.sqrt(np.maximum(rest, 0)) / u[0, 0]
        escapes |= np.any((rest >= 0) & _integers_outside(centre - half, centre + half, search), axis=(1, 2))
        pending[np.flatnonzero(pending)[~escapes]] = False
        if not pending.any():
            return True
    return False


def recompute_wsvec(
    data: WannierData,
    centres,
    lattice,
    mp_grid,
    *,
    search_size=2,
    distance_tolerance=1e-5,
    chunk_bytes=32_000_000,
) -> WignerSeitzData:
    """Reconstruct orbital-dependent Wannier90 WS supercell images natively.

    For ``<i,0|H|j,R>``, retain every supercell shift ``T=n*mp_grid`` whose
    Cartesian distance ``|(R+T)@lattice + centre_j-centre_i|`` is within the
    positive tolerance (Å) of the nearest image. Centres are Cartesian Å and
    must retain the original Wannier home cells. Lattice vectors are rows.

    Search integers span ``[-search_size,search_size]`` on all three axes.
    A reciprocal-plane bound verifies that no omitted image can tie or beat
    the selected images, and where it is inconclusive an exact lattice walk
    over the images within that distance does; increase ``search_size`` if
    neither is conclusive.
    ``chunk_bytes`` bounds estimated temporary distance workspace, excluding
    inputs and the returned compact numeric mapping. Normalization retains
    that chunk layout and applies both HR degeneracy and image weights once.
    """
    from .wannier import WignerSeitzData

    search = _positive_integer(search_size, "search_size")
    budget = _positive_integer(chunk_bytes, "chunk_bytes")
    if isinstance(distance_tolerance, (bool, np.bool_)) or not isinstance(
        distance_tolerance, (int, float, np.integer, np.floating)
    ):
        raise ValueError("distance_tolerance must be positive and finite")
    tolerance = float(distance_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("distance_tolerance must be positive and finite")
    lat = validated_lattice(lattice).copy()
    grid = np.asarray(mp_grid)
    if (
        grid.shape != (3,)
        or grid.dtype.kind not in "iu"
        or np.any(grid < 1)
        or np.any(grid > np.iinfo(np.int64).max // search)
    ):
        raise ValueError("mp_grid must contain three positive integers")
    grid = grid.astype(np.int64)
    translations = np.asarray(data.translations)
    hopping = np.asarray(data.hopping)
    if (
        translations.ndim != 2
        or translations.shape[1] != 3
        or not len(translations)
        or translations.dtype.kind not in "iu"
        or len(set(map(tuple, translations))) != len(translations)
        or hopping.ndim != 3
        or hopping.shape[0] != len(translations)
        or hopping.shape[1] < 1
        or hopping.shape[1] != hopping.shape[2]
        or not np.isfinite(hopping).all()
    ):
        raise ValueError(
            "Wannier data require distinct integer translations and finite square hopping blocks"
        )
    nbnd = hopping.shape[1]
    degeneracies = np.asarray(data.degeneracies)
    if (
        degeneracies.shape != (len(translations),)
        or degeneracies.dtype.kind not in "iu"
        or np.any(degeneracies < 1)
    ):
        raise ValueError("Wannier degeneracies must be positive integers for every translation")
    taus = np.asarray(centres, float)
    if taus.shape != (nbnd, 3) or not np.isfinite(taus).all():
        raise ValueError("centres must be a finite (NB,3) Cartesian Angstrom array")
    if data.lattice is not None and not np.allclose(lat, data.lattice, rtol=1e-8, atol=1e-6):
        raise ValueError("WS lattice does not match the Wannier data lattice")
    candidate_count = (2 * search + 1) ** 3
    fixed_bytes = 80 * candidate_count
    bytes_per_pair = 48 * candidate_count + 128
    pair_chunk = (budget - fixed_bytes) // bytes_per_pair
    if pair_chunk < 1:
        raise ValueError("chunk_bytes cannot fit one WS orbital-pair distance search")
    if candidate_count > np.iinfo(np.uint32).max:
        raise ValueError("WS search has too many candidate images")
    axes = np.arange(-search, search + 1, dtype=np.int64)
    candidates = np.stack(np.meshgrid(axes, axes, axes, indexing="ij"), axis=-1).reshape(-1, 3) * grid
    candidate_cart = candidates @ lat
    supercell = grid[:, None] * lat
    inverse_supercell = np.linalg.inv(supercell)
    inverse_plane_norm = np.linalg.norm(inverse_supercell, axis=0)
    walks = _search_walks(supercell)
    pairs_per_r = nbnd**2
    offsets = np.empty(len(translations) * pairs_per_r + 1, dtype=np.int64)
    offsets[0] = 0
    id_type = np.uint16 if candidate_count <= np.iinfo(np.uint16).max else np.uint32
    image_chunks = []
    image_count = 0
    for index, translation in enumerate(translations):
        for start in range(0, pairs_per_r, pair_chunk):
            stop = min(start + pair_chunk, pairs_per_r)
            pairs = np.arange(start, stop)
            vectors = taus[pairs % nbnd] - taus[pairs // nbnd] + translation @ lat
            displacement = candidate_cart[:, None, :] + vectors[None, :, :]
            distances = np.einsum("cpa,cpa->cp", displacement, displacement)
            del displacement
            np.sqrt(distances, out=distances)
            nearest = distances.min(axis=0)
            # Outside the integer cube, at least one reciprocal coordinate is
            # >= search+1 in magnitude. Its dual-plane distance bounds the norm.
            fractional = vectors @ inverse_supercell
            outside_lower_bound = np.min(
                np.maximum(0, search + 1 - abs(fractional)) / inverse_plane_norm,
                axis=1,
            )
            unproven = outside_lower_bound <= nearest + tolerance
            if np.any(unproven) and not _images_within_search(
                fractional[unproven], nearest[unproven] + tolerance, walks, search
            ):
                raise ValueError(
                    "WS search_size cannot exclude closer or tied images outside the search; increase search_size"
                )
            distances -= nearest[None, :]
            tied = distances < tolerance
            counts = tied.sum(axis=0)
            # Transpose makes the ragged result pair-major, then candidate order.
            _, chosen = np.nonzero(tied.T)
            image_chunks.append(chosen.astype(id_type))
            a = index * pairs_per_r + start
            offsets[a + 1 : a + len(counts) + 1] = image_count + np.cumsum(counts)
            image_count += len(chosen)
    image_ids = np.concatenate(image_chunks)
    shifts = ComputedWignerSeitzShifts(
        translations.astype(np.int64, copy=True), nbnd, candidates, offsets, image_ids, pair_chunk
    )
    return WignerSeitzData(shifts, use_ws_distance=True, ndegen_applied=False)


def site_positions(centres, sites, lattice) -> tuple[np.ndarray, np.ndarray]:
    """One position per Wannier function for the image search: the atom it sits on.

    ``centres`` and ``sites`` (the atoms) are Cartesian Å. A function takes the
    nearest periodic image of its nearest atom when every other atom image is more
    than twice as far; any other function, such as a bond-centred one, keeps its own
    centre. Returns the positions and each function's atom, -1 for its own centre.

    The Wannier run fixes a hop only up to a supercell vector, so equally near images
    have to share it. Its Fourier sum keeps a symmetry, and does not depend on how the
    orbital axes of an atom are drawn, only if the functions of one atom share their
    hops alike. The centre of a single function cannot decide that: it is one diagonal
    element of the atom's position matrix, p_x and p_y are displaced in different
    directions even where the crystal is symmetric, and other axes move both.
    """
    cell = validated_lattice(lattice)
    taus = np.asarray(centres, float)
    atoms = np.asarray(sites, float)
    for name, points in (("centres", taus), ("sites", atoms)):
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError(f"{name} must be a finite (N,3) Cartesian Angstrom array")
    positions, index = taus.copy(), np.full(len(taus), -1)
    if not len(atoms):
        return positions, index
    inverse = np.linalg.inv(cell)
    neighbours = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    for orbital, tau in enumerate(taus):
        home = np.round((tau - atoms) @ inverse)
        images = atoms[:, None, :] + (home[:, None, :] + neighbours[None, :, :]) @ cell
        distances = np.linalg.norm(images - tau, axis=-1).reshape(-1)
        nearest, second = np.argpartition(distances, 1)[:2]
        if 2 * distances[nearest] < distances[second]:
            positions[orbital] = images.reshape(-1, 3)[nearest]
            index[orbital] = nearest // len(neighbours)
    return positions, index


def _integer_translations(translations):
    vectors = np.asarray(translations)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError("translations must be an (NR,3) integer array")
    if vectors.dtype.kind not in "iu" and (
        vectors.dtype.kind != "f"
        or not np.isfinite(vectors).all()
        or not np.equal(vectors, np.round(vectors)).all()
    ):
        raise ValueError("translations must be an (NR,3) integer array")
    return vectors.astype(np.int64)


def periodic_dirs_from_table(translations) -> list[int]:
    """Axes along which any tabulated hop crosses a cell boundary.

    Apply this to the table as written by Wannier90. A Wigner-Seitz image
    correction moves a hop between centres more than half a cell apart through the
    neighbouring cell, so a corrected slab table also has translations along its
    vacuum axis although the model has no dispersion there.
    """
    vectors = _integer_translations(translations)
    return [axis for axis in range(3) if np.any(vectors[:, axis] != 0)]


def fold_vacuum_axes(translations, hopping, periodic_dirs: Sequence[int]):
    """Sum translation components along the non-periodic axes onto zero.

    ``hopping`` is ``(NR,NB,NB,...)`` on ``translations``; trailing axes such as
    stacked position components fold identically. Because ``exp(2*pi*i*k.R)``
    ignores a component whose momentum is zero, the folded table reproduces the
    original Fourier sum exactly wherever ``k`` vanishes on the folded axes, which
    is where a slab model is evaluated. Folded translations are returned in
    lexicographic order; a table without components to fold is returned unchanged.
    """
    vectors = _integer_translations(translations)
    matrices = np.asarray(hopping)
    if matrices.ndim < 3 or matrices.shape[0] != len(vectors) or matrices.shape[1] != matrices.shape[2]:
        raise ValueError("hopping must have shape (NR,NB,NB,...) matching translations")
    periodic = [int(axis) for axis in periodic_dirs]
    if any(axis not in {0, 1, 2} for axis in periodic) or len(set(periodic)) != len(periodic):
        raise ValueError("periodic_dirs must contain distinct axes 0, 1 or 2")
    axes = [axis for axis in range(3) if axis not in periodic]
    if not axes or not np.any(vectors[:, axes]):
        return vectors, matrices
    folded = vectors.copy()
    folded[:, axes] = 0
    keys, inverse = np.unique(folded, axis=0, return_inverse=True)
    output = np.zeros((len(keys),) + matrices.shape[1:], dtype=np.complex128)
    np.add.at(output, np.asarray(inverse).reshape(-1), matrices)
    return keys, output


def _shift_arrays(shifts) -> tuple[np.ndarray, np.ndarray]:
    """Entry rows ``(R1,R2,R3,m,n,count)`` and their images, entry by entry."""
    if isinstance(shifts, PackedWignerSeitzShifts):
        return shifts.entries, shifts.images
    if isinstance(shifts, ComputedWignerSeitzShifts):
        counts = np.diff(shifts.offsets)
        pairs = np.arange(len(counts))
        rows, orbitals = np.divmod(pairs, shifts.nbnd**2)
        entries = np.column_stack(
            (
                shifts.translations[rows],
                orbitals // shifts.nbnd + 1,
                orbitals % shifts.nbnd + 1,
                counts,
            )
        )
        return entries.astype(np.int64), shifts.candidates[shifts.image_ids].astype(np.int64)
    if not isinstance(shifts, Mapping):
        raise ValueError("wsvec must be WignerSeitzData or a mapping of (R1,R2,R3,m,n) to image shifts")
    records: list[list[int]] = []
    blocks: list[np.ndarray] = []
    for key, values in shifts.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 5
            or any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in key)
        ):
            raise ValueError("wsvec keys must be (R1,R2,R3,m,n) integer tuples")
        block = np.asarray(values)
        if not block.size:
            continue
        if block.ndim != 2 or block.shape[1] != 3 or block.dtype.kind not in "iu":
            raise ValueError("wsvec images must be (count,3) integer shifts")
        records.append([*map(int, key), len(block)])
        blocks.append(block.astype(np.int64))
    return (
        np.asarray(records, dtype=np.int64).reshape(-1, 6),
        np.concatenate(blocks) if blocks else np.empty((0, 3), np.int64),
    )


def unfold_from_wsvec(data: WannierData, wsvec, operators=None):
    """Spread HR hops over the supercell images listed by a wsvec mapping.

    Each ``<m,0|H|n,R>/degeneracy(R)`` is shared evenly by its listed shifts ``T``
    and added at ``R+T``. Unlike the strict ``ws_distance`` normalization, a
    translation/orbital pair absent from the mapping keeps its hop at ``R``, and
    entries for other translations or orbitals are ignored. The ``use_ws_distance``
    flag is not consulted, since Wannier90 then lists only zero shifts; images
    already applied to the HR weights are refused. ``wsvec`` is
    :class:`~queer.io.wannier.WignerSeitzData` or a mapping with one-based orbital
    keys. ``operators`` defaults to ``data.hopping`` and may carry trailing axes.
    Returns lexicographically ordered translations and the image-summed operators.
    """
    from .wannier import WignerSeitzData

    shifts = wsvec
    if isinstance(wsvec, WignerSeitzData):
        if wsvec.ndegen_applied:
            raise ValueError("wsvec images were already applied to the HR weights")
        shifts = wsvec.shifts
    translations = _integer_translations(data.translations)
    nbnd = data.nbnd
    matrices = np.asarray(data.hopping if operators is None else operators)
    if matrices.shape[:3] != (len(translations), nbnd, nbnd):
        raise ValueError("operators must have shape (NR,NB,NB,...) on the Wannier translations")
    lookup = {tuple(int(value) for value in row): index for index, row in enumerate(translations)}
    if len(lookup) != len(translations):
        raise ValueError("Wannier translations must be distinct")
    entries, images = _shift_arrays(shifts)
    source = np.full(len(entries), -1, dtype=np.int64)
    if len(entries):
        vectors, inverse = np.unique(entries[:, :3], axis=0, return_inverse=True)
        found = [lookup.get(tuple(int(value) for value in row), -1) for row in vectors]
        source = np.asarray(found, dtype=np.int64)[np.asarray(inverse).reshape(-1)]
    m, n = entries[:, 3] - 1, entries[:, 4] - 1
    keep = (source >= 0) & (m >= 0) & (m < nbnd) & (n >= 0) & (n < nbnd)
    covered = np.zeros((len(translations), nbnd, nbnd), dtype=bool)
    covered[source[keep], m[keep], n[keep]] = True
    absent = np.argwhere(~covered)
    fill = np.column_stack(
        (translations[absent[:, 0]], absent[:, 1:] + 1, np.ones(len(absent), dtype=np.int64))
    )
    complete = PackedWignerSeitzShifts(
        np.concatenate((entries[keep], fill.reshape(-1, 6))),
        np.concatenate((images[np.repeat(keep, entries[:, 5])], np.zeros((len(absent), 3), np.int64))),
    )
    keys, outputs = complete.normalized_operator_arrays(data, (matrices,))
    return keys, outputs[0]
