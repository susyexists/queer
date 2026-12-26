"""Exact images of a tight-binding model under symmetry operations of its basis.

Time reversal Theta = i sigma_y K maps a spinor basis onto itself: Theta|up> = -|down> and
Theta|down> = |up> for functions with real spatial parts. With Theta = U K in the model's basis,
the image keeps every translation and position and has H'(R) = U H(R)* U^dagger, r'(R) = U r(R)*
U^dagger: a magnetic order turns into its time reverse, and a nonmagnetic model into itself.
"""

from __future__ import annotations

from copy import copy

import numpy as np


def time_reversal_matrix(nbnd: int, spin_layout="interleaved") -> np.ndarray:
    """U of Theta = U K in a spinor basis of ``nbnd`` functions.

    ``spin_layout`` says where each function's spin partner sits: ``"interleaved"`` (up, down
    of one orbital next to each other, Wannier90's order for spinor projections),
    ``"blocked"`` (every up function, then every down function in the same order), or a pair
    ``(partners, phases)`` with Theta w_i = phases[i] w_partners[i].
    """
    if isinstance(spin_layout, str):
        if nbnd % 2:
            raise ValueError("a spinor basis has an even number of functions")
        half = nbnd // 2
        if spin_layout == "interleaved":
            partners = np.arange(nbnd) ^ 1
            phases = np.where(np.arange(nbnd) % 2 == 0, -1.0, 1.0)
        elif spin_layout == "blocked":
            partners = np.r_[np.arange(half, nbnd), np.arange(half)]
            phases = np.r_[-np.ones(half), np.ones(half)]
        else:
            raise ValueError("spin_layout must be interleaved, blocked or (partners, phases)")
    else:
        partners, phases = (np.asarray(value) for value in spin_layout)
    partners = np.asarray(partners)
    phases = np.asarray(phases, complex)
    if (
        partners.shape != (nbnd,)
        or phases.shape != (nbnd,)
        or partners.dtype.kind not in "iu"
        or not np.array_equal(np.sort(partners), np.arange(nbnd))
        or not np.allclose(np.abs(phases), 1)
    ):
        raise ValueError("spin_layout must pair every function with one partner by a unit phase")
    matrix = np.zeros((nbnd, nbnd), complex)
    matrix[partners, np.arange(nbnd)] = phases
    if not np.allclose(matrix @ matrix.conj(), -np.eye(nbnd)):
        raise ValueError("spin_layout must square to -1, as fermionic time reversal does")
    return matrix


def time_reversed(model, spin_layout="interleaved"):
    """The model's image under time reversal, as a model of the same kind (see the module).

    Needs a model with ``hopping_matrices`` (NR, NB, NB) and optional ``position_matrices``
    (NR, NB, NB, 3), such as :class:`~queer.models.wannier.WannierModel`. The image of a
    collinear magnet without spin-orbit coupling written as a spinor model is its reversed order.
    """
    hopping = getattr(model, "hopping_matrices", None)
    if hopping is None:
        raise ValueError("time_reversed needs a model with real-space hopping matrices")
    matrix = time_reversal_matrix(model.nbnd, spin_layout)
    image = copy(model)
    flipped = np.einsum("ij,rjk,lk->ril", matrix, np.conj(hopping), matrix.conj())
    flipped.setflags(write=False)
    image.hopping_matrices = flipped
    position = getattr(model, "position_matrices", None)
    if position is not None:
        moved = np.einsum("ij,rjkc,lk->rilc", matrix, np.conj(position), matrix.conj())
        moved.setflags(write=False)
        image.position_matrices = moved
    for name, value in (("raw_data", None), ("_line_context", None)):
        if hasattr(image, name):
            setattr(image, name, value)
    if hasattr(image, "_line_groups"):
        image._line_groups = {}
    if hasattr(image, "_line_cache"):
        from collections import OrderedDict

        image._line_cache = OrderedDict()
        image._line_cache_bytes = 0
    if hasattr(image, "metadata"):
        image.metadata = {**model.metadata, "time_reversed": {"spin_layout": str(spin_layout)}}
    return image
