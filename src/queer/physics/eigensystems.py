"""Pure centered eigensystem calculations with explicit metric normalization."""

import numpy as np

from .validation import NumericalError


def validate_states(hamiltonian, overlap, energies, states, points):
    """Refuse (Nk,N,N) solutions of H C = S C E whose residual or normalization exceeds 1e-10."""
    metric = overlap @ states
    residual = np.linalg.norm(hamiltonian @ states - metric * energies[:, None, :], ord=np.inf, axis=(1, 2))
    scale = np.maximum(
        np.linalg.norm(hamiltonian, ord=np.inf, axis=(1, 2))
        * np.linalg.norm(states, ord=np.inf, axis=(1, 2)),
        np.linalg.norm(metric, ord=np.inf, axis=(1, 2)) * np.abs(energies).max(axis=1, initial=0),
    )
    normalization = states.conj().swapaxes(1, 2) @ metric - np.eye(hamiltonian.shape[1])
    good = residual / np.maximum(1.0, scale) <= 1e-10
    good &= np.abs(normalization).max(axis=(1, 2), initial=0) <= 1e-10
    if not good.all():
        point = np.asarray(points)[int(np.flatnonzero(~good)[0])]
        raise NumericalError(f"Generalized eigenstate validation failed at k={point.tolist()}")


def generalized_states(hamiltonian, overlap, points):
    """Energies (Nk,N), ascending, and states (Nk,N,N) with ``C^dagger S C = 1`` of (Nk,N,N) matrices."""
    from scipy.linalg import eigh

    energies = np.empty(hamiltonian.shape[:2])
    states = np.empty(hamiltonian.shape, complex)
    for index, (h, s) in enumerate(zip(hamiltonian, overlap, strict=True)):
        try:
            energies[index], states[index] = eigh(h, s, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise NumericalError(
                "Positive-definite overlap/generalized solver failed at "
                f"k={np.asarray(points[index]).tolist()}"
            ) from error
    validate_states(hamiltonian, overlap, energies, states, points)
    return energies, states


def centered_pair_gap(hamiltonian, data, pair):
    """Solve an energy-centred generalized problem instead of subtracting absolute levels."""
    from scipy.linalg import eigvalsh

    v, c = pair
    reference = 0.5 * data["energies"][v] + 0.5 * data["energies"][c]
    h = np.asarray(hamiltonian)
    s = data["overlap"]
    centred = h - reference * s
    channels = data["band_channels"]
    members = np.flatnonzero(channels == channels[v])
    if len(members) != len(channels):
        # Generalized eigenvectors are only projected with the physical metric;
        # ordinary Euclidean overlaps are never used to compare channel states.
        coefficients = data["coefficients"][:, members]
        centred = coefficients.conj().T @ centred @ coefficients
        s = coefficients.conj().T @ s @ coefficients
    shifted = eigvalsh(centred, s)
    rank_v = int(np.flatnonzero(members == v)[0])
    rank_c = int(np.flatnonzero(members == c)[0])
    floor = (
        np.finfo(float).eps
        * h.shape[0]
        * (np.linalg.norm(h, ord=np.inf) + abs(reference) * np.linalg.norm(data["overlap"], ord=np.inf))
    )
    return float(shifted[rank_c] - shifted[rank_v]), float(reference), float(floor)
