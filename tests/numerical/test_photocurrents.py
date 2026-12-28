"""Normal and magnetic shift and injection currents from one pass.

References independent of the kernels: the existing shift-current and CPGE estimators, a
finite-difference projector oracle, two-band closed forms, exact time-reversal and inversion
images of random spinor models, and the half mesh and film geometry recomputed directly.
"""

import numpy as np
import pytest
from scipy.constants import elementary_charge as E
from scipy.constants import hbar

from queer.models.evaluation import spin_degeneracy
from queer.models.transforms import time_reversal_matrix, time_reversed
from queer.models.wannier import WannierModel
from queer.observables.nonlinear import (
    PHOTOCURRENT_TENSORS,
    cpge,
    photocurrent,
    photocurrent_point,
    photocurrent_settings,
    shift_current,
)
from queer.physics.tensor_symmetry import forbidden_residual

LATTICE = np.array([[3.1, 0.0, 0.0], [-1.2, 2.9, 0.0], [0.4, 0.3, 3.7]])
CUBE = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
SHEET = np.array([(a, b, 0) for a in (-1, 0, 1) for b in (-1, 0, 1)])
SITE = np.array([0.11, 0.23, 0.17])
OMEGA = np.linspace(0.2, 3.0, 15)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def partners(translations):
    index = {tuple(row): i for i, row in enumerate(np.asarray(translations).tolist())}
    return np.array([index[tuple(-value for value in row)] for row in np.asarray(translations).tolist()])


def hermitian(translations, blocks):
    """(X(R) + X(-R)^dagger)/2: Fourier sums Hermitian at every k (band axes 1 and 2)."""
    return 0.5 * (blocks + np.swapaxes(blocks[partners(translations)], 1, 2).conj())


def spinor_tables(seed, translations=CUBE, lattice=LATTICE, orbitals=2, hop=0.35, dipole=0.12, sites=None):
    """H(R) and r(R) of two sites at +-SITE with ``orbitals`` orbitals each, spins interleaved."""
    rng = np.random.default_rng(seed)
    size = 4 * orbitals
    decay = np.exp(-np.linalg.norm(translations @ lattice, axis=1) / 2.5)
    shape = (len(translations), size, size)
    hopping = hop * decay[:, None, None] * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    noise = rng.normal(size=shape + (3,)) + 1j * rng.normal(size=shape + (3,))
    position = dipole * decay[:, None, None, None] * noise
    zero = int(np.flatnonzero(~np.asarray(translations).any(axis=1))[0])
    hopping[zero] += np.diag(np.repeat(np.linspace(-1.5, 1.5, 2 * orbitals), 2))
    places = np.repeat(np.array([SITE, -SITE]), 2 * orbitals, axis=0) @ lattice if sites is None else sites
    position[zero] += np.einsum("ic,ij->ijc", places, np.eye(size))
    return hermitian(translations, hopping), hermitian(translations, position)


def site_swap(size):
    half = size // 2
    swap = np.zeros((size, size))
    swap[np.arange(size), np.r_[np.arange(half, size), np.arange(half)]] = 1
    return swap


def conjugated(matrix, blocks):
    """matrix X* matrix^dagger for every block of a (NR, NB, NB[, 3]) table."""
    if blocks.ndim == 4:
        return np.einsum("ij,rjkc,lk->rilc", matrix, blocks.conj(), matrix.conj())
    return np.einsum("ij,rjk,lk->ril", matrix, blocks.conj(), matrix.conj())


def permuted(matrix, blocks):
    if blocks.ndim == 4:
        return np.einsum("ij,rjkc,lk->rilc", matrix, blocks, matrix.conj())
    return np.einsum("ij,rjk,lk->ril", matrix, blocks, matrix.conj())


def symmetric(kind, translations, hopping, position):
    """Average a table with its image under T, P or PT (position odd under P)."""
    size, mirror = hopping.shape[1], partners(translations)
    spin, swap = time_reversal_matrix(size), site_swap(size)
    if kind == "T":
        return 0.5 * (hopping + conjugated(spin, hopping)), 0.5 * (position + conjugated(spin, position))
    if kind == "P":
        return (
            0.5 * (hopping + permuted(swap, hopping[mirror])),
            0.5 * (position - permuted(swap, position[mirror])),
        )
    both = spin @ swap
    return (
        0.5 * (hopping + conjugated(both, hopping[mirror])),
        0.5 * (position - conjugated(both, position[mirror])),
    )


def model_from(translations, hopping, position, lattice=LATTICE):
    return WannierModel(translations, hopping, lattice=lattice, position=position, fermi_energy=0.0)


def random_model(seed, kind=None, **kwargs):
    tables = spinor_tables(seed, **kwargs)
    if kind is not None:
        tables = symmetric(kind, CUBE, *tables)
    return model_from(CUBE, *tables)


def inverted(model):
    """The image under inversion of a model with its two sites at +-SITE."""
    swap, mirror = site_swap(model.nbnd), partners(model.translations)
    return model_from(
        model.translations,
        permuted(swap, model.hopping_matrices[mirror]),
        -permuted(swap, model.position_matrices[mirror]),
        model.lattice,
    )


def rotated(model, seed):
    """The same model in a randomly rotated orbital basis."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(model.nbnd,) * 2) + 1j * rng.normal(size=(model.nbnd,) * 2))
    return model_from(
        model.translations,
        np.einsum("ji,rjk,kl->ril", basis.conj(), model.hopping_matrices, basis),
        np.einsum("ji,rjkc,kl->rilc", basis.conj(), model.position_matrices, basis),
        model.lattice,
    )


def close(actual, expected, rtol=1e-11):
    scale = float(np.max(np.abs(expected)))
    assert scale > 0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * scale)


@pytest.mark.parametrize("smearing", ["lorentzian", "gaussian"])
@pytest.mark.parametrize("kind,scissors", [(None, 0.0), ("T", 0.0), (None, 0.4)])
def test_the_normal_tensors_are_shift_current_and_cpge(smearing, kind, scissors):
    model = random_model(1, kind)
    kwargs = {"eta": 0.1, "smearing": smearing, "grid": (3, 3, 2), "temperature_kelvin": 300.0}
    kwargs["scissors"] = scissors
    result = photocurrent(model, OMEGA, include_antiresonant=False, **kwargs)
    close(result["shift_current"], shift_current(model, OMEGA, **kwargs)["shift_current"])
    circular = cpge(model, OMEGA, **kwargs)
    close(result["cpge"], circular["cpge"])
    close(result["helicity_rate"], circular["helicity_rate"])
    assert result.units["magnetic_shift_current"] == "microA/V^2"
    assert result.units["magnetic_injection_current"] == "A/(V^2 s)"
    np.testing.assert_allclose(result["shift_current"], result["shift_current"].swapaxes(2, 3), atol=0)
    np.testing.assert_allclose(
        result["magnetic_shift_current"], -result["magnetic_shift_current"].swapaxes(2, 3), atol=0
    )
    np.testing.assert_allclose(
        result["magnetic_injection_current"], result["magnetic_injection_current"].swapaxes(2, 3), atol=0
    )


def test_time_reversal_and_inversion_images_flip_exactly_the_odd_tensors():
    model = random_model(5)
    kwargs = {"eta": 0.1, "grid": (4, 4, 2)}
    base = photocurrent(model, OMEGA, **kwargs)
    reversed_ = photocurrent(time_reversed(model), OMEGA, **kwargs)
    mirrored = photocurrent(inverted(model), OMEGA, **kwargs)
    for name in PHOTOCURRENT_TENSORS:
        sign = -1 if name.startswith("magnetic") else 1
        close(reversed_[name], sign * base[name], 1e-10)
        close(mirrored[name], -base[name], 1e-10)


def test_a_time_symmetric_model_is_its_own_time_reverse():
    model = random_model(6, "T")
    image = time_reversed(model)
    np.testing.assert_allclose(image.hopping_matrices, model.hopping_matrices, atol=1e-15)
    np.testing.assert_allclose(image.position_matrices, model.position_matrices, atol=1e-15)
    with pytest.raises(ValueError, match="square to -1"):
        time_reversal_matrix(2, (np.array([1, 0]), np.array([1.0, 1.0])))


@pytest.mark.parametrize(
    "kind,vanishing,surviving",
    [
        ("T", ("magnetic_shift_current", "magnetic_injection_current"), ("shift_current", "cpge")),
        ("PT", ("shift_current", "cpge"), ("magnetic_shift_current", "magnetic_injection_current")),
        ("P", PHOTOCURRENT_TENSORS, ()),
    ],
)
def test_symmetric_models_keep_only_the_allowed_tensors(kind, vanishing, surviving):
    model = random_model(7, kind)
    result = photocurrent(model, OMEGA, eta=0.1, grid=(4, 4, 2))
    reference = photocurrent(random_model(7), OMEGA, eta=0.1, grid=(4, 4, 2))
    group = {"T": [(np.eye(3), True)], "PT": [(-np.eye(3), True)], "P": [(-np.eye(3), False)]}[kind]
    for name in vanishing:
        scale = float(np.max(np.abs(reference[name])))
        assert float(np.max(np.abs(result[name]))) <= 1e-9 * scale, name
        assert forbidden_residual(result[name], group, name, scale=scale) <= 1e-9
    for name in surviving:
        assert float(np.max(np.abs(result[name]))) > 1e-3 * float(np.max(np.abs(reference[name]))), name
        assert forbidden_residual(result[name], group, name) <= 1e-9


@pytest.mark.parametrize(
    "kind,grid,scissors", [("PT", (3, 3, 2), 0.0), ("T", (2, 2, 2), 0.0), ("PT", (3, 3, 2), 0.4)]
)
def test_all_four_tensors_are_invariant_under_rotations_within_degenerate_blocks(kind, grid, scissors):
    """With scissors too: a degenerate block keeps its whole velocity matrix."""
    model = random_model(8, kind)
    kwargs = {"eta": 0.1, "grid": grid, "temperature_kelvin": 300.0, "scissors": scissors}
    expected = photocurrent(model, OMEGA, **kwargs)
    actual = photocurrent(rotated(model, 9), OMEGA, **kwargs)
    reference = photocurrent(random_model(8), OMEGA, **kwargs)
    for name in PHOTOCURRENT_TENSORS:
        scale = max(float(np.max(np.abs(expected[name]))), float(np.max(np.abs(reference[name]))))
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-10, atol=1e-10 * scale)


def test_unresolved_splittings_join_their_block_continuously():
    """A tiny PT-breaking exchange splits the Kramers pairs; with the automatic tolerance the
    split pairs act as blocks on their mean levels, so the tensors move by O(splitting/eta).
    Pairs that happen to lie within the tolerance of each other form one block in both models."""
    hopping, position = symmetric("PT", CUBE, *spinor_tables(10))
    zero = int(np.flatnonzero(~CUBE.any(axis=1))[0])
    exchange = np.zeros(hopping.shape[1:], complex)
    exchange[:4, :4] = np.kron(np.eye(2), PAULI[2])
    kwargs = {"eta": 0.1, "grid": (3, 3, 2), "degeneracy_tol": "auto"}
    exact = photocurrent(model_from(CUBE, hopping, position), OMEGA, **kwargs)
    split = hopping.copy()
    split[zero] += 1e-5 * exchange
    nearby = photocurrent(model_from(CUBE, split, position), OMEGA, **kwargs)
    growth = nearby["max_block_splitting"] - exact["max_block_splitting"]
    assert 0 < float(np.max(growth)) < 1e-4
    assert nearby.metadata["degeneracy_rule"] == "auto: eta/2"
    for name in ("magnetic_shift_current", "magnetic_injection_current"):
        close(nearby[name], exact[name], 1e-3)


class NearlyDegeneratePair:
    """Two molecular levels 10 meV apart with a dipole between them, repeated without hopping."""

    nbnd = 2
    fermi_energy = 0.0
    lattice = 10 * np.eye(3)
    g_vec = 2 * np.pi * np.eye(3) / 10

    def hamiltonian(self, k):
        return np.diag([-0.005, 0.005]).astype(complex)

    def overlap(self, k):
        return np.eye(2)

    def position(self, k):
        dipole = np.zeros((3, 2, 2), complex)
        dipole[0] = [[0, 0.7], [0.7, 0]]
        return dipole

    def derivatives(self, k, order=1):
        shape = (3,) * order + (2, 2)
        return {
            "H": np.zeros(shape, complex),
            "S": np.zeros(shape, complex),
            "r": np.zeros((3, *shape), complex),
        }


def test_scissors_move_a_block_the_chemical_potential_splits_as_one():
    """At a 50 meV tolerance the two levels are one block. With mu inside it the block fills or
    empties as one, so the scissor shifts both levels or neither and no line runs inside it."""
    model = NearlyDegeneratePair()
    for mu, shift in ((0.002, 0.0), (-0.002, 0.3)):
        settings = photocurrent_settings(model, OMEGA, mu, eta=0.1, scissors=0.3, degeneracy_tol=0.05)
        point = photocurrent_point(model, np.zeros(3), settings)
        np.testing.assert_allclose(point["energies"], [-0.005 + shift, 0.005 + shift], atol=1e-12)
        assert len(point["pairs"]) == 0


def finite_difference_traces(model, k, occupied, empty, step=1e-4):
    """Block traces of the shift and injection integrands from projectors alone.

    Q^c = P_N (r^c + i d_c P_M) P_M gives r^c_nm in any gauge; its covariant derivative
    D_a Q^c = P_N (d_a Q^c - i[r^a, Q^c]) P_M gives r^c_nm;a. Then sum_nm r^b_mn r^c_nm;a =
    Tr[Q^b+ D_a Q^c] and sum_nm r^b_mn [r^c, v^a]_nm = Tr[Q^b+ (Q^c V^a_M - V^a_N Q^c)].
    """
    to_fraction = np.linalg.inv(model.g_vec)

    def at(point):
        _, vectors = np.linalg.eigh(model.hamiltonian(point))
        low, high = vectors[:, occupied], vectors[:, empty]
        return low @ low.conj().T, high @ high.conj().T

    def moved(point, axis, sign):
        return point + sign * step * np.eye(3)[axis] @ to_fraction

    def q(point, c):
        lower, upper = at(point)
        slope = (at(moved(point, c, 1))[1] - at(moved(point, c, -1))[1]) / (2 * step)
        return lower @ (1j * slope + model.position(point)[c]) @ upper

    lower, upper = at(k)
    here = model.position(k)
    charge = [q(k, c) for c in range(3)]
    shift = np.empty((3, 3, 3), complex)
    injection = np.empty((3, 3, 3), complex)
    for a in range(3):
        slope_h = (model.hamiltonian(moved(k, a, 1)) - model.hamiltonian(moved(k, a, -1))) / (2 * step)
        velocity_low, velocity_high = lower @ slope_h @ lower, upper @ slope_h @ upper
        for c in range(3):
            derivative = (q(moved(k, a, 1), c) - q(moved(k, a, -1), c)) / (2 * step)
            covariant = lower @ (derivative - 1j * (here[a] @ charge[c] - charge[c] @ here[a])) @ upper
            commutator = charge[c] @ velocity_high - velocity_low @ charge[c]
            for b in range(3):
                shift[a, b, c] = np.trace(charge[b].conj().T @ covariant)
                injection[a, b, c] = np.trace(charge[b].conj().T @ commutator)
    return shift, injection


@pytest.mark.parametrize("kind,orbitals,occupied,width", [(None, 1, 2, 1), ("PT", 2, 4, 2)])
def test_integrands_match_a_finite_difference_projector_oracle(kind, orbitals, occupied, width):
    model = random_model(11, kind, orbitals=orbitals)
    settings = photocurrent_settings(model, OMEGA, 0.0, eta=0.1, occupied_bands=occupied)
    for k in ([0.13, 0.29, 0.07], [0.41, -0.18, 0.33]):
        point = photocurrent_point(model, np.asarray(k), settings)
        energies = point["levels"]
        order = np.argsort(energies, kind="stable")
        blocks = [order[i : i + width] for i in range(0, len(order), width)]
        compared = 0
        for low in blocks:
            for high in blocks:
                chosen = np.isin(point["pairs"][:, 0], low) & np.isin(point["pairs"][:, 1], high)
                if not chosen.any():
                    continue
                assert chosen.sum() == width * width
                shift, injection = finite_difference_traces(model, np.asarray(k), low, high)
                expected = np.stack(
                    (
                        0.5 * (shift + shift.swapaxes(1, 2)).imag,
                        0.5 * (injection + injection.swapaxes(1, 2)).real,
                        0.5 * (shift - shift.swapaxes(1, 2)).real,
                        0.5 * (injection - injection.swapaxes(1, 2)).imag,
                    )
                ).reshape(4, 27)
                actual = point["integrands"][:, :, chosen].sum(axis=-1)
                # One scale for all four rows: under PT the normal rows vanish, and the oracle's hold its
                # finite-difference noise.
                scale = float(np.max(np.abs(expected)))
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5 * scale)
                compared += 1
        assert compared >= 2


class TwoBand:
    """Two bands without position matrices: r_nm = i<u_n|d u_m>, so the geometry is the states'."""

    nbnd = 2
    fermi_energy = 0.0
    spin_degeneracy = 1
    lattice = LATTICE
    g_vec = 2 * np.pi * np.linalg.inv(LATTICE).T

    def vector(self, k):
        phase = 2 * np.pi * np.asarray(k)
        return np.array(
            [
                np.sin(phase[0]) + 0.3 * np.cos(phase[2]),
                np.sin(phase[1]) - 0.2 * np.sin(phase[2]),
                0.9 - np.cos(phase[0]) - np.cos(phase[1]) + 0.4 * np.sin(phase[0] + phase[2]),
            ]
        )

    def hamiltonian(self, k):
        phase = 2 * np.pi * np.asarray(k)
        return 0.25 * np.sin(phase[0] - phase[1]) * np.eye(2) + np.einsum("a,aij->ij", self.vector(k), PAULI)

    def overlap(self, k):
        return np.eye(2)

    def position(self, k):
        return np.zeros((3, 2, 2), complex)

    def derivatives(self, k, order=1):
        step = 1e-5
        to_fraction = np.linalg.inv(self.g_vec)

        def slope(function, point, axis):
            shift = step * np.eye(3)[axis] @ to_fraction
            return (function(point + shift) - function(point - shift)) / (2 * step)

        if order == 1:
            h = np.array([slope(self.hamiltonian, k, a) for a in range(3)])
        else:
            first = [lambda p, b=b: slope(self.hamiltonian, p, b) for b in range(3)]
            h = np.array([[slope(first[b], k, a) for b in range(3)] for a in range(3)])
        return {"H": h, "S": np.zeros_like(h), "r": np.zeros((3, *h.shape), complex)}


def test_two_band_injection_integrands_are_the_metric_and_curvature_times_the_velocity_difference():
    model = TwoBand()
    settings = photocurrent_settings(model, OMEGA, 0.0, eta=0.1)
    step = 1e-4
    to_fraction = np.linalg.inv(model.g_vec)
    for k in ([0.07, 0.31, 0.12], [0.38, -0.21, 0.27]):
        k = np.asarray(k)
        point = photocurrent_point(model, k, settings)
        assert len(point["pairs"]) == 1

        def projector(p):
            _, vectors = np.linalg.eigh(model.hamiltonian(p))
            return np.outer(vectors[:, 0], vectors[:, 0].conj())

        def shifted(axis, sign):
            return k + sign * step * np.eye(3)[axis] @ to_fraction

        slopes = [(projector(shifted(a, 1)) - projector(shifted(a, -1))) / (2 * step) for a in range(3)]
        here = projector(k)
        metric = np.array([[0.5 * np.trace(slopes[b] @ slopes[c]).real for c in range(3)] for b in range(3)])

        def flux(b, c):
            return (1j * np.trace(here @ (slopes[b] @ slopes[c] - slopes[c] @ slopes[b]))).real

        curvature = np.array([[flux(b, c) for c in range(3)] for b in range(3)])
        gaps = [
            np.diff(np.linalg.eigvalsh(model.hamiltonian(shifted(a, 1))))[0]
            - np.diff(np.linalg.eigvalsh(model.hamiltonian(shifted(a, -1))))[0]
            for a in range(3)
        ]
        velocity = np.array(gaps) / (2 * step)
        linear = np.einsum("bc,a->abc", metric, velocity).reshape(27)
        # Im(r^b_10 r^c_01) = Omega^bc/2 of the lower band, Omega = -2 Im sum_m r^b_0m r^c_m0.
        circular = np.einsum("bc,a->abc", 0.5 * curvature, velocity).reshape(27)
        for row, expected in ((1, linear), (3, circular)):
            atol = 1e-6 * np.max(np.abs(expected))
            np.testing.assert_allclose(point["integrands"][row, :, 0], expected, rtol=1e-5, atol=atol)


class WeylNode:
    """Linear chiral Weyl cone over a spherical integration domain (as the CPGE reference)."""

    nbnd = 2
    fermi_energy = 0.0
    spin_degeneracy = 1

    def __init__(self, radius=3.0):
        volume = 4 * np.pi * radius**3 / 3
        self.lattice = ((2 * np.pi) ** 3 / volume) ** (1 / 3) * np.eye(3)
        self.g_vec = 2 * np.pi * np.linalg.inv(self.lattice).T

    def hamiltonian(self, k):
        return np.einsum("a,aij->ij", np.asarray(k) @ self.g_vec, PAULI)

    def overlap(self, k):
        return np.eye(2)

    def position(self, k):
        return np.zeros((3, 2, 2), complex)

    def derivatives(self, k, order=1):
        h = PAULI.copy() if order == 1 else np.zeros((3, 3, 2, 2), complex)
        return {"H": h, "S": np.zeros_like(h), "r": np.zeros((3, *h.shape), complex)}


def test_weyl_injection_is_quantized_and_its_magnetic_part_cancels():
    model = WeylNode()
    nodes, radial_weights = np.polynomial.legendre.leggauss(256)
    radii = 1.5 * (nodes + 1)
    directions = np.vstack((np.eye(3), -np.eye(3)))
    points = (radii[:, None, None] * directions[None]).reshape(-1, 3) @ np.linalg.inv(model.g_vec)
    weights = np.repeat(radial_weights * 1.5 * radii**2 / 6, 6)
    options = {"eta": 0.04, "smearing": "gaussian", "include_antiresonant": False}
    result = photocurrent(model, [2.0], kpoints=points, weights=weights, **options)
    quantum = -np.pi * E**3 / (2 * np.pi * hbar) ** 2
    assert np.trace(result["helicity_rate"][0]) == pytest.approx(quantum, rel=2e-7)
    # The metric dipole of an isotropic cone is odd under k -> -k: it cancels between opposite rays.
    assert float(np.max(np.abs(result["magnetic_injection_current"]))) <= 1e-9 * abs(quantum)


def test_each_tensor_is_its_unit_conversion_times_its_line_sum():
    """At one k-point of weight one, each tensor is its documented conversion times the sum over
    lines of integrand * factor * [delta(omega - E) + s delta(omega + E)]: s = +1 for the two
    linear-light tensors, -1 for the two circular ones, and cpge carries a factor i."""
    model = random_model(20)
    k, eta = np.array([0.17, -0.31, 0.23]), 0.1
    result = photocurrent(model, OMEGA, eta=eta, kpoints=[k], weights=[1.0])
    point = photocurrent_point(model, k, photocurrent_settings(model, OMEGA, 0.0, eta=eta))

    def lorentzian(energy):
        return eta / np.pi / (energy**2 + eta**2)

    resonant = lorentzian(OMEGA[:, None] - point["gap"][None])
    mirrored = lorentzian(OMEGA[:, None] + point["gap"][None])
    lines = point["integrands"] * point["factor"]
    per_volume = spin_degeneracy(model) / abs(np.linalg.det(model.lattice))
    shift_unit = -np.pi * E**2 / hbar * 1e6 * per_volume
    injection_unit = -2 * np.pi * E**3 / hbar**2 * per_volume
    rows = {
        "shift_current": (0, resonant + mirrored, shift_unit),
        "magnetic_injection_current": (1, resonant + mirrored, injection_unit),
        "magnetic_shift_current": (2, resonant - mirrored, shift_unit),
        "cpge": (3, resonant - mirrored, 1j * injection_unit),
    }
    assert len(point["gap"]) > 0
    for name, (row, delta, unit) in rows.items():
        expected = unit * np.einsum("wp,ap->wa", delta, lines[row]).reshape(-1, 3, 3, 3)
        close(result[name], expected, 1e-12)


def test_antiresonant_lines_keep_each_tensors_parity_in_the_photon_energy():
    model = random_model(12)
    kwargs = {"eta": 0.1, "grid": (3, 3, 2)}
    full = photocurrent(model, [0.0, 0.5], **kwargs)
    resonant = photocurrent(model, [0.0, 0.5], include_antiresonant=False, **kwargs)
    for name in ("magnetic_shift_current", "cpge"):
        assert float(np.max(np.abs(full[name][0]))) == 0.0
        assert float(np.max(np.abs(resonant[name][0]))) > 0
    for name in ("shift_current", "magnetic_injection_current"):
        close(full[name][0], 2 * resonant[name][0], 1e-13)


def test_binned_lines_match_the_direct_sum_to_the_bin_error():
    model = random_model(13)
    kwargs = {"eta": 0.1, "grid": (3, 3, 2)}
    direct = photocurrent(model, OMEGA, **kwargs)
    binning = {"accumulation": "binned", "bin_width": 0.005, "transition_cutoff": 60.0}
    binned = photocurrent(model, OMEGA, **binning, **kwargs)
    assert binned.metadata["bin_width_eV"] == 0.005
    for name in PHOTOCURRENT_TENSORS:
        close(binned[name], direct[name], 2e-3)


def test_kmaps_above_the_spectrum_keep_their_lines_in_a_binned_pass():
    model = random_model(19)
    maps = {"kmap_omegas": [3.5], "kmap_components": {"cpge": ["xyz"], "magnetic_injection_current": ["xxx"]}}
    kwargs = {"eta": 0.05, "smearing": "gaussian", "grid": (3, 3, 2), **maps}
    direct = photocurrent(model, OMEGA, **kwargs)
    binned = photocurrent(model, OMEGA, accumulation="binned", **kwargs)
    assert binned.metadata["transition_cutoff_eV"] == pytest.approx(3.5 + 8 * 0.05)
    for name in ("kmap_cpge", "kmap_magnetic_injection_current"):
        close(binned[name], direct[name], 1e-10)


def test_the_half_mesh_and_kmaps_come_from_the_same_pass():
    model = random_model(14)
    omega_maps = [OMEGA[3], OMEGA[9]]
    components = {"magnetic_injection_current": ["xxx", "xyz"], "shift_current": ["yyy"], "cpge": ["xyz"]}
    maps = {"kmap_omegas": omega_maps, "kmap_components": components}
    fine = photocurrent(model, OMEGA, eta=0.1, grid=(4, 4, 2), **maps)
    coarse = photocurrent(model, OMEGA, eta=0.1, grid=(2, 2, 1))
    assert fine.metadata["coarse_grid"] == [2, 2, 1]
    for name in PHOTOCURRENT_TENSORS:
        close(fine[f"{name}_coarse"], coarse[name], 1e-11)
    assert fine["kmap_kpoints"].shape == (32, 3)
    assert fine.metadata["kmap_components"] == {
        "shift_current": ["yyy"],
        "cpge": ["xyz"],
        "magnetic_injection_current": ["xxx", "xyz"],
    }
    for name, labels in components.items():
        for column, label in enumerate(labels):
            a, b, c = ("xyz".index(letter) for letter in label)
            tensor = fine[name].imag if name == "cpge" else fine[name]
            for row, energy in enumerate(omega_maps):
                expected = tensor[list(OMEGA).index(energy), a, b, c]
                mean = fine[f"kmap_{name}"][:, row, column].mean()
                assert mean == pytest.approx(expected, rel=1e-11, abs=1e-9)


def test_kmap_band_pairs_split_the_maps_and_leave_the_spectra():
    model = random_model(14)
    maps = {"kmap_omegas": [OMEGA[3], OMEGA[9]], "kmap_components": {"magnetic_injection_current": ["xxx"]}}
    whole = photocurrent(model, OMEGA, eta=0.1, grid=(4, 4, 2), **maps)
    size = model.nbnd
    pairs = [(n, m) for n in range(size) for m in range(n + 1, size)]
    parts = [
        photocurrent(model, OMEGA, eta=0.1, grid=(4, 4, 2), kmap_band_pairs=chosen, **maps)
        for chosen in (pairs[::2], pairs[1::2])
    ]
    name = "kmap_magnetic_injection_current"
    close(parts[0][name] + parts[1][name], whole[name], 1e-11)
    assert np.abs(parts[0][name]).max() > 0 and np.abs(parts[1][name]).max() > 0
    for part in parts:
        close(part["magnetic_injection_current"], whole["magnetic_injection_current"], 1e-12)
    for bad, message in (([(0, size)], "exceed"), ([(-1, 1)], "zero-based"), ([0, 1], "zero-based")):
        with pytest.raises(ValueError, match=message):
            photocurrent(model, OMEGA, eta=0.1, grid=(2, 2, 1), kmap_band_pairs=bad, **maps)
    with pytest.raises(ValueError, match="applies to k-maps"):
        photocurrent(model, OMEGA, eta=0.1, grid=(2, 2, 1), kmap_band_pairs=[(0, 1)])


def test_kpoints_on_a_declared_grid_give_the_same_half_mesh():
    model = random_model(15)
    from queer.observables._sampling import kmesh

    points = kmesh((4, 4, 2))
    whole = photocurrent(model, OMEGA, eta=0.1, grid=(4, 4, 2))
    tiled = photocurrent(model, OMEGA, eta=0.1, kpoints=points[::-1], convergence_grid=(4, 4, 2))
    for name in PHOTOCURRENT_TENSORS:
        close(tiled[f"{name}_coarse"], whole[f"{name}_coarse"], 1e-11)
    with pytest.raises(ValueError, match="lie on convergence_grid"):
        photocurrent(model, OMEGA, eta=0.1, kpoints=points + 0.01, convergence_grid=(4, 4, 2))
    with pytest.raises(ValueError, match="even point counts"):
        photocurrent(model, OMEGA, eta=0.1, kpoints=points, convergence_grid=(3, 4, 2))
    assert "shift_current_coarse" not in photocurrent(model, OMEGA, eta=0.1, grid=(3, 3, 3)).arrays


def test_a_film_reports_sheet_values_independent_of_its_vacuum():
    results = []
    sites = np.repeat(np.array([[0.4, 0.6, 9.5], [-0.4, -0.6, 10.5]]), 4, axis=0)
    for height in (20.0, 30.0):
        lattice = np.array([[3.1, 0.0, 0.0], [-1.2, 2.9, 0.0], [0.0, 0.0, height]])
        tables = spinor_tables(16, translations=SHEET, lattice=lattice, sites=sites)
        model = model_from(SHEET, *tables, lattice)
        results.append(photocurrent(model, OMEGA, eta=0.1, grid=(4, 4, 1), sheet_axis=2))
    thin, thick = results
    for name in PHOTOCURRENT_TENSORS:
        close(thin[f"sheet_{name}"], thick[f"sheet_{name}"], 1e-11)
        # The cell's volume over its in-plane area is its 20 Angstrom height: 2 nm.
        close(thin[f"sheet_{name}"], thin[name] * 2.0, 1e-12)
        close(thick[name], thin[name] * 20.0 / 30.0, 1e-11)
        assert thin.units[f"sheet_{name}"] == "nm*" + thin.units[name]
    assert thin.metadata["film_normal_axis"] == 2
    assert thin.metadata["sheet_thickness_nm"] == pytest.approx(2.0)


def test_registered_tiles_equal_the_direct_photocurrent(tmp_path):
    from types import SimpleNamespace

    from queer.execution import ExecutionOptions
    from queer.io.artifacts import RunStore
    from queer.workflows.registry import REGISTRY, calculate_registered

    model = random_model(17, orbitals=1)
    points = np.column_stack((np.arange(147) / 147, np.full((147, 2), 0.137)))
    params = {
        "kpoints": points.tolist(),
        "weights": np.linspace(0.5, 1.5, len(points)).tolist(),
        "omega": [0.3, 1.4, 3.0],
        "eta": 0.1,
    }
    execution = ExecutionOptions()
    config = SimpleNamespace(
        workflow="photocurrent", parameters=params, execution=execution, inputs={}, material_dir=tmp_path
    )
    serialized = {
        "workflow": "photocurrent",
        "parameters": params,
        "inputs": {},
        "execution": execution.as_dict(),
    }
    store = RunStore(tmp_path / "photocurrent", serialized, [])
    try:
        expected = REGISTRY["photocurrent"].calculator()(model, **params).arrays
        calculate_registered(config, model, store)
        assert len([case for case in store.manifest["cases"] if case != "result"]) == 2
        with np.load(store.root / store.manifest["cases"]["result"]["path"], allow_pickle=False) as actual:
            assert set(actual.files) == set(expected)
            for key, value in expected.items():
                roundoff = 64 * np.finfo(float).eps * max(1, np.max(np.abs(value), initial=0))
                np.testing.assert_allclose(actual[key], value, rtol=3e-12, atol=roundoff)
    finally:
        store.release()


def test_registered_grids_carry_the_half_mesh_at_every_refinement_level(tmp_path):
    """Registered tiles of a grid halve their level's grid as a direct call with that grid does;
    the coarse arrays estimate the error and do not gate convergence."""
    from types import SimpleNamespace

    from queer.execution import ExecutionOptions
    from queer.io.artifacts import RunStore
    from queer.workflows.registry import calculate_registered, validate_parameters

    model = random_model(21, orbitals=1)
    omega, execution = [0.3, 1.4, 3.0], ExecutionOptions()
    adaptive = {"method": "adaptive", "max_levels": 2, "relative_tolerance": 10.0}
    runs = {
        "plain": {"grid": [8, 8, 4]},
        "adaptive": {"grid": [4, 4, 2], "integration": adaptive},
    }
    expected = photocurrent(model, omega, eta=0.1, grid=(8, 8, 4)).arrays
    for label, extra in runs.items():
        params = {"omega": omega, "eta": 0.1, **extra}
        validate_parameters("photocurrent", params)
        config = SimpleNamespace(
            workflow="photocurrent", parameters=params, execution=execution, inputs={}, material_dir=tmp_path
        )
        serialized = {
            "workflow": "photocurrent",
            "parameters": params,
            "inputs": {},
            "execution": execution.as_dict(),
        }
        store = RunStore(tmp_path / label, serialized, [])
        try:
            calculate_registered(config, model, store)
            record = store.manifest["cases"]["result"]
            assert record["metadata"]["coarse_grid"] == [4, 4, 2]
            with np.load(store.root / record["path"], allow_pickle=False) as actual:
                assert set(actual.files) == set(expected)
                for key, value in expected.items():
                    roundoff = 64 * np.finfo(float).eps * max(1, np.max(np.abs(value), initial=0))
                    np.testing.assert_allclose(actual[key], value, rtol=3e-12, atol=roundoff)
        finally:
            store.release()
    with pytest.raises(ValueError, match="convergence_grid is for explicit kpoints"):
        validate_parameters(
            "photocurrent", {"omega": omega, "grid": [4, 4, 2], "convergence_grid": [4, 4, 2]}
        )


def test_invalid_photocurrent_options_are_named():
    model = random_model(18, orbitals=1)
    base = {"eta": 0.1, "grid": (2, 2, 2)}
    for kwargs, message in (
        ({"degeneracy_tol": "tight"}, "degeneracy_tol"),
        ({"smearing": "none"}, "smearing"),
        ({"accumulation": "sparse"}, "accumulation"),
        ({"bin_width": 0.01}, "binned accumulation only"),
        ({"kmap_omegas": [1.0]}, "both kmap_omegas and kmap_components"),
        ({"kmap_omegas": [1.0], "kmap_components": {"hall": ["xxx"]}}, "unknown photocurrent tensor"),
        ({"kmap_omegas": [1.0], "kmap_components": {"cpge": ["xq"]}}, "three Cartesian letters"),
        ({"transition_cutoff": -1.0}, "transition_cutoff"),
        ({"sheet_axis": 3}, "sheet_axis"),
        ({"convergence_grid": (2, 2, 2)}, "convergence_grid is for explicit kpoints"),
    ):
        with pytest.raises(ValueError, match=message):
            photocurrent(model, OMEGA, **{**base, **kwargs})
