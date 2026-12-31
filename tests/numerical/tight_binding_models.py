"""Small analytic tight-binding models shared by the topology, Berry and slab tests."""

import numpy as np

from queer.models.wannier import WannierModel

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
SIGMA = np.concatenate([np.eye(2)[None], PAULI])


def qwz(mass, lattice=None, centres=None):
    """Qi-Wu-Zhang model: C = 1 for -2 < m < 0, -1 for 0 < m < 2, otherwise 0."""
    x, y, z = PAULI
    translations = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
    hopping = [mass * z, (z - 1j * x) / 2, (z + 1j * x) / 2, (z - 1j * y) / 2, (z + 1j * y) / 2]
    lattice = np.diag([1.0, 1.0, 10.0]) if lattice is None else lattice
    return WannierModel(translations, hopping, lattice=lattice, centres=centres)


def quadratic_touching(mass):
    """d = (cos kx - cos ky, sin kx sin ky, 2 - m - cos kx - cos ky), both orbitals on one site mid-cell.

    The gap closes at Gamma with m, the bands touching quadratically: |C| = 2 for 0 < m < 4, 0 for m < 0.
    """
    x, y, z = PAULI
    translations = [[0, 0, 0]] + [[i, j, 0] for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    translations += [[1, -1, 0], [-1, 1, 0], [1, 1, 0], [-1, -1, 0]]
    hopping = [(2 - mass) * z, *[(x - z) / 2] * 2, *[(-x - z) / 2] * 2, *[y / 4] * 2, *[-y / 4] * 2]
    centres = np.array([[0.0, 0.0, 5.0]] * 2)
    return WannierModel(translations, hopping, lattice=np.diag([1.0, 1.0, 10.0]), centres=centres)


def moved(model, k):
    """The model with its bands moved by the fractional ``k``: what sat at Gamma sits there."""
    phases = np.exp(-2j * np.pi * (model.translations @ np.asarray(k, float)))
    hopping = phases[:, None, None] * model.hopping_matrices
    return WannierModel(model.translations, hopping, lattice=model.lattice, centres=model.centres)


def rice_mele(v, w, staggered=0.0, stacking=0.3):
    """Chains along a1 with A at x = 0 and B at x = a1/2, stacked along a2."""
    translations = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    hopping = np.zeros((5, 2, 2), complex)
    hopping[0] = [[staggered, v], [v, -staggered]]
    hopping[1][1, 0] = hopping[2][0, 1] = w
    hopping[3] = hopping[4] = stacking * np.eye(2)
    lattice = np.diag([2.0, 3.0, 12.0])
    centres = np.array([[0.0, 0.0, 6.0], [1.0, 0.0, 6.0]])
    return WannierModel(translations, hopping, lattice=lattice, centres=centres)


def kane_mele(onsite, interlayer=None, height=10.0, rashba=0.25, bond=1.0):
    """Kane-Mele model with Rashba coupling (PythTB's example): Z2 = 1 at onsite 1.0, 0 at 2.5.

    ``interlayer`` stacks the layers along a3 with a spin-independent hop. Without
    the onsite and Rashba terms the model is PT-symmetric: every level is doubly
    degenerate, and in a ribbon the partners of an edge state sit on opposite edges.
    ``bond`` is the hop inside the cell: other than 1 it moves the closing gap away from K.
    """
    lattice = np.array([[1.0, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0, 0, height]])
    table = {(0, 0, 0): np.kron(np.diag([onsite, -onsite]), np.eye(2)).astype(complex)}

    def hop(amplitude, i, j, translation):
        block = np.einsum("s,sij->ij", np.asarray(amplitude, complex), SIGMA)
        reverse = tuple(-value for value in translation)
        for key, a, b, value in ((tuple(translation), i, j, block), (reverse, j, i, block.conj().T)):
            table.setdefault(key, np.zeros((4, 4), complex))[2 * a : 2 * a + 2, 2 * b : 2 * b + 2] += value

    root = np.sqrt(3) / 2
    for translation in ([0, 0, 0], [-1, 0, 0], [0, -1, 0]):
        hop([1.0 if any(translation) else bond, 0, 0, 0], 0, 1, translation)
    hop(1j * rashba * np.array([0, 0.5, -root, 0]), 0, 1, [0, 0, 0])
    hop(1j * rashba * np.array([0, 0.5, root, 0]), 0, 1, [-1, 0, 0])
    hop(1j * rashba * np.array([0, -1.0, 0, 0]), 0, 1, [0, -1, 0])
    for translation in ([1, 0, 0], [-1, 1, 0], [0, -1, 0]):
        hop([0, 0, 0, 0.3j], 0, 0, translation)
        hop([0, 0, 0, 0.3j], 1, 1, [-value for value in translation])
    if interlayer is not None:
        for orbital in (0, 1):
            hop([interlayer, 0, 0, 0], orbital, orbital, [0, 0, 1])
    keys = sorted(table)
    reduced = np.repeat([[1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0]], 2, axis=0)
    return WannierModel(keys, [table[key] for key in keys], lattice=lattice, centres=reduced @ lattice)


def kane_mele_closing(bond=1.0):
    """The onsite energy where ``kane_mele(onsite, rashba=0, bond=bond)`` is gapless, and k: it is at +-k.

    Below that energy Z2 = 1. The bonds cancel where bond + 2 cos(2 pi k_1) = 0 with k_2 = -k_1, and the
    onsite energy the spin-orbit mass there.
    """
    angle = np.arccos(-0.5 * bond)
    return 0.6 * (2 * np.sin(angle) - np.sin(2 * angle)), np.array([angle, -angle, 0.0]) / (2 * np.pi)


def turned(model):
    """The model in the cell a1, a1 + a2: k_1 stays, and k_2 becomes k_1 + k_2."""
    translations = model.translations.copy()
    translations[:, 0] -= translations[:, 1]
    lattice = model.lattice.copy()
    lattice[1] += lattice[0]
    return WannierModel(translations, model.hopping_matrices, lattice=lattice, centres=model.centres)


def inverted_bands(mass, dimensions=2, mixing=0.4):
    """(m + sum cos k_i) tau_z and sines on anticommuting matrices: gapless at the momenta 0 and 1/2 only.

    Both inversion (tau_z) and time reversal hold, so (-1)^Z2 of a plane is the product of the signs of
    m + sum cos k_i at its four momenta: 2D (Bernevig-Hughes-Zhang) Z2 = 1 for 0 < |m| < 2, 3D a strong
    insulator for 1 < |m| < 3. ``mixing`` couples the spins of the layer.
    """
    x, y, z = PAULI
    one = np.eye(2)
    if dimensions == 2:
        sines = [np.kron(z, x) + mixing * np.kron(x, x), np.kron(one, y) + mixing * np.kron(x, x)]
    else:
        sines = [np.kron(spin, x) for spin in PAULI]
    translations, hopping = [[0, 0, 0]], [mass * np.kron(one, z)]
    for axis, matrix in enumerate(sines):
        for sign in (1, -1):
            translations.append([sign * (index == axis) for index in range(3)])
            hopping.append((np.kron(one, z) - 1j * sign * matrix) / 2)
    height = 1.0 if dimensions == 3 else 10.0
    lattice = np.diag([1.0, 1.0, height])
    centres = np.array([[0.0, 0.0, height / 2]] * 4)
    return WannierModel(translations, hopping, lattice=lattice, centres=centres)


def beside_each_other(models):
    """Layers of one lattice as one model whose orbitals do not mix: their Z2 indices add up."""
    keys = sorted({tuple(row) for model in models for row in model.translations.tolist()})
    size = models[0].nbnd
    hopping = np.zeros((len(keys), size * len(models), size * len(models)), complex)
    for place, model in enumerate(models):
        block = slice(size * place, size * (place + 1))
        for row, matrix in zip(model.translations.tolist(), model.hopping_matrices):
            hopping[keys.index(tuple(row)), block, block] += matrix
    centres = np.concatenate([model.centres for model in models])
    return WannierModel(keys, hopping, lattice=models[0].lattice, centres=centres)


def haldane(staggered=0.2, t=-1.0, t2=0.15, phase=np.pi / 2, height=10.0):
    """Haldane model with PythTB's example hops; centres on the honeycomb A and B sites."""
    lattice = np.array([[1.0, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0, 0, height]])
    second = t2 * np.exp(1j * phase)
    table = {(0, 0, 0): np.diag([-staggered, staggered]).astype(complex)}

    def hop(amplitude, i, j, translation):
        reverse = tuple(-value for value in translation)
        for key, a, b, value in ((tuple(translation), i, j, amplitude), (reverse, j, i, np.conj(amplitude))):
            table.setdefault(key, np.zeros((2, 2), complex))[a, b] += value

    hop(t, 0, 1, [0, 0, 0])
    hop(t, 1, 0, [1, 0, 0])
    hop(t, 1, 0, [0, 1, 0])
    for translation, conjugate in (([1, 0, 0], False), ([1, -1, 0], True), ([0, 1, 0], True)):
        hop(np.conj(second) if conjugate else second, 0, 0, translation)
    for translation, conjugate in (([1, -1, 0], False), ([0, 1, 0], False), ([1, 0, 0], True)):
        hop(np.conj(second) if conjugate else second, 1, 1, translation)
    keys = sorted(table)
    reduced = np.array([[1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0]])
    return WannierModel(keys, [table[key] for key in keys], lattice=lattice, centres=reduced @ lattice)


def cell_periodic_operators(model, k):
    """PythTB's convention-I H(k) and dH/dk_red at fractional k.

    H_ij(k) = sum_R H_ij(R) exp(2 pi i k.(R + tau_j - tau_i)); the derivative along
    each reduced axis is what pythtb's ``velocity(cartesian=False)`` returns.
    """
    tau = model.centres @ np.linalg.inv(model.lattice)
    span = model.translations[:, None, None, :] + tau[None, None, :, :] - tau[None, :, None, :]
    terms = np.exp(2j * np.pi * (span @ np.asarray(k, float))) * model.hopping_matrices
    return terms.sum(axis=0), np.einsum("rija,rij->aij", 2j * np.pi * span, terms)
