"""Analytic 3D two-band lattice models with known nodes, for the node-search tests.

Each model is d(k).sigma (+ e(k) 1) on a unit cubic lattice, so Cartesian
k = 2 pi k_frac; the docstrings give the nodes in fractional coordinates.
"""

import numpy as np

from queer.models.wannier import WannierModel

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)
IDENTITY = np.eye(2, dtype=complex)


class Terms:
    """Fourier terms of a 2x2 model: cos(k.R) M and sin(k.R) M."""

    def __init__(self):
        self.table = {}

    def add(self, translation, matrix):
        key = tuple(int(x) for x in translation)
        self.table[key] = self.table.get(key, 0) + np.asarray(matrix, complex)

    def const(self, matrix):
        self.add((0, 0, 0), matrix)

    def cos(self, translation, matrix):
        self.add(translation, np.asarray(matrix) / 2)
        self.add(tuple(-x for x in translation), np.asarray(matrix) / 2)

    def sin(self, translation, matrix):
        self.add(translation, np.asarray(matrix) / 2j)
        self.add(tuple(-x for x in translation), -np.asarray(matrix) / 2j)

    def model(self, fermi_energy=0.0):
        keys = list(self.table)
        hopping = [np.broadcast_to(self.table[key], (2, 2)) for key in keys]
        return WannierModel(np.array(keys), np.array(hopping), lattice=np.eye(3), fermi_energy=fermi_energy)


X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def two_node(k0=np.pi / 2, tilt=0.0, in_plane=1.0, scale=1.0, broken=0.0):
    """d = (v sin kx, v sin ky, cos kz - cos k0 + 2 - cos kx - cos ky) + tilt cos kz 1.

    Nodes at (0, 0, +-k0/2pi) with chirality -1 at +k0 and +1 at -k0
    (J = diag(v, v, -+sin k0), v = ``in_plane``); the cone along z has velocity
    sin k0, so the node is type II when |tilt sin k0| > sin k0, i.e. |tilt| > 1.
    ``scale`` multiplies the whole model; ``broken`` adds sin(kx) 1, which no
    operation that reverses x leaves alone.
    """
    t = Terms()
    x, y, z = PAULI
    t.const((2 - np.cos(k0)) * z)
    t.sin(X, in_plane * x)
    t.sin(Y, in_plane * y)
    t.cos(X, -z)
    t.cos(Y, -z)
    t.cos(Z, z)
    if tilt:
        t.cos(Z, tilt * IDENTITY)
    if broken:
        t.sin(X, broken * IDENTITY)
    if scale != 1.0:
        t.table = {key: scale * value for key, value in t.table.items()}
    return t.model()


def four_node(energy_shift=0.0):
    """Time-reversal symmetric (T = K), inversion broken: d = (cos kx + 2 - cos ky - cos kz, sin ky, sin kx sin kz).

    Nodes at (+-1/4, 0, 0) with chirality -1 and at (1/2, 0, +-1/4) with +1;
    T maps each node to its partner at -k with the same chirality.
    ``energy_shift`` adds shift x (cos kx - 1)/2 1: the first pair stays at
    -shift/2, the second moves to -shift.
    """
    t = Terms()
    x, y, z = PAULI
    t.cos(X, x)
    t.const(2 * x)
    t.cos(Y, -x)
    t.cos(Z, -x)
    t.sin(Y, y)
    t.cos((1, 0, -1), z / 2)
    t.cos((1, 0, 1), -z / 2)
    if energy_shift:
        t.cos(X, energy_shift / 2 * IDENTITY)
        t.const(-energy_shift / 2 * IDENTITY)
    return t.model()


def double_weyl(k0=np.pi / 2):
    """d = (cos kx - cos ky, sin kx sin ky, cos kz - cos k0 + 2 - cos kx - cos ky).

    Two double-Weyl nodes at (0, 0, +-k0/2pi), chirality +2 at +k0 and -2 at
    -k0: the in-plane d winds twice and J has rank one at the node.
    """
    t = Terms()
    x, y, z = PAULI
    t.cos(X, x)
    t.cos(Y, -x)
    t.cos((1, -1, 0), y / 2)
    t.cos((1, 1, 0), -y / 2)
    t.const((2 - np.cos(k0)) * z)
    t.cos(X, -z)
    t.cos(Y, -z)
    t.cos(Z, z)
    return t.model()


def nodal_ring():
    """d = (cos kx + cos ky + cos kz - 3/2, sin kz, 0): one ring cos kx + cos ky = 1/2 at kz = 0."""
    t = Terms()
    x, y, _ = PAULI
    t.cos(X, x)
    t.cos(Y, x)
    t.cos(Z, x)
    t.const(-1.5 * x)
    t.sin(Z, y)
    return t.model()


def gapped():
    """d = (sin kx, sin ky, 7/2 - cos kx - cos ky - cos kz): |d_z| >= 1/2 everywhere."""
    t = Terms()
    x, y, z = PAULI
    t.sin(X, x)
    t.sin(Y, y)
    t.const(3.5 * z)
    t.cos(X, -z)
    t.cos(Y, -z)
    t.cos(Z, -z)
    return t.model()


def embedded(model, seed=3, below=2, above=2, coupling=0.05):
    """``model`` between spectator bands at -6.. and +6.. eV, weakly coupled, in a random basis."""
    rng = np.random.default_rng(seed)
    size = 2 + below + above
    table = {}
    for translation, hopping in zip(model.translations, model.hopping_matrices, strict=True):
        block = np.zeros((size, size), complex)
        block[below : below + 2, below : below + 2] = hopping
        table[tuple(translation)] = block
    onsite = table.setdefault((0, 0, 0), np.zeros((size, size), complex))
    for i in range(below):
        onsite[i, i] -= 6.0 + i
    for i in range(above):
        onsite[below + 2 + i, below + 2 + i] += 6.0 + i
    mixing = coupling * (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
    mixing[below : below + 2, below : below + 2] = 0
    onsite += mixing + mixing.conj().T
    basis, _ = np.linalg.qr(rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
    keys = list(table)
    hopping = [basis.conj().T @ table[key] @ basis for key in keys]
    return WannierModel(np.array(keys), np.array(hopping), lattice=np.eye(3))


def stacked(model, shifts):
    """Copies of ``model`` side by side, the i-th moved by ``shifts[i]`` eV: one band pair per copy."""
    size = model.hopping_matrices.shape[1]
    table = []
    for translation, hopping in zip(model.translations, model.hopping_matrices, strict=True):
        block = np.zeros((size * len(shifts),) * 2, complex)
        for i, shift in enumerate(shifts):
            part = slice(i * size, (i + 1) * size)
            block[part, part] = hopping + (shift * np.eye(size) if not np.any(translation) else 0)
        table.append(block)
    return WannierModel(np.asarray(model.translations), np.array(table), lattice=np.eye(3))
