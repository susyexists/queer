"""The batched Hall curvature against the point-by-point evaluation and a change of basis."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from queer.capabilities import CapabilityError
from queer.compat.generator.openmx_steps import fermi_sea_sum, hall_rows
from queer.execution import ExecutionOptions
from queer.models.openmx import OpenMXModel
from queer.models.wannier import WannierModel
from queer.observables import _sampling
from queer.observables.integrated import ahc
from queer.physics import hall
from queer.physics.validation import NumericalError

LATTICE = np.array([[3.1, 0.2, 0.0], [-0.4, 2.7, 0.1], [0.3, 0.0, 4.9]])
CENTRES = np.array([[0.1, 0.2, 0.0], [1.4, -0.3, 0.8], [0.6, 1.1, 2.0], [-0.9, 0.5, 1.2]])
POINTS = np.random.default_rng(5).uniform(-1, 1, (6, 3))
LEVELS = np.linspace(-1.5, 1.5, 7)


class PointByPoint(WannierModel):
    """The same model without its packed table."""

    def curvature_tables(self):
        return ()


class OverlapPointByPoint(OpenMXModel):
    """The same nonorthogonal model without its packed tables."""

    def curvature_tables(self):
        return ()


def hermitian_blocks(rng, translations, shape):
    """Random decaying blocks with X(-R) = X(R)^dagger on a table closed under R -> -R."""
    lookup = {tuple(r): index for index, r in enumerate(translations.tolist())}
    blocks = rng.normal(size=(len(translations), *shape)) + 1j * rng.normal(size=(len(translations), *shape))
    blocks *= np.exp(-np.linalg.norm(translations, axis=1)).reshape(-1, *[1] * len(shape))
    opposite = [lookup[tuple(-r)] for r in translations]
    return (blocks + blocks[opposite].conj().swapaxes(1, 2)) / 2


def tables(kind, n_bands=4):
    rng = np.random.default_rng(3)
    translations = np.array(list(np.ndindex(3, 3, 3))) - 1
    hopping = hermitian_blocks(rng, translations, (n_bands, n_bands))
    position = None
    if kind == "full":
        position = 0.3 * hermitian_blocks(rng, translations, (n_bands, n_bands, 3))
        home = int(np.flatnonzero(~translations.any(axis=1))[0])
        position[home, np.arange(n_bands), np.arange(n_bands)] += CENTRES
    centres = None if kind == "origin" else CENTRES
    return translations, hopping, {"lattice": LATTICE, "centres": centres, "position": position}


def pair(kind):
    translations, hopping, options = tables(kind)
    return WannierModel(translations, hopping, **options), PointByPoint(translations, hopping, **options)


@pytest.mark.parametrize("engine", ["direct", "kubo"])
@pytest.mark.parametrize("kind", ["origin", "centres", "full"])
def test_batches_give_the_point_by_point_hall_tensor(kind, engine):
    batched, single = pair(kind)
    assert len(batched.curvature_tables()) == 1
    for options in (
        {"grid": (3, 4, 2)},
        {"grid": (3, 4, 2), "temperature_kelvin": 300.0},
        {"kpoints": POINTS, "weights": np.arange(1.0, 7.0)},
        {"grid": (4, 3, 1), "dimension": 2},
        {
            "grid": (3, 3, 2),
            "integration": {"method": "threshold", "threshold": 1.0, "subdivision": [2, 2, 2]},
        },
    ):
        got = ahc(batched, chemical_potentials=LEVELS, engine=engine, **options)
        want = ahc(single, chemical_potentials=LEVELS, engine=engine, **options)
        scale = np.abs(want["ahc"]).max()
        assert scale > 0
        assert_allclose(got["ahc"], want["ahc"], rtol=0, atol=1e-11 * scale)


def test_the_number_of_points_rotated_together_does_not_matter(monkeypatch):
    (table,) = pair("full")[0].curvature_tables()
    energies, curvatures = hall.table_curvatures(table, POINTS, 1e-9)
    monkeypatch.setattr(hall, "ROTATION_BYTES", 1)
    again = hall.table_curvatures(table, POINTS, 1e-9)
    assert_allclose(again[0], energies, atol=1e-13)
    assert_allclose(again[1], curvatures, rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError, match="engine"):
        hall.table_curvatures(table, POINTS, 1e-9, engine="fhs")


def test_a_k_dependent_change_of_basis_leaves_the_curvature_alone():
    """H' = W^dagger H W and r' = W^dagger tau W + i W^dagger dW describe the same states.

    W(k) = V exp(2 pi i k.m_j) V2 spreads the diagonal positions over the table, where only
    the curl of r' and its commutator together give back no curvature of their own.
    """
    translations, hopping, _ = tables("centres")
    rng = np.random.default_rng(8)
    first, second = (
        np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0] for _ in range(2)
    )
    shifts = np.array([[1, 0, 0], [0, 0, 0], [0, -1, 1], [1, 1, 0]])
    h, r = {}, {}

    def spread(target, key, block):
        """Add V2^dagger D^* (V^dagger block V) D V2 of one translation to ``target``."""
        block = first.conj().T @ block @ first
        for i, j in np.ndindex(4, 4):
            at = tuple(int(x) for x in np.asarray(key) + shifts[j] - shifts[i])
            part = np.zeros((4, 4), complex)
            part[i, j] = block[i, j]
            target[at] = target.get(at, 0) + second.conj().T @ part @ second

    for key, block in zip(translations, hopping, strict=True):
        spread(h, key, block)
    for axis in range(3):
        component = {}
        spread(component, (0, 0, 0), np.diag(CENTRES[:, axis]).astype(complex))
        home = -second.conj().T @ np.diag((shifts @ LATTICE)[:, axis]) @ second
        component[0, 0, 0] = component.get((0, 0, 0), 0) + home
        for key, block in component.items():
            r.setdefault(key, np.zeros((4, 4, 3), complex))[..., axis] += block
    keys = sorted(set(h) | set(r))
    plain = WannierModel(translations, hopping, lattice=LATTICE, centres=CENTRES)
    turned = WannierModel(
        keys,
        [h.get(key, np.zeros((4, 4))) for key in keys],
        lattice=LATTICE,
        position=[r.get(key, np.zeros((4, 4, 3))) for key in keys],
    )
    want = hall.table_curvatures(plain.curvature_tables()[0], POINTS, 1e-9)
    for engine in ("direct", "kubo"):
        got = hall.table_curvatures(turned.curvature_tables()[0], POINTS, 1e-9, engine)
        assert_allclose(got[0], want[0], atol=1e-12)
        assert_allclose(got[1], want[1], rtol=1e-9, atol=1e-9)


def test_an_operator_that_is_not_hermitian_is_left_to_the_pointwise_refusal():
    translations, hopping, options = tables("full")
    broken = np.array(options["position"])
    broken[0, 0, 1, 2] += 1e-6
    model = WannierModel(translations, hopping, **{**options, "position": broken})
    assert model.curvature_tables() == ()
    with pytest.raises(NumericalError, match="Non-Hermitian"):
        ahc(model, grid=(1, 1, 1), chemical_potentials=[0.0])
    # A translation without its partner, a repeated one, and no lattice.
    for vectors in ([[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 0]]):
        assert WannierModel(vectors, np.zeros((2, 1, 1)), lattice=LATTICE).curvature_tables() == ()
    assert WannierModel([[0, 0, 0]], np.zeros((1, 1, 1))).curvature_tables() == ()


def overlap_tables(spin_mode):
    """A random nonorthogonal model whose positions obey r(R) - r(-R)^dagger = R S(R)."""
    rng = np.random.default_rng(21)
    translations = np.array(list(np.ndindex(3, 3, 3))) - 1
    home = int(np.flatnonzero(~translations.any(axis=1))[0])
    n = 4
    hopping = hermitian_blocks(rng, translations, (n, n))
    position = 0.3 * hermitian_blocks(rng, translations, (n, n, 3))
    size = n if spin_mode == "nonmagnetic" else n // 2
    overlap = 0.04 * hermitian_blocks(rng, translations, (size, size))
    overlap[home] += np.eye(size)
    if size != n:
        overlap = np.kron(np.eye(2), overlap)
    if spin_mode == "collinear":
        channels = np.kron(np.eye(2), np.ones((size, size)))
        hopping, position = hopping * channels, position * channels[..., None]
    position = position + 0.5 * np.einsum("ra,rij->rija", translations @ LATTICE, overlap)
    options = {"position": np.moveaxis(position, -1, 0), "lattice": LATTICE, "spin_mode": spin_mode}
    return translations, hopping, overlap, options


@pytest.mark.parametrize("engine", ["direct", "kubo"])
@pytest.mark.parametrize("spin_mode", ["nonmagnetic", "soc", "collinear"])
def test_a_nonorthogonal_model_gives_the_point_by_point_hall_tensor(spin_mode, engine):
    *arrays, options = overlap_tables(spin_mode)
    batched, single = OpenMXModel(*arrays, **options), OverlapPointByPoint(*arrays, **options)
    assert len(batched.curvature_tables()) == (2 if spin_mode == "collinear" else 1)
    for controls in (
        {"grid": (3, 4, 2)},
        {"grid": (3, 4, 2), "temperature_kelvin": 300.0},
        {
            "grid": (3, 3, 2),
            "integration": {"method": "threshold", "threshold": 1.0, "subdivision": [2, 2, 2]},
        },
    ):
        got = ahc(batched, chemical_potentials=LEVELS, engine=engine, **controls)["ahc"]
        want = ahc(single, chemical_potentials=LEVELS, engine=engine, **controls)["ahc"]
        scale = np.abs(want).max()
        assert scale > 0
        assert_allclose(got, want, rtol=0, atol=1e-10 * scale)
    for occupied in (None, 2):
        rows = hall_rows(batched, 0.1, engine, occupied, POINTS)
        assert_allclose(rows, hall_rows(single, 0.1, engine, occupied, POINTS), rtol=1e-9, atol=1e-9)
        assert_allclose(rows, hall_rows(batched, 0.1, engine, occupied, POINTS, tables=()), atol=1e-9)
        assert np.isinf(rows[:, 9]).all() == (occupied is not None)
    sea = fermi_sea_sum(batched, LEVELS, engine, POINTS)
    assert_allclose(sea, fermi_sea_sum(single, LEVELS, engine, POINTS), rtol=1e-9, atol=1e-9)


def test_a_nonorthogonal_basis_leaves_the_curvature_alone():
    """chi' = chi T(k), T = T0 + T1 exp(2 pi i k.m): H' = T^dagger H T, S' = T^dagger T and
    r' = T^dagger tau T - i (dT)^dagger T describe the same states."""
    translations, hopping, _ = tables("centres")
    rng = np.random.default_rng(13)
    noise = 0.15 * (rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4)))
    change = {(0, 0, 0): np.eye(4) + noise[0], (1, -1, 0): noise[1]}

    def product(*factors):
        total = factors[0]
        for factor in factors[1:]:
            result = {}
            for left, a in total.items():
                for right, b in factor.items():
                    key = tuple(int(x) + int(y) for x, y in zip(left, right, strict=True))
                    result[key] = result.get(key, 0) + a @ b
            total = result
        return total

    def adjoint(factor):
        return {tuple(-x for x in key): block.conj().T for key, block in factor.items()}

    h = product(adjoint(change), dict(zip(map(tuple, translations), hopping, strict=True)), change)
    s = product(adjoint(change), change)
    r = []
    for axis in range(3):
        centre = {(0, 0, 0): np.diag(CENTRES[:, axis]).astype(complex)}
        slope = {key: 1j * (np.array(key) @ LATTICE)[axis] * block for key, block in change.items()}
        fixed = product(adjoint(change), centre, change)
        moving = product(adjoint(slope), change)
        r.append({key: fixed.get(key, 0) - 1j * moving.get(key, 0) for key in set(fixed) | set(moving)})
    turned = OpenMXModel(np.array(sorted(h)), h, s, position=r, lattice=LATTICE)
    plain = WannierModel(translations, hopping, lattice=LATTICE, centres=CENTRES)
    (table,), (reference,) = turned.curvature_tables(), plain.curvature_tables()
    want = hall.table_curvatures(reference, POINTS, 1e-9)
    for engine in ("direct", "kubo"):
        got = hall.table_curvatures(table, POINTS, 1e-9, engine)
        assert_allclose(got[0], want[0], atol=1e-11)
        assert_allclose(got[1], want[1], rtol=1e-9, atol=1e-9)


def test_a_model_with_operators_of_its_own_is_not_packed():
    class Shifted(WannierModel):
        def hamiltonian(self, k):
            return super().hamiltonian(k) + np.eye(self.nbnd)

    class Stretched(OpenMXModel):
        def derivatives(self, k, order=1):
            return {key: 2 * value for key, value in super().derivatives(k, order).items()}

    translations, hopping, options = tables("full")
    assert Shifted(translations, hopping, **options).curvature_tables() == ()
    *arrays, options = overlap_tables("soc")
    assert Stretched(*arrays, **options).curvature_tables() == ()
    model = OpenMXModel(*arrays, **options)
    assert len(model.curvature_tables()) == 1
    model.hamiltonian = lambda k: np.eye(4)
    assert model.curvature_tables() == ()


def test_a_broken_overlap_identity_is_left_to_the_pointwise_refusal():
    *arrays, options = overlap_tables("nonmagnetic")
    broken = np.array(options["position"])
    broken[0, 0, 1, 2] += 1e-3
    model = OpenMXModel(*arrays, **{**options, "position": broken})
    assert model.curvature_tables() == ()
    with pytest.raises(ValueError, match="dipole covariance"):
        ahc(model, grid=(1, 1, 1), chemical_potentials=[0.0])
    bare = OpenMXModel(*arrays, **{**options, "position": None})
    assert bare.curvature_tables() == ()
    with pytest.raises(CapabilityError, match="Position matrices"):
        ahc(bare, grid=(1, 1, 1), chemical_potentials=[0.0])
    singular = OpenMXModel([[0, 0, 0]], [np.eye(2)], [np.diag([1.0, -1.0])], lattice=LATTICE)
    with pytest.raises(NumericalError, match="Positive-definite overlap"):
        ahc(singular, grid=(1, 1, 1), chemical_potentials=[0.0])


@pytest.mark.parametrize("memory_mb", [None, 64.0])
def test_processes_share_the_points_of_a_batched_hall_sum(memory_mb):
    batched, _ = pair("full")
    options = {"grid": (5, 4, 3), "chemical_potentials": LEVELS}
    serial = ahc(batched, execution=ExecutionOptions(batch_size=7), **options)["ahc"]
    execution = ExecutionOptions(workers=2, batch_size=7, memory_mb=memory_mb)
    assert_allclose(ahc(batched, execution=execution, **options)["ahc"], serial, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("points", [np.arange(99.0).reshape(33, 3), [np.full((2, 3), i) for i in range(5)]])
def test_points_reach_the_workers_in_bounded_ordered_chunks(points, monkeypatch):
    handed = []
    run = _sampling._run_tasks

    def recorded(function, tasks, options):
        handed.extend(len(task[1]) for task in tasks)
        return run(function, tasks, options)

    monkeypatch.setattr(_sampling, "_run_tasks", recorded)
    monkeypatch.setattr(_sampling, "TASKS_PER_WORKER", 2)
    model = WannierModel([[0, 0, 0]], np.zeros((1, 1, 1)), lattice=LATTICE)
    values = _sampling.map_points(model, points, np.sum, ExecutionOptions(batch_size=12))
    assert values == [np.sum(point) for point in points]
    assert sum(handed) == len(points) and max(handed) <= 12
    assert len(handed) == (3 if len(points) == 33 else 2)
