"""Metric-dipole readouts of the finite-field Hall response.

Kernel level: the polarizability G and the induced-curvature kernel W = d_s K_ts - d_t K_ss against the
massive Dirac closed forms, the Wannier fast path, the step of the central difference and the refusals.
Transport level: the readouts of one prepared calculator on a four-band model with four separate bands,
their linear relations, the charge-sign relation between presets, the two mirror directions and storage.
"""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

from queer.capabilities import CapabilityError
from queer.finite_field import (
    FourBandModel,
    FourBandParams,
    NativePlaneModel,
    PreparedHallResponse,
    resolve_options,
)
from queer.finite_field.config import PAPER
from queer.finite_field.geometry.gridded import GriddedGeometry
from queer.finite_field.geometry.kubo import band_geometry
from queer.finite_field.geometry.provider import ModelGeometry
from queer.finite_field.harmonics import harmonics
from queer.finite_field.models.base import field_frame, rotate_derivatives
from queer.finite_field.models.lattice_reg import lattice_regularized_fourband
from queer.finite_field.models.toy import MassiveDirac
from queer.finite_field.native import FieldPlane
from queer.finite_field.transport.hall import READOUT_BANDS, READOUTS, HallCalculator
from queer.finite_field.transport.lines import INDUCED_BANDS, _induced_stage, _other_band_nearer, solve_line
from queer.finite_field.units import eE, hall_prefactor, kappa
from queer.models.wannier import WannierModel
from queer.physics.qgeom import layer_geometry

_S0 = np.eye(2, dtype=complex)
_SX = np.array([[0, 1], [1, 0]], dtype=complex)
_SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
_SZ = np.array([[1, 0], [0, -1]], dtype=complex)
_GX, _GY = np.kron(_SX, _S0), np.kron(_SY, _S0)
_GM, _GB, _GV = np.kron(_SZ, _SZ), np.kron(_SZ, _SX), np.kron(_S0, _SZ)


class WarpedBilayer:
    """Four-band test model with four separate bands (matrices s (x) t, eV and 1/Angstrom):

        H = A (kx sx + strain ky sy) t0 + m(k) sz tz + Bl sz tx + VL s0 tz,
        m(k) = M - B k^2 + lam (kx^3 - 3 kx ky^2).

    Block form. With D = A (kx sx + strain ky sy), Q = D tz + m sz, Z = s0 tz and X = sz tx:
        H = (Q + VL) Z + Bl X,   [Q, Z] = [Q, X] = 0,   {Z, X} = 0,   Z^2 = X^2 = 1,
        Q^2 = n^2,   n(k)^2 = A^2 (kx^2 + strain^2 ky^2) + m^2.
    In the block Q = q (q = +n or -n) Z and X act as two Pauli matrices, so E = +-sqrt((q + VL)^2 + Bl^2).
    The bands are -hi, -lo, lo, hi with lo^2 = (n - |VL|)^2 + Bl^2 and hi^2 = (n + |VL|)^2 + Bl^2:
    separate for VL != 0, pairwise degenerate at VL = 0. The pair is the two inner bands (1, 2), both in
    the block q = -n sign(VL).

    Pair metric. d_a H = (d_a Q) Z and, from Q^2 = n^2, d_a Q = (d_a n / n) Q + R with {R, Q} = 0. R leaves
    the block, so <c| d_a H |v> = q (d_a n / n) <c| Z |v> with |<c| Z |v>| = Bl / lo, and
        g^cv_ab = d_a n d_b n Bl^2 / (4 lo^4).
    n grows from |M| at k = 0. For |VL| < |M| the gap 2 lo of a line is smallest where d_s n = 0: the pair
    metric vanishes there and Eq. 8 has no finite critical field. For |VL| > |M| the inner bands anticross
    on the ring n(k) = |VL| (gap 2 Bl, E_c = pi Bl^2 / |d_s n|), twice on every line through it. The
    default VL = 1.5 meV puts the ring at |k| ~ 3.4e-3 with E_c ~ 2.8e4 V/m on the central line; every
    transport test runs there.

    Symmetries the tests rely on.
    * Antiunitary mirror: only sy is imaginary and m is even in ky, so H*(kx, ky) = H(kx, -ky) for any VL,
      lam and strain. Energies and the Berry curvature are even in ky; of a real symmetric band tensor K
      (metric, polarizability) K_xx and K_yy are even and K_xy is odd.
    * lam breaks kx -> -kx; strain != 1 breaks the threefold axis of the cubic term.
    * Chiral: sz ty anticommutes with every term and maps band c to band v at the same k, so
      Omega_v = Omega_c, g^v = g^c, G^v = -G^c and W^v = -W^c. The Berry "c_minus_v" readout of this
      model is zero, and its parity is tested on the bands c and v.
    * Nearest band: the partner is 2 lo away, the next band hi - lo. On the ring hi - lo ~ 2 |VL| is three
      times the gap. hi - lo < 2 lo needs n^2 - 2.5 n |VL| + VL^2 + Bl^2 > 0, with the defaults
      n > 2.9 meV (|k| beyond about 8e-3): only there a band other than the partner is the nearest.
    """

    n_orb = 4

    def __init__(self, VL=1.5e-3, lam=500.0, strain=1.0, A=0.3290, M=-1.022e-3, B=-0.9994, Bl=0.4573e-3):
        self.VL, self.lam, self.strain = float(VL), float(lam), float(strain)
        self.A, self.M, self.B, self.Bl = float(A), float(M), float(B), float(Bl)

    def band_pair(self):
        return 1, 2

    def describe(self):
        return {"model": "warped_bilayer", **vars(self)}

    def _mass(self, kx, ky):
        """m(k) and its Cartesian gradient."""
        mass = self.M - self.B * (kx * kx + ky * ky) + self.lam * (kx**3 - 3.0 * kx * ky * ky)
        mass_x = -2.0 * self.B * kx + 3.0 * self.lam * (kx * kx - ky * ky)
        mass_y = -2.0 * self.B * ky - 6.0 * self.lam * kx * ky
        return mass, mass_x, mass_y

    def radius(self, kx, ky):
        """n(k) of the class docstring and its Cartesian gradient (from n dn = A^2 k_eff dk + m dm)."""
        mass, mass_x, mass_y = self._mass(kx, ky)
        n = np.sqrt(self.A**2 * (kx * kx + self.strain**2 * ky * ky) + mass * mass)
        return n, (self.A**2 * kx + mass * mass_x) / n, (self.A**2 * self.strain**2 * ky + mass * mass_y) / n

    def hamiltonian(self, kx, ky):
        kx, ky = np.broadcast_arrays(np.asarray(kx, dtype=float), np.asarray(ky, dtype=float))
        mass = self._mass(kx, ky)[0]
        H = (self.A * kx)[..., None, None] * _GX + (self.A * self.strain * ky)[..., None, None] * _GY
        return H + mass[..., None, None] * _GM + self.Bl * _GB + self.VL * _GV

    def dhamiltonian(self, kx, ky):
        kx, ky = np.broadcast_arrays(np.asarray(kx, dtype=float), np.asarray(ky, dtype=float))
        one = np.ones_like(kx)[..., None, None]
        _, mass_x, mass_y = self._mass(kx, ky)
        return (
            self.A * one * _GX + mass_x[..., None, None] * _GM,
            self.A * self.strain * one * _GY + mass_y[..., None, None] * _GM,
        )


class TwoCones:
    """Two massive Dirac cones with masses m +- split (s (x) t), coupled by w kx s0 tx:

        H = v (kx sx + ky sy) t0 + m sz t0 + split sz tz + w kx s0 tx.

    The pair (1, 2) is the cone of the smaller mass, with a Dirac cone's own metric. Band 3 lies about
    2 split above band 2 and is connected to it by w alone: <2| d_x H |3> ~ w, so their connection is
    w / (2 split) and their mixing turns on the width split / w.
    """

    n_orb = 4

    def __init__(self, split, v=0.3, m=1.3e-3, w=1e-3):
        self.split, self.v, self.m, self.w = float(split), float(v), float(m), float(w)

    def band_pair(self):
        return 1, 2

    def describe(self):
        return {"model": "two_cones", **vars(self)}

    def hamiltonian(self, kx, ky):
        kx, ky = np.broadcast_arrays(np.asarray(kx, dtype=float), np.asarray(ky, dtype=float))
        fixed = self.m * np.kron(_SZ, _S0) + self.split * np.kron(_SZ, _SZ)
        linear = self.v * _GX + self.w * np.kron(_S0, _SX)
        return fixed + kx[..., None, None] * linear + ky[..., None, None] * (self.v * _GY)

    def dhamiltonian(self, kx, ky):
        one = np.ones(np.broadcast_shapes(np.shape(kx), np.shape(ky)))[..., None, None]
        return one * (self.v * _GX + self.w * np.kron(_S0, _SX)), one * (self.v * _GY)


P = FourBandParams()
DIRAC = MassiveDirac(v=0.3, m=-1.3e-3)
# strain and a field 0.4 rad off the mirror line: no symmetry cancels a readout in the mechanics tests
TILTED = WarpedBilayer(strain=1.3)
MIRROR = WarpedBilayer()
FIELDS = np.array([-3e4, -2e4, -1e4, 1e4, 2e4, 3e4])
MD_READOUTS = tuple(name for name in READOUTS if name != "berry")
BERRY_KEYS = [("c", 1), ("v", 1), ("c", -1), ("v", -1)]
GEOMETRY_FIELDS = (
    "eps_v",
    "eps_c",
    "omega_v",
    "omega_c",
    "g_cv",
    "g_v_total",
    "g_c_total",
    "v_cv",
    "deg_flag",
)
MD_KEYS = {
    "fd_step",
    "fd_change",
    "fd_diff",
    "fd_scale",
    "wsum_c",
    "wsum_other_c",
    "wsum_v",
    "wsum_other_v",
    "wtotal_c",
    "wdressed_c",
    "wtotal_v",
    "wdressed_v",
}


def _peak(values) -> float:
    return float(np.max(np.abs(values)))


def _left(calc, fields, readout: str, band: str) -> float:
    """Share of a readout's uncancelled size that the sum over its lines leaves."""
    return _peak(calc.J(fields, readout=readout, band=band)) / _peak(
        calc.uncancelled(fields, readout=readout, band=band)
    )


def _options(preset="paper", metric_dipole=True, **changes):
    """Small transport settings of the mechanics tests; the identities they check hold at any resolution."""
    base = resolve_options(
        {
            "preset": preset,
            "drive": {"E_min": 1e3, "E_max": 3e4, "angle": 0.4},
            "crossings": {"window": 0.02, "scan_points": 513},
            "quadrature": {"du": 1.0, "dmin": 1e-7},
        }
    )
    return base.with_(**{"conventions.metric_dipole": metric_dipole, **changes})


@functools.cache
def _prepared(preset: str, metric_dipole: bool) -> HallCalculator:
    options = _options(preset, metric_dipole)
    return HallCalculator(TILTED, options, keep_nodes=True, use_numba=False).prepare()


@functools.cache
def _mirror_run(preset: str, along_y: bool) -> HallCalculator:
    """MIRROR with the field along x (the mirror line) or along y, at the preset's own resolution."""
    options = resolve_options(
        {
            "preset": preset,
            "drive": {"E_min": 1e3, "E_max": 3e4, "angle": 0.5 * math.pi if along_y else 0.0},
            "conventions": {"metric_dipole": True},
        }
    )
    return HallCalculator(MIRROR, options, use_numba=False).prepare()


# ----------------------------------------------------------------------------------------------------
# massive Dirac closed forms
# ----------------------------------------------------------------------------------------------------
# H = v (kx sx + ky sy) + m sz is isotropic, so in the field frame (s along the field, t across) it reads
# H = d . sigma with d = (v s, v t, m) and E = |d|. With the unit vector n = d / E the quantum metric of
# either band is g_ab = (1/4) d_a n . d_b n, and d_s n = v e_s / E - d v^2 s / E^3 gives
#     g_ss = v^2 (v^2 t^2 + m^2) / (4 E^4),  g_st = -v^4 s t / (4 E^4),  g_tt = v^2 (v^2 s^2 + m^2) / (4 E^4).
# The only partner of band c lies 2 E below it and that of band v lies 2 E above, so the polarizability
# (the metric terms over one more power of the signed gap) is
#     G^c_ab = g_ab / (2 E),   G^v_ab = -G^c_ab.
# Induced-curvature kernel of band c, from G_ts = -v^4 s t / (8 E^5), G_ss = v^2 (v^2 t^2 + m^2) / (8 E^5)
# and d_s E = v^2 s / E, d_t E = v^2 t / E:
#     d_s G_ts = -(v^4 t / 8) (E^2 - 5 v^2 s^2) / E^7,
#     d_t G_ss =  (v^4 t / 8) (2 E^2 - 5 (v^2 t^2 + m^2)) / E^7,
#     W^c = d_s G_ts - d_t G_ss = -(v^4 t / (8 E^7)) (3 E^2 - 5 E^2) = v^4 t / (4 E^5),   W^v = -W^c.
# With one partner band the metric over the pair gap is the polarizability: Q^c = G^c, Q^v = G^v.


def _dirac_energy(model, s, t):
    return np.sqrt(model.v**2 * (s * s + t * t) + model.m**2)


def _dirac_polarizability(model, s, t):
    """G^c [ss, st, tt] in the field frame (comment above)."""
    v2 = model.v**2
    scale = v2 / (8.0 * _dirac_energy(model, s, t) ** 5)
    return np.stack(
        [scale * (v2 * t * t + model.m**2), -scale * v2 * s * t, scale * (v2 * s * s + model.m**2)], axis=-1
    )


def _dirac_kernel(model, s, t):
    """W^c in the field frame (comment above)."""
    return model.v**4 * t / (4.0 * _dirac_energy(model, s, t) ** 5)


# ----------------------------------------------------------------------------------------------------
# polarizability
# ----------------------------------------------------------------------------------------------------
def test_polarizability_matches_massive_dirac_closed_form():
    rng = np.random.default_rng(1)
    kx, ky = rng.uniform(-0.012, 0.012, (2, 64))
    for angle in (0.0, 0.37):
        geo = band_geometry(DIRAC, kx, ky, angle=angle, polarizability=True)
        s = kx * math.cos(angle) + ky * math.sin(angle)
        t = -kx * math.sin(angle) + ky * math.cos(angle)
        expected = _dirac_polarizability(DIRAC, s, t)
        scale = _peak(expected)
        for name, sign in (("pol_c", 1.0), ("pol_v", -1.0)):
            deviation = _peak(getattr(geo, name) - sign * expected)
            assert deviation < 1e-10 * scale, (
                f"{name} at angle {angle}: deviation {deviation:.3e} A^2/eV of {scale:.3e}"
            )
        # one partner band: the polarizability is the band metric over the signed pair gap
        ratio = _peak(geo.pol_c - geo.g_c_total / geo.eps_g[:, None]) / scale
        assert ratio < 1e-12, f"pol_c against g_c_total / eps_g at angle {angle}: {ratio:.3e}"


@pytest.mark.parametrize("model", [DIRAC, TILTED], ids=["dirac", "bilayer"])
def test_polarizability_off_leaves_geometry_unchanged(model):
    rng = np.random.default_rng(3)
    kx, ky = rng.uniform(-0.012, 0.012, (2, 8, 5))
    for angle in (0.0, 0.37):
        plain = band_geometry(model, kx, ky, angle=angle, keep_eps=True)
        extended = band_geometry(model, kx, ky, angle=angle, keep_eps=True, polarizability=True)
        assert plain.pol_v is None and plain.pol_c is None
        assert extended.pol_v.shape == extended.pol_c.shape == (8, 5, 3)
        assert np.isfinite(extended.pol_v).all() and np.isfinite(extended.pol_c).all()
        for name in (*GEOMETRY_FIELDS, "eps"):
            np.testing.assert_array_equal(getattr(extended, name), getattr(plain, name), err_msg=name)
    provider = ModelGeometry(model, 0.37)
    default = provider.geometry(kx, ky)
    assert default.pol_v is None and default.pol_c is None and default.eps is None
    extended = provider.geometry(kx, ky, polarizability=True)
    assert extended.eps is None
    for name in GEOMETRY_FIELDS:
        np.testing.assert_array_equal(getattr(extended, name), getattr(default, name), err_msg=name)
    flat = extended.reshape((40,))
    np.testing.assert_array_equal(flat.pol_v, extended.pol_v.reshape(40, 3))
    np.testing.assert_array_equal(flat.pol_c, extended.pol_c.reshape(40, 3))
    assert default.reshape((40,)).pol_c is None


def test_bilayer_bands_and_pair_metric_follow_the_block_form():
    """Class docstring of WarpedBilayer: bands (-hi, -lo, lo, hi) and g^cv_ab = d_a n d_b n Bl^2 / (4 lo^4)."""
    rng = np.random.default_rng(4)
    s, t = rng.uniform(-0.012, 0.012, (2, 200))
    for model, angle in ((TILTED, 0.4), (WarpedBilayer(VL=-0.5e-3, lam=2000.0), 1.1)):
        geo = ModelGeometry(model, angle).geometry(s, t, keep_eps=True)
        n, n_x, n_y = model.radius(*field_frame(s, t, angle))
        n_s = math.cos(angle) * n_x + math.sin(angle) * n_y
        n_t = -math.sin(angle) * n_x + math.cos(angle) * n_y
        lo, hi = (np.sqrt((n + sign * abs(model.VL)) ** 2 + model.Bl**2) for sign in (-1.0, 1.0))
        bands = np.stack([-hi, -lo, lo, hi], axis=-1)
        deviation = _peak(geo.eps - bands)
        assert deviation < 1e-10 * _peak(bands), f"VL = {model.VL}: bands off by {deviation:.3e} eV"
        metric = np.stack([n_s * n_s, n_s * n_t, n_t * n_t], axis=-1) * (model.Bl**2 / (4.0 * lo**4))[:, None]
        deviation = _peak(geo.g_cv - metric)
        assert deviation < 1e-9 * _peak(metric), (
            f"VL = {model.VL}: pair metric off by {deviation:.3e} A^2 of {_peak(metric):.3e}"
        )
    # Field along y: the mirror makes n even in s, so d_s n = 0 at s = 0. Below the ring regime that is
    # the gap minimum of the line, the only place where Eq. 8 reads the pair metric, and it is zero there.
    s = 5e-5 * np.arange(-200, 201)
    geo = ModelGeometry(WarpedBilayer(VL=0.5e-3), 0.5 * math.pi).geometry(s, np.full_like(s, 1e-3))
    centre = int(np.argmin(geo.eps_g))
    assert s[centre] == 0.0, f"gap minimum of the line at s = {s[centre]:.3e}"
    ratio = float(geo.g_cv[centre, 0]) / _peak(geo.g_cv[:, 0])
    assert ratio < 1e-12, f"pair metric at the gap minimum: {ratio:.3e} of its largest value on the line"


def _wannier_model():
    """Small orthogonal Wannier model without centres or position matrices: the fast path is then the
    plain sum over states of the same H(k) and dH/dk."""
    translations = np.array([(a, b, 0) for a in range(-1, 2) for b in range(-1, 2)])
    rng = np.random.default_rng(11)
    hopping = rng.normal(size=(9, 4, 4)) + 1j * rng.normal(size=(9, 4, 4))
    hopping = (hopping + hopping[::-1].conj().transpose(0, 2, 1)) * 0.03
    hopping[4] += np.diag(np.arange(4) * 2.0)
    lattice = np.array([[4, 0, 0], [-2, np.sqrt(12), 0], [0, 0, 20]])
    return WannierModel(translations, hopping, lattice=lattice)


class _PlainView:
    """H and dH of a native view behind the plain model interface (kubo.band_geometry's own sum)."""

    def __init__(self, view):
        self.view = view
        self.n_orb = view.n_orb

    def hamiltonian(self, kx, ky):
        return self.view.hamiltonian(kx, ky)

    def dhamiltonian(self, kx, ky):
        return self.view.dhamiltonian(kx, ky)

    def band_pair(self):
        return self.view.band_pair()


def test_wannier_fast_path_polarizability_matches_plain_sum_and_qgeom():
    """queer.physics.qgeom.layer_geometry returns G = 2 sum_m Re(V_a conj V_b) / (E_n - E_m)^3 (its
    `contrib = 2 Re(pair) / (E_n - E_m)` with pair = V_a conj(V_b) / (E_m - E_n)^2), twice the
    polarizability defined here."""
    view = NativePlaneModel(_wannier_model(), occupied_bands=2)
    v, c = view.band_pair()
    rng = np.random.default_rng(7)
    kx, ky = rng.uniform(-0.2, 0.2, (2, 12))
    for angle in (0.0, 0.37):
        fast = view.geometry(kx, ky, angle, polarizability=True)
        without = view.geometry(kx, ky, angle)
        assert without.pol_v is None and without.pol_c is None
        for name in GEOMETRY_FIELDS:
            np.testing.assert_array_equal(getattr(fast, name), getattr(without, name), err_msg=name)
        plain = band_geometry(_PlainView(view), kx, ky, angle=angle, polarizability=True)
        dH = rotate_derivatives(*view.dhamiltonian(kx, ky), angle)
        half = 0.5 * layer_geometry(view.hamiltonian(kx, ky), dH, window=(v, c + 1))["G"]
        for index, name in enumerate(("pol_v", "pol_c")):
            got = getattr(fast, name)
            scale = _peak(got)
            assert scale > 0
            deviation = _peak(got - getattr(plain, name))
            assert deviation < 1e-9 * scale, f"{name} fast against plain, angle {angle}: {deviation:.3e}"
            reference = np.stack([half[:, index, 0, 0], half[:, index, 0, 1], half[:, index, 1, 1]], axis=-1)
            deviation = _peak(got - reference)
            assert deviation < 1e-9 * scale, f"{name} against qgeom G / 2, angle {angle}: {deviation:.3e}"
    # through the provider the points of one line use the factorised Bloch sums
    provider = ModelGeometry(view, 0.37)
    s, t = np.linspace(-0.15, 0.15, 7), np.full(7, 0.02)
    on_line = provider.geometry(s, t, polarizability=True)
    direct = view.geometry(*provider.cartesian(s, t), 0.37, polarizability=True)
    for name in ("pol_v", "pol_c"):
        deviation = _peak(getattr(on_line, name) - getattr(direct, name))
        assert deviation < 1e-9 * _peak(getattr(direct, name)), f"{name} on a line: {deviation:.3e}"


# ----------------------------------------------------------------------------------------------------
# induced-curvature kernels
# ----------------------------------------------------------------------------------------------------
def test_induced_kernels_match_massive_dirac_closed_form():
    rng = np.random.default_rng(2)
    s, t = rng.uniform(-0.012, 0.012, (2, 8, 10))
    for angle in (0.0, 0.37):
        provider = ModelGeometry(DIRAC, angle)
        kernels = provider.induced_kernels(s, t, h=2e-6)
        expected = _dirac_kernel(DIRAC, s, t)
        scale = _peak(expected)
        assert set(kernels) == set(INDUCED_BANDS)
        for name, sign in (("wc", 1.0), ("wv", -1.0), ("qc", 1.0), ("qv", -1.0)):
            assert kernels[name].shape == (8, 10)
            deviation = _peak(kernels[name] - sign * expected)
            assert deviation < 2e-5 * scale, (
                f"{name} at angle {angle}: deviation {deviation:.3e} A^3/eV of {scale:.3e}"
            )
        # two bands: the metric over the pair gap is the whole polarizability (no other band)
        for metric, total in (("qc", "wc"), ("qv", "wv")):
            difference = _peak(kernels[metric] - kernels[total])
            assert difference < 1e-8 * scale, f"{metric} - {total} at angle {angle}: {difference:.3e}"
        centred = provider.induced_kernels(s, t, h=2e-6, centre=provider.geometry(s, t))
        for name in INDUCED_BANDS:
            difference = _peak(centred[name] - kernels[name])
            assert difference <= 1e-9 * scale, f"{name} with a supplied centre: {difference:.3e}"
    for step in (0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite-difference step"):
            provider.induced_kernels(s, t, h=step)
    with pytest.raises(ValueError, match="centre must be"):
        provider.induced_kernels(s, t, h=2e-6, centre=provider.geometry(s[:, :4], t[:, :4]))


def _dressed_curvature(model, band, s, t, angle, force, side=2e-5):
    """Berry curvature -2 Im <d_s u|d_t u> of a band at (s, t), from the phase its states collect around a
    square of the given side. The states are dressed to first order by the potential energy -force * r_s of a
    carrier that the field pushes along +s with `force` (eV/A); no geometry tensor of the engine enters."""
    corner_s = s + 0.5 * side * np.array([-1.0, 1.0, 1.0, -1.0])
    corner_t = t + 0.5 * side * np.array([-1.0, -1.0, 1.0, 1.0])
    kx, ky = field_frame(corner_s, corner_t, angle)
    eps, U = np.linalg.eigh(model.hamiltonian(kx, ky))
    slope, _ = rotate_derivatives(*model.dhamiltonian(kx, ky), angle)
    states = []
    for e, u, dH in zip(eps, U, slope):
        own, others = u[:, band], np.arange(e.size) != band
        gaps = e[band] - e[others]
        # <m| r_s |n> = i <m| d_s n> = i <m| d_s H |n> / (eps_n - eps_m)
        position = 1j * (u[:, others].conj().T @ dH @ own) / gaps
        states.append(own + u[:, others] @ (-force * position / gaps))
    loop = np.prod([np.vdot(states[i], states[(i + 1) % 4]) for i in range(4)])
    return -float(np.angle(loop)) / side**2


@pytest.mark.parametrize("model", [DIRAC, TILTED], ids=["dirac", "bilayer"])
def test_the_dressed_bands_gain_the_induced_curvature(model):
    """The sign and the factor 2 of Omega^(1) = -charge_sign * 2 eE W, from the dressed states themselves."""
    angle, field = 0.4, float(eE(30.0))
    v, c = model.band_pair()
    provider = ModelGeometry(model, angle)
    s, t = np.random.default_rng(5).uniform(-6e-3, 6e-3, (2, 12))
    geo, kernels = provider.geometry(s, t), provider.induced_kernels(s, t, h=2e-6)

    def curvature(band, force):
        return np.array([_dressed_curvature(model, band, *point, angle, force) for point in zip(s, t)])

    for band, omega, kernel in ((c, geo.omega_c, kernels["wc"]), (v, geo.omega_v, kernels["wv"])):
        assert _peak(curvature(band, 0.0) - omega) < 1e-3 * _peak(omega), f"band {band} without a field"
        for charge_sign in (1, -1):
            force = charge_sign * field
            # odd part in the field: the second-order term of the dressing is even
            gained = 0.5 * (curvature(band, force) - curvature(band, -force))
            expected = -charge_sign * 2.0 * field * kernel
            deviation = _peak(gained - expected) / _peak(expected)
            assert deviation < 1e-3, f"band {band}, charge sign {charge_sign}: {deviation:.3e}"


def test_wannier_induced_kernels_match_the_plain_sum_and_follow_the_plane_origin():
    model = _wannier_model()
    view = NativePlaneModel(model, occupied_bands=2)
    angle = 0.37
    # the points of one line: the Wannier path then uses its factorised Bloch sums, on t and on t +- h
    s, t = np.linspace(-0.15, 0.15, 11), np.full(11, 0.03)
    fast = ModelGeometry(view, angle).induced_kernels(s, t, h=2e-6)
    plain = ModelGeometry(_PlainView(view), angle).induced_kernels(s, t, h=2e-6)
    s0, t0 = 0.04, -0.02
    origin = tuple(view.plane.fractional(model, s0, t0, angle))
    moved = NativePlaneModel(model, plane=FieldPlane(origin=origin), occupied_bands=2)
    shifted = ModelGeometry(moved, angle).induced_kernels(s - s0, t - t0, h=2e-6)
    for name in INDUCED_BANDS:
        scale = _peak(plain[name])
        assert scale > 0, name
        for label, values in (
            ("plain sum", plain[name]),
            ("a plane with its origin elsewhere", shifted[name]),
        ):
            deviation = _peak(fast[name] - values) / scale
            assert deviation < 1e-6, f"{name} of the Wannier path against {label}: {deviation:.3e}"


def test_induced_kernel_step_convergence():
    """A central difference has W_h = W + a h^2 + O(h^4): its error falls fourfold when h halves, and
    (W_4h - W_2h) / (W_2h - W_h) = 12 / 3 = 4."""
    rng = np.random.default_rng(5)
    s, t = rng.uniform(-0.008, 0.008, (2, 120))
    provider = ModelGeometry(DIRAC, 0.37)
    exact = _dirac_kernel(DIRAC, s, t)
    fine = np.linalg.norm(provider.induced_kernels(s, t, h=5e-5)["wc"] - exact)
    coarse = np.linalg.norm(provider.induced_kernels(s, t, h=1e-4)["wc"] - exact)
    assert 3.6 < coarse / fine < 4.4, f"Dirac error ratio h = 1e-4 against 5e-5: {coarse / fine:.4f}"

    bilayer = ModelGeometry(TILTED, 0.4)
    s, t = rng.uniform(-0.006, 0.006, (2, 120))
    one, two, four = (bilayer.induced_kernels(s, t, h=step) for step in (1e-5, 2e-5, 4e-5))
    production, doubled = (bilayer.induced_kernels(s, t, h=step) for step in (2e-6, 4e-6))
    for name in INDUCED_BANDS:
        ratio = np.linalg.norm(four[name] - two[name]) / np.linalg.norm(two[name] - one[name])
        assert 3.5 < ratio < 4.5, f"{name}: Richardson ratio {ratio:.4f} (expected 4)"
        change = _peak(production[name] - doubled[name]) / _peak(production[name])
        assert change < 1e-3, f"{name}: change between h = 2e-6 and 4e-6 is {change:.3e}"


def test_kernels_stay_smooth_where_the_nearest_band_switches():
    """Q is always taken over the gap to the pair partner, so nothing jumps where another band becomes
    the nearest; only the line statistic wsum_other reads that switch."""
    provider = ModelGeometry(FourBandModel(P.at(0.5)))
    radius = np.linspace(2e-4, 6e-3, 581)
    nearer = _other_band_nearer(provider.geometry(radius, 0.0 * radius, keep_eps=True).eps, 2, 1)
    switch = np.flatnonzero(nearer[1:] != nearer[:-1])
    assert switch.size == 1, f"expected one switch of the nearest band on the radius scan, got {switch.size}"
    k_switch = 0.5 * (radius[switch[0]] + radius[switch[0] + 1])
    # a line at t != 0 through the switch radius (W is odd in t for this isotropic model)
    s = 0.8 * k_switch + 1e-6 * np.arange(-20, 21)
    t = np.full_like(s, 0.6 * k_switch)
    geo = provider.geometry(s, t, keep_eps=True)
    flags = _other_band_nearer(geo.eps, 2, 1)
    assert flags[0] != flags[-1], "the stencil line does not cross the switch radius"
    kernels = provider.induced_kernels(s, t, h=2e-6, centre=geo)
    for name in INDUCED_BANDS:
        values = kernels[name]
        assert np.isfinite(values).all()
        jump = _peak(np.diff(values)) / _peak(values)
        assert jump < 0.05, f"{name}: largest step between neighbours {jump:.3e} of its size"


def test_induced_kernels_refuse_the_precision_patch():
    critical = NativePlaneModel(lattice_regularized_fourband(P.at(1.0), 4.33), band_pair=(1, 2))
    provider = ModelGeometry(critical)
    assert provider.patch is not None
    with pytest.raises(CapabilityError, match="precision patch"):
        provider.induced_kernels(np.array([1e-3]), np.array([2e-3]), h=2e-6)
    with pytest.raises(CapabilityError, match="precision patch"):
        provider.geometry(np.array([1e-7]), np.array([1e-7]), polarizability=True)
    with pytest.raises(CapabilityError, match="precision patch"):
        HallCalculator(critical, PAPER.with_(**{"conventions.metric_dipole": True}), use_numba=False)
    # the same model stays available to the Berry readout
    HallCalculator(critical, PAPER, use_numba=False)


def test_induced_kernels_refuse_a_degenerate_carrier_band():
    provider = ModelGeometry(WarpedBilayer(VL=0.0))
    message = r"s = 0\.001, t = 0\.002 1/Angstrom: a carrier band is degenerate"
    with pytest.raises(CapabilityError, match=message):
        provider.induced_kernels(np.array([1e-3]), np.array([2e-3]), h=2e-6)
    # the default geometry of the same point is still served (flagged), as before
    assert provider.geometry(np.array([1e-3]), np.array([2e-3])).deg_flag.all()


def test_metric_dipole_refuses_symmetry_shortcuts():
    with pytest.raises(CapabilityError, match="symmetry shortcuts"):
        HallCalculator(TILTED, _options(use_symmetry_shortcuts=True), use_numba=False)
    HallCalculator(TILTED, _options(metric_dipole=False, use_symmetry_shortcuts=True), use_numba=False)


def test_metric_dipole_refuses_a_gridded_provider():
    axis = np.linspace(-0.03, 0.03, 9)
    grid = GriddedGeometry.sample(ModelGeometry(FourBandModel(P.at(0.5))), kx=axis, ky=axis)
    options = PAPER.with_(**{"conventions.metric_dipole": True})
    with pytest.raises(CapabilityError, match="precomputed fields"):
        HallCalculator(provider=grid, cfg=options, use_numba=False)
    with pytest.raises(CapabilityError, match="precomputed fields"):
        PreparedHallResponse(provider=grid, options=options)
    HallCalculator(provider=grid, cfg=PAPER, use_numba=False)


@pytest.mark.parametrize("angle", [0.5 * math.pi, 0.6])
def test_sea_form_equals_fermi_surface_form_on_the_strained_model(angle):
    """With an occupation f(eps_c) that vanishes at the edge of the grid, integration by parts gives

        Int f (d_s K_ts - d_t K_ss) d^2k = -Int (d_s f K_ts - d_t f K_ss) d^2k
                                         = Int (-df/deps) (v_s K_ts - v_t K_ss) d^2k,   v = d eps_c / dk,

    for K = G (kernel "wc") and for K = Q = g^c / (eps_c - eps_v) (kernel "qc"). The integral is the
    field-direction component of a vector: it vanishes with the threefold axis and, for a field along x,
    by the mirror, so the model is strained and the field is not along x. The midpoint sums converge
    geometrically once the grid step is well below the width Bl / |dn/dk| of the anticrossing ring.
    """
    provider = ModelGeometry(WarpedBilayer(lam=2000.0, strain=1.5), angle)
    n, k_max = 360, 0.036
    axis = (np.arange(n) + 0.5) * (2.0 * k_max / n) - k_max
    s, t = np.meshgrid(axis, axis, indexing="ij")
    geo = provider.geometry(s, t, polarizability=True)
    kernels = provider.induced_kernels(s, t, h=5e-7, centre=geo)
    d = 2e-6
    v_s = (provider.geometry(s + d, t).eps_c - provider.geometry(s - d, t).eps_c) / (2.0 * d)
    v_t = (provider.geometry(s, t + d).eps_c - provider.geometry(s, t - d).eps_c) / (2.0 * d)
    mu, kT = 3e-3, 0.4e-3
    x = (geo.eps_c - mu) / kT
    occupation = expit(-x)
    minus_slope = occupation * expit(x) / kT
    edge = max(_peak(occupation[[0, -1], :]), _peak(occupation[:, [0, -1]]))
    assert edge < 1e-7, f"occupation at the grid edge {edge:.3e}"
    area = (2.0 * k_max / n) ** 2
    tensors = {"wc": geo.pol_c, "qc": geo.g_c_total / geo.eps_g[..., None]}
    for name, K in tensors.items():
        sea = area * float(np.sum(occupation * kernels[name]))
        terms = minus_slope * (v_s * K[..., 1] - v_t * K[..., 0])
        surface = area * float(np.sum(terms))
        scale = area * float(np.sum(np.abs(terms)))
        print(f"sea/surface {name} angle {angle:.4f}: sea {sea:.6e} surface {surface:.6e} scale {scale:.6e}")
        assert abs(surface) > 1e-3 * scale, (
            f"{name}: the Fermi-surface integral {surface:.3e} is only {abs(surface) / scale:.3e} of the "
            "sum of its absolute terms; the comparison would be empty"
        )
        assert abs(sea - surface) <= 5e-5 * scale, (
            f"{name}: sea {sea:.9e} against surface {surface:.9e}, difference "
            f"{abs(sea - surface) / scale:.3e} of the scale {scale:.3e}"
        )


# ----------------------------------------------------------------------------------------------------
# line stage
# ----------------------------------------------------------------------------------------------------
def test_other_band_nearer_compares_against_the_pair_partner():
    eps = np.array([[-3.0, -1.0, 1.0, 1.5], [-3.0, -1.0, 1.0, 4.0], [-1.2, -1.0, 1.0, 9.0]])
    # band 2, partner 1 at distance 2.0: the nearest other band is at 0.5, 3.0 and 2.2
    assert _other_band_nearer(eps, 2, 1).tolist() == [True, False, False]
    # band 1, partner 2 at distance 2.0: the nearest other band is at 2.0 (not nearer), 2.0 and 0.2
    assert _other_band_nearer(eps, 1, 2).tolist() == [False, False, True]
    assert not _other_band_nearer(eps[:, 1:3], 1, 0).any()
    # a line without a crossing enters no table: zero kernels, and the provider is not asked
    nodes = np.linspace(-1.0, 1.0, 5)
    kernels, md = _induced_stage(None, nodes, np.zeros(5), np.ones(5), None, SimpleNamespace(n=0), 2e-6)
    assert set(kernels) == set(INDUCED_BANDS) and all(not values.any() for values in kernels.values())
    assert set(md) == MD_KEYS and md["fd_step"] == 2e-6
    assert all(md[key] == 0.0 for key in MD_KEYS - {"fd_step"})


def test_line_statistics_weigh_the_admixture_of_the_other_bands():
    """x = 2 sqrt(g_ss - g^cv_ss) / (distance to the nearest band but the partner), summed with w |W|."""

    def tensor(*ss):
        return np.array([[value, 0.0, 0.0] for value in ss])

    kernels = {"wc": [2.0, -1.0], "wv": [1.0, 1.0], "qc": [1.0, 1.0], "qv": [1.0, 1.0]}
    provider = SimpleNamespace(
        model=SimpleNamespace(band_pair=lambda: (1, 2)),
        induced_kernels=lambda s, t, *, h, centre=None: {name: np.array(v) for name, v in kernels.items()},
    )
    geo = SimpleNamespace(
        eps=np.array([[-3.0, -1.0, 1.0, 1.5], [-4.0, -1.0, 1.0, 3.0]]),
        g_cv=tensor(1.0, 4.0),
        g_c_total=tensor(5.0, 5.0),
        g_v_total=tensor(1.0, 8.0),
    )
    nodes, weights = np.array([0.0, 1.0]), np.array([1.0, 3.0])
    _, md = _induced_stage(provider, nodes, np.zeros(2), weights, geo, SimpleNamespace(n=1), 2e-6)
    # band c: x = 2 * 2 / 0.5 = 8 and 2 * 1 / 2 = 1, weights 1 * 2 and 3 * 1
    assert md["wtotal_c"] == pytest.approx(5.0) and md["wdressed_c"] == pytest.approx(19.0)
    # band v: the pair holds the whole metric of the first node; x = 2 * 2 / 3 at the second, weights 1 and 3
    assert md["wtotal_v"] == pytest.approx(4.0) and md["wdressed_v"] == pytest.approx(4.0)


def test_a_narrow_splitting_outside_the_pair_is_reported():
    """The number 2 eE <x> of the other bands is small while they are far and large when the carrier band is
    almost degenerate with its neighbour, at the same pair gap; a splitting as narrow as the difference step
    sets the line flag. With the field along x the bands come closest at the crossing, where the nodes are."""
    lines, numbers = {}, {}
    for split in (5e-4, 1e-6, 1e-9):
        calc = HallCalculator(TwoCones(split), _options(**{"drive.angle": 0.0}), use_numba=False)
        lines[split] = solve_line(calc.provider, 1e-3, calc.cfg, calc.grid)
        assert lines[split].n, f"split {split:g}: no crossing"
        md = lines[split].md
        numbers[split] = float(eE(3e4)) * md["wdressed_c"] / md["wtotal_c"]
    print("other-band number at 3e4 V/m:", {split: f"{value:.3g}" for split, value in numbers.items()})
    gaps = [float(line.crossings.crossings[0].eps_g) for line in lines.values()]
    assert max(gaps) < 2.0 * min(gaps), f"pair gaps {gaps}"
    assert numbers[5e-4] < 0.1 and numbers[1e-6] > 10.0, numbers
    assert "induced_step_coarse" not in lines[5e-4].flags | lines[1e-6].flags
    assert "induced_step_coarse" in lines[1e-9].flags


def test_the_line_integral_of_the_induced_kernel_matches_the_closed_form():
    """W^c = v^4 t / (4 E^5) with E^2 = v^2 s^2 + M^2 and M^2 = v^2 t^2 + m^2 integrates over 0 < s < S to
        (v^4 t / 4) S (3 M^2 + 2 v^2 S^2) / (3 M^4 (v^2 S^2 + M^2)^(3/2)),
    which tends to v^3 t / (6 M^4). Band v carries the opposite sign."""
    calc = HallCalculator(DIRAC, _options(**{"quadrature.du": 0.3}), use_numba=False)
    v, window = DIRAC.v, calc.cfg.crossings.window
    for t in (2e-3, -1e-3):
        line = solve_line(calc.provider, t, calc.cfg, calc.grid)
        assert line.n == 1, f"t = {t:g}: {line.n} crossings"
        M2, S2 = v * v * t * t + DIRAC.m**2, (v * window) ** 2
        exact = v**4 * t / 4 * window * (3 * M2 + 2 * S2) / (3 * M2**2 * (S2 + M2) ** 1.5)
        assert abs(exact / (v**3 * t / (6 * M2**2)) - 1) < 1e-2, "the window holds the kernel"
        for band, sign in (("wc", 1.0), ("wv", -1.0), ("qc", 1.0), ("qv", -1.0)):
            for direction in (1, -1):
                got = sign * float(np.sum(line.F_inf[(band, direction)]))
                assert abs(got / exact - 1) < 1e-5, (
                    f"{band}, t = {t:g}, direction {direction}: {got:.9e} against {exact:.9e}"
                )


def test_the_node_rule_resolves_the_induced_kernel():
    calc = HallCalculator(TILTED, _options(), use_numba=False)
    for t in (5e-4, 2e-3):
        coarse, fine = (
            solve_line(calc.provider, t, calc.cfg.with_(**{"quadrature.du": du}), calc.grid)
            for du in (0.3, 0.15)
        )
        for key, values in fine.F_inf.items():
            change = _peak(coarse.F_inf[key] - values) / _peak(values)
            assert change < 1e-5, f"{key} at t = {t:g}: du = 0.3 against 0.15 changes it by {change:.3e}"


def test_line_statistics_of_the_induced_kernels():
    calc = HallCalculator(MIRROR, _options(), use_numba=False)
    line = solve_line(calc.provider, 1e-3, calc.cfg, calc.grid)
    assert line.n == 2, f"{line.n} crossings on a line through the ring"
    md = line.md
    assert set(md) == MD_KEYS
    assert md["fd_step"] == calc.cfg.quadrature.dk_induced == 2e-6
    assert md["fd_scale"] > 0 and md["fd_change"] == pytest.approx(md["fd_diff"] / md["fd_scale"], rel=1e-12)
    assert 0.0 <= md["fd_change"] < 1e-3, f"h against 2h on the line: {md['fd_change']:.3e}"
    for band in ("c", "v"):
        total, other = md["wsum_" + band], md["wsum_other_" + band]
        # around the ring the partner is the nearest band; another one is nearer only far outside it
        assert 0.0 < other < 0.5 * total, f"wsum_other_{band} {other:.6e} of wsum_{band} {total:.6e}"
    # the chiral symmetry of the model gives band v the kernel of band c with the opposite sign
    assert md["wsum_v"] == pytest.approx(md["wsum_c"], rel=1e-6)
    assert "induced_step_coarse" not in line.flags
    assert list(line.tables)[:4] == BERRY_KEYS
    assert set(line.tables) == set(line.F_inf) == set(line.M1)
    assert {band for band, _ in line.tables} == {"c", "v", *INDUCED_BANDS}

    coarse = solve_line(calc.provider, 1e-3, calc.cfg.with_(**{"quadrature.dk_induced": 2e-3}), calc.grid)
    assert coarse.md["fd_step"] == 2e-3
    assert "induced_step_coarse" in coarse.flags, (
        f"h sqrt(g_ss) = {2e-3 * math.sqrt(coarse.g_cross[0]):.3e} at the crossing did not set the flag"
    )
    calc.lines = [coarse]
    assert calc.diagnostics()["numerical_convergence_flags"]["lines"]["induced_step_coarse"] == 1

    off = HallCalculator(MIRROR, _options(metric_dipole=False), use_numba=False)
    plain = solve_line(off.provider, 1e-3, off.cfg, off.grid)
    assert plain.md == {} and list(plain.tables) == BERRY_KEYS
    for key in plain.tables:
        np.testing.assert_array_equal(plain.tables[key], line.tables[key], err_msg=str(key))
        np.testing.assert_array_equal(plain.F_inf[key], line.F_inf[key], err_msg=str(key))
        np.testing.assert_array_equal(plain.M1[key], line.M1[key], err_msg=str(key))

    dirac = HallCalculator(DIRAC, _options(), use_numba=False)
    two_band = solve_line(dirac.provider, 2e-3, dirac.cfg, dirac.grid).md
    assert two_band["wsum_c"] > 0 and two_band["wsum_other_c"] == 0.0 and two_band["wsum_other_v"] == 0.0
    assert two_band["wsum_v"] == pytest.approx(two_band["wsum_c"], rel=1e-9)
    assert 0.0 <= two_band["fd_change"] < 1e-3, f"Dirac line, h against 2h: {two_band['fd_change']:.3e}"


# ----------------------------------------------------------------------------------------------------
# readouts of one prepared calculator
# ----------------------------------------------------------------------------------------------------
def test_berry_readouts_from_one_prepare_match_calculators_per_band():
    model = FourBandModel(P.at(0.5))
    small = {
        "preset": "paper",
        "drive": {"E_min": 1e3, "E_max": 3e4},
        "crossings": {"window": 0.002, "scan_points": 65},
        "quadrature": {"t_max": 0.0002, "du": 2.0, "dmin": 1e-7, "lam_per_decade": 4},
    }
    shared = HallCalculator(
        model, resolve_options({**small, "conventions": {"metric_dipole": True}}), use_numba=False
    ).prepare()
    scale = _peak(shared.J(FIELDS, readout="berry", band="c"))
    assert scale > 0
    for band in READOUT_BANDS:
        options = resolve_options({**small, "conventions": {"berry": band}})
        expected = HallCalculator(model, options, use_numba=False).J(FIELDS)
        assert _peak(expected) > 1e-6 * scale, f"band {band}: reference current {_peak(expected):.3e} A/m"
        deviation = _peak(shared.J(FIELDS, readout="berry", band=band) - expected)
        assert deviation <= 1e-12 * scale, f"band {band}: deviation {deviation:.3e} of {scale:.3e} A/m"


def test_default_current_is_the_berry_readout_of_the_configured_band():
    on, off = _prepared("paper", True), _prepared("paper", False)
    default = on.J(FIELDS)
    scale = _peak(default)
    assert scale > 0, f"layout flags {sorted(on.layout.flags)}"
    np.testing.assert_array_equal(default, on.J(FIELDS, readout="berry", band=None))
    np.testing.assert_array_equal(default, on.J(FIELDS, readout="berry", band="c"))
    np.testing.assert_array_equal(off.J(FIELDS), off.J(FIELDS, readout="berry", band=None))
    # the option adds tables after the Berry ones and changes none of them
    deviation = _peak(default - off.J(FIELDS))
    assert deviation <= 1e-12 * scale, f"Berry current with the option on against off: {deviation:.3e}"
    for line in off.lines:
        assert list(line.tables) == BERRY_KEYS and line.md == {}
        assert all(segment.extra == {} for segments in line.segments.values() for segment in segments)
    for line in on.lines:
        assert list(line.tables)[:4] == BERRY_KEYS and len(line.tables) == 12
        assert set(line.md) == MD_KEYS
    with pytest.raises(ValueError, match="readout="):
        on.J(FIELDS, readout="metric")
    with pytest.raises(ValueError, match="band="):
        on.J(FIELDS, band="cv")
    for readout in MD_READOUTS:
        with pytest.raises(CapabilityError, match="conventions.metric_dipole = True"):
            off.J(FIELDS, readout=readout)
        with pytest.raises(CapabilityError, match="conventions.metric_dipole = True"):
            off.J_direct(FIELDS, readout=readout)


def _table_bands(readout: str, band: str) -> list:
    """[(table band, sign)] of a metric-dipole readout: total reads K = G, qmd K = Q, aic G - Q."""
    kernels = {
        "metric_dipole": [("w", 1.0)],
        "metric_dipole_qmd": [("q", 1.0)],
        "metric_dipole_aic": [("w", 1.0), ("q", -1.0)],
    }[readout]
    carriers = {"c": [("c", 1.0)], "v": [("v", 1.0)], "c_minus_v": [("c", 1.0), ("v", -1.0)]}[band]
    return [(kernel + carrier, a * b) for kernel, a in kernels for carrier, b in carriers]


def _node_sums(calc: HallCalculator, field: float, bands: list) -> tuple[float, float]:
    """J_md of one field by direct sums over the kept nodes, and the same sum of absolute terms.

    J_md = -charge_sign * 2 eE * G * E * sum_lines w sum_j rho_j sum_nodes w_s K exp(-|s - s_j| / lambda_1),
    the drift direction being charge_sign * sign(E).
    """
    conv, rel = calc.cfg.conventions, calc.cfg.relaxation
    direction = conv.charge_sign * int(np.sign(field))
    lam = float(kappa(abs(field), rel.T1))
    signed = absolute = 0.0
    for line, weight in zip(calc.lines, calc.layout.t_weights):
        if line.n == 0:
            continue
        rho = calc.line_populations(line, abs(field), direction)[:, 0]
        for j, segment in enumerate(line.segments[direction]):
            kernel = sum(sign * segment.extra[band] for band, sign in bands)
            terms = segment.w * kernel * np.exp(-segment.r / lam)
            signed += weight * rho[j] * float(np.sum(terms))
            absolute += abs(weight) * rho[j] * float(np.sum(np.abs(terms)))
    G = hall_prefactor(conv.prefactor) * conv.figure_scale * calc.spin_degeneracy
    factor = -conv.charge_sign * 2.0 * float(eE(field)) * G * field
    return factor * signed, abs(factor) * absolute


@pytest.mark.parametrize("preset", ["paper", "physical_eq8"])
def test_metric_dipole_tables_match_direct_node_sums(preset):
    calc = _prepared(preset, True)
    for readout in MD_READOUTS:
        for band in READOUT_BANDS:
            table = calc.J(FIELDS, readout=readout, band=band)
            direct = calc.J_direct(FIELDS, readout=readout, band=band)
            for index, field in enumerate(FIELDS):
                nodes, scale = _node_sums(calc, float(field), _table_bands(readout, band))
                label = f"{preset} {readout} {band} E = {field:g} V/m"
                assert scale > 0, f"{label}: layout flags {sorted(calc.layout.flags)}"
                error = abs(table[index] - nodes) / scale
                assert error <= 2e-6, (
                    f"{label}: tables {table[index]:.9e} against nodes {nodes:.9e} A/m, difference "
                    f"{error:.3e} of the absolute sum {scale:.3e} (signal {abs(nodes) / scale:.3e})"
                )
                error = abs(direct[index] - nodes) / scale
                assert error <= 1e-10, (
                    f"{label}: J_direct {direct[index]:.9e} against {nodes:.9e}: {error:.3e}"
                )
    signal, scale = _node_sums(calc, 2e4, _table_bands("metric_dipole", "c"))
    print(f"{preset}: metric-dipole signal over the absolute node sum at 2e4 V/m: {abs(signal) / scale:.3e}")


def test_readouts_obey_their_linear_relations():
    calc = _prepared("paper", True)
    current = {(r, b): calc.J(FIELDS, readout=r, band=b) for r in READOUTS for b in READOUT_BANDS}
    for band in READOUT_BANDS:
        total, qmd, aic = (current[(readout, band)] for readout in MD_READOUTS)
        scale = max(_peak(total), _peak(qmd), _peak(aic))
        assert scale > 0
        residual = _peak(total - qmd - aic)
        assert residual <= 1e-10 * scale, f"band {band}: total - qmd - aic = {residual:.3e} of {scale:.3e}"
    for readout in READOUTS:
        c, v, difference = (current[(readout, band)] for band in READOUT_BANDS)
        scale = max(_peak(c), _peak(v))
        assert scale > 0
        residual = _peak(difference - (c - v))
        assert residual <= 1e-10 * scale, f"{readout}: c_minus_v - (c - v) = {residual:.3e} of {scale:.3e}"


def test_charge_sign_relation_between_paper_and_physical_eq8():
    """Equal relaxation and lines; physical_eq8 has charge_sign -1 and the prefactor e^2 / (2 pi h).

    Berry: J = G E F(direction), direction = charge_sign * sign(E), so the physical current at E reads
    the direction of the paper current at -E: J_phys(E) = (G / 2 pi) E F(-sign E) = -J_paper(-E) / (2 pi).
    Metric dipole: the extra factor -charge_sign * 2 eE(E) is the same for (charge_sign -1, E) and
    (charge_sign +1, -E), so the same relation holds for every readout.
    """
    paper, physical = _prepared("paper", True), _prepared("physical_eq8", True)
    assert (paper.cfg.conventions.charge_sign, physical.cfg.conventions.charge_sign) == (1, -1)
    assert physical.cfg.conventions.berry == "c_minus_v"
    np.testing.assert_array_equal(physical.J(FIELDS), physical.J(FIELDS, band="c_minus_v"))
    for readout in READOUTS:
        scale = _peak(paper.J(FIELDS, readout=readout, band="c")) / (2.0 * math.pi)
        assert scale > 0, readout
        for band in READOUT_BANDS:
            got = physical.J(FIELDS, readout=readout, band=band)
            expected = -paper.J(-FIELDS, readout=readout, band=band) / (2.0 * math.pi)
            deviation = _peak(got - expected)
            assert deviation <= 1e-10 * scale, (
                f"{readout} {band}: deviation {deviation:.3e} of the band-c scale {scale:.3e} A/m"
            )


def test_compiled_response_matches_numpy_for_every_readout():
    pytest.importorskip("numba")
    base = _prepared("paper", True)
    fast = HallCalculator(TILTED, _options(), keep_nodes=True, use_numba=True)
    assert fast.use_numba
    fast.prepare(load_layout=lambda: base.layout, load_line=lambda i, t: base.lines[i])
    fields = np.r_[np.geomspace(1e3, 3e4, 12), -np.geomspace(1e3, 3e4, 12)]
    np.testing.assert_array_equal(fast.J(fields), fast.J(fields, readout="berry", band=None))
    for readout in READOUTS:
        scale = _peak(base.J(fields, readout=readout, band="c"))
        assert scale > 0, readout
        for band in READOUT_BANDS:
            expected = base.J(fields, readout=readout, band=band)
            deviation = _peak(fast.J(fields, readout=readout, band=band) - expected)
            assert deviation <= 1e-9 * scale, f"{readout} {band}: {deviation:.3e} of {scale:.3e} A/m"


def test_the_uncancelled_size_bounds_every_readout():
    calc = _prepared("paper", True)
    for readout in READOUTS:
        for band in READOUT_BANDS:
            current = np.abs(calc.J(FIELDS, readout=readout, band=band))
            size = calc.uncancelled(FIELDS, readout=readout, band=band)
            assert size.shape == FIELDS.shape and np.all(size > 0), f"{readout} {band}: {size}"
            assert np.all(current <= size * (1 + 1e-12)), f"{readout} {band}: {current} against {size}"
    # the curvature of a Dirac cone has one sign: its lines add up and nothing cancels
    cone = HallCalculator(DIRAC, _options(), use_numba=False).prepare()
    np.testing.assert_allclose(cone.uncancelled(FIELDS), np.abs(cone.J(FIELDS)), rtol=1e-12)
    np.testing.assert_array_equal(calc.uncancelled([0.0, np.nan]), [0.0, np.nan])
    with pytest.raises(ValueError, match="band="):
        calc.uncancelled(FIELDS, band="cv")
    with pytest.raises(CapabilityError, match="conventions.metric_dipole = True"):
        _prepared("paper", False).uncancelled(FIELDS, readout="metric_dipole")


def test_a_current_that_is_rounding_is_projected_against_the_floor():
    """What is left of parts that cancel changes from field to field: no number of nodes makes it converge
    against itself, and the floor, their size, says when to stop."""

    def rounding(field):
        return 1e-16 * np.sin(1e7 * np.asarray(field, dtype=float))

    amplitudes = np.array([1e4, 3e4])
    alone = harmonics(rounding, amplitudes, n_max=5, n_theta=24, n_cap=192)
    assert not alone.converged and alone.n_theta == 192
    result = harmonics(rounding, amplitudes, n_max=5, n_theta=24, n_cap=192, floor=[1e-3, 2e-3])
    assert result.converged and result.info["n_history"] == [24, 48]
    # the floor ends the refinement and changes no coefficient
    same = harmonics(rounding, amplitudes, n_max=5, n_theta=48, adaptive=False)
    np.testing.assert_array_equal(result.a, same.a)
    np.testing.assert_array_equal(result.b, same.b)
    for floor in (-1.0, np.nan, [1.0, 2.0, 3.0]):
        with pytest.raises(ValueError):
            harmonics(rounding, amplitudes, n_max=5, floor=floor)


def test_a_readout_the_mirror_forbids_converges_at_the_first_doubling():
    base = _mirror_run("paper", False)
    prepared = PreparedHallResponse(MIRROR, base.cfg)
    prepared.prepare(load_layout=lambda: base.layout, load_line=lambda i, t: base.lines[i])
    amplitudes = np.array([1e4, 3e4])
    for readout in MD_READOUTS:
        spectrum = prepared.harmonics(amplitudes, n_max=5, readout=readout, band="c")
        size = _peak(base.uncancelled(amplitudes, readout=readout, band="c"))
        left = max(_peak(spectrum["a"]), _peak(spectrum["b"])) / size
        nodes = spectrum.metadata["fourier"]["n_history"]
        print(f"{readout}: {left:.3e} of the uncancelled size, nodes {nodes}")
        assert left < 1e-9, f"{readout}: {left:.3e} of the uncancelled size"
        assert spectrum.metadata["converged"] and len(nodes) == 2, f"{readout}: nodes {nodes}"


def test_prepared_response_passes_readout_and_band_through():
    base = _prepared("paper", True)
    options = _options(**{"fourier.n_theta": 48, "fourier.adaptive": False})
    prepared = PreparedHallResponse(TILTED, options, keep_nodes=True)
    prepared.prepare(load_layout=lambda: base.layout, load_line=lambda i, t: base.lines[i])
    default = prepared.hall(FIELDS)
    assert "readout" not in default.metadata and "band" not in default.metadata
    np.testing.assert_array_equal(default["current"], base.J(FIELDS))
    result = prepared.hall(FIELDS, readout="metric_dipole_aic", band="v")
    assert (result.metadata["readout"], result.metadata["band"]) == ("metric_dipole_aic", "v")
    np.testing.assert_array_equal(result["current"], base.J(FIELDS, readout="metric_dipole_aic", band="v"))
    # band None is recorded as the configured band once a readout is named
    configured = prepared.hall(FIELDS, readout="metric_dipole")
    assert (configured.metadata["readout"], configured.metadata["band"]) == ("metric_dipole", "c")
    assert prepared.hall(FIELDS, band="v").metadata["readout"] == "berry"
    np.testing.assert_array_equal(
        prepared.J(FIELDS, readout="metric_dipole_qmd", band="c_minus_v"),
        base.J(FIELDS, readout="metric_dipole_qmd", band="c_minus_v"),
    )
    spectrum = prepared.harmonics([2e4], n_max=4, readout="metric_dipole", band="c")
    assert (spectrum.metadata["readout"], spectrum.metadata["band"]) == ("metric_dipole", "c")
    reference = harmonics(
        lambda field: base.J(field, readout="metric_dipole", band="c"),
        np.array([2e4]),
        n_max=4,
        n_theta=48,
        adaptive=False,
    )
    np.testing.assert_array_equal(spectrum["a"], reference.a)
    np.testing.assert_array_equal(spectrum["b"], reference.b)
    assert _peak(reference.a) + _peak(reference.b) > 0
    assert "readout" not in prepared.harmonics([2e4], n_max=4).metadata
    with pytest.raises(ValueError, match="readout="):
        prepared.hall(FIELDS, readout="induced")
    with pytest.raises(ValueError, match="band="):
        prepared.harmonics([2e4], readout="metric_dipole", band="both")
    off = PreparedHallResponse(TILTED, _options(metric_dipole=False))
    for call in (off.J, off.hall, off.harmonics):
        with pytest.raises(CapabilityError, match="conventions.metric_dipole = True"):
            call([2e4], readout="metric_dipole")
    # refused before any line is solved
    assert off.lines is None


def test_loaded_lines_without_induced_tables_are_rejected():
    on, off = _prepared("paper", True), _prepared("paper", False)
    fresh = HallCalculator(TILTED, _options(), keep_nodes=True, use_numba=False)
    with pytest.raises(ValueError, match="no induced-curvature tables"):
        fresh.prepare(load_layout=lambda: off.layout, load_line=lambda i, t: off.lines[i])
    assert fresh._groups is None
    # a Berry-only calculator reads lines that hold more tables than it needs
    berry_only = HallCalculator(TILTED, _options(metric_dipole=False), keep_nodes=True, use_numba=False)
    berry_only.prepare(load_layout=lambda: on.layout, load_line=lambda i, t: on.lines[i])
    expected = off.J(FIELDS)
    deviation = _peak(berry_only.J(FIELDS) - expected)
    assert deviation <= 1e-12 * _peak(expected), f"Berry current from the wider lines: {deviation:.3e}"
    with pytest.raises(CapabilityError, match="conventions.metric_dipole = True"):
        berry_only.J(FIELDS, readout="metric_dipole")


@pytest.mark.parametrize("native", [False, True])
def test_parallel_lines_match_serial_with_metric_dipole(native):
    # package classes only: the worker processes cannot import a model defined in a test module
    model = FourBandModel(P.at(0.5), warping=500.0)
    if native:
        model = NativePlaneModel(lattice_regularized_fourband(model, 4.33), band_pair=(1, 2))
    cfg = PAPER.with_(
        **{
            "conventions.metric_dipole": True,
            "drive.angle": 0.4,
            "drive.E_min": 1e3,
            "drive.E_max": 3e4,
            "crossings.window": 0.02,
            "crossings.scan_points": 257,
            "quadrature.du": 2.0,
            "quadrature.dmin": 1e-7,
            "quadrature.t_max": 0.004,
        }
    )
    serial = HallCalculator(model, cfg, t_scan=16, use_numba=False).prepare(1)
    saved = {}
    parallel = HallCalculator(model, cfg, t_scan=16, use_numba=False).prepare(
        3, save_line=lambda i, t, line: saved.setdefault(i, (t, line))
    )
    assert saved.keys() == set(range(len(parallel.lines)))
    assert serial.layout.t_nodes.size == parallel.layout.t_nodes.size
    np.testing.assert_allclose(serial.layout.t_nodes, parallel.layout.t_nodes, rtol=0, atol=1e-9 * 0.02)
    assert any(line.n for line in serial.lines)
    for a, b in zip(serial.lines, parallel.lines):
        assert a.n == b.n and set(a.tables) == set(b.tables) and set(a.md) == set(b.md) == MD_KEYS
        assert b.md["wsum_c"] == pytest.approx(a.md["wsum_c"], rel=1e-6, abs=1e-300)
    fields = np.array([-2e4, 5e3, 2e4, 3e4])
    for readout in READOUTS:
        for band in ("c", "v"):
            expected = serial.J(fields, readout=readout, band=band)
            scale = _peak(expected)
            assert scale > 0, f"{readout} {band}"
            deviation = _peak(parallel.J(fields, readout=readout, band=band) - expected)
            limit = 1e-8 if readout == "berry" else 1e-6
            assert deviation <= limit * scale, (
                f"native {native} {readout} {band}: deviation {deviation:.3e} of {scale:.3e} A/m"
            )


# ----------------------------------------------------------------------------------------------------
# the two mirror directions
# ----------------------------------------------------------------------------------------------------
# The antiunitary mirror of WarpedBilayer sends (kx, ky) to (kx, -ky): energies and Omega are even in ky,
# K_xx and K_yy are even and K_xy is odd (class docstring).
# Field along x (s = kx, t = ky): W = d_x K_yx - d_y K_xx is odd in t, the gap and g_ss = g_xx (hence
# E_c and the populations) are even in t. The lines at +t and -t carry opposite kernel integrals with
# equal weights: every metric-dipole readout vanishes. Omega is even in t and nothing relates s to -s
# (lam breaks kx -> -kx), so the Berry current has an odd and an even part in E.
# Field along y (s = ky, t = -kx): the mirror sends s to -s on every line. K_ss = K_yy is even and
# K_st = -K_yx is odd in s, so W = d_s K_ts - d_t K_ss is even in s, like Omega and the gap. Reversing
# the field reverses the drift direction, which the mirror undoes: the line integrals are those of the
# other direction. J_berry = G E F is then odd in E, and J_md = -charge_sign 2 eE G E F_W is even.
# The lines at +t and -t are not related (lam), so the even metric-dipole current does not cancel.


@pytest.mark.parametrize("preset", ["paper", "paper_figures", "physical_eq8"])
def test_field_along_the_mirror_line_gives_no_metric_dipole_current(preset):
    along_x, along_y = _mirror_run(preset, False), _mirror_run(preset, True)
    fields = np.array([1e4, 2e4, 3e4, -1e4, -2e4, -3e4])
    weight = max(line.md["wsum_c"] for line in along_x.lines)
    assert weight > 0, f"no kernel on the lines along x (layout flags {sorted(along_x.layout.flags)})"
    for readout in MD_READOUTS:
        for band in READOUT_BANDS:
            x = _peak(along_x.J(fields, readout=readout, band=band))
            y = _peak(along_y.J(fields, readout=readout, band=band))
            assert y > 0, f"{preset} {readout} {band}: no current for the field along y"
            print(f"{preset} {readout} {band}: |J| along x {x:.3e}, along y {y:.3e} A/m, ratio {x / y:.3e}")
            assert x <= 2e-2 * y, (
                f"{preset} {readout} {band}: |J| along x {x:.3e} is {x / y:.3e} of the value along y {y:.3e}"
            )
            left_x, left_y = (_left(calc, fields, readout, band) for calc in (along_x, along_y))
            print(f"{preset} {readout} {band}: left of the lines {left_x:.3e} along x, {left_y:.3e} along y")
            assert left_x < 2e-2, f"{preset} {readout} {band}: {left_x:.3e} of the lines is left along x"
    for band in ("c", "v"):
        left = _left(along_x, fields, "berry", band)
        assert left > 0.1, f"Berry {band}: the lines cancel to {left:.3e}"
        current = along_x.J(fields, readout="berry", band=band)
        odd, even = _peak(current[:3] - current[3:]) / 2.0, _peak(current[:3] + current[3:]) / 2.0
        scale = _peak(current)
        print(f"{preset} berry {band} along x: odd {odd / scale:.3e}, even {even / scale:.3e} of the peak")
        assert odd > 1e-6 * scale and even > 1e-6 * scale, (
            f"{preset} berry {band}: odd part {odd / scale:.3e}, even part {even / scale:.3e} of the peak"
        )


@pytest.mark.parametrize("preset", ["paper", "paper_figures", "physical_eq8"])
def test_field_across_the_mirror_line_gives_even_metric_dipole_and_odd_berry(preset):
    calc = _mirror_run(preset, True)
    fields = np.array([1e4, 2e4, 3e4])
    for readout in MD_READOUTS:
        for band in READOUT_BANDS:
            forward = calc.J(fields, readout=readout, band=band)
            backward = calc.J(-fields, readout=readout, band=band)
            scale = _peak(forward)
            assert scale > 0, f"{preset} {readout} {band}"
            odd = _peak(forward - backward) / scale
            print(f"{preset} {readout} {band} along y: odd part {odd:.3e} of the peak {scale:.3e} A/m")
            assert odd <= 1e-3, f"{preset} {readout} {band}: J(E) - J(-E) is {odd:.3e} of the peak"
    for band in ("c", "v"):
        forward, backward = calc.J(fields, band=band), calc.J(-fields, band=band)
        scale = _peak(forward)
        assert scale > 0, f"{preset} berry {band}"
        even = _peak(forward + backward) / scale
        print(f"{preset} berry {band} along y: even part {even:.3e} of the peak {scale:.3e} A/m")
        assert even <= 1e-5, f"{preset} berry {band}: J(E) + J(-E) is {even:.3e} of the peak"
    # the reported step check of the whole run: largest difference over largest kernel
    difference = max(line.md["fd_diff"] for line in calc.lines)
    kernel = max(line.md["fd_scale"] for line in calc.lines)
    assert kernel > 0 and difference / kernel < 1e-3, f"h against 2h over the run: {difference / kernel:.3e}"
