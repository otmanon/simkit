"""Tests for ``simkit.optimize_cubature`` (An, Kim and James 2008).

The reference here builds the paper's fitting system (eq. 12) element by
element from simkit's Jacobian and stress, and runs Algorithm 1 literally, so
the implementation is checked against the paper, not against itself.
"""

from __future__ import annotations

import math
import sys
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import nnls

from simkit.deformation_jacobian import deformation_jacobian
from simkit.energies.arap import arap_gradient_element_F
from simkit.energies.linear_elasticity import linear_elasticity_gradient_element_F
from simkit.energies.neo_hookean import neo_hookean_energy_element_F, neo_hookean_gradient_element_F
from simkit.energies.stvk import stvk_energy_element_F, stvk_gradient_element_F
from simkit.optimize_cubature import _greedy_cubature, _training_data, optimize_cubature
from simkit.volume import volume
from simkit.ympr_to_lame import ympr_to_lame

MU, LAM = ympr_to_lame(1.0e4, 0.4)
# simkit.optimize_cubature names the function once simkit is imported; the module is here.
_module = sys.modules["simkit.optimize_cubature"]


def _mesh(dim: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Jittered grid: 24 triangles in 2D, 48 tets in 3D, all positively oriented."""
    rng = np.random.default_rng(seed)
    n = (5, 4) if dim == 2 else (3, 3, 3)
    axes = [np.linspace(0.0, 1.0, k) for k in n]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dim)
    idx = np.arange(len(X)).reshape(n)
    T = []
    if dim == 2:
        for i in range(n[0] - 1):
            for j in range(n[1] - 1):
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                T += [[a, b, c], [a, c, d]]
    else:
        for i in range(n[0] - 1):
            for j in range(n[1] - 1):
                for k in range(n[2] - 1):
                    c = [idx[i, j, k], idx[i + 1, j, k], idx[i + 1, j + 1, k], idx[i, j + 1, k],
                         idx[i, j, k + 1], idx[i + 1, j, k + 1], idx[i + 1, j + 1, k + 1], idx[i, j + 1, k + 1]]
                    for p, q in ((1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1)):
                        T.append([c[0], c[6], c[p], c[q]])
    T = np.array(T)
    X = X + rng.uniform(-0.08, 0.08, size=X.shape)
    E = X[T]
    flip = np.linalg.det(E[:, 1:] - E[:, :1]) < 0
    T[flip] = T[flip][:, [0, 2, 1, 3] if dim == 3 else [0, 2, 1]]
    return X, T


def _problem(dim: int, r: int = 4, s: int = 20, seed: int = 0):
    """Mesh, random basis and training poses, the first pose at rest."""
    X, T = _mesh(dim, seed)
    rng = np.random.default_rng(seed + 1)
    B = rng.normal(size=(X.size, r))
    z = rng.normal(scale=0.005, size=(s, r))
    z[0] = 0.0
    return X, T, B, z


def _take(p, e):
    return p if p is None or np.size(p) == 1 else np.asarray(p).reshape(-1, 1)[[e]]


def _reference(X, T, B, mu, lam, gradient_F, z):
    """Eq. 12 of the paper: A (s*r, t) and b (s*r,), each pose's block divided by ||f_t||."""
    dim = X.shape[1]
    J = deformation_jacobian(X, T).toarray()
    vol = np.asarray(volume(X, T)).reshape(-1)
    g = np.zeros((len(T), len(z), B.shape[1]))
    for e in range(len(T)):
        J_e = J[e * dim * dim:(e + 1) * dim * dim]
        for k, pose in enumerate(z):
            F = (J_e @ (X.reshape(-1) + B @ pose)).reshape(1, dim, dim)
            assert np.linalg.det(F)[0] > 1.0e-8, "reference poses must not invert an element"
            g[e, k] = (J_e @ B).T @ gradient_F(F, _take(mu, e), _take(lam, e)).reshape(-1)
    f = np.einsum("e,esr->sr", vol, g)
    norms = np.linalg.norm(f, axis=1)
    norms = np.where(norms**2 > 1.0e-8, norms, 1.0)
    return (g / norms[None, :, None]).reshape(len(T), -1).T, (f / norms[:, None]).reshape(-1)


def _algorithm_1(A, b, tol, max_points):
    """GREEDYCUBATURE(A, b, TOL) with every unused element a candidate."""
    S, w, res = [], np.zeros(0), b.copy()
    while np.linalg.norm(res) / np.linalg.norm(b) > tol and len(S) < max_points:
        C = [e for e in range(A.shape[1]) if e not in S]
        S.append(max(C, key=lambda e: A[:, e] @ res / (np.linalg.norm(A[:, e]) * np.linalg.norm(res))))
        w, _ = nnls(A[:, S], b, maxiter=100000)
        res = b - A[:, S] @ w
    return np.array(S), w


def _error(A, b, cI, cW):
    return np.linalg.norm(b - A[:, cI] @ cW.reshape(-1)) / np.linalg.norm(b)


@pytest.mark.parametrize("dim", [2, 3])
def test_matches_algorithm_1_exactly(dim: int) -> None:
    X, T, B, z = _problem(dim)
    A, b = _reference(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z)
    S, w = _algorithm_1(A, b, tol=1.0e-6, max_points=12)
    with pytest.warns(RuntimeWarning, match="above tol"):
        cI, cW = optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z=z,
                                   tol=1.0e-6, max_points=12, num_candidates=len(T))
    np.testing.assert_array_equal(cI, S)
    np.testing.assert_allclose(cW.reshape(-1), w, rtol=1.0e-9, atol=1.0e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_stops_at_the_first_rule_within_tolerance(dim: int) -> None:
    X, T, B, z = _problem(dim)
    A, b = _reference(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z)
    tol = 0.05
    cI, cW = optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z=z,
                               tol=tol, num_candidates=len(T))
    assert _error(A, b, cI, cW) <= tol
    shorter, _ = nnls(A[:, cI[:-1]], b, maxiter=100000)
    assert _error(A, b, cI[:-1], shorter) > tol


def test_modal_frequencies_give_gaussian_poses_with_inverse_frequency_deviation() -> None:
    X, T, B, _ = _problem(2)
    omega = np.array([200.0, 300.0, 400.0, 500.0])
    common = dict(tol=0.05, num_candidates=len(T))
    drawn = optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F,
                              modal_frequencies=omega, num_training=30, seed=7, **common)
    z = np.random.default_rng(7).normal(size=(30, 4)) / omega
    given = optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z=z, **common)
    np.testing.assert_array_equal(drawn[0], given[0])
    np.testing.assert_allclose(drawn[1], given[1], rtol=1.0e-12)


def test_subset_training_fits_few_poses_between_full_fits() -> None:
    X, T, B, z = _problem(2)
    A, b = _reference(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z)
    with patch.object(_module, "nnls", wraps=nnls) as fits, pytest.warns(RuntimeWarning, match="above tol"):
        cI, cW = optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z=z, tol=0.0,
                                   max_points=6, num_candidates=len(T), use_subset=True, num_subset_poses=5)
    # r = 4, so a full fit every r // 2 = 2 picks and at the last pick; otherwise 5 poses of 4 rows.
    assert [call.args[0].shape for call in fits.call_args_list] == [
        (20, 1), (80, 2), (20, 3), (80, 4), (20, 5), (80, 6)]
    full, _ = nnls(A[:, cI], b, maxiter=100000)
    np.testing.assert_allclose(cW.reshape(-1), full, rtol=1.0e-9, atol=1.0e-12)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("gradient_F, energy_F", [
    (neo_hookean_gradient_element_F, neo_hookean_energy_element_F),
    (stvk_gradient_element_F, stvk_energy_element_F)])
def test_training_forces_are_the_energy_gradient(dim: int, gradient_F, energy_F) -> None:
    X, T, B, z = _problem(dim, s=4)
    J = deformation_jacobian(X, T)
    G = np.asarray(J @ B)
    F_bar = (J @ X.reshape(-1)).reshape(-1, dim, dim)
    vol = np.asarray(volume(X, T)).reshape(-1)
    poses, forces = _training_data(G, F_bar, vol, MU, LAM, gradient_F, z)

    def energy(q):
        F = F_bar + (G @ q).reshape(-1, dim, dim)
        return float(vol @ np.asarray(energy_F(F, MU, LAM)).reshape(-1))

    h = 1.0e-6
    fd = np.array([[(energy(q + h * d) - energy(q - h * d)) / (2 * h) for d in np.eye(B.shape[1])] for q in z])
    np.testing.assert_array_equal(poses, z)
    np.testing.assert_allclose(forces, fd, rtol=1.0e-5, atol=1.0e-6 * np.abs(fd).max())


@pytest.mark.parametrize("dim", [2, 3])
def test_two_independent_stretches_give_the_element_volumes(dim: int) -> None:
    first = np.vstack([np.zeros(dim), np.diag([2.0] + [1.0] * (dim - 1))])
    second = np.vstack([np.zeros(dim), np.diag([3.0, 2.0] + [1.0] * (dim - 2))])
    X = np.vstack([first, second + 5.0])
    T = np.arange(len(X)).reshape(2, dim + 1)
    B = np.zeros((X.size, 2))
    B[T[0] * dim, 0] = first[:, 0]
    B[T[1] * dim, 1] = second[:, 0]
    measures = np.array([2.0, 6.0]) / math.factorial(dim)
    z = np.array([[0.04, -0.02], [-0.03, 0.06], [0.01, 0.03]])

    cI, cW = optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z=z, tol=1.0e-12)
    np.testing.assert_array_equal(np.sort(cI), [0, 1])
    np.testing.assert_allclose(cW.reshape(-1), measures[cI], rtol=1.0e-10)
    unseen = np.array([[0.08, -0.07], [-0.05, 0.02]])
    A, b = _reference(X, T, B, MU, LAM, neo_hookean_gradient_element_F, unseen)
    assert _error(A, b, cI, cW) < 1.0e-10


def _arap(F, mu, lam):
    return arap_gradient_element_F(F, mu)


@pytest.mark.parametrize("gradient_F, per_element, lam", [
    (stvk_gradient_element_F, False, LAM),
    (linear_elasticity_gradient_element_F, False, LAM),
    (_arap, False, None),
    (neo_hookean_gradient_element_F, True, LAM)])
def test_any_energy_and_per_element_materials(gradient_F, per_element: bool, lam) -> None:
    X, T, B, z = _problem(3)
    mu = MU * np.linspace(1.0, 10.0, len(T)).reshape(-1, 1) if per_element else MU
    if per_element:
        lam = LAM * np.linspace(10.0, 1.0, len(T)).reshape(-1, 1)
    tol = 0.05
    cI, cW = optimize_cubature(X, T, B, mu, lam, gradient_F, z=z, tol=tol)
    assert cI.shape == (len(cW),) and cW.shape == (len(cI), 1)
    assert np.issubdtype(cI.dtype, np.integer)
    assert len(np.unique(cI)) == len(cI) and cI.min() >= 0 and cI.max() < len(T)
    assert np.all(cW >= 0)
    A, b = _reference(X, T, B, mu, lam, gradient_F, z)
    assert _error(A, b, cI, cW) <= tol


def test_seed_and_threads_reproduce_the_rule() -> None:
    X, T, B, _ = _problem(3)
    omega = np.array([200.0, 300.0, 400.0, 500.0])
    args = (X, T, B, MU, LAM, neo_hookean_gradient_element_F)
    common = dict(modal_frequencies=omega, num_training=40, tol=0.02, num_candidates=10, seed=3)
    one = optimize_cubature(*args, **common)
    again = optimize_cubature(*args, **common)
    threads = optimize_cubature(*args, num_threads=4, **common)
    for other in (again, threads):
        np.testing.assert_array_equal(one[0], other[0])
        np.testing.assert_array_equal(one[1], other[1])


def test_training_poses_are_required() -> None:
    X, T, B, z = _problem(2)
    with pytest.raises(ValueError, match="training poses"):
        optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F)
    with pytest.raises(ValueError, match="one pose per row"):
        optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F, z=z[:, :3])


def test_a_pose_that_inverts_an_element_is_shrunk_by_powers_of_0_8() -> None:
    dim = 2
    X, T, B, z = _problem(dim, s=3)
    z[1] = 40.0 * np.array([1.0, -1.0, 0.5, 2.0])
    original = z.copy()
    J = deformation_jacobian(X, T)
    G = np.asarray(J @ B)
    F_bar = (J @ X.reshape(-1)).reshape(-1, dim, dim)
    poses, _ = _training_data(G, F_bar, np.asarray(volume(X, T)).reshape(-1), MU, LAM,
                                 neo_hookean_gradient_element_F, z)

    def valid(q):
        return np.all(np.linalg.det(F_bar + (G @ q).reshape(-1, dim, dim)) > 1.0e-8)

    np.testing.assert_array_equal(z, original)
    np.testing.assert_array_equal(poses[[0, 2]], z[[0, 2]])
    k = round(np.log(poses[1, 0] / z[1, 0]) / np.log(0.8))
    assert k >= 1
    np.testing.assert_allclose(poses[1], z[1] * 0.8**k, rtol=1.0e-12)
    assert valid(poses[1]) and not valid(poses[1] / 0.8)


def test_rule_generalizes_to_unseen_poses() -> None:
    X, T, B, _ = _problem(3)
    omega = np.array([200.0, 300.0, 400.0, 500.0])
    tol = 0.02
    cI, cW = optimize_cubature(X, T, B, MU, LAM, neo_hookean_gradient_element_F,
                               modal_frequencies=omega, num_training=100, tol=tol, seed=0)
    unseen = np.random.default_rng(99).normal(size=(100, 4)) / omega
    A, b = _reference(X, T, B, MU, LAM, neo_hookean_gradient_element_F, unseen)
    assert _error(A, b, cI, cW) < 3 * tol


def test_a_pick_that_nnls_sets_to_zero_stays_in_the_rule() -> None:
    # Columns (1, 0) and (1, 0.1) against b = (1, -0.1): the first pick fits b's first entry, the
    # second candidate scores negatively but is still the argmax (Algorithm 1), and NNLS gives it 0.
    A = np.array([[1.0, 1.0], [0.0, 0.1]])
    b = np.array([1.0, -0.1])
    with pytest.warns(RuntimeWarning, match="above tol"):
        cI, cW = _greedy_cubature(lambda e, pose_ids: A[:, e].copy(), b, 2, 2, 1, tol=0.0, max_points=2,
                                     num_candidates=2, use_subset=False, num_subset_poses=1,
                                     full_fit_interval=1, rng=np.random.default_rng(0), verbose=False)
    np.testing.assert_array_equal(cI, [0, 1])
    np.testing.assert_allclose(cW, [[1.0], [0.0]], atol=1.0e-15)
