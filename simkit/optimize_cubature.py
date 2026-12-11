"""Optimized cubature for reduced elastic forces (An, Kim and James 2008).

Greedy element selection with nonnegative least-squares weights: training
poses give the full reduced elastic force, and elements are added one at a
time, each the one most aligned with the current fitting residual.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np
import scipy as sp
import scipy.sparse
from scipy.optimize import nnls

from .deformation_jacobian import deformation_jacobian
from .volume import volume

_MIN_DET = 1.0e-8   # a training pose is shrunk until every element has det F above this


def optimize_cubature(
    X: np.ndarray,
    T: np.ndarray,
    B: np.ndarray | sp.sparse.spmatrix,
    mu: float | np.ndarray,
    lam: float | np.ndarray | None,
    gradient_F: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    z: Optional[np.ndarray] = None,
    modal_frequencies: Optional[np.ndarray] = None,
    num_training: int = 1000,
    tol: float = 0.01,
    max_points: Optional[int] = None,
    num_candidates: int = 100,
    use_subset: bool = False,
    num_subset_poses: int = 10,
    full_fit_interval: Optional[int] = None,
    num_threads: int = 1,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimized cubature for reduced elastic forces (An, Kim and James 2008).

    Greedily picks the elements whose force contributions best match the full
    reduced elastic force over a set of training poses, refitting nonnegative
    weights by NNLS after every pick, until the relative training error is
    below ``tol``.

    Parameters
    ----------
    X : np.ndarray (n, dim)
        Rest vertex positions.
    T : np.ndarray (t, dim + 1)
        Simplex connectivity.
    B : np.ndarray or scipy.sparse matrix (n * dim, r)
        Subspace basis; deformed positions are ``X + B z``.
    mu : float or np.ndarray (t, 1)
        First material parameter, passed to ``gradient_F``.
    lam : float or np.ndarray (t, 1) or None
        Second material parameter, passed to ``gradient_F``.
    gradient_F : callable
        ``gradient_F(F, mu, lam) -> P``: per-element ``dpsi/dF`` for
        deformation gradients ``F`` (m, dim, dim), with ``mu`` and ``lam``
        given one row per matrix in ``F`` (or as scalars), e.g.
        :func:`simkit.energies.neo_hookean_gradient_element_F`.
    z : np.ndarray (s, r), optional
        Training poses, one per row, e.g. simulation snapshots projected into
        the subspace.
    modal_frequencies : np.ndarray (r,), optional
        Frequencies of a linear modal analysis basis. Used when ``z`` is not
        given: ``num_training`` Gaussian poses are drawn with standard
        deviation ``1 / modal_frequencies``.
    num_training : int, optional
        Number of poses drawn from ``modal_frequencies``. Default 1000.
    tol : float, optional
        Target relative training error ``||b - A w|| / ||b||``. Default 0.01.
    max_points : int, optional
        Maximum number of cubature elements. Default: every element.
    num_candidates : int, optional
        Random candidate elements scored per pick (``|C|``). Default 100.
    use_subset : bool, optional
        Fit NNLS on ``num_subset_poses`` random poses between full fits
        (paper section 5.4). Default False.
    num_subset_poses : int, optional
        Poses per subset fit (``T_s``). Default 10.
    full_fit_interval : int, optional
        Picks between full NNLS fits when ``use_subset``. Default ``r // 2``.
    num_threads : int, optional
        Threads used to evaluate the training forces. Default 1.
    seed : int, optional
        Seed for training poses and candidate sampling. Default 0.
    verbose : bool, optional
        Print the training error after every pick. Default False.

    Returns
    -------
    cI : np.ndarray (k,)
        Indices of the cubature elements, in the order they were picked.
    cW : np.ndarray (k, 1)
        Nonnegative weights, element volume included: the reduced force is
        ``sum_i cW[i] * G_i^T vec(P(F_i))``, where ``G_i`` are element
        ``cI[i]``'s rows of ``J B``. A pick NNLS sets to zero keeps weight 0.

    Raises
    ------
    ValueError
        If neither ``z`` nor ``modal_frequencies`` is given, or if the forces
        are not finite.

    Notes
    -----
    Each training force is divided by its norm, so the fit minimizes relative
    error; a force with squared norm below 1e-8 is left unscaled, as in the
    authors' C++ code. A training pose that inverts an element is scaled by
    0.8 until every element has ``det F > 1e-8``. Candidates with an all-zero
    column are skipped, and if a whole batch is unusable the next random batch
    is scored.

    References
    ----------
    S. S. An, T. Kim and D. L. James. Optimizing cubature for efficient
    integration of subspace deformations. ACM Trans. Graph. 27(5), 2008.

    Ported from Rahim's implementation (GitHub rahim620) in the Taylor subspaces project.

    Examples
    --------
    >>> mu, lam = sk.ympr_to_lame(1e5, 0.45)
    >>> cI, cW = sk.optimize_cubature(X, T, B, mu, lam,
    ...     sk.energies.neo_hookean_gradient_element_F, z=z, tol=0.01)
    """
    X = np.asarray(X, dtype=float)
    T = np.asarray(T)
    B = B.toarray() if sp.sparse.issparse(B) else np.asarray(B, dtype=float)
    dim, num_elements, r = X.shape[1], len(T), B.shape[1]

    rng = np.random.default_rng(seed)
    if z is not None:
        poses = np.atleast_2d(np.array(z, dtype=float))
        if poses.ndim != 2 or poses.shape[1] != r or len(poses) == 0:
            raise ValueError(f"z must be (s, {r}), one pose per row, got shape {np.shape(z)}")
    elif modal_frequencies is not None:
        poses = rng.normal(size=(num_training, r)) / np.asarray(modal_frequencies, dtype=float).reshape(-1)
    else:
        raise ValueError("Give training poses z or the basis' modal_frequencies")

    J = deformation_jacobian(X, T)
    G = np.asarray(J @ B)                                       # (t*dim*dim, r)
    F_bar = (J @ X.reshape(-1)).reshape(-1, dim, dim)           # (t, dim, dim)
    vol = np.asarray(volume(X, T)).reshape(-1)

    poses, forces = _training_data(G, F_bar, vol, mu, lam, gradient_F, poses, num_threads, verbose)
    norms = np.linalg.norm(forces, axis=1)
    norms = np.where(norms**2 > 1.0e-8, norms, 1.0)
    b = (forces / norms[:, None]).reshape(-1)                   # (s*r,)

    def column(e, pose_ids):
        return _element_column(e, G, F_bar, mu, lam, gradient_F, poses[pose_ids], norms[pose_ids])

    return _greedy_cubature(column, b, num_elements, r, len(poses), tol,
                            num_elements if max_points is None else max_points, num_candidates,
                            use_subset, num_subset_poses, max(1, r // 2) if full_fit_interval is None else full_fit_interval,
                            rng, verbose)


def _element_params(p, E, repeats):
    """Material parameter ``p`` for elements ``E``, each repeated ``repeats`` times."""
    if p is None or np.size(p) == 1:
        return p
    return np.repeat(np.asarray(p).reshape(-1, 1)[E], repeats, axis=0)


def _training_data(G, F_bar, vol, mu, lam, gradient_F, poses, num_threads=1, verbose=False):
    """Full reduced elastic force of each pose (rows), shrinking poses that invert an element."""
    dim = F_bar.shape[1]
    if np.any(np.linalg.det(F_bar) <= _MIN_DET):
        raise ValueError("The rest shape has inverted or degenerate elements")
    poses = poses.copy()
    forces = np.zeros_like(poses)
    shrunk = np.ones(len(poses))

    def evaluate(i):
        F = F_bar + (G @ poses[i]).reshape(-1, dim, dim)
        det = np.linalg.det(F)
        while not np.all(np.isfinite(det) & (det > _MIN_DET)):
            poses[i] *= 0.8
            shrunk[i] *= 0.8
            F = F_bar + (G @ poses[i]).reshape(-1, dim, dim)
            det = np.linalg.det(F)
        P = gradient_F(F, mu, lam) * vol.reshape(-1, 1, 1)
        forces[i] = G.T @ P.reshape(-1)

    if num_threads > 1:
        with ThreadPoolExecutor(num_threads) as pool:
            list(pool.map(evaluate, range(len(poses))))
    else:
        for i in range(len(poses)):
            evaluate(i)

    if not np.all(np.isfinite(forces)):
        raise ValueError("Training poses gave non-finite elastic forces")
    if verbose and np.any(shrunk < 1.0):
        print(f"Cubature: scaled down {np.sum(shrunk < 1.0)} training poses that inverted an element")
    return poses, forces


def _element_column(e, G, F_bar, mu, lam, gradient_F, poses, norms):
    """Element ``e``'s normalized force density over ``poses``, flattened to (len(poses) * r,)."""
    dim = F_bar.shape[1]
    G_e = G[e * dim * dim:(e + 1) * dim * dim]                  # (dim*dim, r)
    F = F_bar[e] + (poses @ G_e.T).reshape(-1, dim, dim)
    P = gradient_F(F, _element_params(mu, [e], len(poses)), _element_params(lam, [e], len(poses)))
    return ((P.reshape(len(poses), -1) @ G_e) / norms[:, None]).reshape(-1)


def _greedy_cubature(column, b, num_elements, r, num_poses, tol, max_points, num_candidates,
                     use_subset, num_subset_poses, full_fit_interval, rng, verbose):
    """Algorithm 1 of An et al. 2008, with the subset training of their section 5.4."""
    b_norm = np.linalg.norm(b)
    all_poses = np.arange(num_poses)
    pose_ids, rows = all_poses, slice(None)
    selected, columns, remaining = [], [], list(range(num_elements))
    residual = b.copy()
    weights = np.zeros(0)
    error = 1.0 if b_norm > 0 else 0.0

    while error > tol and len(selected) < max_points and remaining:
        target = residual[rows]
        candidates = rng.permutation(remaining)
        best, best_score, best_column = None, -np.inf, None
        for start in range(0, len(candidates), num_candidates):
            for e in candidates[start:start + num_candidates]:
                c = column(e, pose_ids)
                c_norm = np.linalg.norm(c)
                if c_norm == 0:
                    continue
                score = (c @ target) / c_norm          # ||target|| is shared by all candidates
                if score > best_score:
                    best, best_score, best_column = e, score, c
            if best is not None:
                break
        if best is None:
            break

        selected.append(int(best))
        remaining.remove(best)
        columns.append(best_column if pose_ids is all_poses else column(best, all_poses))
        A = np.column_stack(columns)

        subset_fit = (use_subset and len(selected) % full_fit_interval != 0
                      and len(selected) < max_points and len(remaining) > 0)
        if subset_fit:
            pose_ids = np.sort(rng.choice(num_poses, num_subset_poses, replace=False))
            rows = (pose_ids[:, None] * r + np.arange(r)).reshape(-1)
        else:
            pose_ids, rows = all_poses, slice(None)

        weights, _ = nnls(A[rows], b[rows], maxiter=100000)
        residual = b - A @ weights
        error = np.linalg.norm(residual) / b_norm
        if subset_fit and error <= tol:
            weights, _ = nnls(A, b, maxiter=100000)
            residual = b - A @ weights
            error = np.linalg.norm(residual) / b_norm
            pose_ids, rows = all_poses, slice(None)

        if verbose:
            print(f"Cubature: {len(selected)} elements, relative training error {error:.6g}")

    if not selected:
        raise ValueError("No element gives a nonzero force contribution on the training poses")
    if pose_ids is not all_poses:
        weights, _ = nnls(A, b, maxiter=100000)
        error = np.linalg.norm(b - A @ weights) / b_norm
    if error > tol:
        warnings.warn(f"Cubature stopped at {len(selected)} elements with relative training error "
                      f"{error:.3g}, above tol {tol:.3g}", RuntimeWarning, stacklevel=3)

    return np.asarray(selected, dtype=int), weights.reshape(-1, 1)
