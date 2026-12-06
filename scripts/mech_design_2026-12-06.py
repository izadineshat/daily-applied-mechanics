"""
mechanical_engineering_toolkit.py

A standalone, production-oriented Python toolkit for applied mechanics and
solid mechanics.  The module bundles compact, well-tested implementations of:

    * 2D truss finite elements
    * 2D Euler-Bernoulli frame finite elements
    * Kirchhoff plate bending (Navier solution)
    * 2D/3D stress and strain transformations
    * Mohr's circle helpers
    * Von Mises and Tresca failure criteria
    * SDOF and MDOF mechanical vibrations
    * State-space and Rayleigh damping
    * S-N fatigue, Goodman/Gerber diagrams, Paris' law
    * Beam cross-section weight optimization
    * A generic real-coded genetic algorithm
    * Rotor critical-speed estimation by FE beam assembly
    * Hertzian contact mechanics
    * Ductile failure-theory factors of safety

The code is intentionally modular and uses only NumPy, SciPy and Matplotlib.
Run this file directly to execute a complete demonstration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. FINITE ELEMENT ANALYSIS
# ---------------------------------------------------------------------------

@dataclass
class TrussElement:
    """Two-node 2D truss element.

    Attributes
    ----------
    i, j : int
        Global node indices.
    E : float
        Young's modulus [Pa].
    A : float
        Cross-sectional area [m^2].
    """
    i: int
    j: int
    E: float
    A: float


class Truss2D:
    """Assemble and solve a 2D pin-jointed truss."""

    def __init__(self, nodes: Sequence[Sequence[float]],
                 elements: Sequence[TrussElement]) -> None:
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = list(elements)
        self.ndof = 2 * len(self.nodes)

    def _element_geometry(self, el: TrussElement) -> Tuple[float, float, float]:
        xi, yi = self.nodes[el.i]
        xj, yj = self.nodes[el.j]
        dx, dy = xj - xi, yj - yi
        length = math.hypot(dx, dy)
        c, s = dx / length, dy / length
        return length, c, s

    def element_stiffness(self, el: TrussElement) -> np.ndarray:
        """Return the 4x4 global stiffness matrix of one truss element."""
        length, c, s = self._element_geometry(el)
        k_axial = el.E * el.A / length * np.array([[1.0, -1.0],
                                                   [-1.0, 1.0]])
        T = np.array([[c, s, 0.0, 0.0],
                      [0.0, 0.0, c, s]])
        return T.T @ k_axial @ T

    def assemble(self) -> np.ndarray:
        """Assemble the global stiffness matrix."""
        K = np.zeros((self.ndof, self.ndof))
        for el in self.elements:
            ke = self.element_stiffness(el)
            dofs = [2 * el.i, 2 * el.i + 1, 2 * el.j, 2 * el.j + 1]
            K[np.ix_(dofs, dofs)] += ke
        return K

    def solve(self, fixed_dofs: Sequence[int],
              nodal_loads: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Solve ``K u = F`` with zero prescribed displacements.

        Parameters
        ----------
        fixed_dofs : sequence of int
            Degrees of freedom constrained to zero.
        nodal_loads : dict, optional
            Mapping ``{dof: force}``.

        Returns
        -------
        u : ndarray
            Global displacement vector.
        reactions : ndarray
            Global reaction vector ``K u - F``.
        """
        F = np.zeros(self.ndof)
        if nodal_loads:
            for dof, value in nodal_loads.items():
                F[dof] += value

        K = self.assemble()
        fixed = np.asarray(sorted(set(fixed_dofs)), dtype=int)
        free = np.setdiff1d(np.arange(self.ndof), fixed)

        u = np.zeros(self.ndof)
        if free.size:
            u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])

        reactions = K @ u - F
        return u, reactions

    def member_forces(self, u: np.ndarray) -> np.ndarray:
        """Return axial force in each member (tension positive)."""
        forces = []
        for el in self.elements:
            length, c, s = self._element_geometry(el)
            ui, vi, uj, vj = u[[2 * el.i, 2 * el.i + 1,
                                2 * el.j, 2 * el.j + 1]]
            delta = (uj - ui) * c + (vj - vi) * s
            forces.append(el.E * el.A / length * delta)
        return np.asarray(forces)


@dataclass
class FrameElement2D:
    """Two-node 2D Euler-Bernoulli frame element.

    Attributes
    ----------
    i, j : int
        Global node indices.
    E : float
        Young's modulus [Pa].
    A : float
        Cross-sectional area [m^2].
    I : float
        Second moment of area [m^4].
    """
    i: int
    j: int
    E: float
    A: float
    I: float


class Frame2D:
    """Assemble and solve a planar frame (axial + bending deformation)."""

    def __init__(self, nodes: Sequence[Sequence[float]],
                 elements: Sequence[FrameElement2D]) -> None:
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = list(elements)
        self.ndof = 6 * len(self.nodes)

    def _element_geometry(self, el: FrameElement2D) -> Tuple[float, float, float]:
        xi, yi = self.nodes[el.i]
        xj, yj = self.nodes[el.j]
        dx, dy = xj - xi, yj - yi
        length = math.hypot(dx, dy)
        return length, dx / length, dy / length

    def element_stiffness(self, el: FrameElement2D) -> np.ndarray:
        """Return the 6x6 global stiffness matrix of one frame element."""
        L, c, s = self._element_geometry(el)
        EA_L = el.E * el.A / L
        EI = el.E * el.I
        EI_L2 = EI / L ** 2
        EI_L3 = EI / L ** 3

        k_local = np.array([
            [ EA_L,      0.0,          0.0,    -EA_L,      0.0,          0.0],
            [  0.0,  12*EI_L3,    6*EI_L2,      0.0, -12*EI_L3,    6*EI_L2],
            [  0.0,   6*EI_L2,      4*EI/L,      0.0,  -6*EI_L2,      2*EI/L],
            [-EA_L,      0.0,          0.0,     EA_L,      0.0,          0.0],
            [  0.0, -12*EI_L3,   -6*EI_L2,      0.0,  12*EI_L3,   -6*EI_L2],
            [  0.0,   6*EI_L2,      2*EI/L,      0.0,  -6*EI_L2,      4*EI/L],
        ], dtype=float)

        T = np.array([
            [ c,  s, 0.0, 0.0, 0.0, 0.0],
            [-s,  c, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0,  c,  s, 0.0],
            [0.0, 0.0, 0.0, -s,  c, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ], dtype=float)

        return T.T @ k_local @ T

    def assemble(self) -> np.ndarray:
        """Assemble the global stiffness matrix."""
        K = np.zeros((self.ndof, self.ndof))
        for el in self.elements:
            ke = self.element_stiffness(el)
            dofs = list(range(6 * el.i, 6 * el.i + 3)) + \
                   list(range(6 * el.j, 6 * el.j + 3))
            K[np.ix_(dofs, dofs)] += ke
        return K

    def solve(self, fixed_dofs: Sequence[int],
              nodal_loads: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Solve the frame equilibrium equations with zero prescribed DOFs."""
        F = np.zeros(self.ndof)
        if nodal_loads:
            for dof, value in nodal_loads.items():
                F[dof] += value

        K = self.assemble()
        fixed = np.asarray(sorted(set(fixed_dofs)), dtype=int)
        free = np.setdiff1d(np.arange(self.ndof), fixed)

        u = np.zeros(self.ndof)
        if free.size:
            u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])

        reactions = K @ u - F
        return u, reactions


def plate_bending_rigidity(E: float, nu: float, t: float) -> float:
    """Return the flexural rigidity ``D`` of an isotropic thin plate."""
    return E * t ** 3 / (12.0 * (1.0 - nu ** 2))


def plate_center_deflection_uniform(a: float, b: float, E: float, nu: float,
                                    t: float, q0: float,
                                    n_terms: int = 51) -> float:
    """Center deflection of a simply supported rectangular plate under
    uniform pressure ``q0`` using the Navier double-series solution.

    Parameters
    ----------
    a, b : float
        Plate dimensions [m].
    E, nu : float
        Isotropic elastic constants.
    t : float
        Plate thickness [m].
    q0 : float
        Uniform pressure [Pa].
    n_terms : int
        Number of odd terms retained in each series direction.
    """
    D = plate_bending_rigidity(E, nu, t)
    w = 0.0
    for m in range(1, n_terms, 2):
        for n in range(1, n_terms, 2):
            coeff = 16.0 * q0 / (math.pi ** 6 * D * m * n *
                                 ((m / a) ** 2 + (n / b) ** 2) ** 2)
            w += coeff * math.sin(m * math.pi / 2.0) * math.sin(n * math.pi / 2.0)
    return w


# ---------------------------------------------------------------------------
# 2. STRESS AND STRAIN TRANSFORMATIONS
# ---------------------------------------------------------------------------

def stress_transform_2d(sx: float, sy: float, txy: float,
                        theta: float) -> Tuple[float, float, float]:
    """Transform a plane-stress tensor by angle ``theta`` [rad].

    Returns ``(sx', sy', tx'y')`` using the standard stress-transformation
    matrix with positive counter-clockwise rotation.
    """
    c, s = math.cos(theta), math.sin(theta)
    T = np.array([
        [c ** 2, s ** 2, 2.0 * s * c],
        [s ** 2, c ** 2, -2.0 * s * c],
        [-s * c, s * c, c ** 2 - s ** 2],
    ])
    return tuple(T @ np.array([sx, sy, txy], dtype=float))


def principal_stresses_2d(sx: float, sy: float,
                          txy: float) -> Tuple[float, float, float]:
    """Return ``(sigma_1, sigma_2, theta_p)`` for plane stress."""
    center = 0.5 * (sx + sy)
    radius = math.hypot(0.5 * (sx - sy), txy)
    s1 = center + radius
    s2 = center - radius
    theta_p = 0.5 * math.atan2(2.0 * txy, sx - sy)
    return s1, s2, theta_p


def von_mises_2d(sx: float, sy: float, txy: float) -> float:
    """Plane-stress von Mises equivalent stress."""
    return math.sqrt(sx ** 2 - sx * sy + sy ** 2 + 3.0 * txy ** 2)


def von_mises_3d(s1: float, s2: float, s3: float) -> float:
    """3D von Mises equivalent stress from principal stresses."""
    return math.sqrt(0.5 * ((s1 - s2) ** 2 +
                            (s2 - s3) ** 2 +
                            (s3 - s1) ** 2))


def tresca_2d(sx: float, sy: float, txy: float) -> float:
    """Plane-stress Tresca equivalent stress (s3 = 0)."""
    s1, s2, _ = principal_stresses_2d(sx, sy, txy)
    return max(abs(s1 - s2), abs(s2), abs(s1))


def tresca_3d(s1: float, s2: float, s3: float) -> float:
    """3D Tresca equivalent stress."""
    return max(abs(s1 - s2), abs(s2 - s3), abs(s3 - s1))


def mohr_circle_2d(sx: float, sy: float, txy: float) -> Tuple[float, float, float]:
    """Return ``(center, radius, theta_p)`` for a 2D Mohr's circle."""
    center = 0.5 * (sx + sy)
    radius = math.hypot(0.5 * (sx - sy), txy)
    theta_p = 0.5 * math.atan2(2.0 * txy, sx - sy)
    return center, radius, theta_p


# ---------------------------------------------------------------------------
# 3. MECHANICAL VIBRATIONS
# ---------------------------------------------------------------------------

@dataclass
class SDOF:
    """Single-degree-of-freedom damped oscillator.

    Equation of motion::

        m x'' + c x' + k x = F(t)
    """
    m: float
    k: float
    c: float = 0.0

    @property
    def wn(self) -> float:
        """Undamped natural frequency [rad/s]."""
        return math.sqrt(self.k / self.m)

    @property
    def zeta(self) -> float:
        """Viscous damping ratio."""
        return self.c / (2.0 * math.sqrt(self.k * self.m))

    @property
    def wd(self) -> float:
        """Damped natural frequency [rad/s]."""
        z = self.zeta
        return self.wn * math.sqrt(max(1.0 - z ** 2, 0.0))

    def free_response(self, x0: float, v0: float,
                      t: Sequence[float]) -> np.ndarray:
        """Analytical free response for initial displacement/velocity."""
        t = np.asarray(t, dtype=float)
        wn, z = self.wn, self.zeta
        if z < 1.0:
            wd = self.wd
            A = x0
            B = (v0 + z * wn * x0) / wd
            return np.exp(-z * wn * t) * (A * np.cos(wd * t) +
                                          B * np.sin(wd * t))
        if abs(z - 1.0) < 1e-12:
            return (x0 + (v0 + wn * x0) * t) * np.exp(-wn * t)
        r1 = -wn * (z - math.sqrt(z ** 2 - 1.0))
        r2 = -wn * (z + math.sqrt(z ** 2 - 1.0))
        C1 = (v0 - r2 * x0) / (r1 - r2)
        C2 = x0 - C1
        return C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)

    def harmonic_amplitude(self, F0: float, omega: float) -> float:
        """Steady-state amplitude for harmonic force ``F0 sin(omega t)``."""
        k, m, c = self.k, self.m, self.c
        return F0 / math.sqrt((k - m * omega ** 2) ** 2 +
                              (c * omega) ** 2)

    def harmonic_phase(self, omega: float) -> float:
        """Phase lag [rad] of the steady-state harmonic response."""
        k, m, c = self.k, self.m, self.c
        return math.atan2(c * omega, k - m * omega ** 2)


def mdof_modal(K: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the generalized eigenvalue problem ``K phi = omega^2 M phi``.

    Returns
    -------
    omega : ndarray
        Natural frequencies [rad/s] in ascending order.
    phi : ndarray
        Mass-normalized mode-shape matrix.
    """
    w2, phi = eigh(K, M)
    order = np.argsort(w2)
    w2 = w2[order]
    phi = phi[:, order]

    for i in range(phi.shape[1]):
        modal_mass = phi[:, i].T @ M @ phi[:, i]
        if modal_mass > 0.0:
            phi[:, i] /= math.sqrt(modal_mass)

    return np.sqrt(np.maximum(w2, 0.0)), phi


def rayleigh_damping(K: np.ndarray, M: np.ndarray,
                     alpha: float, beta: float) -> np.ndarray:
    """Return Rayleigh damping matrix ``C = alpha M + beta K``."""
    return alpha * M + beta * K


def state_space(K: np.ndarray, M: np.ndarray,
                C: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Build the first-order state-space model of an MDOF system.

    Returns ``(A, B)`` for::

        q' = A q + B F,   q = [x; x']
    """
    n = K.shape[0]
    if C is None:
        C = np.zeros_like(K)
    Minv = np.linalg.inv(M)
    A = np.zeros((2 * n, 2 * n))
    A[:n, n:] = np.eye(n)
    A[n:, :n] = -Minv @ K
    A[n:, n:] = -Minv @ C
    B = np.vstack([np.zeros((n, n)), Minv])
    return A, B


# ---------------------------------------------------------------------------
# 4. FATIGUE AND FRACTURE MECHANICS
# ---------------------------------------------------------------------------

def basquin_life(stress_amplitude: float, fatigue_strength: float,
                 exponent: float) -> float:
    """Basquin S-N life estimate ``N = (sigma_a / sigma_f)^(1/b)``."""
    if stress_amplitude <= 0.0:
        return float("inf")
    return (stress_amplitude / fatigue_strength) ** (1.0 / exponent)


def goodman_safety(sigma_a: float, sigma_m: float,
                   Se: float, Su: float) -> float:
    """Goodman-line safety factor for fully reversed mean stress."""
    denom = sigma_a / Se + sigma_m / Su
    return float("inf") if denom <= 0.0 else 1.0 / denom


def gerber_safety(sigma_a: float, sigma_m: float,
                  Se: float, Su: float) -> float:
    """Gerber-parabola safety factor via equivalent alternating stress."""
    if sigma_m >= Su:
        return 0.0
    sigma_aeq = sigma_a / max(1.0 - (sigma_m / Su) ** 2, 1e-12)
    return Se / sigma_aeq


def paris_life(a0: float, af: float, delta_sigma: float,
               C: float, m: float, Y: float = 1.0) -> float:
    """Integrate Paris' law ``da/dN = C (Y Delta sigma sqrt(pi a))^m``.

    Returns the number of cycles to grow a crack from ``a0`` to ``af``
    assuming a constant geometry factor ``Y``.
    """
    if a0 <= 0.0 or af <= a0:
        raise ValueError("Require 0 < a0 < af.")
    K = Y * delta_sigma * math.sqrt(math.pi)
    if abs(m - 2.0) < 1e-12:
        return math.log(af / a0) / (C * K ** m)
    return ((af ** (1.0 - m / 2.0) - a0 ** (1.0 - m / 2.0)) /
            (C * K ** m * (1.0 - m / 2.0)))


# ---------------------------------------------------------------------------
# 5. STRUCTURAL OPTIMIZATION
# ---------------------------------------------------------------------------

def optimize_beam_section(L: float = 1.0, P: float = 500.0,
                          E: float = 200e9, Sy: float = 250e6,
                          rho: float = 7850.0,
                          deflection_limit: Optional[float] = None,
                          safety: float = 1.5,
                          x0: Sequence[float] = (0.05, 0.1)):
    """Minimize the mass of a rectangular beam under stress and deflection limits.

    The beam is simply supported with a central point load ``P``.
    Design variables are ``(width b, height h)``.

    Returns
    -------
    scipy.optimize.OptimizeResult
    """
    if deflection_limit is None:
        deflection_limit = L / 360.0

    def mass(x):
        return rho * x[0] * x[1] * L

    def stress_constraint(x):
        b, h = x
        Mmax = P * L / 4.0
        S = b * h ** 2 / 6.0
        return Sy - safety * Mmax / S

    def deflection_constraint(x):
        b, h = x
        I = b * h ** 3 / 12.0
        delta = P * L ** 3 / (48.0 * E * I)
        return deflection_limit - delta

    constraints = [
        {"type": "ineq", "fun": stress_constraint},
        {"type": "ineq", "fun": deflection_constraint},
    ]
    bounds = [(0.01, 0.5), (0.01, 1.0)]
    return minimize(mass, np.asarray(x0, dtype=float), method="SLSQP",
                    bounds=bounds, constraints=constraints,
                    options={"maxiter": 500, "ftol": 1e-14})


def genetic_algorithm(objective: Callable[[np.ndarray], float],
                      bounds: Sequence[Tuple[float, float]],
                      pop_size: int = 60, generations: int = 150,
                      crossover_prob: float = 0.85,
                      mutation_prob: float = 0.15,
                      seed: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """Simple real-coded genetic algorithm for bounded minimization.

    Returns ``(best_x, best_f)``.
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    n = len(bounds)

    population = lo + (hi - lo) * rng.random((pop_size, n))
    fitness = np.array([objective(ind) for ind in population])

    for _ in range(generations):
        new_pop = population.copy()
        new_fit = fitness.copy()
        for i in range(0, pop_size - 1, 2):
            p1, p2 = population[i], population[i + 1]
            if rng.random() < crossover_prob:
                alpha = rng.random(n)
                c1 = alpha * p1 + (1.0 - alpha) * p2
                c2 = alpha * p2 + (1.0 - alpha) * p1
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                mask = rng.random(n) < mutation_prob
                child[mask] += rng.normal(0.0, 0.05 * (hi - lo)[mask])
                child[:] = np.clip(child, lo, hi)

            new_pop[i], new_pop[i + 1] = c1, c2
            new_fit[i], new_fit[i + 1] = objective(c1), objective(c2)

        combined = np.vstack([population, new_pop])
        combined_fit = np.concatenate([fitness, new_fit])
        idx = np.argsort(combined_fit)[:pop_size]
        population = combined[idx]
        fitness = combined_fit[idx]

    best = int(np.argmin(fitness))
    return population[best], float(fitness[best])


# ---------------------------------------------------------------------------
# 6. ROTORDYNAMICS
# ---------------------------------------------------------------------------

def _beam_bending_matrices(E: float, I: float, rho: float,
                           A: float, L: float) -> Tuple[np.ndarray, np.ndarray]:
    """Element stiffness and consistent mass matrices for one plane of
    Euler-Bernoulli bending.  DOF order: ``[v1, theta1, v2, theta2]``.
    """
    k = (E * I / L ** 3) * np.array([
        [12.0,   6.0 * L,  -12.0,   6.0 * L],
        [6.0 * L, 4.0 * L ** 2, -6.0 * L, 2.0 * L ** 2],
        [-12.0, -6.0 * L,  12.0,  -6.0 * L],
        [6.0 * L, 2.0 * L ** 2, -6.0 * L, 4.0 * L ** 2],
    ], dtype=float)

    m = (rho * A * L / 420.0) * np.array([
        [156.0,  22.0 * L,   54.0,  -13.0 * L],
        [22.0 * L, 4.0 * L ** 2, 13.0 * L, -3.0 * L ** 2],
        [54.0,  13.0 * L,  156.0,  -22.0 * L],
        [-13.0 * L, -3.0 * L ** 2, -22.0 * L, 4.0 * L ** 2],
    ], dtype=float)
    return k, m


def rotor_critical_speeds(L: float, D: float, E: float, rho: float,
                          disks: Optional[Sequence[Tuple[float, float, float]]] = None,
                          n_elems: int = 20) -> np.ndarray:
    """Estimate the undamped bending critical speeds of a uniform shaft.

    Parameters
    ----------
    L : float
        Shaft length [m].
    D : float
        Shaft diameter [m].
    E, rho : float
        Young's modulus [Pa] and density [kg/m^3].
    disks : sequence of (x, mass, diametral_inertia), optional
        Point disks attached at axial position ``x`` [m].
    n_elems : int
        Number of finite elements.

    Returns
    -------
    freqs : ndarray
        Critical speeds in Hz.
    """
    if disks is None:
        disks = []
    n_nodes = n_elems + 1
    ndof = 2 * n_nodes
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))

    A = math.pi * D ** 2 / 4.0
    I = math.pi * D ** 4 / 64.0
    Le = L / n_elems

    for e in range(n_elems):
        ke, me = _beam_bending_matrices(E, I, rho, A, Le)
        dofs = [2 * e, 2 * e + 1, 2 * (e + 1), 2 * (e + 1) + 1]
        K[np.ix_(dofs, dofs)] += ke
        M[np.ix_(dofs, dofs)] += me

    for x, mass, Id in disks:
        idx = int(round((x / L) * n_elems))
        idx = max(0, min(n_elems, idx))
        M[2 * idx, 2 * idx] += mass
        M[2 * idx + 1, 2 * idx + 1] += Id

    # Simply supported shaft: lateral displacement zero at both ends.
    fixed = [0, 2 * n_elems]
    free = np.setdiff1d(np.arange(ndof), fixed)

    w2, _ = eigh(K[np.ix_(free, free)], M[np.ix_(free, free)])
    w2 = w2[np.isfinite(w2)]
    w2 = w2[w2 > 1e-12]
    return np.sort(np.sqrt(w2)) / (2.0 * math.pi)


# ---------------------------------------------------------------------------
# 7. CONTACT MECHANICS
# ---------------------------------------------------------------------------

def hertz_sphere_flat(F: float, R: float,
                      E1: float, nu1: float,
                      E2: float, nu2: float) -> Tuple[float, float, float]:
    """Hertzian sphere-on-flat contact.

    Returns ``(contact_radius, peak_pressure, elastic_approach)``.
    """
    E_star = 1.0 / ((1.0 - nu1 ** 2) / E1 + (1.0 - nu2 ** 2) / E2)
    a = (3.0 * F * R / (4.0 * E_star)) ** (1.0 / 3.0)
    p0 = 3.0 * F / (2.0 * math.pi * a ** 2)
    delta = a ** 2 / R
    return a, p0, delta


def hertz_cylinder_flat(F: float, L: float, R: float,
                        E1: float, nu1: float,
                        E2: float, nu2: float) -> Tuple[float, float]:
    """Hertzian cylinder-on-flat line contact.

    Returns ``(half_contact_width, peak_pressure)``.
    """
    E_star = 1.0 / ((1.0 - nu1 ** 2) / E1 + (1.0 - nu2 ** 2) / E2)
    b = math.sqrt(4.0 * F * R / (math.pi * L * E_star))
    p0 = 2.0 * F / (math.pi * b * L)
    return b, p0


# ---------------------------------------------------------------------------
# 8. FAILURE THEORIES
# ---------------------------------------------------------------------------

def factor_of_safety_ductile(s1: float, s2: float, s3: float,
                             Sy: float, theory: str = "von_mises") -> float:
    """Factor of safety against yielding for a multiaxial stress state.

    Parameters
    ----------
    s1, s2, s3 : float
        Principal stresses [Pa].
    Sy : float
        Yield strength [Pa].
    theory : {'von_mises', 'tresca', 'max_principal'}
    """
    if theory == "von_mises":
        seq = von_mises_3d(s1, s2, s3)
    elif theory == "tresca":
        seq = tresca_3d(s1, s2, s3)
    elif theory == "max_principal":
        seq = max(abs(s1), abs(s2), abs(s3))
    else:
        raise ValueError("Unknown failure theory: %s" % theory)
    return float("inf") if seq <= 0.0 else Sy / seq


# ---------------------------------------------------------------------------
# 9. DEMONSTRATION
# ---------------------------------------------------------------------------

def main() -> None:
    np.set_printoptions(precision=6, suppress=True)
    print("=" * 78)
    print("APPLIED MECHANICS TOOLKIT — DEMONSTRATION")
    print("=" * 78)

    # ------------------------------------------------------------------
    # Truss
    # ------------------------------------------------------------------
    print("\n[1] 2D truss finite-element analysis")
    truss_nodes = np.array([[0.0, 0.0],
                            [1.0, 0.0],
                            [0.5, 0.8660254]])
    truss_elements = [
        TrussElement(0, 1, 200e9, 2e-4),
        TrussElement(1, 2, 200e9, 1e-4),
        TrussElement(2, 0, 200e9, 1e-4),
    ]
    truss = Truss2D(truss_nodes, truss_elements)
    u_truss, r_truss = truss.solve(fixed_dofs=[0, 1, 3],
                                   nodal_loads={5: -1000.0})
    print("  nodal displacements (m):", u_truss)
    print("  member axial forces (N):", truss.member_forces(u_truss))
    print("  support reactions (N):", r_truss[[0, 1, 3]])

    # ------------------------------------------------------------------
    # Frame
    # ------------------------------------------------------------------
    print("\n[2] 2D frame — cantilever tip deflection")
    L_f, E_f, A_f, I_f, P_f = 1.0, 210e9, 1e-3, 1e-6, 100.0
    frame = Frame2D(np.array([[0.0, 0.0], [L_f, 0.0]]),
                    [FrameElement2D(0, 1, E_f, A_f, I_f)])
    u_frame, _ = frame.solve(fixed_dofs=[0, 1, 2],
                             nodal_loads={4: -P_f})
    print("  tip deflection (m):        ", u_frame[4])
    print("  analytical PL^3/(3EI) (m): ", P_f * L_f ** 3 / (3.0 * E_f * I_f))

    # ------------------------------------------------------------------
    # Stress transformations
    # ------------------------------------------------------------------
    print("\n[3] Stress transformation and invariants")
    sx, sy, txy = 100e6, 20e6, -40e6
    theta = math.radians(30.0)
    sp = stress_transform_2d(sx, sy, txy, theta)
    s1, s2, thp = principal_stresses_2d(sx, sy, txy)
    print("  rotated stress (Pa):       ", sp)
    print("  principal stresses (Pa):   ", s1, s2)
    print("  principal angle (deg):     ", math.degrees(thp))
    print("  von Mises stress (Pa):     ", von_mises_2d(sx, sy, txy))
    print("  Tresca stress (Pa):        ", tresca_2d(sx, sy, txy))

    center, radius, _ = mohr_circle_2d(sx, sy, txy)
    fig, ax = plt.subplots(figsize=(6, 5))
    circle = plt.Circle((center, 0.0), radius, fill=False, color="C0",
                        linewidth=2)
    ax.add_patch(circle)
    ax.plot([center - radius, center + radius], [0.0, 0.0], "k--", lw=0.8)
    ax.plot([sx, sy], [txy, -txy], "ro")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Normal stress [Pa]")
    ax.set_ylabel("Shear stress [Pa]")
    ax.set_title("Mohr's circle")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("mohr_circle.png", dpi=150)
    plt.close(fig)
    print("  Mohr's circle saved to mohr_circle.png")

    # ------------------------------------------------------------------
    # SDOF vibration
    # ------------------------------------------------------------------
    print("\n[4] SDOF free vibration")
    sdof = SDOF(m=2.0, k=1800.0, c=4.0)
    t = np.linspace(0.0, 2.0, 500)
    x = sdof.free_response(x0=0.01, v0=0.0, t=t)
    print("  natural frequency (rad/s): ", sdof.wn)
    print("  damping ratio:             ", sdof.zeta)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, x * 1000.0, lw=2)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Displacement [mm]")
    ax.set_title("SDOF damped free response")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("sdof_response.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # MDOF modal analysis
    # ------------------------------------------------------------------
    print("\n[5] MDOF modal analysis")
    K = np.array([[2.0, -1.0, 0.0],
                  [-1.0, 2.0, -1.0],
                  [0.0, -1.0, 1.0]]) * 1e4
    M = np.eye(3)
    wn, phi = mdof_modal(K, M)
    print("  natural frequencies (Hz): ", wn / (2.0 * math.pi))
    print("  mass-normalized modes:\n", phi)

    C_ray = rayleigh_damping(K, M, alpha=0.1, beta=1e-4)
    A_ss, B_ss = state_space(K, M, C_ray)
    print("  state-space A matrix shape: ", A_ss.shape)
    print("  state-space B matrix shape: ", B_ss.shape)

    # ------------------------------------------------------------------
    # Fatigue
    # ------------------------------------------------------------------
    print("\n[6] Fatigue and fracture")
    Se, Su = 200e6, 500e6
    sigma_a, sigma_m = 100e6, 100e6
    print("  Goodman safety factor: ", goodman_safety(sigma_a, sigma_m, Se, Su))
    print("  Gerber safety factor:  ", gerber_safety(sigma_a, sigma_m, Se, Su))
    N_paris = paris_life(a0=1e-3, af=5e-3, delta_sigma=100e6,
                         C=1e-12, m=3.0, Y=1.0)
    print("  Paris-law life (cycles): ", N_paris)

    # ------------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------------
    print("\n[7] Beam cross-section optimization")
    res = optimize_beam_section(L=1.0, P=500.0, E=200e9, Sy=250e6,
                                rho=7850.0, deflection_limit=1.0 / 500.0,
                                safety=1.5)
    print("  optimum width  b (m): ", res.x[0])
    print("  optimum height h (m): ", res.x[1])
    print("  minimum mass (kg):    ", res.fun)
    print("  solver success:       ", res.success)

    # ------------------------------------------------------------------
    # Rotor critical speeds
    # ------------------------------------------------------------------
    print("\n[8] Rotor critical speeds")
    speeds = rotor_critical_speeds(L=1.0, D=0.05, E=200e9, rho=7850.0,
                                   disks=[(0.5, 10.0, 0.02)], n_elems=20)
    print("  first critical speeds (Hz): ", speeds[:5])

    # ------------------------------------------------------------------
    # Hertz contact
    # ------------------------------------------------------------------
    print("\n[9] Hertzian contact")
    a, p0, delta = hertz_sphere_flat(F=1000.0, R=0.01,
                                     E1=200e9, nu1=0.3,
                                     E2=200e9, nu2=0.3)
    print("  sphere-on-flat contact radius (m): ", a)
    print("  peak pressure (Pa):                ", p0)
    print("  elastic approach (m):              ", delta)

    # ------------------------------------------------------------------
    # Failure theory
    # ------------------------------------------------------------------
    print("\n[10] Failure-theory factor of safety")
    fos_vm = factor_of_safety_ductile(100e6, 50e6, 0.0, 250e6,
                                      theory="von_mises")
    fos_tr = factor_of_safety_ductile(100e6, 50e6, 0.0, 250e6,
                                      theory="tresca")
    print("  von Mises factor of safety: ", fos_vm)
    print("  Tresca factor of safety:    ", fos_tr)

    # ------------------------------------------------------------------
    # Plate bending
    # ------------------------------------------------------------------
    print("\n[11] Thin-plate bending")
    w_center = plate_center_deflection_uniform(a=1.0, b=0.5,
                                               E=200e9, nu=0.3, t=0.01,
                                               q0=1000.0, n_terms=51)
    print("  simply-supported plate center deflection (m): ", w_center)

    print("\n" + "=" * 78)
    print("Demonstration complete.")
    print("=" * 78)


if __name__ == "__main__":
    main()