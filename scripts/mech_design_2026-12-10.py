#!/usr/bin/env python3
"""
Mechanical Engineering Analysis Toolkit
=======================================

A standalone production-oriented module covering:

* Finite Element Analysis
  - 1D bar elements
  - 2D truss elements and structures
  - Euler-Bernoulli beam elements and structures
  - 4-node quadrilateral plate elements (Q4)
* Stress and strain transformations
  - Mohr's circle quantities
  - Principal stresses and strains
  - von Mises and Tresca equivalent stresses
* Mechanical vibrations
  - SDOF analytical and numerical response
  - MDOF modal analysis
  - Rayleigh damping
  - State-space matrices and MDOF time integration
* Fatigue and fracture mechanics
  - Basquin S-N curves
  - Marin endurance-limit factors
  - Goodman, Gerber and Soderberg criteria
  - Miner cumulative damage
  - Paris' law crack growth and critical crack size
* Structural optimization
  - Minimum-weight rectangular beam section
  - SLSQP local optimization and differential-evolution global search
* Rotordynamics, Hertz contact mechanics and failure assessment

Units are SI unless a function explicitly states otherwise.
Fatigue and fracture functions use MPa, MPa*sqrt(m), metres and cycles,
which is the conventional unit system for Paris-law data.

Run directly with:

    python mechanical_engineering_toolkit.py

The demonstration writes ``mechanical_engineering_analysis.png`` when
matplotlib plotting is available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh
from scipy.optimize import NonlinearConstraint, differential_evolution, minimize


# ---------------------------------------------------------------------------
# Material data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Material:
    """Engineering material properties used by the examples."""

    name: str
    E_Pa: float
    nu: float
    yield_strength_Pa: float
    ultimate_strength_Pa: float
    density_kg_per_m3: float
    sigma_f_prime_MPa: float = 1100.0
    basquin_b: float = -0.09
    paris_C: float = 1.0e-11
    paris_m: float = 3.0
    fracture_toughness_MPa_sqrtm: float = 80.0


STEEL_1045 = Material(
    name="AISI 1045 steel",
    E_Pa=200.0e9,
    nu=0.30,
    yield_strength_Pa=310.0e6,
    ultimate_strength_Pa=565.0e6,
    density_kg_per_m3=7850.0,
    sigma_f_prime_MPa=1100.0,
    basquin_b=-0.09,
    paris_C=1.0e-11,
    paris_m=3.0,
    fracture_toughness_MPa_sqrtm=80.0,
)

ALUMINUM_6061_T6 = Material(
    name="Aluminum 6061-T6",
    E_Pa=68.9e9,
    nu=0.33,
    yield_strength_Pa=276.0e6,
    ultimate_strength_Pa=310.0e6,
    density_kg_per_m3=2700.0,
    sigma_f_prime_MPa=700.0,
    basquin_b=-0.11,
    paris_C=5.0e-11,
    paris_m=3.0,
    fracture_toughness_MPa_sqrtm=29.0,
)

TITANIUM_TI6AL4V = Material(
    name="Titanium Ti-6Al-4V",
    E_Pa=113.8e9,
    nu=0.34,
    yield_strength_Pa=880.0e6,
    ultimate_strength_Pa=950.0e6,
    density_kg_per_m3=4430.0,
    sigma_f_prime_MPa=1800.0,
    basquin_b=-0.07,
    paris_C=2.0e-12,
    paris_m=3.2,
    fracture_toughness_MPa_sqrtm=55.0,
)


# ---------------------------------------------------------------------------
# General linear-system helper
# ---------------------------------------------------------------------------

def solve_constrained(K: np.ndarray, F: np.ndarray, fixed_dofs: Sequence[int]):
    """
    Solve ``K u = F`` after eliminating prescribed zero-displacement DOFs.

    Returns
    -------
    displacements, reactions
        ``reactions = K u - F``.
    """
    K = np.asarray(K, dtype=float)
    F = np.asarray(F, dtype=float).reshape(-1)

    if K.shape[0] != K.shape[1] or K.shape[0] != F.size:
        raise ValueError("K must be square and have the same size as F.")

    n_dof = F.size
    fixed = np.array(sorted({int(i) for i in fixed_dofs}), dtype=int)
    if fixed.size and (np.min(fixed) < 0 or np.max(fixed) >= n_dof):
        raise IndexError("A fixed degree of freedom is outside the system size.")

    free = np.setdiff1d(np.arange(n_dof), fixed)
    u = np.zeros(n_dof, dtype=float)

    if free.size:
        K_ff = K[np.ix_(free, free)]
        try:
            u[free] = np.linalg.solve(K_ff, F[free])
        except np.linalg.LinAlgError:
            u[free] = np.linalg.lstsq(K_ff, F[free], rcond=None)[0]

    reactions = K @ u - F
    return u, reactions


def _support_flags(flags) -> Tuple[bool, bool]:
    """Convert scalar or pair support specifications to an (x, y) pair."""
    if isinstance(flags, (bool, np.bool_)):
        return bool(flags), bool(flags)
    values = tuple(flags)
    if len(values) == 0:
        return False, False
    if len(values) == 1:
        return bool(values[0]), False
    return bool(values[0]), bool(values[1])


# ---------------------------------------------------------------------------
# Finite Element Analysis
# ---------------------------------------------------------------------------

def bar_element_stiffness(E_Pa: float, A_m2: float, L_m: float) -> np.ndarray:
    """Stiffness matrix of a 1D axial bar element."""
    if E_Pa <= 0 or A_m2 <= 0 or L_m <= 0:
        raise ValueError("E, A and L must be positive.")
    return (E_Pa * A_m2 / L_m) * np.array([[1.0, -1.0], [-1.0, 1.0]])


def truss_element_stiffness(
    E_Pa: float, A_m2: float, L_m: float, theta_rad: float
) -> np.ndarray:
    """Global stiffness matrix of a 2D truss element inclined at theta."""
    if E_Pa <= 0 or A_m2 <= 0 or L_m <= 0:
        raise ValueError("E, A and L must be positive.")
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    factor = E_Pa * A_m2 / L_m
    return factor * np.array(
        [
            [c * c, c * s, -c * c, -c * s],
            [c * s, s * s, -c * s, -s * s],
            [-c * c, -c * s, c * c, c * s],
            [-c * s, -s * s, c * s, s * s],
        ],
        dtype=float,
    )


@dataclass
class TrussResult:
    displacements_m: np.ndarray
    reactions_N: np.ndarray
    element_forces_N: np.ndarray
    element_stresses_Pa: np.ndarray
    element_lengths_m: np.ndarray


def solve_truss_structure(
    nodes: Sequence[Sequence[float]],
    elements: Sequence[Tuple[int, int]],
    E_Pa: float,
    areas_m2,
    supports: Dict[int, object],
    loads: Dict[int, Sequence[float]],
) -> TrussResult:
    """
    Assemble and solve a statically determinate or indeterminate 2D truss.

    Parameters
    ----------
    nodes
        Coordinates in metres, shape ``(n_nodes, 2)``.
    elements
        Connectivity pairs ``(i, j)`` using zero-based node indices.
    areas_m2
        Scalar area or one area per element.
    supports
        Mapping ``node -> (fix_x, fix_y)``.
    loads
        Mapping ``node -> (Fx, Fy)`` in newtons.
    """
    nodes_arr = np.asarray(nodes, dtype=float)
    if nodes_arr.ndim != 2 or nodes_arr.shape[1] != 2:
        raise ValueError("nodes must have shape (n_nodes, 2).")

    n_nodes = nodes_arr.shape[0]
    n_elements = len(elements)
    if np.isscalar(areas_m2):
        areas = np.full(n_elements, float(areas_m2))
    else:
        areas = np.asarray(areas_m2, dtype=float).reshape(-1)
    if areas.size != n_elements:
        raise ValueError("areas_m2 must be scalar or contain one value per element.")

    K = np.zeros((2 * n_nodes, 2 * n_nodes), dtype=float)
    lengths = np.zeros(n_elements, dtype=float)

    for e_idx, (i, j) in enumerate(elements):
        i = int(i)
        j = int(j)
        if not (0 <= i < n_nodes and 0 <= j < n_nodes):
            raise IndexError("Element connectivity contains an invalid node index.")
        delta = nodes_arr[j] - nodes_arr[i]
        length = float(np.hypot(delta[0], delta[1]))
        if length <= 0:
            raise ValueError("Truss elements must have positive length.")
        theta = math.atan2(delta[1], delta[0])
        lengths[e_idx] = length
        ke = truss_element_stiffness(E_Pa, float(areas[e_idx]), length, theta)
        dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        K[np.ix_(dofs, dofs)] += ke

    F = np.zeros(2 * n_nodes, dtype=float)
    for node, force in loads.items():
        node = int(node)
        values = np.asarray(force, dtype=float).reshape(-1)
        if values.size > 0:
            F[2 * node] += float(values[0])
        if values.size > 1:
            F[2 * node + 1] += float(values[1])

    fixed: List[int] = []
    for node, flags in supports.items():
        node = int(node)
        fix_x, fix_y = _support_flags(flags)
        if fix_x:
            fixed.append(2 * node)
        if fix_y:
            fixed.append(2 * node + 1)

    u, reactions = solve_constrained(K, F, fixed)

    forces = np.zeros(n_elements, dtype=float)
    stresses = np.zeros(n_elements, dtype=float)
    displacements = u.reshape(n_nodes, 2)

    for e_idx, (i, j) in enumerate(elements):
        delta = nodes_arr[int(j)] - nodes_arr[int(i)]
        direction = delta / lengths[e_idx]
        elongation = float(direction @ (displacements[int(j)] - displacements[int(i)]))
        forces[e_idx] = E_Pa * areas[e_idx] / lengths[e_idx] * elongation
        stresses[e_idx] = forces[e_idx] / areas[e_idx]

    return TrussResult(
        displacements_m=displacements,
        reactions_N=reactions.reshape(n_nodes, 2),
        element_forces_N=forces,
        element_stresses_Pa=stresses,
        element_lengths_m=lengths,
    )


def beam_element_stiffness(E_Pa: float, I_m4: float, L_m: float) -> np.ndarray:
    """Euler-Bernoulli beam element stiffness matrix in (w, theta) DOFs."""
    if E_Pa <= 0 or I_m4 <= 0 or L_m <= 0:
        raise ValueError("E, I and L must be positive.")
    L = float(L_m)
    return (E_Pa * I_m4 / L**3) * np.array(
        [
            [12.0, 6.0 * L, -12.0, 6.0 * L],
            [6.0 * L, 4.0 * L * L, -6.0 * L, 2.0 * L * L],
            [-12.0, -6.0 * L, 12.0, -6.0 * L],
            [6.0 * L, 2.0 * L * L, -6.0 * L, 4.0 * L * L],
        ],
        dtype=float,
    )


@dataclass
class BeamResult:
    x_coordinates_m: np.ndarray
    displacements_m: np.ndarray  # columns: transverse displacement, rotation
    reactions: np.ndarray
    element_length_m: float


def solve_euler_bernoulli_beam(
    L_m: float,
    n_elements: int,
    E_Pa: float,
    I_m4: float,
    supports: Dict[int, object],
    point_loads: Dict[int, Sequence[float]],
) -> BeamResult:
    """
    Solve a beam of total length ``L_m`` using equal Euler-Bernoulli elements.

    supports[node] = (fix_transverse_displacement, fix_rotation)
    point_loads[node] = (transverse_force_N, moment_N_m)
    """
    if L_m <= 0 or n_elements < 1:
        raise ValueError("L_m must be positive and n_elements must be at least 1.")

    n_nodes = n_elements + 1
    Le = L_m / n_elements
    ke = beam_element_stiffness(E_Pa, I_m4, Le)
    K = np.zeros((2 * n_nodes, 2 * n_nodes), dtype=float)

    for e_idx in range(n_elements):
        dofs = [2 * e_idx, 2 * e_idx + 1, 2 * (e_idx + 1), 2 * (e_idx + 1) + 1]
        K[np.ix_(dofs, dofs)] += ke

    F = np.zeros(2 * n_nodes, dtype=float)
    for node, load in point_loads.items():
        node = int(node)
        if not (0 <= node < n_nodes):
            raise IndexError("Point load node index is out of range.")
        values = np.asarray(load, dtype=float).reshape(-1)
        if values.size > 0:
            F[2 * node] += float(values[0])
        if values.size > 1:
            F[2 * node + 1] += float(values[1])

    fixed: List[int] = []
    for node, flags in supports.items():
        node = int(node)
        fix_w, fix_theta = _support_flags(flags)
        if fix_w:
            fixed.append(2 * node)
        if fix_theta:
            fixed.append(2 * node + 1)

    u, reactions = solve_constrained(K, F, fixed)
    return BeamResult(
        x_coordinates_m=np.linspace(0.0, L_m, n_nodes),
        displacements_m=u.reshape(n_nodes, 2),
        reactions=reactions.reshape(n_nodes, 2),
        element_length_m=Le,
    )


def q4_element_stiffness(
    coords_m: Sequence[Sequence[float]],
    E_Pa: float,
    nu: float,
    thickness_m: float,
    plane_stress: bool = True,
) -> np.ndarray:
    """
    Stiffness matrix of a 4-node quadrilateral plate element.

    Node order must be counter-clockwise:
    (-1,-1), (1,-1), (1,1), (-1,1) in natural coordinates.
    A 2x2 Gauss rule is used.
    """
    coords = np.asarray(coords_m, dtype=float)
    if coords.shape != (4, 2):
        raise ValueError("coords_m must have shape (4, 2).")
    if E_Pa <= 0 or thickness_m <= 0:
        raise ValueError("E and thickness must be positive.")
    if not (-1.0 < nu < 0.5):
        raise ValueError("Poisson's ratio must satisfy -1 < nu < 0.5.")

    if plane_stress:
        D = (E_Pa / (1.0 - nu**2)) * np.array(
            [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]]
        )
    else:
        factor = E_Pa / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = factor * np.array(
            [
                [1.0 - nu, nu, 0.0],
                [nu, 1.0 - nu, 0.0],
                [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0],
            ]
        )

    Ke = np.zeros((8, 8), dtype=float)
    gauss = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)])

    for xi in gauss:
        for eta in gauss:
            dN_dxi = 0.25 * np.array(
                [-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)]
            )
            dN_deta = 0.25 * np.array(
                [-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)]
            )

            # Jacobian of the isoparametric mapping x(xi, eta).
            J = np.array(
                [
                    [coords[:, 0] @ dN_dxi, coords[:, 0] @ dN_deta],
                    [coords[:, 1] @ dN_dxi, coords[:, 1] @ dN_deta],
                ]
            )
            detJ = float(np.linalg.det(J))
            if detJ <= 0:
                raise ValueError("Q4 element orientation is invalid or det(J) <= 0.")

            dN_dnatural = np.vstack([dN_dxi, dN_deta])
            dN_dxy = np.linalg.inv(J) @ dN_dnatural

            B = np.zeros((3, 8), dtype=float)
            for i in range(4):
                B[0, 2 * i] = dN_dxy[0, i]
                B[1, 2 * i + 1] = dN_dxy[1, i]
                B[2, 2 * i] = dN_dxy[1, i]
                B[2, 2 * i + 1] = dN_dxy[0, i]

            Ke += (B.T @ D @ B) * detJ * thickness_m

    return 0.5 * (Ke + Ke.T)


# ---------------------------------------------------------------------------
# Stress and strain transformations
# ---------------------------------------------------------------------------

def stress_transform(sx, sy, txy, theta_deg):
    """
    Transform plane stress to axes rotated by theta_deg degrees.

    Positive theta is counter-clockwise. Scalar or array input is accepted.
    Returns ``(sigma_x_prime, sigma_y_prime, tau_x_prime_y_prime)``.
    """
    theta = np.deg2rad(theta_deg)
    cos2 = np.cos(2.0 * theta)
    sin2 = np.sin(2.0 * theta)
    average = 0.5 * (sx + sy)
    difference = 0.5 * (sx - sy)

    sx_p = average + difference * cos2 + txy * sin2
    sy_p = average - difference * cos2 - txy * sin2
    txy_p = -difference * sin2 + txy * cos2
    return sx_p, sy_p, txy_p


def principal_stresses_plane(sx: float, sy: float, txy: float) -> Tuple[float, float]:
    """Return in-plane principal stresses ordered sigma1 >= sigma2."""
    centre = 0.5 * (sx + sy)
    radius = math.sqrt((0.5 * (sx - sy)) ** 2 + txy**2)
    return centre + radius, centre - radius


def von_mises_plane_stress(sx: float, sy: float, txy: float) -> float:
    """von Mises equivalent stress for plane stress."""
    value = sx**2 - sx * sy + sy**2 + 3.0 * txy**2
    return math.sqrt(max(0.0, value))


def von_mises_from_principals(s1: float, s2: float, s3: float) -> float:
    """von Mises equivalent stress from three principal stresses."""
    value = 0.5 * (
        (s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2
    )
    return math.sqrt(max(0.0, value))


def tresca_equivalent_from_principals(s1: float, s2: float, s3: float) -> float:
    """Tresca equivalent stress: maximum principal-stress difference."""
    values = (float(s1), float(s2), float(s3))
    return max(values) - min(values)


@dataclass
class PlaneStress:
    """Plane-stress state (sigma_x, sigma_y, tau_xy)."""

    sx: float
    sy: float
    txy: float

    def mohr_centre_radius(self) -> Tuple[float, float]:
        centre = 0.5 * (self.sx + self.sy)
        radius = math.sqrt((0.5 * (self.sx - self.sy)) ** 2 + self.txy**2)
        return centre, radius

    def principal_stresses(self) -> Tuple[float, float]:
        return principal_stresses_plane(self.sx, self.sy, self.txy)

    def principal_angle_deg(self) -> float:
        """Counter-clockwise angle to the sigma1 plane, in degrees."""
        return 0.5 * math.degrees(math.atan2(2.0 * self.txy, self.sx - self.sy))

    def transformed(self, theta_deg):
        return stress_transform(self.sx, self.sy, self.txy, theta_deg)

    def von_mises(self) -> float:
        return von_mises_plane_stress(self.sx, self.sy, self.txy)

    def tresca_equivalent(self) -> float:
        s1, s2 = self.principal_stresses()
        return tresca_equivalent_from_principals(s1, s2, 0.0)

    def max_inplane_shear(self) -> float:
        _, radius = self.mohr_centre_radius()
        return radius

    def principal_strains(self, E, nu: float) -> Tuple[float, float]:
        """
        Principal strains for plane stress.

        E and the stresses must use consistent units.
        """
        s1, s2 = self.principal_stresses()
        e1 = (s1 - nu * s2) / E
        e2 = (s2 - nu * s1) / E
        return e1, e2


def principal_strains_plane(sx, sy, txy, E, nu: float) -> Tuple[float, float]:
    """Standalone helper for principal strains under plane stress."""
    return PlaneStress(float(sx), float(sy), float(txy)).principal_strains(E, nu)


def principal_stresses_3d(sigma_tensor) -> np.ndarray:
    """Principal stresses of a symmetric 3x3 stress tensor, descending."""
    sigma = np.asarray(sigma_tensor, dtype=float)
    if sigma.shape != (3, 3):
        raise ValueError("sigma_tensor must have shape (3, 3).")
    sigma = 0.5 * (sigma + sigma.T)
    values = np.linalg.eigvalsh(sigma)
    return np.sort(values)[::-1]


# ---------------------------------------------------------------------------
# Mechanical vibrations
# ---------------------------------------------------------------------------

@dataclass
class SDOFSystem:
    """Single-degree-of-freedom mass-spring-damper system."""

    m_kg: float
    k_N_per_m: float
    c_Ns_per_m: float = 0.0
    force_amplitude_N: float = 0.0
    force_frequency_rad_per_s: float = 0.0
    initial_displacement_m: float = 0.0
    initial_velocity_m_per_s: float = 0.0

    def __post_init__(self):
        if self.m_kg <= 0 or self.k_N_per_m <= 0:
            raise ValueError("Mass and stiffness must be positive.")
        if self.c_Ns_per_m < 0:
            raise ValueError("Damping coefficient cannot be negative.")

    @property
    def wn(self) -> float:
        return math.sqrt(self.k_N_per_m / self.m_kg)

    @property
    def natural_frequency_rad_per_s(self) -> float:
        return self.wn

    @property
    def natural_frequency_hz(self) -> float:
        return self.wn / (2.0 * math.pi)

    @property
    def critical_damping_Ns_per_m(self) -> float:
        return 2.0 * math.sqrt(self.k_N_per_m * self.m_kg)

    @property
    def zeta(self) -> float:
        return self.c_Ns_per_m / self.critical_damping_Ns_per_m

    @property
    def damping_ratio(self) -> float:
        return self.zeta

    @property
    def wd(self) -> float:
        """Damped natural frequency; zero for critical/overdamped systems."""
        if self.zeta >= 1.0:
            return 0.0
        return self.wn * math.sqrt(1.0 - self.zeta**2)

    def dynamic_magnification(self, omega_rad_per_s: Optional[float] = None) -> float:
        """Steady-state displacement magnification for harmonic force input."""
        omega = self.force_frequency_rad_per_s if omega_rad_per_s is None else omega_rad_per_s
        r = omega / self.wn
        denominator = math.sqrt((1.0 - r**2) ** 2 + (2.0 * self.zeta * r) ** 2)
        return math.inf if denominator == 0 else 1.0 / denominator

    def transmissibility(self, omega_rad_per_s: float) -> float:
        """Force transmissibility for a harmonically forced SDOF system."""
        r = omega_rad_per_s / self.wn
        denominator = math.sqrt((1.0 - r**2) ** 2 + (2.0 * self.zeta * r) ** 2)
        numerator = math.sqrt(1.0 + (2.0 * self.zeta * r) ** 2)
        return math.inf if denominator == 0 else numerator / denominator

    def steady_state_amplitude(self, omega_rad_per_s: Optional[float] = None) -> float:
        omega = self.force_frequency_rad_per_s if omega_rad_per_s is None else omega_rad_per_s
        denominator = math.sqrt(
            (self.k_N_per_m - self.m_kg * omega**2) ** 2
            + (self.c_Ns_per_m * omega) ** 2
        )
        return math.inf if denominator == 0 else abs(self.force_amplitude_N) / denominator

    def frequency_response(self, omega_array):
        """
        Complex frequency response H(omega) = X/F.

        Returns ``(H, amplitude, phase_deg)``.
        """
        omega = np.asarray(omega_array, dtype=float)
        H = 1.0 / (
            self.k_N_per_m
            - self.m_kg * omega**2
            + 1j * self.c_Ns_per_m * omega
        )
        return H, np.abs(H), np.degrees(np.angle(H))

    def free_response_analytical(self, t_array) -> np.ndarray:
        """Exact free-decay displacement for under-, critically and overdamped cases."""
        t = np.asarray(t_array, dtype=float)
        x0 = float(self.initial_displacement_m)
        v0 = float(self.initial_velocity_m_per_s)
        wn = self.wn
        zeta = self.zeta

        if zeta < 1.0 - 1e-12:
            wd = self.wd
            return np.exp(-zeta * wn * t) * (
                x0 * np.cos(wd * t)
                + ((v0 + zeta * wn * x0) / wd) * np.sin(wd * t)
            )
        if abs(zeta - 1.0) <= 1e-8:
            return (x0 + (v0 + wn * x0) * t) * np.exp(-wn * t)

        root = math.sqrt(max(0.0, zeta**2 - 1.0))
        r1 = -wn * (zeta - root)
        r2 = -wn * (zeta + root)
        if abs(r1 - r2) < 1e-14:
            return (x0 + (v0 + wn * x0) * t) * np.exp(-wn * t)
        a = (v0 - r2 * x0) / (r1 - r2)
        b = x0 - a
        return a * np.exp(r1 * t) + b * np.exp(r2 * t)

    def response_numerical(
        self,
        t_eval=None,
        t_span: Optional[Tuple[float, float]] = None,
        force_function: Optional[Callable[[float], float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Numerically integrate forced or free SDOF response.

        If no force function is supplied, a harmonic force defined by
        ``force_amplitude_N`` and ``force_frequency_rad_per_s`` is used when
        the prescribed force amplitude is non-zero.
        """
        if t_eval is None:
            if t_span is None:
                t_span = (0.0, 10.0)
            t_eval_arr = np.linspace(float(t_span[0]), float(t_span[1]), 1001)
        else:
            t_eval_arr = np.asarray(t_eval, dtype=float).reshape(-1)
            if t_span is None:
                t_span = (float(t_eval_arr[0]), float(t_eval_arr[-1]))

        if t_eval_arr.size < 2:
            raise ValueError("t_eval must contain at least two points.")
        span = float(t_span[1] - t_span[0])
        if span <= 0:
            raise ValueError("The time interval must be increasing.")

        def applied_force(t: float) -> float:
            if force_function is not None:
                return float(np.asarray(force_function(t), dtype=float).reshape(-1)[0])
            if self.force_amplitude_N != 0.0:
                return float(
                    self.force_amplitude_N
                    * math.cos(self.force_frequency_rad_per_s * t)
                )
            return 0.0

        def rhs(t, y):
            x, v = y
            acceleration = (
                applied_force(t) - self.c_Ns_per_m * v - self.k_N_per_m * x
            ) / self.m_kg
            return [v, acceleration]

        y0 = [self.initial_displacement_m, self.initial_velocity_m_per_s]
        solution = solve_ivp(
            rhs,
            (float(t_span[0]), float(t_span[1])),
            y0,
            t_eval=t_eval_arr,
            rtol=1e-9,
            atol=1e-12,
            max_step=span / 1000.0,
        )
        if not solution.success:
            raise RuntimeError(f"SDOF integration failed: {solution.message}")
        return solution.t, solution.y[0], solution.y[1]


@dataclass
class ModalResult:
    angular_frequencies_rad_per_s: np.ndarray
    frequencies_hz: np.ndarray
    periods_s: np.ndarray
    mode_shapes: np.ndarray  # eigenvectors stored as columns
    squared_angular_frequencies: np.ndarray


def modal_analysis(M: np.ndarray, K: np.ndarray) -> ModalResult:
    """
    Solve the generalized eigenproblem ``K phi = omega^2 M phi``.

    Mode shapes returned by ``scipy.linalg.eigh`` are mass-normalized.
    """
    M_arr = np.asarray(M, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    if M_arr.shape != K_arr.shape or M_arr.shape[0] != M_arr.shape[1]:
        raise ValueError("M and K must be square matrices of equal size.")

    M_sym = 0.5 * (M_arr + M_arr.T)
    K_sym = 0.5 * (K_arr + K_arr.T)

    squared_freqs, modes = eigh(K_sym, M_sym)
    order = np.argsort(squared_freqs)
    squared_freqs = squared_freqs[order]
    modes = modes[:, order]

    scale = max(1.0, float(np.max(np.abs(squared_freqs))) if squared_freqs.size else 1.0)
    if np.min(squared_freqs) < -1e-6 * scale:
        raise ValueError("Negative eigenvalue found; K may not be positive definite.")

    wn = np.sqrt(np.clip(squared_freqs, 0.0, None))
    freqs = wn / (2.0 * math.pi)
    periods = np.where(wn > 0, 2.0 * math.pi / np.where(wn == 0, np.nan, wn), np.inf)

    return ModalResult(
        angular_frequencies_rad_per_s=wn,
        frequencies_hz=freqs,
        periods_s=periods,
        mode_shapes=modes,
        squared_angular_frequencies=squared_freqs,
    )


def rayleigh_damping_matrix(alpha: float, beta: float, M: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Rayleigh damping matrix C = alpha*M + beta*K."""
    return float(alpha) * np.asarray(M, dtype=float) + float(beta) * np.asarray(K, dtype=float)


def modal_damping_ratios(wn_array, alpha: float, beta: float) -> np.ndarray:
    """Modal damping ratios resulting from Rayleigh coefficients alpha, beta."""
    wn = np.asarray(wn_array, dtype=float)
    return alpha / (2.0 * wn) + beta * wn / 2.0


def state_space_matrices(M: np.ndarray, K: np.ndarray, C: np.ndarray):
    """
    First-order state-space matrices for M x'' + C x' + K x = F.

    With state ``z = [x; x']``:

        z' = A z + B F
        A = [[0, I], [-M^-1 K, -M^-1 C]]
        B = [[0], [M^-1]]
    """
    M_arr = np.asarray(M, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    C_arr = np.asarray(C, dtype=float)
    n = M_arr.shape[0]
    M_inv = np.linalg.inv(M_arr)
    A = np.block(
        [
            [np.zeros((n, n)), np.eye(n)],
            [-M_inv @ K_arr, -M_inv @ C_arr],
        ]
    )
    B = np.vstack([np.zeros((n, n)), M_inv])
    return A, B


def mdof_response(
    M: np.ndarray,
    K: np.ndarray,
    C: np.ndarray,
    x0: Sequence[float],
    v0: Sequence[float],
    t_eval,
    force_function: Optional[Callable[[float], Union[float, Sequence[float]]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate an MDOF system.

    Returns ``(t, displacements, velocities)`` where displacement and
    velocity arrays have shape ``(len(t), n_dof)``.
    """
    M_arr = np.asarray(M, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    C_arr = np.asarray(C, dtype=float)
    n = M_arr.shape[0]
    if M_arr.shape != (n, n) or K_arr.shape != (n, n) or C_arr.shape != (n, n):
        raise ValueError("M, K and C must be square matrices of equal size.")

    x0_arr = np.asarray(x0, dtype=float).reshape(-1)
    v0_arr = np.asarray(v0, dtype=float).reshape(-1)
    if x0_arr.size != n or v0_arr.size != n:
        raise ValueError("Initial displacement and velocity sizes must match M.")

    t_arr = np.asarray(t_eval, dtype=float).reshape(-1)
    if t_arr.size < 2 or np.any(np.diff(t_arr) <= 0):
        raise ValueError("t_eval must be strictly increasing with at least two points.")

    M_inv = np.linalg.inv(M_arr)
    span = float(t_arr[-1] - t_arr[0])

    def rhs(t, y):
        x = y[:n]
        v = y[n:]
        if force_function is None:
            F = np.zeros(n)
        else:
            F = np.asarray(force_function(t), dtype=float).reshape(-1)
            if F.size == 1:
                F = np.full(n, float(F[0]))
            elif F.size != n:
                raise ValueError("force_function must return a scalar or n-vector.")
        acceleration = M_inv @ (F - C_arr @ v - K_arr @ x)
        return np.concatenate([v, acceleration])

    y0 = np.concatenate([x0_arr, v0_arr])
    solution = solve_ivp(
        rhs,
        (float(t_arr[0]), float(t_arr[-1])),
        y0,
        t_eval=t_arr,
        rtol=1e-9,
        atol=1e-12,
        max_step=span / 1000.0,
    )
    if not solution.success:
        raise RuntimeError(f"MDOF integration failed: {solution.message}")

    displacements = solution.y[:n].T.copy()
    velocities = solution.y[n:].T.copy()
    return solution.t, displacements, velocities


# ---------------------------------------------------------------------------
# Fatigue and fracture mechanics
# ---------------------------------------------------------------------------

def basquin_life(sigma_a_MPa: float, sigma_f_prime_MPa: float, b: float) -> float:
    """
    Cycles to failure from Basquin's relation.

    sigma_a = sigma_f' (2 Nf)^b  =>  Nf = 0.5 (sigma_a/sigma_f')^(1/b)
    """
    if sigma_a_MPa <= 0:
        return math.inf
    if sigma_f_prime_MPa <= 0 or b >= 0:
        raise ValueError("sigma_f_prime must be positive and b must be negative.")
    return 0.5 * (float(sigma_a_MPa) / float(sigma_f_prime_MPa)) ** (1.0 / float(b))


def basquin_stress(N_cycles: float, sigma_f_prime_MPa: float, b: float) -> float:
    """Alternating stress amplitude corresponding to life N from Basquin's law."""
    if N_cycles <= 0:
        raise ValueError("N_cycles must be positive.")
    if sigma_f_prime_MPa <= 0 or b >= 0:
        raise ValueError("sigma_f_prime must be positive and b must be negative.")
    return float(sigma_f_prime_MPa) * (2.0 * float(N_cycles)) ** float(b)


def marin_endurance_limit(
    Sut_MPa: float,
    ka: float = 0.90,
    kb: float = 0.85,
    kc: float = 0.897,
    kd: float = 1.00,
    ke: float = 0.814,
    kf: float = 1.00,
) -> float:
    """
    Estimate a corrected endurance limit using Marin factors.

    For steels, S'e is taken as 0.5*Sut, capped at 700 MPa in this
    engineering approximation.
    """
    if Sut_MPa <= 0:
        raise ValueError("Ultimate tensile strength must be positive.")
    se_prime = 0.5 * Sut_MPa if Sut_MPa <= 1400.0 else 700.0
    return se_prime * ka * kb * kc * kd * ke * kf


def goodman_allowable_mean(sigma_a_MPa: float, Se_MPa: float, Sut_MPa: float) -> float:
    """Allowable mean stress from the Goodman diagram."""
    if sigma_a_MPa < 0 or Se_MPa <= 0 or Sut_MPa <= 0:
        raise ValueError("Invalid Goodman diagram input.")
    if sigma_a_MPa >= Se_MPa:
        return 0.0
    return Sut_MPa * (1.0 - sigma_a_MPa / Se_MPa)


def gerber_allowable_mean(sigma_a_MPa: float, Se_MPa: float, Sut_MPa: float) -> float:
    """Allowable mean stress from the Gerber parabola."""
    if sigma_a_MPa < 0 or Se_MPa <= 0 or Sut_MPa <= 0:
        raise ValueError("Invalid Gerber diagram input.")
    if sigma_a_MPa >= Se_MPa:
        return 0.0
    return Sut_MPa * math.sqrt(max(0.0, 1.0 - sigma_a_MPa / Se_MPa))


def soderberg_allowable_mean(
    sigma_a_MPa: float, Se_MPa: float, Sy_MPa: float
) -> float:
    """Allowable mean stress from the conservative Soderberg line."""
    if sigma_a_MPa < 0 or Se_MPa <= 0 or Sy_MPa <= 0:
        raise ValueError("Invalid Soderberg diagram input.")
    if sigma_a_MPa >= Se_MPa:
        return 0.0
    return Sy_MPa * (1.0 - sigma_a_MPa / Se_MPa)


def fatigue_safety_factor(
    sigma_a_MPa: float,
    sigma_m_MPa: float,
    Se_MPa: float,
    Sut_MPa: float,
    Sy_MPa: Optional[float] = None,
    theory: str = "goodman",
) -> float:
    """
    Fatigue safety factor for Goodman, Gerber or Soderberg loading.

    The applied alternating and mean stresses are both scaled by the
    returned factor n in the failure criterion.
    """
    if sigma_a_MPa < 0 or Se_MPa <= 0 or Sut_MPa <= 0:
        raise ValueError("Invalid fatigue safety-factor input.")
    theory_norm = theory.lower().strip()

    if theory_norm == "goodman":
        denominator = sigma_a_MPa / Se_MPa + sigma_m_MPa / Sut_MPa
        return math.inf if denominator <= 0 else 1.0 / denominator

    if theory_norm == "soderberg":
        if Sy_MPa is None or Sy_MPa <= 0:
            raise ValueError("Sy_MPa is required for the Soderberg criterion.")
        denominator = sigma_a_MPa / Se_MPa + sigma_m_MPa / Sy_MPa
        return math.inf if denominator <= 0 else 1.0 / denominator

    if theory_norm == "gerber":
        # (n*sa/Se) + (n*sm/Sut)^2 = 1; solve the resulting quadratic.
        a_coeff = (sigma_m_MPa / Sut_MPa) ** 2
        b_coeff = sigma_a_MPa / Se_MPa
        if a_coeff < 1e-30:
            return math.inf if b_coeff == 0 else 1.0 / b_coeff
        discriminant = b_coeff**2 + 4.0 * a_coeff
        return (-b_coeff + math.sqrt(discriminant)) / (2.0 * a_coeff)

    raise ValueError("theory must be 'goodman', 'gerber' or 'soderberg'.")


def miner_damage(
    load_blocks: Iterable[Tuple[float, float]],
    sigma_f_prime_MPa: float,
    basquin_b: float,
) -> float:
    """
    Miner cumulative damage sum(n_i/N_i).

    load_blocks contains ``(alternating_stress_MPa, applied_cycles)`` pairs.
    A value of 1.0 corresponds to the classical Miner failure prediction.
    """
    damage = 0.0
    for sigma_a, n_cycles in load_blocks:
        if n_cycles < 0:
            raise ValueError("Applied cycle counts cannot be negative.")
        if sigma_a <= 0 or n_cycles == 0:
            continue
        life = basquin_life(float(sigma_a), sigma_f_prime_MPa, basquin_b)
        damage += float(n_cycles) / life
    return float(damage)


def _geometry_factor(Y, a_m: float) -> float:
    """Evaluate a scalar or callable crack geometry factor."""
    return float(Y(a_m)) if callable(Y) else float(Y)


def stress_intensity_factor(
    delta_sigma_MPa: float,
    a_m: float,
    Y: Union[float, Callable[[float], float]] = 1.12,
) -> float:
    """Mode-I stress-intensity-factor range, Delta K = Y delta_sigma sqrt(pi a)."""
    if delta_sigma_MPa < 0 or a_m <= 0:
        raise ValueError("delta_sigma must be non-negative and crack length positive.")
    factor = _geometry_factor(Y, float(a_m))
    if factor <= 0:
        raise ValueError("Geometry factor Y must be positive.")
    return factor * float(delta_sigma_MPa) * math.sqrt(math.pi * float(a_m))


def paris_life_cycles(
    a_initial_m: float,
    a_final_m: float,
    delta_sigma_MPa: float,
    paris_C: float,
    paris_m: float,
    Y: Union[float, Callable[[float], float]] = 1.12,
) -> float:
    """
    Paris-law life by numerical integration:

        N = integral_{a_i}^{a_f} da / [C (Delta K(a))^m]

    Paris C must use units consistent with MPa*sqrt(m) and metres/cycle.
    """
    if a_initial_m <= 0 or a_final_m <= a_initial_m:
        raise ValueError("Require 0 < a_initial_m < a_final_m.")
    if delta_sigma_MPa <= 0 or paris_C <= 0 or paris_m <= 0:
        raise ValueError("delta_sigma, Paris C and Paris m must be positive.")

    def integrand(a: float) -> float:
        delta_K = stress_intensity_factor(delta_sigma_MPa, a, Y)
        return 1.0 / (float(paris_C) * delta_K ** float(paris_m))

    cycles, _error = quad(integrand, a_initial_m, a_final_m, epsrel=1e-9, limit=200)
    return float(cycles)


def paris_growth_curve(
    a_initial_m: float,
    a_final_m: float,
    delta_sigma_MPa: float,
    paris_C: float,
    paris_m: float,
    Y: Union[float, Callable[[float], float]] = 1.12,
    n_points: int = 301,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crack length versus cycles obtained by integrating Paris' law."""
    total_cycles = paris_life_cycles(
        a_initial_m, a_final_m, delta_sigma_MPa, paris_C, paris_m, Y
    )

    def rhs(_cycles, y):
        a = max(float(y[0]), 1e-15)
        delta_K = stress_intensity_factor(delta_sigma_MPa, a, Y)
        return [float(paris_C) * delta_K ** float(paris_m)]

    def crack_reached_final(_cycles, y):
        return float(y[0] - a_final_m)

    crack_reached_final.terminal = True
    crack_reached_final.direction = 1.0

    solution = solve_ivp(
        rhs,
        (0.0, total_cycles),
        [float(a_initial_m)],
        t_eval=np.linspace(0.0, total_cycles, int(n_points)),
        events=crack_reached_final,
        rtol=1e-8,
        atol=1e-13,
        max_step=total_cycles / 200.0 if total_cycles > 0 else np.inf,
    )
    if not solution.success:
        raise RuntimeError(f"Paris-law integration failed: {solution.message}")
    return solution.t, solution.y[0]


def critical_crack_size_m(
    K_IC_MPa_sqrtm: float,
    sigma_max_MPa: float,
    Y: Union[float, Callable[[float], float]] = 1.12,
) -> float:
    """Critical crack size a_c = (1/pi) [K_IC/(Y sigma_max)]^2."""
    if K_IC_MPa_sqrtm <= 0 or sigma_max_MPa <= 0:
        raise ValueError("Fracture toughness and stress must be positive.")
    Y_value = _geometry_factor(Y, 0.01) if callable(Y) else float(Y)
    if Y_value <= 0:
        raise ValueError("Geometry factor Y must be positive.")
    return (1.0 / math.pi) * (float(K_IC_MPa_sqrtm) / (Y_value * float(sigma_max_MPa))) ** 2


# ---------------------------------------------------------------------------
# Structural optimization of a simply supported rectangular beam
# ---------------------------------------------------------------------------

def rectangular_beam_response(
    b_m: float,
    h_m: float,
    L_m: float,
    P_N: float,
    E_Pa: float,
) -> Tuple[float, float, float, float]:
    """
    Centre-loaded simply supported rectangular beam response.

    Returns ``(max_stress_Pa, centre_deflection_m, I_m4, S_m3)`` using
    sigma_max = PL/(4S) and delta_max = PL^3/(48EI).
    """
    if b_m <= 0 or h_m <= 0 or L_m <= 0 or P_N < 0 or E_Pa <= 0:
        raise ValueError("Invalid rectangular-beam input.")
    I = b_m * h_m**3 / 12.0
    S = b_m * h_m**2 / 6.0
    stress = P_N * L_m / (4.0 * S)
    deflection = P_N * L_m**3 / (48.0 * E_Pa * I)
    return float(stress), float(deflection), float(I), float(S)


@dataclass
class BeamDesignResult:
    width_m: float
    height_m: float
    weight_kg: float
    max_stress_Pa: float
    max_deflection_m: float
    section_modulus_m3: float
    second_moment_m4: float
    success: bool
    message: str


def optimize_rectangular_beam(
    L_m: float,
    P_N: float,
    E_Pa: float,
    rho_kg_per_m3: float,
    sigma_allow_Pa: float,
    delta_allow_m: float,
    initial_b_m: float = 0.06,
    initial_h_m: float = 0.12,
    bounds_b_m: Tuple[float, float] = (0.01, 0.30),
    bounds_h_m: Tuple[float, float] = (0.02, 0.50),
    min_aspect_ratio: float = 1.0,
    max_aspect_ratio: float = 4.0,
) -> BeamDesignResult:
    """
    Minimize beam mass subject to bending-stress, deflection and
    section aspect-ratio constraints using SLSQP.
    """
    if rho_kg_per_m3 <= 0 or sigma_allow_Pa <= 0 or delta_allow_m <= 0:
        raise ValueError("Density and allowable limits must be positive.")
    if min_aspect_ratio <= 0 or max_aspect_ratio < min_aspect_ratio:
        raise ValueError("Invalid aspect-ratio limits.")

    x0 = np.array([float(initial_b_m), float(initial_h_m)], dtype=float)
    x0[0] = np.clip(x0[0], bounds_b_m[0] + 1e-9, bounds_b_m[1] - 1e-9)
    x0[1] = np.clip(x0[1], bounds_h_m[0] + 1e-9, bounds_h_m[1] - 1e-9)

    def objective(x):
        return rho_kg_per_m3 * L_m * x[0] * x[1]

    def stress_slack(x):
        stress, _, _, _ = rectangular_beam_response(x[0], x[1], L_m, P_N, E_Pa)
        return sigma_allow_Pa - stress

    def deflection_slack(x):
        _, deflection, _, _ = rectangular_beam_response(x[0], x[1], L_m, P_N, E_Pa)
        return delta_allow_m - deflection

    def min_aspect_slack(x):
        return x[1] - min_aspect_ratio * x[0]

    def max_aspect_slack(x):
        return max_aspect_ratio * x[0] - x[1]

    constraints = [
        {"type": "ineq", "fun": stress_slack},
        {"type": "ineq", "fun": deflection_slack},
        {"type": "ineq", "fun": min_aspect_slack},
        {"type": "ineq", "fun": max_aspect_slack},
    ]

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[bounds_b_m, bounds_h_m],
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )

    b_opt, h_opt = [float(v) for v in result.x]
    stress, deflection, I, S = rectangular_beam_response(
        b_opt, h_opt, L_m, P_N, E_Pa
    )
    return BeamDesignResult(
        width_m=b_opt,
        height_m=h_opt,
        weight_kg=float(rho_kg_per_m3 * L_m * b_opt * h_opt),
        max_stress_Pa=stress,
        max_deflection_m=deflection,
        section_modulus_m3=S,
        second_moment_m4=I,
        success=bool(result.success),
        message=str(result.message),
    )


def optimize_rectangular_beam_global(
    L_m: float,
    P_N: float,
    E_Pa: float,
    rho_kg_per_m3: float,
    sigma_allow_Pa: float,
    delta_allow_m: float,
    bounds_b_m: Tuple[float, float] = (0.01, 0.30),
    bounds_h_m: Tuple[float, float] = (0.02, 0.50),
    min_aspect_ratio: float = 1.0,
    max_aspect_ratio: float = 4.0,
    seed: int = 42,
) -> BeamDesignResult:
    """
    Global beam-section search using differential evolution, followed by
    an SLSQP polish started from the differential-evolution solution.
    """
    def objective(x):
        return rho_kg_per_m3 * L_m * x[0] * x[1]

    def stress_slack(x):
        stress, _, _, _ = rectangular_beam_response(x[0], x[1], L_m, P_N, E_Pa)
        return sigma_allow_Pa - stress

    def deflection_slack(x):
        _, deflection, _, _ = rectangular_beam_response(x[0], x[1], L_m, P_N, E_Pa)
        return delta_allow_m - deflection

    constraints = (
        NonlinearConstraint(stress_slack, 0.0, np.inf),
        NonlinearConstraint(deflection_slack, 0.0, np.inf),
        NonlinearConstraint(lambda x: x[1] - min_aspect_ratio * x[0], 0.0, np.inf),
        NonlinearConstraint(lambda x: max_aspect_ratio * x[0] - x[1], 0.0, np.inf),
    )

    de_result = differential_evolution(
        objective,
        bounds=[bounds_b_m, bounds_h_m],
        constraints=constraints,
        seed=seed,
        maxiter=250,
        popsize=18,
        tol=1e-7,
        polish=False,
        updating="deferred",
    )

    return optimize_rectangular_beam(
        L_m=L_m,
        P_N=P_N,
        E_Pa=E_Pa,
        rho_kg_per_m3=rho_kg_per_m3,
        sigma_allow_Pa=sigma_allow_Pa,
        delta_allow_m=delta_allow_m,
        initial_b_m=float(de_result.x[0]),
        initial_h_m=float(de_result.x[1]),
        bounds_b_m=bounds_b_m,
        bounds_h_m=bounds_h_m,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
    )


# ---------------------------------------------------------------------------
# Rotordynamics
# ---------------------------------------------------------------------------

def simply_supported_shaft_critical_speeds(
    E_Pa: float,
    I_m4: float,
    rho_kg_per_m3: float,
    A_m2: float,
    L_m: float,
    n_modes: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Undamped bending critical speeds of a simply supported uniform shaft.

    omega_n = (n*pi/L)^2 sqrt(EI/(rho*A))
    Returns angular frequencies (rad/s) and cyclic frequencies (Hz).
    """
    if min(E_Pa, I_m4, rho_kg_per_m3, A_m2, L_m) <= 0 or n_modes < 1:
        raise ValueError("Invalid shaft input.")
    modes = np.arange(1, int(n_modes) + 1, dtype=float)
    omega = (modes * math.pi / L_m) ** 2 * math.sqrt(E_Pa * I_m4 / (rho_kg_per_m3 * A_m2))
    return omega, omega / (2.0 * math.pi)


def jeffcott_amplitude(
    omega_rad_per_s,
    mass_kg: float,
    stiffness_N_per_m: float,
    damping_Ns_per_m: float,
    unbalance_kg_m: float,
):
    """
    Jeffcott-rotor radial amplitude under mass unbalance.

        X = m_e*e*omega^2 / sqrt((k-m*omega^2)^2+(c*omega)^2)
    """
    omega = np.asarray(omega_rad_per_s, dtype=float)
    denominator = np.sqrt(
        (stiffness_N_per_m - mass_kg * omega**2) ** 2
        + (damping_Ns_per_m * omega) ** 2
    )
    return unbalance_kg_m * omega**2 / denominator


def jeffcott_critical_info(
    mass_kg: float, stiffness_N_per_m: float, damping_Ns_per_m: float
) -> Dict[str, float]:
    """Undamped and approximate damped critical-speed information."""
    if mass_kg <= 0 or stiffness_N_per_m <= 0 or damping_Ns_per_m < 0:
        raise ValueError("Invalid Jeffcott-rotor input.")
    wn = math.sqrt(stiffness_N_per_m / mass_kg)
    zeta = damping_Ns_per_m / (2.0 * math.sqrt(stiffness_N_per_m * mass_kg))
    if zeta < 1.0 / math.sqrt(2.0):
        damped_peak = wn * math.sqrt(max(0.0, 1.0 - 2.0 * zeta**2))
    else:
        damped_peak = 0.0
    return {
        "undamped_critical_speed_rad_per_s": wn,
        "undamped_critical_speed_rpm": wn * 60.0 / (2.0 * math.pi),
        "damping_ratio": zeta,
        "approximate_damped_peak_rad_per_s": damped_peak,
        "approximate_damped_peak_rpm": damped_peak * 60.0 / (2.0 * math.pi),
    }


# ---------------------------------------------------------------------------
# Hertz contact mechanics
# ---------------------------------------------------------------------------

def equivalent_modulus(E1_Pa: float, nu1: float, E2_Pa: float, nu2: float) -> float:
    """Hertz equivalent elastic modulus 1/E*."""
    if E1_Pa <= 0 or E2_Pa <= 0:
        raise ValueError("Elastic moduli must be positive.")
    if not (-1.0 < nu1 < 0.5 and -1.0 < nu2 < 0.5):
        raise ValueError("Poisson's ratios must satisfy -1 < nu < 0.5.")
    return 1.0 / ((1.0 - nu1**2) / E1_Pa + (1.0 - nu2**2) / E2_Pa)


def _equivalent_radius(R1_m: float, R2_m: float) -> float:
    inverse = 0.0
    for radius in (R1_m, R2_m):
        if math.isinf(radius):
            continue
        if radius == 0:
            raise ValueError("Contact radii cannot be zero.")
        inverse += 1.0 / float(radius)
    if inverse <= 0:
        raise ValueError("Equivalent radius must be positive for convex contact.")
    return 1.0 / inverse


@dataclass
class HertzSphereResult:
    contact_radius_m: float
    approach_m: float
    max_pressure_Pa: float
    mean_pressure_Pa: float
    equivalent_modulus_Pa: float
    equivalent_radius_m: float


def hertz_sphere_contact(
    P_N: float,
    R1_m: float,
    R2_m: float,
    E1_Pa: float,
    nu1: float,
    E2_Pa: float,
    nu2: float,
) -> HertzSphereResult:
    """
    Hertz point contact between two elastic spheres.

    A negative radius represents a concave surface. ``math.inf`` may be
    used for a flat surface.
    """
    if P_N <= 0:
        raise ValueError("Contact load must be positive.")
    R_star = _equivalent_radius(R1_m, R2_m)
    E_star = equivalent_modulus(E1_Pa, nu1, E2_Pa, nu2)
    a = (3.0 * P_N * R_star / (4.0 * E_star)) ** (1.0 / 3.0)
    delta = a**2 / R_star
    p_max = 3.0 * P_N / (2.0 * math.pi * a**2)
    p_mean = P_N / (math.pi * a**2)
    return HertzSphereResult(
        contact_radius_m=float(a),
        approach_m=float(delta),
        max_pressure_Pa=float(p_max),
        mean_pressure_Pa=float(p_mean),
        equivalent_modulus_Pa=float(E_star),
        equivalent_radius_m=float(R_star),
    )


@dataclass
class HertzLineContactResult:
    half_width_m: float
    max_pressure_Pa: float
    equivalent_modulus_Pa: float
    equivalent_radius_m: float


def hertz_line_contact(
    force_per_length_N_per_m: float,
    R1_m: float,
    R2_m: float,
    E1_Pa: float,
    nu1: float,
    E2_Pa: float,
    nu2: float,
) -> HertzLineContactResult:
    """Hertz line contact for parallel cylinders (force per unit length)."""
    if force_per_length_N_per_m <= 0:
        raise ValueError("Force per unit length must be positive.")
    R_star = _equivalent_radius(R1_m, R2_m)
    E_star = equivalent_modulus(E1_Pa, nu1, E2_Pa, nu2)
    half_width = math.sqrt(
        4.0 * force_per_length_N_per_m * R_star / (math.pi * E_star)
    )
    p_max = 2.0 * force_per_length_N_per_m / (math.pi * half_width)
    return HertzLineContactResult(
        half_width_m=float(half_width),
        max_pressure_Pa=float(p_max),
        equivalent_modulus_Pa=float(E_star),
        equivalent_radius_m=float(R_star),
    )


# ---------------------------------------------------------------------------
# Failure theories
# ---------------------------------------------------------------------------

@dataclass
class FailureResult:
    principal_stresses: np.ndarray
    von_mises_equivalent_stress: float
    tresca_equivalent_stress: float
    maximum_shear_stress: float
    safety_factor_von_mises: float
    safety_factor_tresca: float
    governing_theory: str


def failure_assessment_from_tensor(sigma_tensor, yield_strength: float) -> FailureResult:
    """
    Assess a 3-D stress tensor against von Mises and Tresca yielding.

    Stress-tensor components and yield strength must use the same units.
    """
    if yield_strength <= 0:
        raise ValueError("Yield strength must be positive.")
    principals = principal_stresses_3d(sigma_tensor)
    s1, s2, s3 = [float(v) for v in principals]
    vm = von_mises_from_principals(s1, s2, s3)
    tresca = tresca_equivalent_from_principals(s1, s2, s3)
    return FailureResult(
        principal_stresses=principals,
        von_mises_equivalent_stress=float(vm),
        tresca_equivalent_stress=float(tresca),
        maximum_shear_stress=float(0.5 * tresca),
        safety_factor_von_mises=float(yield_strength / vm) if vm > 0 else math.inf,
        safety_factor_tresca=float(yield_strength / tresca) if tresca > 0 else math.inf,
        governing_theory="Tresca" if tresca >= vm else "von Mises",
    )


def coulomb_mohr_equivalent_stress(
    s1: float, s2: float, s3: float, Sut: float, Syc: float
) -> float:
    """
    Coulomb-Mohr equivalent tensile stress from ordered principal stresses.

    Sut and Syc are the ultimate tensile and compressive strengths in the
    same stress units as the principal stresses.
    """
    if Sut <= 0 or Syc <= 0:
        raise ValueError("Ultimate strengths must be positive.")
    ordered = sorted([float(s1), float(s2), float(s3)], reverse=True)
    smax, _smid, smin = ordered
    ratio = float(Sut) / float(Syc)
    if smax <= 0:
        return -ratio * smin
    if smin >= 0:
        return smax
    return smax - ratio * smin


# ---------------------------------------------------------------------------
# Demonstration plots
# ---------------------------------------------------------------------------

def create_demo_plots(output_path: str = "mechanical_engineering_analysis.png") -> str:
    """Create a six-panel engineering demonstration graphic."""
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 9.0))
    fig.suptitle("Mechanical Engineering Analysis Toolkit", fontsize=16, fontweight="bold")

    # 1. Mohr's circle.
    ax = axes[0, 0]
    state = PlaneStress(90.0, -30.0, 40.0)
    centre, radius = state.mohr_centre_radius()
    theta_circle = np.linspace(0.0, 2.0 * math.pi, 360)
    ax.plot(
        centre + radius * np.cos(theta_circle),
        radius * np.sin(theta_circle),
        color="#3366aa",
        lw=2.0,
        label="Mohr circle",
    )
    theta_deg = np.linspace(0.0, 180.0, 361)
    sx_p, _sy_p, txy_p = stress_transform(state.sx, state.sy, state.txy, theta_deg)
    ax.plot(sx_p, txy_p, color="#cc3311", lw=1.2, linestyle="--", label="Stress elements")
    ax.scatter([state.sx, state.sy], [state.txy, -state.txy], color="black", zorder=5)
    s1, s2 = state.principal_stresses()
    ax.scatter([s1, s2], [0.0, 0.0], color="#228833", zorder=5, marker="s")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"Normal stress, $\sigma$ (MPa)")
    ax.set_ylabel(r"Shear stress, $\tau$ (MPa)")
    ax.set_title("Mohr's circle")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. SDOF dynamic magnification.
    ax = axes[0, 1]
    sdof = SDOFSystem(
        m_kg=50.0,
        k_N_per_m=20000.0,
        c_Ns_per_m=100.0,
        force_amplitude_N=500.0,
        force_frequency_rad_per_s=15.0,
    )
    ratios = np.linspace(0.02, 3.0, 500)
    magnification = np.array(
        [sdof.dynamic_magnification(r * sdof.wn) for r in ratios]
    )
    ax.plot(ratios, magnification, color="#3366aa", lw=2.0)
    ax.axvline(1.0, color="#cc3311", linestyle="--", lw=1.2, label="Resonance")
    ax.set_ylim(0.0, min(12.0, float(np.max(magnification))))
    ax.set_xlabel(r"Frequency ratio, $\omega/\omega_n$")
    ax.set_ylabel("Dynamic magnification")
    ax.set_title("SDOF frequency response")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Basquin S-N curve.
    ax = axes[0, 2]
    cycles = np.logspace(3.0, 7.0, 250)
    stresses = np.array(
        [
            basquin_stress(n, STEEL_1045.sigma_f_prime_MPa, STEEL_1045.basquin_b)
            for n in cycles
        ]
    )
    ax.loglog(cycles, stresses, color="#3366aa", lw=2.0)
    ax.set_xlabel("Cycles to failure, Nf")
    ax.set_ylabel("Alternating stress (MPa)")
    ax.set_title("Basquin S-N curve (steel)")
    ax.grid(True, which="both", alpha=0.3)

    # 4. Goodman, Gerber and Soderberg diagrams.
    ax = axes[1, 0]
    Sut_MPa = STEEL_1045.ultimate_strength_Pa / 1e6
    Sy_MPa = STEEL_1045.yield_strength_Pa / 1e6
    Se_MPa = marin_endurance_limit(Sut_MPa)
    sigma_alt = np.linspace(0.0, Se_MPa, 250)
    ax.plot(
        sigma_alt,
        [goodman_allowable_mean(s, Se_MPa, Sut_MPa) for s in sigma_alt],
        label="Goodman",
        lw=2.0,
    )
    ax.plot(
        sigma_alt,
        [gerber_allowable_mean(s, Se_MPa, Sut_MPa) for s in sigma_alt],
        label="Gerber",
        lw=2.0,
    )
    ax.plot(
        sigma_alt,
        [soderberg_allowable_mean(s, Se_MPa, Sy_MPa) for s in sigma_alt],
        label="Soderberg",
        lw=2.0,
    )
    ax.scatter([100.0], [80.0], color="black", zorder=5, label="Example point")
    ax.set_xlabel("Alternating stress (MPa)")
    ax.set_ylabel("Allowable mean stress (MPa)")
    ax.set_title("Fatigue failure diagrams")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. Paris crack growth.
    ax = axes[1, 1]
    paris_cycles, crack_lengths = paris_growth_curve(
        a_initial_m=0.002,
        a_final_m=0.015,
        delta_sigma_MPa=120.0,
        paris_C=STEEL_1045.paris_C,
        paris_m=STEEL_1045.paris_m,
        Y=1.12,
    )
    ax.plot(paris_cycles, crack_lengths * 1000.0, color="#cc3311", lw=2.0)
    ax.set_xlabel("Cycles")
    ax.set_ylabel("Crack length (mm)")
    ax.set_title("Paris-law crack growth")
    ax.grid(True, alpha=0.3)

    # 6. FE cantilever-beam deflection.
    ax = axes[1, 2]
    I_beam = 0.05 * 0.10**3 / 12.0
    beam = solve_euler_bernoulli_beam(
        L_m=2.0,
        n_elements=20,
        E_Pa=STEEL_1045.E_Pa,
        I_m4=I_beam,
        supports={0: (True, True)},
        point_loads={20: (-1000.0, 0.0)},
    )
    ax.plot(
        beam.x_coordinates_m,
        beam.displacements_m[:, 0] * 1000.0,
        marker="o",
        ms=3.0,
        color="#228833",
        lw=2.0,
    )
    ax.set_xlabel("Position along beam (m)")
    ax.set_ylabel("Transverse displacement (mm)")
    ax.set_title("FE cantilever deflection")
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Demonstration driver
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    print("\n" + "-" * 84)
    print(title)
    print("-" * 84)


def main() -> None:
    """Run a compact but representative mechanical-engineering demonstration."""
    print("=" * 84)
    print("MECHANICAL ENGINEERING ANALYSIS TOOLKIT")
    print("=" * 84)

    print("\nRepresentative materials:")
    for material in (STEEL_1045, ALUMINUM_6061_T6, TITANIUM_TI6AL4V):
        print(
            f"  {material.name:20s} E={material.E_Pa / 1e9:6.1f} GPa, "
            f"Sy={material.yield_strength_Pa / 1e6:6.0f} MPa, "
            f"Su={material.ultimate_strength_Pa / 1e6:6.0f} MPa, "
            f"rho={material.density_kg_per_m3:.0f} kg/m^3"
        )

    # ------------------------------------------------------------------
    # 1. Truss FEA
    # ------------------------------------------------------------------
    _section("1. Two-dimensional truss finite-element analysis")
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.75]])
    truss = solve_truss_structure(
        nodes=nodes,
        elements=[(0, 2), (1, 2)],
        E_Pa=STEEL_1045.E_Pa,
        areas_m2=0.001,
        supports={0: (True, True), 1: (True, True)},
        loads={2: (0.0, -10000.0)},
    )
    apex = truss.displacements_m[2]
    print(f"  Apex displacement: dx={apex[0] * 1000.0:+.5f} mm, dy={apex[1] * 1000.0:+.5f} mm")
    print(f"  Support reactions (kN):\n{truss.reactions_N / 1000.0}")
    print(f"  Element forces (kN): {truss.element_forces_N / 1000.0}")
    print(f"  Element stresses (MPa): {truss.element_stresses_Pa / 1e6}")

    # ------------------------------------------------------------------
    # 2. Beam FEA
    # ------------------------------------------------------------------
    _section("2. Euler-Bernoulli cantilever-beam finite-element analysis")
    beam_L = 2.0
    beam_b = 0.05
    beam_h = 0.10
    beam_I = beam_b * beam_h**3 / 12.0
    beam_S = beam_b * beam_h**2 / 6.0
    beam_P = 1000.0
    beam_result = solve_euler_bernoulli_beam(
        L_m=beam_L,
        n_elements=10,
        E_Pa=STEEL_1045.E_Pa,
        I_m4=beam_I,
        supports={0: (True, True)},
        point_loads={10: (-beam_P, 0.0)},
    )
    fe_tip = beam_result.displacements_m[-1, 0]
    theory_tip = -beam_P * beam_L**3 / (3.0 * STEEL_1045.E_Pa * beam_I)
    max_bending_stress = beam_P * beam_L / beam_S
    print(f"  FE tip deflection:        {fe_tip * 1000.0:.4f} mm")
    print(f"  Analytical tip deflection:{theory_tip * 1000.0:.4f} mm")
    print(f"  Maximum bending stress:   {max_bending_stress / 1e6:.2f} MPa")

    # ------------------------------------------------------------------
    # 3. Q4 plate element sanity check
    # ------------------------------------------------------------------
    _section("3. Q4 plate-element stiffness check")
    plate_coords = np.array(
        [[0.0, 0.0], [0.10, 0.0], [0.10, 0.10], [0.0, 0.10]]
    )
    Ke_plate = q4_element_stiffness(
        plate_coords,
        E_Pa=STEEL_1045.E_Pa,
        nu=STEEL_1045.nu,
        thickness_m=0.002,
        plane_stress=True,
    )
    plate_eigs = np.linalg.eigvalsh(Ke_plate)
    print(f"  Stiffness-matrix size: {Ke_plate.shape[0]} x {Ke_plate.shape[1]}")
    print("  Three smallest eigenvalues (should be rigid-body modes):")
    print(f"    {plate_eigs[:3]}")
    print(f"  Largest eigenvalue: {plate_eigs[-1]:.4e}")

    # ------------------------------------------------------------------
    # 4. Stress transformation
    # ------------------------------------------------------------------
    _section("4. Plane-stress transformation and Mohr's circle")
    stress_state = PlaneStress(sx=90.0, sy=-30.0, txy=40.0)  # MPa
    centre, radius = stress_state.mohr_centre_radius()
    s1, s2 = stress_state.principal_stresses()
    angle = stress_state.principal_angle_deg()
    strains = stress_state.principal_strains(STEEL_1045.E_Pa / 1e6, STEEL_1045.nu)
    print(f"  State: sx=90 MPa, sy=-30 MPa, tau_xy=40 MPa")
    print(f"  Mohr centre={centre:.2f} MPa, radius={radius:.2f} MPa")
    print(f"  Principal stresses: sigma1={s1:.2f} MPa, sigma2={s2:.2f} MPa")
    print(f"  Principal direction: theta_p={angle:.2f} degrees")
    print(f"  von Mises stress: {stress_state.von_mises():.2f} MPa")
    print(f"  Tresca equivalent stress: {stress_state.tresca_equivalent():.2f} MPa")
    print(f"  Maximum in-plane shear: {stress_state.max_inplane_shear():.2f} MPa")
    print(
        "  Principal strains (microstrain): "
        f"e1={strains[0] * 1e6:.1f}, e2={strains[1] * 1e6:.1f}"
    )

    # ------------------------------------------------------------------
    # 5. SDOF vibration
    # ------------------------------------------------------------------
    _section("5. SDOF forced vibration")
    sdof = SDOFSystem(
        m_kg=50.0,
        k_N_per_m=20000.0,
        c_Ns_per_m=100.0,
        force_amplitude_N=500.0,
        force_frequency_rad_per_s=15.0,
    )
    t_sdof = np.linspace(0.0, 3.0, 601)
    _t, x_sdof, _v_sdof = sdof.response_numerical(t_eval=t_sdof)
    last_second = x_sdof[t_sdof >= 2.0]
    print(f"  Natural frequency: {sdof.wn:.3f} rad/s ({sdof.natural_frequency_hz:.3f} Hz)")
    print(f"  Damping ratio zeta: {sdof.zeta:.4f}")
    print(f"  Critical damping: {sdof.critical_damping_Ns_per_m:.1f} N*s/m")
    print(
        "  Steady-state amplitude at forcing frequency: "
        f"{sdof.steady_state_amplitude() * 1000.0:.3f} mm"
    )
    print(f"  Dynamic magnification at wn: {sdof.dynamic_magnification(sdof.wn):.3f}")
    print(f"  Maximum |x| during final second: {np.max(np.abs(last_second)) * 1000.0:.3f} mm")

    # ------------------------------------------------------------------
    # 6. MDOF modal and state-space response
    # ------------------------------------------------------------------
    _section("6. MDOF modal analysis and state-space response")
    M_mat = np.diag([10.0, 10.0])
    K_mat = np.array([[40000.0, -20000.0], [-20000.0, 20000.0]])
    modal = modal_analysis(M_mat, K_mat)
    print("  Modal frequencies:")
    for i in range(len(modal.frequencies_hz)):
        print(
            f"    Mode {i + 1}: {modal.frequencies_hz[i]:.3f} Hz, "
            f"omega={modal.angular_frequencies_rad_per_s[i]:.3f} rad/s, "
            f"T={modal.periods_s[i]:.4f} s"
        )
    print("  Mode shapes (columns):")
    print(np.array2string(modal.mode_shapes, precision=4, suppress_small=True))

    alpha_rayleigh = 1.0
    beta_rayleigh = 0.0005
    C_mat = rayleigh_damping_matrix(alpha_rayleigh, beta_rayleigh, M_mat, K_mat)
    zeta_modes = modal_damping_ratios(
        modal.angular_frequencies_rad_per_s, alpha_rayleigh, beta_rayleigh
    )
    A_ss, B_ss = state_space_matrices(M_mat, K_mat, C_mat)
    print(f"  Rayleigh modal damping ratios: {zeta_modes}")
    print(f"  State-space matrix shapes: A{A_ss.shape}, B{B_ss.shape}")

    t_mdof = np.linspace(0.0, 0.5, 501)
    _t, X_mdof, _V_mdof = mdof_response(
        M_mat,
        K_mat,
        C_mat,
        x0=[0.01, 0.0],
        v0=[0.0, 0.0],
        t_eval=t_mdof,
    )
    print(
        "  Maximum transient displacements (mm): "
        f"mass1={np.max(np.abs(X_mdof[:, 0])) * 1000.0:.3f}, "
        f"mass2={np.max(np.abs(X_mdof[:, 1])) * 1000.0:.3f}"
    )

    # ------------------------------------------------------------------
    # 7. Fatigue and fracture
    # ------------------------------------------------------------------
    _section("7. Fatigue, Miner damage and Paris-law fracture mechanics")
    Sut_MPa = STEEL_1045.ultimate_strength_Pa / 1e6
    Sy_MPa = STEEL_1045.yield_strength_Pa / 1e6
    Se_MPa = marin_endurance_limit(Sut_MPa)

    print(f"  Corrected endurance limit estimate Se: {Se_MPa:.1f} MPa")
    print("  Basquin lives:")
    for sigma_a in (300.0, 250.0, 200.0, 150.0):
        life = basquin_life(
            sigma_a, STEEL_1045.sigma_f_prime_MPa, STEEL_1045.basquin_b
        )
        print(f"    sigma_a={sigma_a:5.0f} MPa  ->  Nf={life:.4g} cycles")

    sigma_a_ex = 100.0
    sigma_m_ex = 80.0
    print(f"  Example fatigue point: sigma_a={sigma_a_ex:.0f} MPa, sigma_m={sigma_m_ex:.0f} MPa")
    print(
        "    Allowable mean stress: "
        f"Goodman={goodman_allowable_mean(sigma_a_ex, Se_MPa, Sut_MPa):.1f} MPa, "
        f"Gerber={gerber_allowable_mean(sigma_a_ex, Se_MPa, Sut_MPa):.1f} MPa, "
        f"Soderberg={soderberg_allowable_mean(sigma_a_ex, Se_MPa, Sy_MPa):.1f} MPa"
    )
    print(
        "    Safety factors: "
        f"Goodman={fatigue_safety_factor(sigma_a_ex, sigma_m_ex, Se_MPa, Sut_MPa, theory='goodman'):.3f}, "
        f"Gerber={fatigue_safety_factor(sigma_a_ex, sigma_m_ex, Se_MPa, Sut_MPa, theory='gerber'):.3f}, "
        f"Soderberg={fatigue_safety_factor(sigma_a_ex, sigma_m_ex, Se_MPa, Sut_MPa, Sy_MPa, theory='soderberg'):.3f}"
    )

    blocks = [(250.0, 10000.0), (200.0, 50000.0), (150.0, 200000.0)]
    damage = miner_damage(
        blocks, STEEL_1045.sigma_f_prime_MPa, STEEL_1045.basquin_b
    )
    print("  Miner damage by load block:")
    for sigma_a, applied in blocks:
        block_life = basquin_life(
            sigma_a, STEEL_1045.sigma_f_prime_MPa, STEEL_1045.basquin_b
        )
        print(
            f"    {sigma_a:.0f} MPa: n={applied:.0f}, Nf={block_life:.4g}, "
            f"n/N={applied / block_life:.5f}"
        )
    print(f"  Total Miner damage D={damage:.5f}; virgin-life fraction={max(0.0, 1.0 - damage):.3f}")

    a_i = 0.002
    a_f = 0.015
    delta_sigma = 120.0
    sigma_max = 170.0
    paris_N = paris_life_cycles(
        a_i,
        a_f,
        delta_sigma,
        STEEL_1045.paris_C,
        STEEL_1045.paris_m,
        Y=1.12,
    )
    dK_i = stress_intensity_factor(delta_sigma, a_i, Y=1.12)
    dK_f = stress_intensity_factor(delta_sigma, a_f, Y=1.12)
    a_crit = critical_crack_size_m(
        STEEL_1045.fracture_toughness_MPa_sqrtm, sigma_max, Y=1.12
    )
    print(f"  Paris interval: {a_i * 1000.0:.1f} mm -> {a_f * 1000.0:.1f} mm")
    print(f"    Delta K initial={dK_i:.2f} MPa*sqrt(m), final={dK_f:.2f} MPa*sqrt(m)")
    print(f"    Predicted Paris life={paris_N:.4g} cycles")
    print(f"    Critical crack size at sigma_max=170 MPa: {a_crit * 1000.0:.1f} mm")

    # ------------------------------------------------------------------
    # 8. Structural optimization
    # ------------------------------------------------------------------
    _section("8. Minimum-weight rectangular beam optimization")
    opt = optimize_rectangular_beam(
        L_m=2.0,
        P_N=5000.0,
        E_Pa=STEEL_1045.E_Pa,
        rho_kg_per_m3=STEEL_1045.density_kg_per_m3,
        sigma_allow_Pa=125.0e6,
        delta_allow_m=2.0 / 250.0,
        initial_b_m=0.06,
        initial_h_m=0.12,
        bounds_b_m=(0.01, 0.30),
        bounds_h_m=(0.02, 0.50),
        min_aspect_ratio=1.0,
        max_aspect_ratio=4.0,
    )
    print(f"  Optimizer success: {opt.success} ({opt.message})")
    print(f"  Width b = {opt.width_m * 1000.0:.2f} mm")
    print(f"  Height h = {opt.height_m * 1000.0:.2f} mm")
    print(f"  Aspect ratio h/b = {opt.height_m / opt.width_m:.2f}")
    print(f"  Beam mass = {opt.weight_kg:.2f} kg")
    print(f"  Maximum stress = {opt.max_stress_Pa / 1e6:.2f} MPa (allowable 125 MPa)")
    print(
        "  Centre deflection = "
        f"{opt.max_deflection_m * 1000.0:.3f} mm "
        f"(allowable {2000.0 / 250.0:.3f} mm)"
    )

    # ------------------------------------------------------------------
    # 9. Rotordynamics, contact and failure theories
    # ------------------------------------------------------------------
    _section("9. Rotordynamics, Hertz contact and failure assessment")
    shaft_d = 0.05
    shaft_L = 1.2
    shaft_I = math.pi * shaft_d**4 / 64.0
    shaft_A = math.pi * shaft_d**2 / 4.0
    omega_modes, freq_modes = simply_supported_shaft_critical_speeds(
        STEEL_1045.E_Pa,
        shaft_I,
        STEEL_1045.density_kg_per_m3,
        shaft_A,
        shaft_L,
        n_modes=3,
    )
    print("  Simply supported steel shaft critical speeds:")
    for i, (omega_n, freq_n) in enumerate(zip(omega_modes, freq_modes), start=1):
        print(
            f"    Mode {i}: omega={omega_n:.1f} rad/s, "
            f"f={freq_n:.2f} Hz, N={freq_n * 60.0:.0f} rpm"
        )

    rotor_mass = 20.0
    rotor_stiffness = 48.0 * STEEL_1045.E_Pa * shaft_I / shaft_L**3
    rotor_damping = 200.0
    unbalance = 0.5 * 0.0002  # 0.5 kg at 0.2 mm eccentricity -> kg*m
    jeffcott = jeffcott_critical_info(rotor_mass, rotor_stiffness, rotor_damping)
    crit_omega = jeffcott["undamped_critical_speed_rad_per_s"]
    operating_omega = 3600.0 * 2.0 * math.pi / 60.0
    amp_critical = float(
        jeffcott_amplitude(crit_omega, rotor_mass, rotor_stiffness, rotor_damping, unbalance)
    )
    amp_operating = float(
        jeffcott_amplitude(
            operating_omega, rotor_mass, rotor_stiffness, rotor_damping, unbalance
        )
    )
    print(f"  Jeffcott rotor stiffness: {rotor_stiffness:.4e} N/m")
    print(
        "  Jeffcott critical speed: "
        f"{jeffcott['undamped_critical_speed_rpm']:.0f} rpm "
        f"(damping ratio {jeffcott['damping_ratio']:.4f})"
    )
    print(f"  Unbalance amplitude at critical speed: {amp_critical * 1000.0:.3f} mm")
    print(f"  Unbalance amplitude at 3600 rpm: {amp_operating * 1000.0:.3f} mm")

    hertz = hertz_sphere_contact(
        P_N=400.0,
        R1_m=0.01,
        R2_m=np.inf,
        E1_Pa=STEEL_1045.E_Pa,
        nu1=STEEL_1045.nu,
        E2_Pa=STEEL_1045.E_Pa,
        nu2=STEEL_1045.nu,
    )
    print("  Hertz sphere-on-flat contact (400 N, R=10 mm):")
    print(f"    Contact radius a = {hertz.contact_radius_m * 1000.0:.3f} mm")
    print(f"    Elastic approach delta = {hertz.approach_m * 1e6:.2f} micrometres")
    print(f"    Maximum pressure = {hertz.max_pressure_Pa / 1e9:.3f} GPa")
    print(f"    Mean pressure = {hertz.mean_pressure_Pa / 1e9:.3f} GPa")

    line_contact = hertz_line_contact(
        force_per_length_N_per_m=40000.0,
        R1_m=0.01,
        R2_m=np.inf,
        E1_Pa=STEEL_1045.E_Pa,
        nu1=STEEL_1045.nu,
        E2_Pa=STEEL_1045.E_Pa,
        nu2=STEEL_1045.nu,
    )
    print("  Hertz cylinder-on-flat line contact (40000 N/m):")
    print(f"    Half-width b = {line_contact.half_width_m * 1000.0:.4f} mm")
    print(f"    Maximum pressure = {line_contact.max_pressure_Pa / 1e6:.1f} MPa")

    sigma_tensor_MPa = np.array(
        [
            [180.0, 40.0, 0.0],
            [40.0, 90.0, 0.0],
            [0.0, 0.0, -20.0],
        ]
    )
    failure = failure_assessment_from_tensor(
        sigma_tensor_MPa, STEEL_1045.yield_strength_Pa / 1e6
    )
    cm_equiv = coulomb_mohr_equivalent_stress(
        *failure.principal_stresses, Sut_MPa, STEEL_1045.yield_strength_Pa / 1e6
    )
    print("  Three-dimensional failure assessment (stresses in MPa):")
    print(f"    Principal stresses: {failure.principal_stresses}")
    print(f"    von Mises equivalent: {failure.von_mises_equivalent_stress:.2f} MPa")
    print(f"    Tresca equivalent: {failure.tresca_equivalent_stress:.2f} MPa")
    print(f"    Maximum shear stress: {failure.maximum_shear_stress:.2f} MPa")
    print(f"    Safety factor (von Mises): {failure.safety_factor_von_mises:.3f}")
    print(f"    Safety factor (Tresca): {failure.safety_factor_tresca:.3f}")
    print(f"    Governing yield theory: {failure.governing_theory}")
    print(f"    Coulomb-Mohr equivalent tensile stress: {cm_equiv:.2f} MPa")

    # ------------------------------------------------------------------
    # Plots and finish
    # ------------------------------------------------------------------
    _section("10. Demonstration plots")
    try:
        plot_path = create_demo_plots("mechanical_engineering_analysis.png")
        print(f"  Saved demonstration graphic to: {plot_path}")
    except Exception as exc:  # Plotting must not invalidate numerical results.
        print(f"  Plotting skipped: {exc}")

    print("\nAll mechanical-engineering demonstration calculations completed successfully.")


if __name__ == "__main__":
    main()