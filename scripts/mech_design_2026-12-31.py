#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mechpy_toolkit.py
=================
A self-contained, production-oriented Python module + demo driver covering
classical topics in applied mechanics / solid mechanics / mechanical design:

    1.  Stress & strain transformation  (Mohr's circle, von Mises, Tresca,
        Coulomb-Mohr / maximum-normal-stress brittle theories)
    2.  Finite Element Analysis         (2-D truss, Euler-Bernoulli frame with
        consistent-mass modal analysis, Kirchhoff rectangular plate bending)
    3.  Mechanical Vibrations           (SDOF analytics, MDOF modal analysis,
        Rayleigh damping, state-space damped response, FRFs)
    4.  Fatigue & Fracture Mechanics    (Basquin S-N curves, Goodman / Gerber /
        Soderberg diagrams, Paris-law crack-growth life integration)
    5.  Structural Optimization         (SLSQP beam sizing, real-coded GA)
    6.  Rotordynamics                   (Jeffcott rotor, rigid-disc gyroscopic
        Campbell diagram)
    7.  Contact Mechanics               (Hertzian point & line contacts)

Conventions
-----------
*  SI units throughout (m, N, Pa, kg, s, rad) unless a docstring says otherwise.
*  ``PlaneStress`` is unit agnostic - feed Pa or MPa, but stay consistent.
*  Running this file executes every demo, prints an engineering summary and
   writes PNG figures to ``./mechpy_figures/``.

Dependencies : numpy, scipy, matplotlib      (Python >= 3.9)
"""

from __future__ import annotations

import math
import os
import traceback
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, linalg, optimize
from scipy.signal import StateSpace, find_peaks, lsim

import matplotlib
matplotlib.use("Agg")                      # headless-safe backend
import matplotlib.pyplot as plt

__all__ = [
    "PlaneStress", "strain_transform", "principal_strains", "hooke_plane_stress",
    "Node", "TrussElement2D", "Truss2D", "TrussResult",
    "FrameElement2D", "Frame2D", "FrameResult",
    "KirchhoffPlate", "RectPlateBendingModel",
    "modal_frequencies", "rayleigh_damping", "damping_from_log_decrement",
    "SDOFSystem", "mdof_state_space", "mdof_response", "mdof_receptance",
    "SNCurve", "fatigue_safety_factors", "ParisLaw",
    "SimplySupportedBeamProblem", "GeneticAlgorithm", "GAResult",
    "JeffcottRotor", "RigidDiscRotor",
    "effective_modulus", "effective_radius",
    "hertz_point_contact", "hertz_line_contact",
    "HertzPointResult", "HertzLineResult", "main",
]

FIG_DIR = os.path.join(os.getcwd(), "mechpy_figures")


# =====================================================================
#  small helpers
# =====================================================================
def _hr(title: str) -> None:
    """Print a section banner."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _save(fig, name: str) -> None:
    """Save a matplotlib figure into FIG_DIR and close it."""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [figure saved] {path}")


# =====================================================================
# 1. STRESS / STRAIN TRANSFORMATION & STATIC FAILURE THEORIES
# =====================================================================
class PlaneStress:
    """Plane-stress state (sigma_x, sigma_y, tau_xy) with Mohr-circle tools.

    The class is unit agnostic: pass Pa or MPa, but be consistent.
    """

    __slots__ = ("sigma_x", "sigma_y", "tau_xy")

    def __init__(self, sigma_x: float, sigma_y: float, tau_xy: float) -> None:
        v = np.asarray([sigma_x, sigma_y, tau_xy], dtype=float)
        if not np.all(np.isfinite(v)):
            raise ValueError("stress components must be finite numbers")
        self.sigma_x, self.sigma_y, self.tau_xy = v

    # -- invariants -------------------------------------------------
    @property
    def center(self) -> float:
        return 0.5 * (self.sigma_x + self.sigma_y)

    @property
    def radius(self) -> float:
        return math.hypot(0.5 * (self.sigma_x - self.sigma_y), self.tau_xy)

    @property
    def mean(self) -> float:
        """Hydrostatic (mean) stress component."""
        return self.center

    @property
    def principal(self) -> Tuple[float, float]:
        return self.center + self.radius, self.center - self.radius

    @property
    def principal_angle_deg(self) -> float:
        """Angle (deg) from +x to the sigma_1 principal direction."""
        return 0.5 * math.degrees(
            math.atan2(2.0 * self.tau_xy, self.sigma_x - self.sigma_y))

    @property
    def max_inplane_shear(self) -> float:
        return self.radius

    @property
    def von_mises(self) -> float:
        sx, sy, t = self.sigma_x, self.sigma_y, self.tau_xy
        return math.sqrt(sx * sx - sx * sy + sy * sy + 3.0 * t * t)

    @property
    def tresca(self) -> float:
        return 2.0 * self.radius

    # -- transformations --------------------------------------------
    def transformed(self, theta_deg: float) -> "PlaneStress":
        """Full in-plane tensor rotation by ``theta_deg`` about +z."""
        th = math.radians(theta_deg)
        c, s = math.cos(th), math.sin(th)
        c2, s2, cs = c * c, s * s, c * s
        sx, sy, t = self.sigma_x, self.sigma_y, self.tau_xy
        sn = sx * c2 + sy * s2 + 2.0 * t * cs          # sigma on plane at theta
        st = sx * s2 + sy * c2 - 2.0 * t * cs          # sigma on plane at 90+theta
        tn = -(sx - sy) * cs + t * (c2 - s2)
        return PlaneStress(sn, st, tn)

    # -- failure theories -------------------------------------------
    def ductile_safety_factors(self, yield_stress: float) -> Dict[str, float]:
        """Distortion-energy (von Mises) and max-shear (Tresca) factors."""
        if yield_stress <= 0.0:
            raise ValueError("yield_stress must be > 0")
        return {"von_mises": yield_stress / self.von_mises,
                "tresca": yield_stress / self.tresca}

    def brittle_safety_factors(self, sut: float, suc: float) -> Dict[str, float]:
        """Maximum-normal-stress and Coulomb-Mohr factors (tension +)."""
        if sut <= 0 or suc <= 0:
            raise ValueError("sut and suc must be > 0")
        s1, s2 = self.principal
        cand = []
        if s1 > 0:
            cand.append(sut / s1)
        if s2 < 0:
            cand.append(suc / abs(s2))
        n_mns = min(cand) if cand else math.inf
        if s1 >= 0 >= s2:                    # mixed tension / compression
            n_cm = 1.0 / (s1 / sut + abs(s2) / suc)
        elif s1 < 0:                         # biaxial compression
            n_cm = suc / abs(min(s1, s2, 0.0))
        else:                                # biaxial tension
            n_cm = sut / max(s1, s2, 0.0)
        return {"max_normal": n_mns, "coulomb_mohr": n_cm}

    # -- plotting ---------------------------------------------------
    def plot_mohrs_circle(self, ax, unit: str = "") -> None:
        """Draw Mohr's circle with the principal and theta=0 points."""
        c, r = self.center, self.radius
        phi = np.linspace(0.0, 2.0 * np.pi, 361)
        ax.plot(c + r * np.cos(phi), r * np.sin(phi),
                color="tab:blue", lw=2, label="Mohr's circle")
        ax.plot([self.sigma_x, self.sigma_y], [self.tau_xy, -self.tau_xy],
                "o--", color="tab:orange", ms=5, label="planes theta=0 / 90 deg")
        s1, s2 = self.principal
        ax.plot([s1, s2], [0.0, 0.0], "ks", ms=7, label="principal stresses")
        ax.annotate(f"s1 = {s1:.1f}", (s1, 0), textcoords="offset points",
                    xytext=(6, 8))
        ax.annotate(f"s2 = {s2:.1f}", (s2, 0), textcoords="offset points",
                    xytext=(-6, -16))
        ax.axhline(0.0, color="0.75", lw=0.6)
        ax.axvline(0.0, color="0.75", lw=0.6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"normal stress {unit}".strip())
        ax.set_ylabel(f"shear stress {unit}".strip())
        ax.set_title("Mohr's circle (plane stress)")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)


def strain_transform(eps_x: float, eps_y: float, gamma_xy: float,
                     theta_deg: float) -> Tuple[float, float, float]:
    """Rotated in-plane strains (eps_n, eps_t, gamma_nt) at angle theta."""
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    c2, s2, cs = c * c, s * s, c * s
    en = eps_x * c2 + eps_y * s2 + gamma_xy * cs
    et = eps_x * s2 + eps_y * c2 - gamma_xy * cs
    gn = -2.0 * (eps_x - eps_y) * cs + gamma_xy * (c2 - s2)
    return en, et, gn


def principal_strains(eps_x: float, eps_y: float,
                      gamma_xy: float) -> Tuple[float, float, float]:
    """Return (eps_1, eps_2, theta_p_deg) for an in-plane strain state."""
    c = 0.5 * (eps_x + eps_y)
    r = math.hypot(0.5 * (eps_x - eps_y), 0.5 * gamma_xy)
    th = 0.5 * math.degrees(math.atan2(gamma_xy, eps_x - eps_y))
    return c + r, c - r, th


def hooke_plane_stress(E: float, nu: float, eps_x: float, eps_y: float,
                       gamma_xy: float) -> Tuple[float, float, float]:
    """(sigma_x, sigma_y, tau_xy) from in-plane strains (plane stress)."""
    if not (E > 0 and -1.0 < nu < 0.5):
        raise ValueError("invalid material constants")
    f = E / (1.0 - nu * nu)
    return (f * (eps_x + nu * eps_y),
            f * (eps_y + nu * eps_x),
            E / (2.0 * (1.0 + nu)) * gamma_xy)


# =====================================================================
# 2. FINITE ELEMENT ANALYSIS — truss, frame, plate
# =====================================================================
@dataclass(frozen=True)
class Node:
    """A 2-D node (SI units)."""
    x: float
    y: float = 0.0


# ---------------------------- truss ----------------------------------
@dataclass
class TrussElement2D:
    """Two-node, two-force-member with constant (E, A)."""
    ni: int
    nj: int
    E: float
    A: float

    def _geom(self, nodes: Sequence[Node]) -> Tuple[float, float, float]:
        if self.A <= 0 or self.E <= 0:
            raise ValueError("E and A must be positive")
        dx = nodes[self.nj].x - nodes[self.ni].x
        dy = nodes[self.nj].y - nodes[self.ni].y
        L = math.hypot(dx, dy)
        if L <= 0.0:
            raise ValueError("zero-length truss element")
        return dx / L, dy / L, L

    def dofs(self) -> List[int]:
        return [2 * self.ni, 2 * self.ni + 1, 2 * self.nj, 2 * self.nj + 1]

    def stiffness_global(self, nodes: Sequence[Node]) -> np.ndarray:
        c, s, L = self._geom(nodes)
        v = np.array([c, s, -c, -s])
        return (self.E * self.A / L) * np.outer(v, v)

    def response(self, nodes: Sequence[Node],
                 u_e: np.ndarray) -> Tuple[float, float, float]:
        """(axial force, axial stress, axial strain) from nodal dofs."""
        c, s, L = self._geom(nodes)
        eps = (c * (u_e[2] - u_e[0]) + s * (u_e[3] - u_e[1])) / L
        return self.E * self.A * eps, self.E * eps, eps


@dataclass
class TrussResult:
    displacements: np.ndarray      # (n_nodes, 2) [m]
    reactions: np.ndarray           # (n_nodes, 2) [N]
    member_forces: np.ndarray       # (n_elements,) [N]   tension positive
    member_stresses: np.ndarray     # (n_elements,) [Pa]
    residual_norm: float            # max |K u - f| on free dofs [N]


class Truss2D:
    """Small-displacement, linear-elastic 2-D truss solver."""

    def __init__(self, nodes: Sequence[Node],
                 elements: Sequence[TrussElement2D]) -> None:
        if not nodes:
            raise ValueError("truss needs at least one node")
        self.nodes = [Node(float(n.x), float(n.y)) for n in nodes]
        self.elements = list(elements)
        nn = len(self.nodes)
        for e in self.elements:
            if not (0 <= e.ni < nn and 0 <= e.nj < nn):
                raise ValueError("element references node outside the mesh")
        self.ndof = 2 * nn

    @staticmethod
    def _dof(node: int, comp: str) -> int:
        if comp not in ("x", "y"):
            raise ValueError("component must be 'x' or 'y'")
        return 2 * node + (0 if comp == "x" else 1)

    def assemble(self) -> np.ndarray:
        K = np.zeros((self.ndof, self.ndof))
        for e in self.elements:
            d = e.dofs()
            K[np.ix_(d, d)] += e.stiffness_global(self.nodes)
        return K

    def mass(self, rho: float) -> float:
        """Total structural mass [kg] for density rho."""
        m = 0.0
        for e in self.elements:
            _, _, L = e._geom(self.nodes)
            m += rho * e.A * L
        return m

    def solve(self, loads: Dict[int, Sequence[float]],
              fixed: Sequence[Tuple[int, str]]) -> TrussResult:
        """Linear static solve. ``loads``: {node: (fx, fy)} (SI)."""
        f = np.zeros(self.ndof)
        for node, val in (loads or {}).items():
            if not 0 <= node < len(self.nodes):
                raise ValueError("load references node outside the mesh")
            f[2 * node:2 * node + 2] = np.asarray(val, dtype=float)
        fixed_idx = sorted({self._dof(n, c) for n, c in fixed})
        free = np.setdiff1d(np.arange(self.ndof), fixed_idx)
        K = self.assemble()
        u = np.zeros(self.ndof)
        try:
            u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("singular stiffness - check supports") from exc
        reactions = K @ u - f
        forces, stresses = [], []
        for e in self.elements:
            N, sig, _ = e.response(self.nodes, u[e.dofs()])
            forces.append(N)
            stresses.append(sig)
        return TrussResult(u.reshape(-1, 2), reactions.reshape(-1, 2),
                           np.asarray(forces), np.asarray(stresses),
                           float(np.max(np.abs(reactions[free]))))


# ---------------------------- frame ----------------------------------
@dataclass
class FrameElement2D:
    """Euler-Bernoulli 2-D frame element. Local dofs: [u, v, th] x 2."""
    ni: int
    nj: int
    E: float
    A: float
    I: float
    rho: float = 0.0

    def _geom(self, nodes: Sequence[Node]) -> Tuple[float, float, float]:
        if min(self.E, self.A, self.I) <= 0:
            raise ValueError("E, A, I must be positive")
        dx = nodes[self.nj].x - nodes[self.ni].x
        dy = nodes[self.nj].y - nodes[self.ni].y
        L = math.hypot(dx, dy)
        if L <= 0.0:
            raise ValueError("zero-length frame element")
        return dx / L, dy / L, L

    def dofs(self) -> List[int]:
        return [3 * self.ni, 3 * self.ni + 1, 3 * self.ni + 2,
                3 * self.nj, 3 * self.nj + 1, 3 * self.nj + 2]

    def transformation(self, nodes: Sequence[Node]) -> np.ndarray:
        c, s, _ = self._geom(nodes)
        T = np.zeros((6, 6))
        T[0, 0] = T[1, 1] = T[3, 3] = T[4, 4] = c
        T[0, 1] = T[3, 4] = s
        T[1, 0] = T[4, 3] = -s
        T[2, 2] = T[5, 5] = 1.0
        return T

    def stiffness_local(self, nodes: Sequence[Node]) -> np.ndarray:
        _, _, L = self._geom(nodes)
        EA, EI = self.E * self.A, self.E * self.I
        k = np.zeros((6, 6))
        k[0, 0] = k[3, 3] = EA / L
        k[0, 3] = k[3, 0] = -EA / L
        kb = np.array([
            [12 * EI / L ** 3, 6 * EI / L ** 2, -12 * EI / L ** 3, 6 * EI / L ** 2],
            [6 * EI / L ** 2, 4 * EI / L, -6 * EI / L ** 2, 2 * EI / L],
            [-12 * EI / L ** 3, -6 * EI / L ** 2, 12 * EI / L ** 3, -6 * EI / L ** 2],
            [6 * EI / L ** 2, 2 * EI / L, -6 * EI / L ** 2, 4 * EI / L]])
        idx = [1, 2, 4, 5]
        k[np.ix_(idx, idx)] = kb
        return k

    def stiffness_global(self, nodes: Sequence[Node]) -> np.ndarray:
        T = self.transformation(nodes)
        return T.T @ self.stiffness_local(nodes) @ T

    def mass_local(self, nodes: Sequence[Node]) -> np.ndarray:
        """Consistent (Hermitian) mass matrix; needs rho > 0."""
        if self.rho <= 0:
            raise ValueError("rho must be positive for a mass matrix")
        _, _, L = self._geom(nodes)
        rA = self.rho * self.A
        m = np.zeros((6, 6))
        m[0, 0] = m[3, 3] = rA * L / 3.0
        m[0, 3] = m[3, 0] = rA * L / 6.0
        mb = rA * L / 420.0 * np.array([
            [156.0, 22 * L, 54.0, -13 * L],
            [22 * L, 4 * L * L, 13 * L, -3 * L * L],
            [54.0, 13 * L, 156.0, -22 * L],
            [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
        idx = [1, 2, 4, 5]
        m[np.ix_(idx, idx)] = mb
        return m

    def mass_global(self, nodes: Sequence[Node]) -> np.ndarray:
        T = self.transformation(nodes)
        return T.T @ self.mass_local(nodes) @ T

    def consistent_load_uniform(self, nodes: Sequence[Node],
                                q_local_y: float) -> np.ndarray:
        """Global equivalent nodal loads for uniform transverse load q."""
        _, _, L = self._geom(nodes)
        fl = np.zeros(6)
        fl[1] = fl[4] = q_local_y * L / 2.0
        fl[2] = q_local_y * L * L / 12.0
        fl[5] = -q_local_y * L * L / 12.0
        return self.transformation(nodes).T @ fl


@dataclass
class FrameResult:
    displacements: np.ndarray      # (n_nodes, 3): ux, uy, theta_z
    reactions: np.ndarray         # (n_nodes, 3)
    end_forces: List[np.ndarray]   # per element, global 6-vector
    residual_norm: float


class Frame2D:
    """2-D frame: linear statics + consistent-mass modal analysis."""

    def __init__(self, nodes: Sequence[Node],
                 elements: Sequence[FrameElement2D]) -> None:
        self.nodes = [Node(float(n.x), float(n.y)) for n in nodes]
        self.elements = list(elements)
        nn = len(self.nodes)
        for e in self.elements:
            if not (0 <= e.ni < nn and 0 <= e.nj < nn):
                raise ValueError("element references node outside the mesh")
        self.ndof = 3 * nn

    @staticmethod
    def _dof(node: int, comp: str) -> int:
        off = {"x": 0, "y": 1, "rz": 2}.get(comp)
        if off is None:
            raise ValueError("component must be 'x', 'y' or 'rz'")
        return 3 * node + off

    def assemble(self, kind: str = "K") -> np.ndarray:
        mat = np.zeros((self.ndof, self.ndof))
        for e in self.elements:
            d = e.dofs()
            ke = (e.stiffness_global(self.nodes) if kind == "K"
                  else e.mass_global(self.nodes))
            mat[np.ix_(d, d)] += ke
        return mat

    def solve_static(self, loads: Dict[int, Sequence[float]],
                     fixed: Sequence[Tuple[int, str]],
                     element_loads: Optional[List[Tuple[int, float]]] = None
                     ) -> FrameResult:
        """Nodal loads {node: (fx, fy, mz)}; optional [(elem_idx, q_local_y)]."""
        f = np.zeros(self.ndof)
        for node, val in (loads or {}).items():
            if not 0 <= node < len(self.nodes):
                raise ValueError("load references node outside the mesh")
            f[3 * node:3 * node + 3] = np.asarray(val, dtype=float)
        eq: Dict[int, np.ndarray] = {}
        for idx, q in (element_loads or []):
            e = self.elements[idx]
            fg = e.consistent_load_uniform(self.nodes, q)
            f[e.dofs()] += fg
            eq[idx] = fg
        fixed_idx = sorted({self._dof(n, c) for n, c in fixed})
        free = np.setdiff1d(np.arange(self.ndof), fixed_idx)
        K = self.assemble()
        u = np.zeros(self.ndof)
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        reactions = K @ u - f
        end_forces = []
        for i, e in enumerate(self.elements):
            fe = e.stiffness_global(self.nodes) @ u[e.dofs()]
            if i in eq:
                fe = fe - eq[i]
            end_forces.append(fe)
        return FrameResult(u.reshape(-1, 3), reactions.reshape(-1, 3),
                           end_forces,
                           float(np.max(np.abs(reactions[free]))))

    def modal(self, fixed: Sequence[Tuple[int, str]],
              n_modes: int = 6) -> Tuple[np.ndarray, np.ndarray]:
        """Return (frequencies [Hz], full-dof mode matrix)."""
        K = self.assemble()
        M = self.assemble(kind="M")
        fixed_idx = sorted({self._dof(n, c) for n, c in fixed})
        free = np.setdiff1d(np.arange(self.ndof), fixed_idx)
        w, phi = linalg.eigh(K[np.ix_(free, free)], M[np.ix_(free, free)])
        freqs = np.sqrt(np.clip(w, 0.0, None)) / (2.0 * np.pi)
        modes = np.zeros((self.ndof, len(w)))
        modes[free, :] = phi
        k = int(min(n_modes, len(w)))
        return freqs[:k], modes[:, :k]


# ---------------------------- plate ---------------------------------
# 4-point Gauss-Legendre (exact for the degree-6 integrand of the ACM element)
_GL4_X = (-0.861136311584053, -0.339981043584856,
          0.339981043584856, 0.861136311584053)
_GL4_W = (0.347854845137454, 0.652145154862546,
          0.652145154862546, 0.347854845137454)


def _hermite_pair(s: float, L: float, side: float):
    """Value / slope Hermite bases (and s-derivatives) at the node on `side`.

    Returns (H, H', H'', S, S', S''); S is conjugate to the dof dw/dx and
    satisfies dS/dx = 1 at its own end (x = L*(1+s)/2 mapping).
    """
    if side < 0:
        H, H1, H2 = (2 - 3 * s + s ** 3) / 4, (-3 + 3 * s * s) / 4, 1.5 * s
        S = L * (1 - s - s * s + s ** 3) / 8
        S1 = L * (-1 - 2 * s + 3 * s * s) / 8
        S2 = L * (-2 + 6 * s) / 8
    else:
        H, H1, H2 = (2 + 3 * s - s ** 3) / 4, (3 - 3 * s * s) / 4, -1.5 * s
        S = L * (-1 - s + s * s + s ** 3) / 8
        S1 = L * (-1 + 2 * s + 3 * s * s) / 8
        S2 = L * (2 + 6 * s) / 8
    return H, H1, H2, S, S1, S2


class KirchhoffPlate:
    """Isotropic Kirchhoff plate: D-matrix + 12-dof rectangular ACM element.

    Nodal dofs per node: (w, dw/dx, dw/dy).
    Corner order: (-1,-1), (+1,-1), (+1,+1), (-1,+1) in natural coords.
    """

    _SIDES = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))

    def __init__(self, E: float, nu: float, thickness: float) -> None:
        if thickness <= 0 or not (E > 0 and -1.0 < nu < 0.5):
            raise ValueError("invalid plate material/geometry")
        self.E, self.nu, self.h = float(E), float(nu), float(thickness)
        self.D = (self.E * self.h ** 3 / 12.0 / (1.0 - self.nu ** 2)) * np.array(
            [[1.0, self.nu, 0.0],
             [self.nu, 1.0, 0.0],
             [0.0, 0.0, (1.0 - self.nu) / 2.0]])

    @property
    def flexural_rigidity(self) -> float:
        """D = E h^3 / [12 (1 - nu^2)]  [N m]."""
        return self.D[0, 0]

    @classmethod
    def _basis(cls, xi: float, eta: float, a: float, b: float):
        """Shape functions N (12,) and curvature matrix B (3, 12)."""
        N = np.zeros(12)
        B = np.zeros((3, 12))
        for k, (sx, sy) in enumerate(cls._SIDES):
            Hx, Hx1, Hx2, Sx, Sx1, Sx2 = _hermite_pair(xi, a, sx)
            Hy, Hy1, Hy2, Sy, Sy1, Sy2 = _hermite_pair(eta, b, sy)
            j = 3 * k
            N[j], N[j + 1], N[j + 2] = Hx * Hy, Sx * Hy, Hx * Sy
            kx, ky, kxy = 4.0 / a ** 2, 4.0 / b ** 2, 8.0 / (a * b)
            B[0, j], B[0, j + 1], B[0, j + 2] = \
                kx * Hx2 * Hy, kx * Sx2 * Hy, kx * Hx2 * Sy
            B[1, j], B[1, j + 1], B[1, j + 2] = \
                ky * Hx * Hy2, ky * Sx * Hy2, ky * Hx * Sy2
            B[2, j], B[2, j + 1], B[2, j + 2] = \
                kxy * Hx1 * Hy1, kxy * Sx1 * Hy1, kxy * Hx1 * Sy1
        return N, B

    def element_stiffness(self, a: float, b: float) -> np.ndarray:
        """12x12 stiffness of a rectangular element a x b (exact 4x4 Gauss)."""
        K = np.zeros((12, 12))
        for i, xi in enumerate(_GL4_X):
            for j, eta in enumerate(_GL4_X):
                _, B = self._basis(xi, eta, a, b)
                K += (_GL4_W[i] * _GL4_W[j] * a * b / 4.0) * (B.T @ self.D @ B)
        return K

    def element_load(self, a: float, b: float, q: float) -> np.ndarray:
        """Consistent nodal loads for uniform pressure q (positive +w)."""
        f = np.zeros(12)
        for i, xi in enumerate(_GL4_X):
            for j, eta in enumerate(_GL4_X):
                N, _ = self._basis(xi, eta, a, b)
                f += (_GL4_W[i] * _GL4_W[j] * a * b / 4.0) * q * N
        return f

    def deflection(self, a: float, b: float, xi: float, eta: float,
                   qe: np.ndarray) -> float:
        N, _ = self._basis(xi, eta, a, b)
        return float(N @ qe)

    def curvatures(self, a: float, b: float, xi: float, eta: float,
                   qe: np.ndarray) -> np.ndarray:
        _, B = self._basis(xi, eta, a, b)
        return B @ qe


class RectPlateBendingModel:
    """Uniform rectangular mesh of ACM plate-bending elements."""

    def __init__(self, plate: KirchhoffPlate, Lx: float, Ly: float,
                 nx: int, ny: int) -> None:
        if nx < 1 or ny < 1 or Lx <= 0 or Ly <= 0:
            raise ValueError("invalid mesh dimensions")
        self.plate, self.Lx, self.Ly = plate, float(Lx), float(Ly)
        self.nx, self.ny = int(nx), int(ny)
        self.a, self.b = Lx / nx, Ly / ny
        self.n_nodes = (nx + 1) * (ny + 1)
        self.ndof = 3 * self.n_nodes
        self.connectivity: List[List[int]] = []
        for j in range(ny):
            for i in range(nx):
                self.connectivity.append([
                    self.node_index(i, j), self.node_index(i + 1, j),
                    self.node_index(i + 1, j + 1), self.node_index(i, j + 1)])

    def node_index(self, i: int, j: int) -> int:
        return j * (self.nx + 1) + i

    def _edofs(self, conn: Sequence[int]) -> List[int]:
        d: List[int] = []
        for n in conn:
            d += [3 * n, 3 * n + 1, 3 * n + 2]
        return d

    def assemble(self, q_uniform: float) -> Tuple[np.ndarray, np.ndarray]:
        K = np.zeros((self.ndof, self.ndof))
        f = np.zeros(self.ndof)
        ke = self.plate.element_stiffness(self.a, self.b)
        fe = self.plate.element_load(self.a, self.b, q_uniform)
        for conn in self.connectivity:
            d = self._edofs(conn)
            K[np.ix_(d, d)] += ke
            f[d] += fe
        return K, f

    def simply_supported_dofs(self) -> List[int]:
        """w = 0 on every boundary node (slopes remain free)."""
        out = []
        for j in range(self.ny + 1):
            for i in range(self.nx + 1):
                if i in (0, self.nx) or j in (0, self.ny):
                    out.append(3 * self.node_index(i, j))
        return out

    def solve_uniform(self, q_uniform: float) -> np.ndarray:
        K, f = self.assemble(q_uniform)
        free = np.setdiff1d(np.arange(self.ndof),
                            np.asarray(self.simply_supported_dofs()))
        u = np.zeros(self.ndof)
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        return u

    def _center_element(self):
        i = (self.nx - 1) // 2
        j = (self.ny - 1) // 2
        elem = self.connectivity[j * self.nx + i]
        xi = 2.0 * (0.5 * self.Lx - i * self.a) / self.a - 1.0
        eta = 2.0 * (0.5 * self.Ly - j * self.b) / self.b - 1.0
        return elem, xi, eta

    def center_deflection(self, u: np.ndarray) -> float:
        elem, xi, eta = self._center_element()
        return self.plate.deflection(self.a, self.b, xi, eta,
                                     u[self._edofs(elem)])

    def center_curvatures(self, u: np.ndarray) -> np.ndarray:
        elem, xi, eta = self._center_element()
        return self.plate.curvatures(self.a, self.b, xi, eta,
                                     u[self._edofs(elem)])

    def centerline(self, u: np.ndarray):
        """(x, w) along the mid-line y = Ly/2 (odd meshes: exact center)."""
        j = self.ny // 2
        xs, ws = [], []
        for i in range(self.nx + 1):
            xs.append(i * self.a)
            ws.append(u[3 * self.node_index(i, j)])
        return np.asarray(xs), np.asarray(ws)


# =====================================================================
# 3. MECHANICAL VIBRATIONS
# =====================================================================
def modal_frequencies(M: np.ndarray, K: np.ndarray
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Generalized eigenproblem K phi = w^2 M phi (M SPD).

    Returns (frequencies [Hz] ascending, mass-normalized mode matrix).
    """
    M = np.asarray(M, dtype=float)
    K = np.asarray(K, dtype=float)
    if M.shape != K.shape or M.ndim != 2:
        raise ValueError("M and K must be square matrices of equal size")
    w, phi = linalg.eigh(K, M)
    return np.sqrt(np.clip(w, 0.0, None)) / (2.0 * np.pi), phi


def rayleigh_damping(M: np.ndarray, K: np.ndarray, zeta: float,
                     omega_a: float, omega_b: float
                     ) -> Tuple[np.ndarray, float, float]:
    """C = alpha M + beta K matching damping ratio zeta at two frequencies."""
    A = np.array([[1.0 / (2.0 * omega_a), omega_a / 2.0],
                  [1.0 / (2.0 * omega_b), omega_b / 2.0]])
    alpha, beta = np.linalg.solve(A, np.array([zeta, zeta]))
    return alpha * M + beta * K, float(alpha), float(beta)


def damping_from_log_decrement(t: np.ndarray, x: np.ndarray) -> float:
    """Estimate the damping ratio from successive positive peaks of a decay."""
    peaks, _ = find_peaks(np.asarray(x))
    if peaks.size < 2:
        raise ValueError("need at least two positive peaks")
    amps = np.asarray(x)[peaks]
    delta = float(np.mean(np.log(amps[:-1] / amps[1:])))
    return delta / math.sqrt(4.0 * math.pi ** 2 + delta ** 2)


@dataclass
class SDOFSystem:
    """Classical single-degree-of-freedom oscillator (SI units)."""
    mass: float
    stiffness: float
    damping: float = 0.0

    def __post_init__(self) -> None:
        if self.mass <= 0 or self.stiffness <= 0 or self.damping < 0:
            raise ValueError("invalid SDOF parameters")

    @classmethod
    def from_natural_frequency(cls, mass: float, f_hz: float,
                               zeta: float = 0.0) -> "SDOFSystem":
        wn = 2.0 * math.pi * f_hz
        k = mass * wn * wn
        return cls(mass, k, 2.0 * zeta * math.sqrt(k * mass))

    @property
    def omega_n(self) -> float:
        return math.sqrt(self.stiffness / self.mass)

    @property
    def f_n(self) -> float:
        return self.omega_n / (2.0 * math.pi)

    @property
    def zeta(self) -> float:
        return self.damping / (2.0 * math.sqrt(self.stiffness * self.mass))

    @property
    def omega_d(self) -> float:
        return self.omega_n * math.sqrt(max(1.0 - self.zeta ** 2, 0.0))

    @property
    def f_d(self) -> float:
        return self.omega_d / (2.0 * math.pi)

    def free_response(self, t: np.ndarray, x0: float, v0: float
                      ) -> Tuple[np.ndarray, np.ndarray]:
        """Analytic underdamped free response; state-space otherwise."""
        t = np.asarray(t, dtype=float)
        wn, z = self.omega_n, self.zeta
        if z < 1.0:
            wd = self.omega_d
            B = (v0 + z * wn * x0) / wd
            x = np.exp(-z * wn * t) * (x0 * np.cos(wd * t) + B * np.sin(wd * t))
            v = np.exp(-z * wn * t) * ((B * wd - z * wn * x0) * np.cos(wd * t)
                                       - (z * wn * B + x0 * wd) * np.sin(wd * t))
            return x, v
        x, v = self.forced_response(t, np.zeros_like(t), x0, v0)
        return x, v

    def _state_space(self):
        A = np.array([[0.0, 1.0],
                      [-self.stiffness / self.mass, -self.damping / self.mass]])
        B = np.array([[0.0], [1.0 / self.mass]])
        return A, B

    def forced_response(self, t: np.ndarray, force: np.ndarray,
                        x0: float = 0.0, v0: float = 0.0
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """Response (x, v) to an arbitrary force history via state-space."""
        t = np.asarray(t, dtype=float)
        U = np.asarray(force, dtype=float).reshape(-1, 1)
        if U.shape[0] != t.size:
            raise ValueError("force history length must match t")
        A, B = self._state_space()
        sys = StateSpace(A, B, np.eye(2), np.zeros((2, 1)))
        _, _, xs = lsim(sys, U, t, np.array([x0, v0]))
        return xs[:, 0], xs[:, 1]

    def step_response(self, t: np.ndarray, F0: float,
                      x0: float = 0.0, v0: float = 0.0
                      ) -> Tuple[np.ndarray, np.ndarray]:
        return self.forced_response(t, np.full_like(np.asarray(t, float), F0),
                                    x0, v0)

    def receptance(self, omega: float) -> complex:
        """Displacement / force transfer function H(omega) [m/N]."""
        return 1.0 / (self.stiffness - self.mass * omega ** 2
                      + 1j * self.damping * omega)


def mdof_state_space(M: np.ndarray, C: np.ndarray, K: np.ndarray,
                     input_matrix: Optional[np.ndarray] = None
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """State-space (A, B) for  x = [q; qdot],  M q'' + C q' + K q = B_f u."""
    M = np.asarray(M, float)
    C = np.asarray(C, float)
    K = np.asarray(K, float)
    n = M.shape[0]
    Bf = np.eye(n) if input_matrix is None else np.asarray(input_matrix, float)
    Minv = np.linalg.inv(M)
    A = np.zeros((2 * n, 2 * n))
    A[:n, n:] = np.eye(n)
    A[n:, :n] = -Minv @ K
    A[n:, n:] = -Minv @ C
    B = np.vstack([np.zeros((n, Bf.shape[1])), Minv @ Bf])
    return A, B


def mdof_response(M: np.ndarray, C: np.ndarray, K: np.ndarray,
                  t: np.ndarray, force: Optional[np.ndarray] = None,
                  q0: Optional[np.ndarray] = None,
                  v0: Optional[np.ndarray] = None,
                  input_matrix: Optional[np.ndarray] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Time histories (q, v) of shape (len(t), n) via scipy.signal.lsim."""
    M = np.asarray(M, float)
    t = np.asarray(t, dtype=float)
    n = M.shape[0]
    A, B = mdof_state_space(M, C, K, input_matrix)
    n_in = B.shape[1]
    U = (np.zeros((t.size, n_in)) if force is None
         else np.asarray(force, float))
    if U.ndim == 1:
        U = U.reshape(-1, 1)
    if U.shape != (t.size, n_in):
        raise ValueError("force array must be (len(t), n_inputs)")
    q0v = np.zeros(n) if q0 is None else np.asarray(q0, float)
    v0v = np.zeros(n) if v0 is None else np.asarray(v0, float)
    sys = StateSpace(A, B, np.eye(2 * n), np.zeros((2 * n, n_in)))
    _, _, xs = lsim(sys, U, t, np.concatenate([q0v, v0v]))
    return xs[:, :n], xs[:, n:]


def mdof_receptance(M: np.ndarray, C: np.ndarray, K: np.ndarray,
                    omega: float) -> np.ndarray:
    """H(omega) = (K - w^2 M + i w C)^-1  (full receptance matrix)."""
    M = np.asarray(M, float)
    return np.linalg.solve(np.asarray(K, float) - omega ** 2 * M
                           + 1j * omega * np.asarray(C, float), np.eye(M.shape[0]))


# =====================================================================
# 4. FATIGUE & FRACTURE MECHANICS
# =====================================================================
@dataclass(frozen=True)
class SNCurve:
    """Basquin power law  S_a = S_f * N^b  over [N1, N2] (finite life)."""
    S_f: float
    b: float
    N1: float = 1.0e3
    N2: float = 1.0e6

    @classmethod
    def from_two_points(cls, S1: float, N1: float, S2: float, N2: float
                        ) -> "SNCurve":
        if not (S1 > S2 > 0 and N2 > N1 > 0):
            raise ValueError("need S1 > S2 > 0 and N2 > N1 > 0")
        b = math.log(S2 / S1) / math.log(N2 / N1)
        return cls(S1 * N1 ** (-b), b, N1, N2)

    def amplitude(self, N: float) -> float:
        """Stress amplitude at N cycles (clamped to the fitted band)."""
        Nc = min(max(float(N), self.N1), self.N2)
        return self.S_f * Nc ** self.b

    def cycles(self, S_a: float) -> float:
        """Cycles to failure; returns N1 above the band, inf below the knee."""
        if S_a <= 0:
            return math.inf
        if S_a >= self.amplitude(self.N1):
            return self.N1
        if S_a <= self.amplitude(self.N2):
            return math.inf
        return (S_a / self.S_f) ** (1.0 / self.b)


def fatigue_safety_factors(S_a: float, S_m: float, S_e: float, S_ut: float,
                           S_y: Optional[float] = None) -> Dict[str, float]:
    """Mean-stress correction safety factors (>1 = safe).

    Tensile mean stress is assumed (pass |S_m| for compressive means, which
    these classical criteria treat conservatively as zero or tensile).
    """
    for name, v in (("S_a", S_a), ("S_e", S_e), ("S_ut", S_ut)):
        if v <= 0:
            raise ValueError(f"{name} must be positive")
    if S_m < 0:
        S_m = abs(S_m)
    goodman = 1.0 / (S_a / S_e + S_m / S_ut)
    gerber = 1.0 / (S_a / S_e + (S_m / S_ut) ** 2)
    out = {"goodman": goodman, "gerber": gerber}
    if S_y is not None and S_y > 0:
        out["soderberg"] = 1.0 / (S_a / S_e + S_m / S_y)
        out["yielding"] = S_y / (S_a + S_m)
        out["modified_goodman"] = min(goodman, out["yielding"])
    return out


@dataclass
class ParisLaw:
    """Paris crack-growth law  da/dN = C (dK)^m  (dK in MPa*sqrt(m))."""
    C: float
    m: float
    Y: float = 1.0          # geometry / correction factor

    def __post_init__(self) -> None:
        if self.C <= 0 or self.m <= 0 or self.Y <= 0:
            raise ValueError("C, m and Y must be positive")

    def growth_rate(self, dK: float) -> float:
        """da/dN [m/cycle] for stress-intensity range dK."""
        return 0.0 if dK <= 0 else self.C * dK ** self.m

    def delta_K(self, d_sigma: float, a: float) -> float:
        return self.Y * d_sigma * math.sqrt(math.pi * a)

    def critical_size(self, K_IC: float, sigma_max: float) -> float:
        """Critical crack length from K_I = K_IC (uniform tension)."""
        if K_IC <= 0 or sigma_max <= 0:
            raise ValueError("K_IC and sigma_max must be positive")
        return (K_IC / (self.Y * sigma_max)) ** 2 / math.pi

    def life(self, a0: float, a_c: float, d_sigma: float) -> float:
        """Integrated cycles from a0 to a_c under constant d_sigma."""
        if not (0.0 < a0 < a_c):
            raise ValueError("need 0 < a0 < a_c")

        def integrand(a: float) -> float:
            return 1.0 / (self.C * (self.Y * d_sigma
                                    * math.sqrt(math.pi * a)) ** self.m)

        val, _ = integrate.quad(integrand, a0, a_c, limit=200)
        return float(val)

    def growth_history(self, a0: float, a_c: float, d_sigma: float,
                       n_points: int = 200) -> Tuple[np.ndarray, np.ndarray]:
        """(a(N), N) arrays for plotting crack propagation."""
        a = np.linspace(a0, a_c, int(n_points))
        N = np.zeros_like(a)

        def integrand(ai: float) -> float:
            return 1.0 / (self.C * (self.Y * d_sigma
                                    * math.sqrt(math.pi * ai)) ** self.m)

        for i in range(1, a.size):
            N[i] = N[i - 1] + integrate.quad(integrand, a[i - 1], a[i])[0]
        return a, N


# =====================================================================
# 5. STRUCTURAL OPTIMIZATION
# =====================================================================
@dataclass
class SimplySupportedBeamProblem:
    """Weight-minimal rectangular section of a simply supported beam with a
    central point load P, span L (design vector x = [b, h])."""

    span: float = 3.0                 # [m]
    load: float = 10.0e3              # [N]
    E: float = 210.0e9                # [Pa]
    sigma_allow: float = 150.0e6      # [Pa]
    delta_allow: float = 5.0e-3       # [m]
    rho: float = 7850.0               # [kg/m^3]
    min_aspect: float = 0.30          # b/h >= 0.3 (lateral stability)

    def _bh(self, x) -> Tuple[float, float]:
        b, h = float(x[0]), float(x[1])
        if b <= 0 or h <= 0:
            raise ValueError("section dimensions must be positive")
        return b, h

    def max_moment(self) -> float:
        return self.load * self.span / 4.0

    def bending_stress(self, b: float, h: float) -> float:
        return 6.0 * self.max_moment() / (b * h * h)      # sigma = M c / I

    def deflection(self, b: float, h: float) -> float:
        return self.load * self.span ** 3 / (4.0 * self.E * b * h ** 3)

    def mass(self, b: float, h: float) -> float:
        return self.rho * b * h * self.span

    def objective(self, x) -> float:
        b, h = self._bh(x)
        return b * h

    def objective_grad(self, x) -> np.ndarray:
        _, h = self._bh(x)
        return np.array([h, float(x[0])])

    def constraints(self, x) -> np.ndarray:
        """Normalized inequality constraints g(x) >= 0."""
        b, h = self._bh(x)
        s = self.bending_stress(b, h)
        d = self.deflection(b, h)
        return np.array([1.0 - s / self.sigma_allow,
                         1.0 - d / self.delta_allow,
                         b / h - self.min_aspect])

    def constraint_jac(self, x) -> np.ndarray:
        b, h = self._bh(x)
        s = self.bending_stress(b, h)
        d = self.deflection(b, h)
        return np.array([
            [s / (self.sigma_allow * b), 2.0 * s / (self.sigma_allow * h)],
            [d / (self.delta_allow * b), 3.0 * d / (self.delta_allow * h)],
            [1.0 / h, -b / h ** 2]])

    def solve(self, x0: Sequence[float] = (0.06, 0.12)):
        """SLSQP sizing optimization with analytic gradients."""
        res = optimize.minimize(
            self.objective, np.asarray(x0, dtype=float),
            jac=self.objective_grad, method="SLSQP",
            bounds=optimize.Bounds([5.0e-3, 2.0e-2], [0.25, 0.50]),
            constraints=[{"type": "ineq", "fun": self.constraints,
                          "jac": self.constraint_jac}],
            options={"maxiter": 300, "ftol": 1e-12})
        return res


@dataclass
class GAResult:
    x: np.ndarray
    fitness: float
    best_history: np.ndarray
    mean_history: np.ndarray


class GeneticAlgorithm:
    """Real-coded genetic algorithm (minimization).

    Tournament selection, BLX-alpha (alpha = 0.5) crossover, Gaussian
    mutation and elitism.  ``bounds``: array-like (d, 2) of [lb, ub] pairs.
    """

    def __init__(self, fitness: Callable[[np.ndarray], float],
                 bounds, pop_size: int = 32, generations: int = 50,
                 crossover_rate: float = 0.9, mutation_rate: float = 0.25,
                 mutation_scale: float = 0.15, tournament_size: int = 3,
                 elitism: int = 2, seed: int = 0) -> None:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError("bounds must have shape (d, 2)")
        if np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("each bound must satisfy lb < ub")
        if pop_size < 4 or generations < 1:
            raise ValueError("pop_size >= 4 and generations >= 1 required")
        self.fitness = fitness
        self.bounds = bounds
        self.d = bounds.shape[0]
        self.lb, self.ub = bounds[:, 0], bounds[:, 1]
        self.pop_size, self.generations = int(pop_size), int(generations)
        self.crossover_rate = crossover_rate
        self.mutation_rate, self.mutation_scale = mutation_rate, mutation_scale
        self.tournament_size, self.elitism = int(tournament_size), int(elitism)
        self.rng = np.random.default_rng(seed)

    def _evaluate(self, pop: np.ndarray) -> np.ndarray:
        fits = np.full(len(pop), math.inf)
        for i, x in enumerate(pop):
            try:
                val = float(self.fitness(x))
            except Exception:
                val = math.inf
            if not math.isfinite(val):
                val = math.inf
            fits[i] = val
        return fits

    def _tournament(self, fits: np.ndarray) -> int:
        idx = self.rng.integers(0, len(fits), self.tournament_size)
        return int(idx[np.argmin(fits[idx])])

    def _crossover(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        d = hi - lo
        child = self.rng.uniform(lo - 0.5 * d, hi + 0.5 * d)
        return np.clip(child, self.lb, self.ub)

    def _mutate(self, child: np.ndarray) -> np.ndarray:
        if self.rng.random() < self.mutation_rate:
            child = child + self.rng.normal(0.0, 1.0, self.d) \
                * self.mutation_scale * (self.ub - self.lb)
        return np.clip(child, self.lb, self.ub)

    def run(self) -> GAResult:
        pop = self.lb + self.rng.random((self.pop_size, self.d)) \
            * (self.ub - self.lb)
        fits = self._evaluate(pop)
        best_hist, mean_hist = [], []
        for _ in range(self.generations):
            order = np.argsort(fits)
            pop, fits = pop[order], fits[order]
            best_hist.append(fits[0])
            mean_hist.append(float(np.mean(fits)))
            offspring = [p.copy() for p in pop[:self.elitism]]
            while len(offspring) < self.pop_size:
                p1 = pop[self._tournament(fits)]
                p2 = pop[self._tournament(fits)]
                child = (self._crossover(p1, p2)
                         if self.rng.random() < self.crossover_rate
                         else p1.copy())
                offspring.append(self._mutate(child))
            pop = np.array(offspring)
            fits = self._evaluate(pop)
        order = np.argsort(fits)
        pop, fits = pop[order], fits[order]
        best_hist.append(fits[0])
        mean_hist.append(float(np.mean(fits)))
        return GAResult(pop[0].copy(), float(fits[0]),
                        np.asarray(best_hist), np.asarray(mean_hist))


# =====================================================================
# 6. ROTORDYNAMICS
# =====================================================================
@dataclass
class JeffcottRotor:
    """Laval / Jeffcott rotor: rigid disc on a massless flexible shaft."""

    mass: float                 # [kg]
    stiffness: float            # shaft lateral stiffness [N/m]
    damping: float = 0.0        # [N s/m]
    eccentricity: float = 0.0   # mass eccentricity [m]

    @classmethod
    def from_critical_speed(cls, mass: float, rpm: float, zeta: float = 0.0,
                            eccentricity: float = 0.0) -> "JeffcottRotor":
        wn = rpm * 2.0 * math.pi / 60.0
        k = mass * wn * wn
        return cls(mass, k, 2.0 * zeta * math.sqrt(k * mass), eccentricity)

    @property
    def omega_n(self) -> float:
        return math.sqrt(self.stiffness / self.mass)

    @property
    def critical_speed_rpm(self) -> float:
        return self.omega_n * 60.0 / (2.0 * math.pi)

    @property
    def zeta(self) -> float:
        return self.damping / (2.0 * math.sqrt(self.stiffness * self.mass))

    def response(self, omega: float) -> Tuple[float, float, float]:
        """Steady unbalance whirl: (amplitude [m], phase lag [deg], X/e)."""
        r = omega / self.omega_n
        denom = math.sqrt((1.0 - r * r) ** 2 + (2.0 * self.zeta * r) ** 2)
        ratio = r * r / denom
        phase = math.degrees(math.atan2(2.0 * self.zeta * r, 1.0 - r * r))
        return self.eccentricity * ratio, phase, ratio


@dataclass
class RigidDiscRotor:
    """Rigid disc centered between two identical isotropic bearings.

    4 DOF: q = [x, y, theta_x, theta_y]; gyroscopics split the conical modes.
    """

    mass: float    # [kg]
    Id: float      # diametral inertia about in-plane axes [kg m^2]
    Ip: float      # polar inertia about the spin axis [kg m^2]
    kb: float      # stiffness per bearing [N/m]
    a: float       # half distance between bearings [m]

    def matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        M = np.diag([self.mass, self.mass, self.Id, self.Id])
        kt = 2.0 * self.kb
        K = np.diag([kt, kt, kt * self.a ** 2, kt * self.a ** 2])
        G = np.zeros((4, 4))
        G[2, 3] = self.Ip
        G[3, 2] = -self.Ip
        return M, K, G

    def natural_frequencies(self, omega_spin: float) -> np.ndarray:
        """Four positive whirl frequencies at spin speed omega_spin [rad/s]."""
        M, K, G = self.matrices()
        Minv = np.linalg.inv(M)
        A = np.block([[np.zeros((4, 4)), np.eye(4)],
                      [-Minv @ K, -Minv @ (omega_spin * G)]])
        imag = np.linalg.eigvals(A).imag
        tol = 1e-8 * max(1.0, float(np.max(np.abs(imag))))
        pos = np.sort(imag[imag > tol])
        if pos.size != 4:
            raise RuntimeError("unexpected gyroscopic eigenvalue structure")
        return pos

    def campbell(self, speeds: np.ndarray) -> np.ndarray:
        """Array (len(speeds), 4) of natural frequencies vs spin speed."""
        return np.array([self.natural_frequencies(float(s))
                         for s in np.asarray(speeds)])


# =====================================================================
# 7. CONTACT MECHANICS (HERTZIAN THEORY)
# =====================================================================
def effective_modulus(E1: float, nu1: float, E2: float,
                      nu2: float) -> float:
    """1/E* = (1-nu1^2)/E1 + (1-nu2^2)/E2  [Pa]."""
    for E, nu in ((E1, nu1), (E2, nu2)):
        if E <= 0 or not -1.0 < nu < 0.5:
            raise ValueError("invalid material constants")
    return 1.0 / ((1.0 - nu1 ** 2) / E1 + (1.0 - nu2 ** 2) / E2)


def effective_radius(R1: float, R2: float) -> float:
    """1/R* = 1/R1 + 1/R2 (concave mating surface: pass negative radius)."""
    if R1 <= 0 or R2 <= 0:
        raise ValueError("radii must be positive (use sign for concavity)")
    return 1.0 / (1.0 / R1 + 1.0 / R2)


@dataclass(frozen=True)
class HertzPointResult:
    force: float
    radius_eff: float
    modulus_eff: float
    contact_radius: float     # a [m]
    peak_pressure: float      # p_max [Pa]
    approach: float           # delta [m]
    contact_area: float       # [m^2]
    tau_max: float            # max subsurface shear [Pa]
    depth_tau_max: float      # depth of tau_max [m]


@dataclass(frozen=True)
class HertzLineResult:
    force: float
    half_width: float          # b [m]
    peak_pressure: float       # p_max [Pa]
    tau_max: float
    depth_tau_max: float


def hertz_point_contact(F: float, R_eff: float,
                        E_eff: float) -> HertzPointResult:
    """Sphere-on-flat (or two spheres via R*): Hertz point contact."""
    if F <= 0 or R_eff <= 0 or E_eff <= 0:
        raise ValueError("F, R_eff and E_eff must be positive")
    a = (3.0 * F * R_eff / (4.0 * E_eff)) ** (1.0 / 3.0)
    p_max = 3.0 * F / (2.0 * math.pi * a * a)
    return HertzPointResult(F, R_eff, E_eff, a, p_max,
                            a * a / R_eff, math.pi * a * a,
                            0.31 * p_max, 0.48 * a)


def hertz_line_contact(F: float, R_eff: float, E_eff: float,
                       length: float) -> HertzLineResult:
    """Cylinder-on-flat line contact of axial length `length`."""
    if F <= 0 or R_eff <= 0 or E_eff <= 0 or length <= 0:
        raise ValueError("F, R_eff, E_eff and length must be positive")
    b = math.sqrt(4.0 * F * R_eff / (math.pi * E_eff * length))
    p_max = 2.0 * F / (math.pi * b * length)
    return HertzLineResult(F, b, p_max, 0.30 * p_max, 0.78 * b)


# =====================================================================
# DEMO DRIVER
# =====================================================================
def demo_stress_and_failure() -> None:
    _hr("1 | STRESS TRANSFORMATION, MOHR'S CIRCLE & FAILURE THEORIES")
    s = PlaneStress(120.0, -70.0, 45.0)                       # MPa
    print(f"  Plane stress (MPa)      : sx={s.sigma_x:g}, sy={s.sigma_y:g}, "
          f"txy={s.tau_xy:g}")
    s1, s2 = s.principal
    print(f"  Principal stresses (MPa) : s1={s1:.2f}, s2={s2:.2f} "
          f"(theta_p = {s.principal_angle_deg:.2f} deg)")
    print(f"  Von Mises (MPa)          : {s.von_mises:.2f}")
    print(f"  Tresca  (MPa)            : {s.tresca:.2f}")
    st = s.transformed(30.0)
    print(f"  Rotated 30 deg (MPa)     : sx'={st.sigma_x:.2f}, "
          f"sy'={st.sigma_y:.2f}, txy'={st.tau_xy:.2f}")
    Sy = 250.0
    for k, v in s.ductile_safety_factors(Sy).items():
        print(f"  ductile  n[{k:<10s}]      = {v:.3f}   (Sy = {Sy:g} MPa)")
    Sut, Suc = 210.0, 760.0                                   # gray cast iron
    for k, v in s.brittle_safety_factors(Sut, Suc).items():
        print(f"  brittle  n[{k:<14s}]   = {v:.3f}   (Sut={Sut:g}, Suc={Suc:g} MPa)")

    E_MPa, nu = 210.0e3, 0.29
    G_MPa = E_MPa / (2.0 * (1.0 + nu))
    ex = (s.sigma_x - nu * s.sigma_y) / E_MPa
    ey = (s.sigma_y - nu * s.sigma_x) / E_MPa
    gam = s.tau_xy / G_MPa
    e1, e2, th_e = principal_strains(ex, ey, gam)
    print(f"  Principal strains       : e1={e1:.4e}, e2={e2:.4e} "
          f"(theta = {th_e:.2f} deg)")
    sx_b, sy_b, txy_b = hooke_plane_stress(E_MPa, nu, e1, e2, 0.0)
    print(f"  Hooke check along e1     : sx={sx_b:.2f}, sy={sy_b:.2f} MPa "
          "(expect s1, s2)")

    fig, ax = plt.subplots(figsize=(7.0, 6.0), constrained_layout=True)
    s.plot_mohrs_circle(ax, unit="(MPa)")
    _save(fig, "01_mohrs_circle.png")


def demo_fea_truss() -> None:
    _hr("2A | FEA - 2-D TRUSS: displacements, reactions, member forces")
    nodes = [Node(0.0, 0.0), Node(2.0, 0.0), Node(1.0, 1.0)]
    E, A = 200.0e9, 1.0e-3
    elements = [TrussElement2D(0, 2, E, A),
                TrussElement2D(1, 2, E, A),
                TrussElement2D(0, 1, E, A)]
    truss = Truss2D(nodes, elements)
    res = truss.solve(loads={2: (30.0e3, -40.0e3)},
                      fixed=[(0, "x"), (0, "y"), (1, "y")])

    print("  Nodal displacements (mm):")
    for i, (ux, uy) in enumerate(res.displacements * 1.0e3):
        print(f"   node {i}: ux = {ux:10.5f}   uy = {uy:10.5f}")
    print("  Support reactions (kN):")
    for i, (rx, ry) in enumerate(res.reactions / 1.0e3):
        print(f"   node {i}: Rx = {rx:9.3f}   Ry = {ry:9.3f}")
    tot = res.reactions.sum(axis=0)
    print(f"   global equilibrium: sum Rx = {tot[0]:+.3e} N, "
          f"sum Ry = {tot[1]:+.3e} N")

    # hand solution by statics (statically determinate 3-bar truss)
    hand = np.array([10.0e3 / math.sqrt(2.0), 35.0e3 * math.sqrt(2.0), 35.0e3])
    print("  Member forces (kN) [FEA vs statics] and stresses (MPa):")
    for i, (n_fe, n_h) in enumerate(zip(res.member_forces, hand)):
        err = abs(n_fe - n_h) / abs(n_h) * 100.0
        print(f"   member {i}: N = {n_fe / 1e3:8.3f} vs {n_h / 1e3:8.3f}"
              f"   (err {err:.2e} %)   sigma = {res.member_stresses[i] / 1e6:7.2f}")
    print(f"  Residual ||K u - f|| on free dofs : {res.residual_norm:.3e} N")
    print(f"  Total structural mass             : {truss.mass(7850.0):.2f} kg")

    xy = np.array([[n.x, n.y] for n in truss.nodes])
    scale = 0.2 / max(np.max(np.linalg.norm(res.displacements, axis=1)), 1e-30)
    fig, ax = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
    for i, e in enumerate(truss.elements):
        p = xy[[e.ni, e.nj]]
        ax.plot(p[:, 0], p[:, 1], "-", color="0.65", lw=4, label="undeformed" if i == 0 else None)
        pd = (xy + scale * res.displacements)[[e.ni, e.nj]]
        color = "crimson" if res.member_forces[i] > 0 else "steelblue"
        ax.plot(pd[:, 0], pd[:, 1], "--", color=color, lw=2,
                label="deformed (tension)" if i == 0 and color == "crimson"
                else ("deformed (compression)" if i == 1 else None))
    for i, (x, y) in enumerate(xy):
        ax.annotate(f"n{i}", (x, y), textcoords="offset points", xytext=(6, 6))
    ax.annotate("P = (30 kN, -40 kN)", xy=xy[2] + scale * res.displacements[2],
                textcoords="offset points", xytext=(10, -20), color="k")
    ax.set_aspect("equal")
    ax.set_title(f"3-bar truss, deformed shape x{scale:.0f}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, "02_truss_deformed.png")


def demo_fea_frame() -> None:
    _hr("2B | FEA - EULER-BERNOULLI FRAME: cantilever statics + modal")
    L, P = 2.0, 5.0e3
    E, rho = 210.0e9, 7850.0
    b, h = 0.04, 0.08
    A, I = b * h, b * h ** 3 / 12.0
    ne = 4
    nodes = [Node(x, 0.0) for x in np.linspace(0.0, L, ne + 1)]
    els = [FrameElement2D(i, i + 1, E, A, I, rho) for i in range(ne)]
    frame = Frame2D(nodes, els)
    fixed = [(0, "x"), (0, "y"), (0, "rz")]

    res = frame.solve_static(loads={ne: (0.0, -P, 0.0)}, fixed=fixed)
    d_th = P * L ** 3 / (3.0 * E * I)
    t_th = P * L ** 2 / (2.0 * E * I)
    ux, uy, th = res.displacements[-1]
    print(f"  Tip deflection : FE = {uy * 1e3:9.4f} mm | theory = "
          f"{-d_th * 1e3:9.4f} mm | err = {abs(uy + d_th) / d_th:.2e}")
    print(f"  Tip rotation   : FE = {th:9.6f} rad | theory = "
          f"{-t_th:9.6f} rad | err = {abs(th + t_th) / t_th:.2e}")
    rx, ry, mz = res.reactions[0]
    print(f"  Wall reactions : Rx = {rx:.3f} N, Ry = {ry:.3f} N "
          f"(expect {P:.1f}), Mz = {mz:.2f} N m (expect {P * L:.1f})")
    assert np.isclose(ry, P, rtol=1e-8) and np.isclose(mz, P * L, rtol=1e-8)
    print(f"  Static verification (reaction equilibrium): PASS")

    freqs, modes = frame.modal(fixed, n_modes=3)
    beta = np.array([1.87510, 4.69409, 7.85476])     # cantilever beta_n L
    f_th = beta ** 2 / (2.0 * math.pi) * math.sqrt(E * I / (rho * A)) / L ** 2
    print("  Bending natural frequencies (consistent mass):")
    for i in range(3):
        err = (freqs[i] - f_th[i]) / f_th[i] * 100.0
        print(f"   mode {i + 1}: FE = {freqs[i]:8.3f} Hz | "
              f"theory = {f_th[i]:8.3f} Hz | err = {err:+6.2f} %")

    xs = np.linspace(0.0, L, ne + 1)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    for i in range(3):
        v = modes[1::3, i]
        v = v / np.max(np.abs(v))
        ax.plot(xs, v, marker="o", label=f"mode {i + 1}: {freqs[i]:.1f} Hz")
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("normalized deflection")
    ax.set_title("Cantilever mode shapes (4 frame elements)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "03_cantilever_modes.png")


def demo_fea_plate() -> None:
    _hr("2C | FEA - KIRCHHOFF PLATE BENDING (12-dof ACM element)")
    plate = KirchhoffPlate(210.0e9, 0.30, 5.0e-3)
    a = b = 0.4
    ke = plate.element_stiffness(a, b)
    corners = [(0.0, 0.0), (a, 0.0), (a, b), (0.0, b)]

    # patch test 1: w = x^2  ->  kappa = (2, 0, 0)
    q1 = np.array([[x * x, 2.0 * x, 0.0] for x, _ in corners]).ravel()
    U1_fe = 0.5 * q1 @ ke @ q1
    k1 = np.array([2.0, 0.0, 0.0])
    U1_ex = 0.5 * a * b * (k1 @ plate.D @ k1)
    # patch test 2: w = x y  ->  kappa = (0, 0, 2)
    q2 = np.array([[x * y, y, x] for x, y in corners]).ravel()
    U2_fe = 0.5 * q2 @ ke @ q2
    k2 = np.array([0.0, 0.0, 2.0])
    U2_ex = 0.5 * a * b * (k2 @ plate.D @ k2)
    assert abs(U1_fe - U1_ex) < 1e-8 * U1_ex
    assert abs(U2_fe - U2_ex) < 1e-8 * U2_ex
    print(f"  Patch tests (constant curvature / twist): PASS "
          f"(U_err = {abs(U1_fe - U1_ex) / U1_ex:.1e}, "
          f"{abs(U2_fe - U2_ex) / U2_ex:.1e})")

    L, q_load = 1.0, -1000.0               # Pa, downward (w positive up)
    D = plate.flexural_rigidity
    wc_th = 0.00406 * abs(q_load) * L ** 4 / D      # Timoshenko, nu = 0.3
    mx_th = 0.0479 * abs(q_load) * L ** 2
    print(f"  Plate: L = {L} m, h = {plate.h * 1e3:g} mm, "
          f"D = {D:.1f} N m, q = {q_load:g} Pa (SS, UDL)")
    print("  Mesh convergence for center deflection (theory "
          f"{wc_th * 1e3:.4f} mm):")
    last = None
    for n in (3, 5, 7, 9):
        model = RectPlateBendingModel(plate, L, L, n, n)
        u = model.solve_uniform(q_load)
        wc = model.center_deflection(u)
        err = (abs(wc) - wc_th) / wc_th * 100.0
        print(f"   {n}x{n} mesh : w_c = {abs(wc) * 1e3:9.5f} mm, "
              f"error = {err:+7.3f} %")
        last = model, u
    model, u = last
    kappa = model.center_curvatures(u)
    m_vec = plate.D @ kappa
    print(f"  Center moments (9x9 mesh): Mx = {abs(m_vec[0]):.2f} N m/m, "
          f"My = {abs(m_vec[1]):.2f} N m/m  (theory Mx = {mx_th:.2f})")

    xs, ws = model.centerline(u)
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.plot(xs, ws * 1e3, "o-", lw=2)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("deflection w [mm] (+ up)")
    ax.set_title("SS square plate under UDL - mid-line deflection (9x9)")
    ax.grid(alpha=0.3)
    _save(fig, "04_plate_deflection.png")


def demo_vibrations_sdof() -> None:
    _hr("3A | VIBRATIONS - SDOF: free decay, step response, FRF")
    sdof = SDOFSystem.from_natural_frequency(mass=12.0, f_hz=5.0, zeta=0.05)
    print(f"  m = {sdof.mass:g} kg, k = {sdof.stiffness:.1f} N/m, "
          f"c = {sdof.damping:.3f} N s/m")
    print(f"  f_n = {sdof.f_n:.3f} Hz, zeta = {sdof.zeta:.3f}, "
          f"f_d = {sdof.f_d:.3f} Hz, Q = {1.0 / (2.0 * sdof.zeta):.1f}")

    t = np.linspace(0.0, 1.5, 1500)
    x0 = 0.01
    x, _ = sdof.free_response(t, x0=x0, v0=0.0)
    zeta_est = damping_from_log_decrement(t, x)
    print(f"  Log-decrement damping estimate: zeta = {zeta_est:.4f} "
          f"(exact {sdof.zeta:.4f})")

    t2 = np.linspace(0.0, 2.0, 2000)
    F0 = 100.0
    xs, _ = sdof.step_response(t2, F0)
    print(f"  Step response (F0 = {F0:g} N): static = {F0 / sdof.stiffness * 1e3:.3f} mm, "
          f"peak = {np.max(xs) * 1e3:.3f} mm, final = {xs[-1] * 1e3:.3f} mm")

    f = np.linspace(0.05, 12.0, 1200)
    Hmag = np.abs([sdof.receptance(w) for w in 2.0 * np.pi * f])
    print(f"  Receptance peak |H(f_n)| = "
          f"{np.abs(sdof.receptance(sdof.omega_n)) * 1e3:.4f} mm/N "
          f"(= 1/(c w_n) = {1.0 / (sdof.damping * sdof.omega_n) * 1e3:.4f})")

    B = sdof.zeta * sdof.omega_n * x0 / sdof.omega_d
    env = math.hypot(x0, B) * np.exp(-sdof.zeta * sdof.omega_n * t)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0),
                             constrained_layout=True)
    axes[0].plot(t, x * 1e3, lw=1.4)
    axes[0].plot(t, env * 1e3, "k--", lw=0.8)
    axes[0].plot(t, -env * 1e3, "k--", lw=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("x [mm]")
    axes[0].set_title("free decay (zeta = 0.05)")
    axes[1].plot(t2, xs * 1e3, lw=1.4)
    axes[1].axhline(F0 / sdof.stiffness * 1e3, color="r", ls="--", lw=0.9,
                    label="static")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("x [mm]")
    axes[1].set_title("step response")
    axes[1].legend(fontsize=8)
    axes[2].semilogy(f, Hmag * 1e3, lw=1.4)
    axes[2].axvline(sdof.f_n, color="r", ls="--", lw=0.9, label="f_n")
    axes[2].set_xlabel("f [Hz]")
    axes[2].set_ylabel("|H| [mm/N]")
    axes[2].set_title("receptance FRF")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    _save(fig, "05_sdof_response.png")


def demo_vibrations_mdof() -> None:
    _hr("3B | VIBRATIONS - 2-DOF SHEAR BUILDING: modal + state-space")
    m, k = 1000.0, 1.5e6
    M = np.diag([m, m])
    K = k * np.array([[2.0, -1.0], [-1.0, 1.0]])
    f_hz, phi = modal_frequencies(M, K)
    w_exact = np.sqrt(k / m * np.array([(3.0 - math.sqrt(5.0)) / 2.0,
                                        (3.0 + math.sqrt(5.0)) / 2.0]))
    print("  Undamped modal analysis (vs analytic two-story shear frame):")
    for i in range(2):
        print(f"   mode {i + 1}: f = {f_hz[i]:8.4f} Hz | "
              f"exact = {w_exact[i] / (2 * math.pi):8.4f} Hz | mode = "
              f"[{phi[0, i]:+.4f}, {phi[1, i]:+.4f}]")
    orth = np.max(np.abs(phi.T @ M @ phi - np.eye(2)))
    print(f"  Mass-orthonormality check  ||phi^T M phi - I|| = {orth:.2e}")

    C, alpha, beta = rayleigh_damping(M, K, 0.04,
                                      w_exact[0], w_exact[1])
    print(f"  Rayleigh damping (zeta = 0.04 both modes): "
          f"alpha = {alpha:.4f} 1/s, beta = {beta:.3e} s")

    t = np.linspace(0.0, 2.0, 2000)
    force = np.column_stack([np.zeros_like(t), 4000.0 * np.ones_like(t)])
    q, _ = mdof_response(M, C, K, t, force=force)
    static = np.linalg.solve(K, np.array([0.0, 4000.0]))
    print("  Step load 4 kN at the top floor:")
    print(f"   static floor disp   : [{static[0] * 1e3:.3f}, "
          f"{static[1] * 1e3:.3f}] mm")
    print(f"   response at t = 2 s : [{q[-1, 0] * 1e3:.3f}, "
          f"{q[-1, 1] * 1e3:.3f}] mm")

    f = np.linspace(0.05, 15.0, 900)
    Htop = np.array([mdof_receptance(M, C, K, w)[1, 1]
                     for w in 2.0 * np.pi * f])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4),
                             constrained_layout=True)
    axes[0].plot(t, q[:, 0] * 1e3, lw=1.4, label="floor 1")
    axes[0].plot(t, q[:, 1] * 1e3, lw=1.4, label="floor 2")
    axes[0].axhline(static[0] * 1e3, color="0.5", ls=":", lw=0.8)
    axes[0].axhline(static[1] * 1e3, color="0.5", ls=":", lw=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("displacement [mm]")
    axes[0].set_title("damped step response (state-space)")
    axes[0].legend(fontsize=8)
    axes[1].semilogy(f, np.abs(Htop) * 1e3, lw=1.4)
    for fh in f_hz:
        axes[1].axvline(fh, color="r", ls="--", lw=0.7)
    axes[1].set_xlabel("f [Hz]")
    axes[1].set_ylabel("|H_22| [mm/N]")
    axes[1].set_title("top-floor receptance")
    for ax in axes:
        ax.grid(alpha=0.3)
    _save(fig, "06_mdof_response.png")


def demo_fatigue() -> None:
    _hr("4A | FATIGUE - BASQUIN S-N CURVE & MEAN-STRESS CORRECTIONS (MPa)")
    Sut, Sy, Se = 900.0, 780.0, 400.0
    sn = SNCurve.from_two_points(0.9 * Sut, 1.0e3, Se, 1.0e6)
    print(f"  Steel: Sut = {Sut:g} MPa, Sy = {Sy:g} MPa, "
          f"corrected Se = {Se:g} MPa")
    print(f"  Basquin fit: S_a = {sn.S_f:.1f} * N^({sn.b:+.4f}) MPa "
          f"over N = [1e3, 1e6]")
    Sa_design = 500.0
    N_d = sn.cycles(Sa_design)
    print(f"  Predicted life at S_a = {Sa_design:g} MPa : {N_d:,.0f} cycles")

    S_a, S_m = 280.0, 180.0
    sfs = fatigue_safety_factors(S_a, S_m, Se, Sut, Sy)
    print(f"  Design point (S_a = {S_a:g}, S_m = {S_m:g} MPa):")
    for key in ("goodman", "gerber", "soderberg", "yielding",
                "modified_goodman"):
        print(f"   n[{key:<17s}] = {sfs[key]:7.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8),
                             constrained_layout=True)
    N = np.logspace(3, 6, 300)
    axes[0].loglog(N, sn.S_f * N ** sn.b, lw=2, label="Basquin S-N")
    axes[0].loglog([1e6, 1e8], [Se, Se], "g--", label="endurance limit")
    axes[0].plot(N_d, Sa_design, "ro", label="design point")
    axes[0].set_xlabel("cycles to failure N")
    axes[0].set_ylabel("stress amplitude [MPa]")
    axes[0].set_title("S-N curve")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)

    sm = np.linspace(0.0, Sut, 300)
    axes[1].plot(sm, Se * (1.0 - sm / Sut), lw=2, label="Goodman")
    axes[1].plot(sm, Se * (1.0 - (sm / Sut) ** 2), lw=2, label="Gerber")
    axes[1].plot(sm, Se * (1.0 - sm / Sy), lw=2, label="Soderberg")
    axes[1].plot(sm, Sy - sm, "k:", lw=1.5, label="yield line")
    axes[1].plot(S_m, S_a, "ro", label="design point")
    axes[1].set_xlabel("mean stress [MPa]")
    axes[1].set_ylabel("alternating stress [MPa]")
    axes[1].set_title("constant-life diagrams")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    _save(fig, "07_fatigue.png")


def demo_fracture() -> None:
    _hr("4B | FRACTURE - PARIS-LAW CRACK PROPAGATION LIFE")
    paris = ParisLaw(C=6.9e-12, m=3.0, Y=1.12)     # edge crack, MPa sqrt(m)
    K_IC, d_sigma, R_ratio = 80.0, 120.0, 0.1
    sigma_max = d_sigma / (1.0 - R_ratio)
    a0 = 0.5e-3
    ac = paris.critical_size(K_IC, sigma_max)
    print(f"  Paris law: da/dN = {paris.C:g} dK^{paris.m:g}, "
          f"Y = {paris.Y:g}")
    print(f"  d_sigma = {d_sigma:g} MPa, R = {R_ratio:g} -> "
          f"sigma_max = {sigma_max:.2f} MPa")
    print(f"  Initial crack  a0 = {a0 * 1e3:.2f} mm")
    print(f"  Critical crack ac = {ac * 1e3:.2f} mm  (K_IC = {K_IC:g} MPa sqrt m)")

    N_life = paris.life(a0, ac, d_sigma)
    N_closed = 2.0 / (paris.C * (paris.Y * d_sigma) ** 3 * math.pi ** 1.5) \
        * (1.0 / math.sqrt(a0) - 1.0 / math.sqrt(ac))
    print(f"  Life (quad)      N = {N_life:,.0f} cycles")
    print(f"  Life (m = 3 closed form) = {N_closed:,.0f} cycles "
          f"(diff {abs(N_life - N_closed) / N_closed:.2e})")
    print(f"  K_I at ac = {paris.Y * sigma_max * math.sqrt(math.pi * ac):.2f} "
          f"MPa sqrt m  (== K_IC by construction)")

    a_hist, N_hist = paris.growth_history(a0, ac, d_sigma, 200)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4),
                             constrained_layout=True)
    axes[0].semilogx(np.clip(N_hist, 1.0, None), a_hist * 1e3, lw=2)
    axes[0].axhline(ac * 1e3, color="r", ls="--", label="a_c")
    axes[0].set_xlabel("cycles N")
    axes[0].set_ylabel("crack length a [mm]")
    axes[0].set_title("Paris-law propagation")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    dK = np.linspace(3.0, 80.0, 300)
    axes[1].loglog(dK, paris.C * dK ** paris.m, lw=2)
    axes[1].set_xlabel("dK [MPa sqrt m]")
    axes[1].set_ylabel("da/dN [m/cycle]")
    axes[1].set_title("Paris crack-growth law")
    axes[1].grid(True, which="both", alpha=0.3)
    _save(fig, "08_crack_growth.png")


def demo_optimization_gradient() -> None:
    _hr("5A | OPTIMIZATION - SLSQP BEAM CROSS-SECTION WEIGHT MINIMIZATION")
    prob = SimplySupportedBeamProblem()
    res = prob.solve(np.array([0.06, 0.12]))
    b_opt, h_opt = res.x
    s = prob.bending_stress(b_opt, h_opt)
    d = prob.deflection(b_opt, h_opt)
    print(f"  Problem: SS beam, L = {prob.span:g} m, P = {prob.load / 1e3:g} kN "
          f"at midspan; steel E = {prob.E / 1e9:g} GPa")
    print(f"  SLSQP status: {res.status} ({res.message})")
    print(f"  Optimum section : b = {b_opt * 1e3:.2f} mm, "
          f"h = {h_opt * 1e3:.2f} mm, A = {b_opt * h_opt * 1e6:.1f} mm^2")
    print(f"  Mass            : {prob.mass(b_opt, h_opt):.2f} kg "
          f"(start: {prob.mass(0.06, 0.12):.2f} kg)")
    print(f"  Constraints     : stress {s / 1e6:.2f} MPa "
          f"({s / prob.sigma_allow * 100:.1f}% of allow), "
          f"deflection {d * 1e3:.3f} mm ({d / prob.delta_allow * 100:.1f}%), "
          f"b/h = {b_opt / h_opt:.3f} (min {prob.min_aspect})")
    print("  Active constraints at optimum: deflection and aspect ratio")

    hs = np.linspace(0.03, 0.28, 300)
    bs = np.linspace(0.004, 0.12, 300)
    HG, BG = np.meshgrid(hs, bs)
    MASS = prob.rho * BG * HG * prob.span
    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    lv = np.linspace(MASS.min(), MASS.max(), 18)
    cf = ax.contourf(HG, BG, MASS, levels=lv, cmap="viridis", alpha=0.75)
    cs = ax.contour(HG, BG, MASS, levels=lv[::3], colors="k",
                    linewidths=0.4)
    ax.clabel(cs, fmt="%.0f kg", fontsize=6)
    ax.plot(hs, 6.0 * prob.max_moment() / prob.sigma_allow / hs ** 2,
            "r-", lw=2, label="bending stress limit")
    ax.plot(hs, prob.load * prob.span ** 3
            / (4.0 * prob.E * prob.delta_allow) / hs ** 3,
            "g-", lw=2, label="deflection limit")
    ax.plot(hs, prob.min_aspect * hs, "m-", lw=2,
            label=f"aspect b/h >= {prob.min_aspect}")
    ax.plot(h_opt, b_opt, "r*", ms=16, label="optimum")
    ax.plot(0.12, 0.06, "ks", ms=7, label="start")
    ax.annotate("feasible region:\nabove all three curves",
                xy=(0.16, 0.09), fontsize=9, color="w")
    ax.set_xlim(0.03, 0.28)
    ax.set_ylim(0.004, 0.12)
    ax.set_xlabel("section height h [m]")
    ax.set_ylabel("section width b [m]")
    ax.set_title("Beam sizing: minimize mass (contours = total mass)")
    fig.colorbar(cf, ax=ax, label="mass [kg]")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, "09_beam_optimization.png")


def demo_optimization_ga() -> None:
    _hr("5B | OPTIMIZATION - GENETIC ALGORITHM TRUSS MEMBER SIZING")
    nodes = [Node(0.0, 0.0), Node(2.0, 0.0), Node(1.0, 1.0)]
    E, rho = 200.0e9, 7850.0
    sigma_allow, u_allow = 150.0e6, 5.0e-3
    Lmem = np.array([math.sqrt(2.0), math.sqrt(2.0), 2.0])
    loads, fixed = {2: (30.0e3, -40.0e3)}, [(0, "x"), (0, "y"), (1, "y")]

    def fitness(x: np.ndarray) -> float:
        els = [TrussElement2D(0, 2, E, x[0]),
               TrussElement2D(1, 2, E, x[1]),
               TrussElement2D(0, 1, E, x[2])]
        res = Truss2D(nodes, els).solve(loads, fixed)
        mass = rho * float(np.dot(x, Lmem))
        sviol = np.clip(np.abs(res.member_stresses) / sigma_allow - 1.0,
                        0.0, None).sum()
        dviol = np.clip(np.abs(res.displacements[2]) / u_allow - 1.0,
                        0.0, None).sum()
        return mass + 100.0 * (sviol + dviol)

    F_hand = np.array([10.0e3 / math.sqrt(2.0), 35.0e3 * math.sqrt(2.0),
                       35.0e3])
    A_opt = F_hand / sigma_allow
    mass_opt = rho * float(np.dot(A_opt, Lmem))
    print("  3-bar truss sizing: minimize mass s.t. |sigma| <= 150 MPa, "
          "|u| <= 5 mm")
    print(f"  Analytic optimum (determinate truss): areas = "
          f"{(A_opt * 1e6).round(2)} mm^2, mass = {mass_opt:.2f} kg")

    ga = GeneticAlgorithm(fitness, [(1.0e-5, 1.5e-3)] * 3,
                          pop_size=32, generations=45, seed=11)
    result = ga.run()
    best_x = result.x
    res = Truss2D(nodes, [TrussElement2D(0, 2, E, best_x[0]),
                          TrussElement2D(1, 2, E, best_x[1]),
                          TrussElement2D(0, 1, E, best_x[2])]).solve(loads, fixed)
    print(f"  GA optimum : areas = {(best_x * 1e6).round(2)} mm^2 "
          f"(fitness {result.fitness:.3f})")
    print(f"  GA check   : mass = {rho * float(np.dot(best_x, Lmem)):.3f} kg, "
          f"max |sigma| = {np.max(np.abs(res.member_stresses)) / 1e6:.2f} MPa, "
          f"max |u| = {np.max(np.abs(res.displacements[2])) * 1e3:.3f} mm")

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    ax.plot(result.best_history, lw=2, label="best")
    ax.plot(result.mean_history, lw=1.2, alpha=0.8, label="population mean")
    ax.axhline(mass_opt, color="k", ls="--", lw=1.2,
               label=f"analytic optimum {mass_opt:.2f} kg")
    ax.set_yscale("log")
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (mass + penalty) [kg]")
    ax.set_title("GA convergence - truss member sizing")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "10_ga_convergence.png")


def demo_rotordynamics() -> None:
    _hr("6 | ROTORDYNAMICS - JEFFCOTT ROTOR & GYROSCOPIC CAMPBELL DIAGRAM")
    rotor = JeffcottRotor.from_critical_speed(mass=18.0, rpm=2500.0,
                                               zeta=0.06,
                                               eccentricity=25.0e-6)
    print(f"  Jeffcott rotor: m = {rotor.mass:g} kg, "
          f"k = {rotor.stiffness:.3e} N/m, zeta = {rotor.zeta:g}, "
          f"e = {rotor.eccentricity * 1e6:g} um")
    print(f"  Critical speed = {rotor.critical_speed_rpm:.1f} rpm "
          f"({rotor.f_n:.2f} Hz)")
    amp, phase, ratio = rotor.response(rotor.omega_n)
    print(f"  Peak response at critical speed: X = {amp * 1e6:.1f} um "
          f"= e/(2 zeta) = {rotor.eccentricity / (2 * rotor.zeta) * 1e6:.1f} um, "
          f"phase = {phase:.1f} deg")

    rpm = np.linspace(1.0, 5000.0, 500)
    amp_um = np.empty_like(rpm)
    ph = np.empty_like(rpm)
    for i, w in enumerate(rpm * 2.0 * math.pi / 60.0):
        amp_um[i], ph[i], _ = rotor.response(w)
    fig, ax1 = plt.subplots(figsize=(8.0, 5.0), constrained_layout=True)
    ax1.plot(rpm, amp_um, lw=2, color="tab:blue")
    ax1.axvline(rotor.critical_speed_rpm, color="k", ls=":", lw=1)
    ax1.set_xlabel("rotational speed [rpm]")
    ax1.set_ylabel("whirl amplitude [um]", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(rpm, ph, "r--", lw=1.5)
    ax2.set_ylabel("phase lag [deg]", color="r")
    ax1.set_title("Jeffcott rotor unbalance response")
    ax1.grid(alpha=0.3)
    _save(fig, "11_jeffcott_response.png")

    disc = RigidDiscRotor(mass=15.0, Id=0.054, Ip=0.108,
                          kb=4.0e5, a=0.30)
    speeds = np.linspace(0.0, 1200.0, 25)
    freqs = disc.campbell(speeds)
    w_trans = math.sqrt(2.0 * disc.kb / disc.mass)
    print(f"  Rigid disc on two bearings: translation wn = "
          f"{w_trans:.1f} rad/s = {w_trans * 60 / (2 * math.pi):.0f} rpm")
    print(f"    conical modes at Omega = {speeds[-1]:.0f} rad/s: "
          f"backward = {freqs[-1, 2]:.0f} rad/s, "
          f"forward = {freqs[-1, 3]:.0f} rad/s (gyroscopic split)")
    print(f"  Translation critical speed = {w_trans:.1f} rad/s = "
          f"{w_trans * 60 / (2 * math.pi):.0f} rpm "
          "(1x line crosses translation branch)")

    fig, ax = plt.subplots(figsize=(8.0, 5.2), constrained_layout=True)
    ax.plot(speeds, freqs[:, 0], lw=2, label="translation (x & y)")
    ax.plot(speeds, freqs[:, 2], lw=2, label="conical backward")
    ax.plot(speeds, freqs[:, 3], lw=2, label="conical forward")
    ax.plot(speeds, speeds, "k--", lw=1.2, label="1x excitation")
    ax.plot(w_trans, w_trans, "ko", ms=8)
    ax.annotate("critical speed", xy=(w_trans, w_trans),
                textcoords="offset points", xytext=(12, 4))
    ax.set_xlabel("spin speed Omega [rad/s]")
    ax.set_ylabel("natural frequency [rad/s]")
    ax.set_title("Campbell diagram - rigid disc with gyroscopics")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    try:
        sec = ax.secondary_xaxis(
            "top", functions=(lambda x: x * 60.0 / (2.0 * math.pi),
                              lambda x: x * 2.0 * math.pi / 60.0))
        sec.set_xlabel("[rpm]")
    except Exception:            # pragma: no cover - old matplotlib fallback
        pass
    _save(fig, "12_campbell_diagram.png")


def demo_contact() -> None:
    _hr("7 | CONTACT MECHANICS - HERTZIAN POINT & LINE CONTACTS")
    E_star = effective_modulus(210.0e9, 0.30, 210.0e9, 0.30)
    print(f"  Effective modulus E* = {E_star:.3e} Pa "
          "(two identical steel bodies)")

    R_ball = 6.35e-3                     # 1/2 inch ball on a flat race
    ball = hertz_point_contact(500.0, R_ball, E_star)
    print("  Point contact (ball on flat), F = 500 N:")
    print(f"   contact radius a = {ball.contact_radius * 1e6:7.1f} um, "
          f"contact area = {ball.contact_area * 1e6:.2f} mm^2")
    print(f"   peak pressure p_max = {ball.peak_pressure / 1e9:.2f} GPa, "
          f"approach delta = {ball.approach * 1e6:.2f} um")
    print(f"   max subsurface shear = {ball.tau_max / 1e9:.2f} GPa at "
          f"z = {ball.depth_tau_max * 1e6:.0f} um (0.48 a)")

    roller = hertz_line_contact(3000.0, 8.0e-3, E_star, 0.025)
    print("  Line contact (roller r = 8 mm, L = 25 mm), F = 3 kN:")
    print(f"   half width b = {roller.half_width * 1e6:7.1f} um, "
          f"p_max = {roller.peak_pressure / 1e9:.3f} GPa")
    print(f"   max shear = {roller.tau_max / 1e6:.1f} MPa at "
          f"z = {roller.depth_tau_max * 1e6:.0f} um (0.78 b)")

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    r = np.linspace(-1.5 * ball.contact_radius, 1.5 * ball.contact_radius, 500)
    p = ball.peak_pressure * np.sqrt(
        np.clip(1.0 - (r / ball.contact_radius) ** 2, 0.0, None))
    ax.plot(r * 1e6, p / 1e9, lw=2,
            label=f"point: a = {ball.contact_radius * 1e6:.0f} um")
    x = np.linspace(-1.5 * roller.half_width, 1.5 * roller.half_width, 500)
    pl = roller.peak_pressure * np.sqrt(
        np.clip(1.0 - (x / roller.half_width) ** 2, 0.0, None))
    ax.plot(x * 1e6, pl / 1e9, lw=2,
            label=f"line: b = {roller.half_width * 1e6:.0f} um")
    ax.set_xlabel("surface coordinate [um]")
    ax.set_ylabel("pressure [GPa]")
    ax.set_title("Hertzian pressure distributions (semi-ellipses)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, "13_hertz_pressure.png")


# =====================================================================
# main
# =====================================================================
def main() -> None:
    """Run the full demonstration suite and write all figures."""
    os.makedirs(FIG_DIR, exist_ok=True)
    print("=" * 78)
    print("MECHPY TOOLKIT - applied mechanics / solid mechanics demo suite")
    print(f"figures will be written to: {FIG_DIR}")
    print("=" * 78)

    demos = [
        demo_stress_and_failure,
        demo_fea_truss,
        demo_fea_frame,
        demo_fea_plate,
        demo_vibrations_sdof,
        demo_vibrations_mdof,
        demo_fatigue,
        demo_fracture,
        demo_optimization_gradient,
        demo_optimization_ga,
        demo_rotordynamics,
        demo_contact,
    ]
    failures = 0
    for demo in demos:
        try:
            demo()
        except Exception:                        # keep the suite running
            failures += 1
            print(f"  !! demo '{demo.__name__}' raised an exception:")
            traceback.print_exc(limit=4)

    print("\n" + "=" * 78)
    print(f"Demo suite finished. Figures written to: {FIG_DIR}")
    if failures:
        print(f"WARNING: {failures} demo(s) raised exceptions (see above).")
    else:
        print("All demos completed successfully.")
    print("=" * 78)


if __name__ == "__main__":
    main()