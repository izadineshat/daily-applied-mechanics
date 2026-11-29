"""
Mechanical Engineering Computational Toolkit
============================================
Standalone production-ready script for applied mechanics and solid mechanics.

Modules:
- Finite Element Analysis: 2D truss and Euler-Bernoulli beam assemblers.
- Stress/Strain transformations: Mohr's circle, von Mises, Tresca.
- Mechanical Vibrations: SDOF/MDOF modal and frequency response, state-space.
- Fatigue & Fracture: S-N curves, Goodman/Gerber, Paris' law crack growth.
- Structural Optimization: beam cross-section sizing (SLSQP + real-coded GA).
- Rotordynamics & Contact: Jeffcott rotor, Hertzian contact, failure theories.

Dependencies: numpy, scipy, matplotlib
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, linalg, optimize


# ============================================================================
# Finite Element Analysis
# ============================================================================

class Truss2D:
    """Linear elastic 2D truss finite element model."""

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        E: float | Sequence[float],
        A: float | Sequence[float],
    ) -> None:
        """
        Parameters
        ----------
        nodes : (n_nodes, 2) array of [x, y] coordinates.
        elements : (n_elem, 2) array of node indices (0-based).
        E : scalar or (n_elem,) Young's modulus per element.
        A : scalar or (n_elem,) Cross-sectional area per element.
        """
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = np.asarray(elements, dtype=int)
        n_elem = self.elements.shape[0]
        self.E = np.broadcast_to(np.asarray(E, dtype=float), (n_elem,)).copy()
        self.A = np.broadcast_to(np.asarray(A, dtype=float), (n_elem,)).copy()
        self.n_nodes = self.nodes.shape[0]
        self.ndof = 2 * self.n_nodes
        self.F = np.zeros(self.ndof)
        self.prescribed: Dict[int, float] = {}
        self.K: Optional[np.ndarray] = None
        self.U: Optional[np.ndarray] = None
        self.reactions: Optional[np.ndarray] = None

    def add_force(self, node: int, fx: float = 0.0, fy: float = 0.0) -> None:
        """Add nodal force components."""
        self.F[2 * node] += fx
        self.F[2 * node + 1] += fy

    def fix(self, node: int, x: bool = True, y: bool = True, value: float = 0.0) -> None:
        """Prescribe nodal displacement(s)."""
        if x:
            self.prescribed[2 * node] = value
        if y:
            self.prescribed[2 * node + 1] = value

    def _element_stiffness(self, e: int) -> Tuple[np.ndarray, np.ndarray, float]:
        n1, n2 = self.elements[e]
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]
        dx = x2 - x1
        dy = y2 - y1
        L = float(np.hypot(dx, dy))
        if L <= 0.0:
            raise ValueError(f"Truss element {e} has zero length.")
        c = dx / L
        s = dy / L
        k_local = (self.E[e] * self.A[e] / L) * np.array(
            [[1.0, -1.0], [-1.0, 1.0]]
        )
        # Local DOFs -> global DOFs transformation
        T = np.array(
            [[c, s, 0.0, 0.0], [0.0, 0.0, c, s]]
        )
        return k_local, T, L

    def assemble(self) -> np.ndarray:
        K = np.zeros((self.ndof, self.ndof))
        for e in range(self.elements.shape[0]):
            k_local, T, _ = self._element_stiffness(e)
            k_global = T.T @ k_local @ T
            dofs = np.array(
                [
                    2 * self.elements[e, 0],
                    2 * self.elements[e, 0] + 1,
                    2 * self.elements[e, 1],
                    2 * self.elements[e, 1] + 1,
                ]
            )
            K[np.ix_(dofs, dofs)] += k_global
        self.K = K
        return K

    def solve(self) -> np.ndarray:
        if self.K is None:
            self.assemble()
        assert self.K is not None
        K = self.K.copy()
        F = self.F.copy()
        for dof, val in self.prescribed.items():
            K[dof, :] = 0.0
            K[:, dof] = 0.0
            K[dof, dof] = 1.0
            F[dof] = val
        self.U = linalg.solve(K, F, assume_a="sym")
        self.reactions = self.K @ self.U - self.F
        return self.U

    def element_forces(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.U is None:
            self.solve()
        assert self.U is not None
        n_elem = self.elements.shape[0]
        forces = np.zeros(n_elem)
        stresses = np.zeros(n_elem)
        for e in range(n_elem):
            n1, n2 = self.elements[e]
            x1, y1 = self.nodes[n1]
            x2, y2 = self.nodes[n2]
            dx = x2 - x1
            dy = y2 - y1
            L = float(np.hypot(dx, dy))
            c = dx / L
            s = dy / L
            u = self.U[[2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]]
            T = np.array([[c, s, 0.0, 0.0], [0.0, 0.0, c, s]])
            d_local = T @ u
            delta = d_local[1] - d_local[0]
            forces[e] = self.E[e] * self.A[e] * delta / L
            stresses[e] = forces[e] / self.A[e]
        return forces, stresses

    def plot_undeformed(self, ax=None) -> None:
        if ax is None:
            ax = plt.gca()
        ax.plot(self.nodes[:, 0], self.nodes[:, 1], "ko", label="Nodes")
        for e in range(self.elements.shape[0]):
            n1, n2 = self.elements[e]
            ax.plot(
                [self.nodes[n1, 0], self.nodes[n2, 0]],
                [self.nodes[n1, 1], self.nodes[n2, 1]],
                "b-",
                lw=2,
            )
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title("2D Truss - Undeformed")
        ax.grid(True)
        ax.axis("equal")


class Beam2D:
    """2D Euler-Bernoulli beam finite element model (axial + bending)."""

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        E: float | Sequence[float],
        I: float | Sequence[float],
        A: Optional[float | Sequence[float]] = None,
    ) -> None:
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = np.asarray(elements, dtype=int)
        n_elem = self.elements.shape[0]
        self.E = np.broadcast_to(np.asarray(E, dtype=float), (n_elem,)).copy()
        self.I = np.broadcast_to(np.asarray(I, dtype=float), (n_elem,)).copy()
        if A is None:
            self.A = np.ones(n_elem)
        else:
            self.A = np.broadcast_to(np.asarray(A, dtype=float), (n_elem,)).copy()
        self.n_nodes = self.nodes.shape[0]
        self.ndof = 3 * self.n_nodes
        self.F = np.zeros(self.ndof)
        self.prescribed: Dict[int, float] = {}
        self.K: Optional[np.ndarray] = None
        self.U: Optional[np.ndarray] = None
        self.reactions: Optional[np.ndarray] = None

    def add_force(self, node: int, fx: float = 0.0, fy: float = 0.0, m: float = 0.0) -> None:
        self.F[3 * node] += fx
        self.F[3 * node + 1] += fy
        self.F[3 * node + 2] += m

    def fix(self, node: int, x: bool = True, y: bool = True, rot: bool = True, value: float = 0.0) -> None:
        if x:
            self.prescribed[3 * node] = value
        if y:
            self.prescribed[3 * node + 1] = value
        if rot:
            self.prescribed[3 * node + 2] = value

    def _element_stiffness(self, e: int) -> Tuple[np.ndarray, np.ndarray]:
        n1, n2 = self.elements[e]
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]
        dx = x2 - x1
        dy = y2 - y1
        L = float(np.hypot(dx, dy))
        if L <= 0.0:
            raise ValueError(f"Beam element {e} has zero length.")
        c = dx / L
        s = dy / L
        EA_L = self.E[e] * self.A[e] / L
        EI_L3 = self.E[e] * self.I[e] / L**3
        EI_L2 = self.E[e] * self.I[e] / L**2
        EI_L = self.E[e] * self.I[e] / L
        k_local = np.array(
            [
                [EA_L, 0.0, 0.0, -EA_L, 0.0, 0.0],
                [0.0, 12.0 * EI_L3, 6.0 * EI_L2, 0.0, -12.0 * EI_L3, 6.0 * EI_L2],
                [0.0, 6.0 * EI_L2, 4.0 * EI_L, 0.0, -6.0 * EI_L2, 2.0 * EI_L],
                [-EA_L, 0.0, 0.0, EA_L, 0.0, 0.0],
                [0.0, -12.0 * EI_L3, -6.0 * EI_L2, 0.0, 12.0 * EI_L3, -6.0 * EI_L2],
                [0.0, 6.0 * EI_L2, 2.0 * EI_L, 0.0, -6.0 * EI_L2, 4.0 * EI_L],
            ]
        )
        R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        T = np.zeros((6, 6))
        T[0:3, 0:3] = R
        T[3:6, 3:6] = R
        return k_local, T

    def assemble(self) -> np.ndarray:
        K = np.zeros((self.ndof, self.ndof))
        for e in range(self.elements.shape[0]):
            k_local, T = self._element_stiffness(e)
            k_global = T.T @ k_local @ T
            n1, n2 = self.elements[e]
            dofs = np.array(
                [3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2]
            )
            K[np.ix_(dofs, dofs)] += k_global
        self.K = K
        return K

    def solve(self) -> np.ndarray:
        if self.K is None:
            self.assemble()
        assert self.K is not None
        K = self.K.copy()
        F = self.F.copy()
        for dof, val in self.prescribed.items():
            K[dof, :] = 0.0
            K[:, dof] = 0.0
            K[dof, dof] = 1.0
            F[dof] = val
        self.U = linalg.solve(K, F, assume_a="sym")
        self.reactions = self.K @ self.U - self.F
        return self.U

    def tip_deflection(self, node: Optional[int] = None) -> float:
        if self.U is None:
            self.solve()
        assert self.U is not None
        if node is None:
            node = self.n_nodes - 1
        return float(self.U[3 * node + 1])


# ============================================================================
# Stress & Strain Transformations
# ============================================================================

@dataclass
class StressState:
    sx: float = 0.0
    sy: float = 0.0
    sz: float = 0.0
    txy: float = 0.0
    tyz: float = 0.0
    txz: float = 0.0

    def tensor(self) -> np.ndarray:
        return np.array(
            [
                [self.sx, self.txy, self.txz],
                [self.txy, self.sy, self.tyz],
                [self.txz, self.tyz, self.sz],
            ]
        )

    def principal_stresses(self) -> Tuple[np.ndarray, np.ndarray]:
        vals, vecs = linalg.eigh(self.tensor())
        order = np.argsort(vals)[::-1]
        return vals[order], vecs[:, order]

    def von_mises(self) -> float:
        s = self.tensor()
        s_dev = s - np.trace(s) / 3.0 * np.eye(3)
        return float(np.sqrt(3.0 / 2.0 * np.sum(s_dev * s_dev)))

    def tresca(self) -> float:
        """Maximum shear stress = (s_max - s_min) / 2."""
        vals, _ = self.principal_stresses()
        return float(0.5 * (vals[0] - vals[2]))

    def max_principal_stress(self) -> float:
        vals, _ = self.principal_stresses()
        return float(vals[0])

    def min_principal_stress(self) -> float:
        vals, _ = self.principal_stresses()
        return float(vals[2])

    def mohr_circle_2d(self, plane: str = "xy") -> Dict[str, float]:
        if plane == "xy":
            sx, sy, t = self.sx, self.sy, self.txy
        elif plane == "yz":
            sx, sy, t = self.sy, self.sz, self.tyz
        elif plane == "xz":
            sx, sy, t = self.sx, self.sz, self.txz
        else:
            raise ValueError("plane must be 'xy', 'yz', or 'xz'")
        center = 0.5 * (sx + sy)
        radius = float(np.sqrt(((sx - sy) / 2.0) ** 2 + t**2))
        theta_p = 0.5 * np.arctan2(2.0 * t, sx - sy)
        return {
            "center": center,
            "radius": radius,
            "s1": center + radius,
            "s2": center - radius,
            "max_shear": radius,
            "theta_p_rad": theta_p,
            "theta_p_deg": float(np.degrees(theta_p)),
        }

    def transform_2d(self, theta_deg: float) -> StressState:
        """Rotate stress state in the x-y plane by theta_deg (CCW)."""
        theta = np.radians(theta_deg)
        c = np.cos(theta)
        s = np.sin(theta)
        sx_p = self.sx * c**2 + self.sy * s**2 + 2.0 * self.txy * s * c
        sy_p = self.sx * s**2 + self.sy * c**2 - 2.0 * self.txy * s * c
        txy_p = (self.sy - self.sx) * s * c + self.txy * (c**2 - s**2)
        return StressState(
            sx=sx_p,
            sy=sy_p,
            sz=self.sz,
            txy=txy_p,
            tyz=self.tyz,
            txz=self.txz,
        )


# ============================================================================
# Mechanical Vibrations
# ============================================================================

class SDOFSystem:
    """Single-degree-of-freedom damped oscillator."""

    def __init__(self, m: float, k: float, c: float = 0.0) -> None:
        self.m = m
        self.k = k
        self.c = c

    @property
    def wn(self) -> float:
        return float(np.sqrt(self.k / self.m))

    @property
    def zeta(self) -> float:
        return float(self.c / (2.0 * np.sqrt(self.m * self.k)))

    @property
    def wd(self) -> float:
        return float(self.wn * np.sqrt(max(0.0, 1.0 - self.zeta**2)))

    def free_response(self, t: np.ndarray, x0: float, v0: float) -> np.ndarray:
        zeta = self.zeta
        wn = self.wn
        if zeta < 1.0:
            wd = self.wd
            x = np.exp(-zeta * wn * t) * (
                x0 * np.cos(wd * t) + (v0 + zeta * wn * x0) / wd * np.sin(wd * t)
            )
        elif abs(zeta - 1.0) < 1e-12:
            x = np.exp(-wn * t) * (x0 + (v0 + wn * x0) * t)
        else:
            lam1 = -wn * (zeta + np.sqrt(zeta**2 - 1.0))
            lam2 = -wn * (zeta - np.sqrt(zeta**2 - 1.0))
            c2 = (v0 - lam1 * x0) / (lam2 - lam1)
            c1 = x0 - c2
            x = c1 * np.exp(lam1 * t) + c2 * np.exp(lam2 * t)
        return x

    def harmonic_frf(
        self, omega: np.ndarray, F0: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        X = F0 / np.sqrt((self.k - self.m * omega**2) ** 2 + (self.c * omega) ** 2)
        phase = -np.arctan2(self.c * omega, self.k - self.m * omega**2)
        return X, phase


class MDOFSystem:
    """Multi-degree-of-freedom linear vibrating system."""

    def __init__(
        self,
        M: np.ndarray,
        K: np.ndarray,
        C: Optional[np.ndarray] = None,
    ) -> None:
        self.M = np.asarray(M, dtype=float)
        self.K = np.asarray(K, dtype=float)
        self.C = np.asarray(C, dtype=float) if C is not None else np.zeros_like(M)
        self.n_dof = M.shape[0]
        self.wn: Optional[np.ndarray] = None
        self.phi: Optional[np.ndarray] = None

    def modal_analysis(
        self, num_modes: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        if num_modes is None:
            num_modes = self.n_dof
        w2, phi = linalg.eigh(self.K, self.M)
        idx = np.argsort(w2)
        w2 = w2[idx[:num_modes]]
        phi = phi[:, idx[:num_modes]]
        for i in range(num_modes):
            mode = phi[:, i]
            mn = np.sqrt(mode @ self.M @ mode)
            phi[:, i] = mode / mn
        self.wn = np.sqrt(np.maximum(w2, 0.0))
        self.phi = phi
        return self.wn, self.phi

    def harmonic_response(self, omega: np.ndarray, F: np.ndarray) -> np.ndarray:
        if F.ndim == 1:
            F = F[:, np.newaxis]
        n_freq = omega.shape[0]
        X = np.zeros((self.n_dof, n_freq), dtype=complex)
        for i, w in enumerate(omega):
            Z = self.K - w**2 * self.M + 1j * w * self.C
            X[:, i] = linalg.solve(Z, F[:, 0])
        return X

    def state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Minv = linalg.inv(self.M)
        Minv_K = Minv @ self.K
        Minv_C = Minv @ self.C
        A = np.zeros((2 * self.n_dof, 2 * self.n_dof))
        A[0 : self.n_dof, self.n_dof : 2 * self.n_dof] = np.eye(self.n_dof)
        A[self.n_dof : 2 * self.n_dof, 0 : self.n_dof] = -Minv_K
        A[self.n_dof : 2 * self.n_dof, self.n_dof : 2 * self.n_dof] = -Minv_C
        B = np.zeros((2 * self.n_dof, self.n_dof))
        B[self.n_dof : 2 * self.n_dof, :] = Minv
        C_mat = np.hstack([np.eye(self.n_dof), np.zeros((self.n_dof, self.n_dof))])
        D = np.zeros((self.n_dof, self.n_dof))
        return A, B, C_mat, D

    def time_response(
        self,
        t: np.ndarray,
        x0: np.ndarray,
        v0: np.ndarray,
        F_func: Optional[Callable[[float], np.ndarray]] = None,
    ) -> np.ndarray:
        z0 = np.concatenate([x0, v0])

        def rhs(tt: float, zz: np.ndarray) -> np.ndarray:
            q = zz[: self.n_dof]
            qd = zz[self.n_dof :]
            F = np.zeros(self.n_dof) if F_func is None else np.asarray(F_func(tt), dtype=float)
            qdd = linalg.solve(self.M, F - self.C @ qd - self.K @ q, assume_a="gen")
            return np.concatenate([qd, qdd])

        sol = integrate.solve_ivp(
            rhs, (t[0], t[-1]), z0, t_eval=t, method="RK45", rtol=1e-8, atol=1e-10
        )
        return sol.y.T


# ============================================================================
# Fatigue & Fracture Mechanics
# ============================================================================

class SNCurve:
    """Basquin-type S-N curve: sigma_a = sigma_f_prime * (2N)^b."""

    def __init__(
        self,
        sigma_f_prime: float,
        b: float,
        Se: Optional[float] = None,
        Sut: Optional[float] = None,
    ) -> None:
        self.sigma_f_prime = sigma_f_prime
        self.b = b
        self.Se = Se
        self.Sut = Sut

    def cycles_to_failure(self, sigma_a: float) -> float:
        if sigma_a <= 0.0:
            return float("inf")
        N = 0.5 * (sigma_a / self.sigma_f_prime) ** (1.0 / self.b)
        return float(max(N, 0.0))

    def stress_for_cycles(self, N: float) -> float:
        return float(self.sigma_f_prime * (2.0 * N) ** self.b)

    def plot(self, N_min: float = 1.0, N_max: float = 1e7, ax=None) -> None:
        N = np.logspace(np.log10(N_min), np.log10(N_max), 200)
        sa = self.stress_for_cycles(N)
        if ax is None:
            ax = plt.gca()
        ax.loglog(N, sa, "r-", label="S-N (Basquin)")
        if self.Se is not None:
            ax.axhline(self.Se, color="g", ls="--", label=f"Endurance limit = {self.Se:.1f} MPa")
        ax.set_xlabel("Cycles to failure N")
        ax.set_ylabel("Stress amplitude [MPa]")
        ax.set_title("S-N Curve")
        ax.grid(True, which="both")
        ax.legend()


def goodman_fos(sigma_a: float, sigma_m: float, Se: float, Sut: float) -> float:
    denom = sigma_a / Se + sigma_m / Sut
    return float(1.0 / denom) if denom > 0.0 else float("inf")


def gerber_fos(sigma_a: float, sigma_m: float, Se: float, Sut: float) -> float:
    sigma_a_allow = Se * max(0.0, 1.0 - (sigma_m / Sut) ** 2)
    return float(sigma_a_allow / sigma_a) if sigma_a > 0.0 else float("inf")


class ParisLaw:
    """Paris' law crack growth: da/dN = C * (Delta K)^m."""

    def __init__(self, C: float, m: float, Y: float = 1.0) -> None:
        self.C = C
        self.m = m
        self.Y = Y

    def delta_k(self, delta_sigma: float, a: float) -> float:
        return self.Y * delta_sigma * np.sqrt(np.pi * a)

    def growth_rate(self, delta_sigma: float, a: float) -> float:
        return self.C * (self.delta_k(delta_sigma, a)) ** self.m

    def cycles_to_crack(self, a0: float, ac: float, delta_sigma: float) -> float:
        C_prime = self.C * (self.Y * delta_sigma * np.sqrt(np.pi)) ** self.m
        if abs(self.m - 2.0) < 1e-9:
            return float((1.0 / C_prime) * np.log(ac / a0))
        return float(
            (ac ** (1.0 - self.m / 2.0) - a0 ** (1.0 - self.m / 2.0))
            / (C_prime * (1.0 - self.m / 2.0))
        )

    def critical_crack_size(self, sigma_max: float, K_ic: float) -> float:
        return float((1.0 / np.pi) * (K_ic / (self.Y * sigma_max)) ** 2)


# ============================================================================
# Structural Optimization
# ============================================================================

def beam_objective(x: np.ndarray, L: float, rho: float) -> float:
    b, h = x
    return float(rho * b * h * L)


def beam_constraints(
    x: np.ndarray, L: float, q: float, E: float, sigma_y: float, FS: float, delta_allow: float
) -> np.ndarray:
    b, h = x
    I = b * h**3 / 12.0
    M_max = q * L**2 / 8.0
    sigma = 6.0 * M_max / (b * h**2)
    delta = 5.0 * q * L**4 / (384.0 * E * I)
    return np.array(
        [
            sigma_y / FS - sigma,
            delta_allow - delta,
            b - 1e-3,
            h - 1e-3,
        ]
    )


def optimize_beam_slsqp(
    L: float = 2.0,
    q: float = 5000.0,
    E: float = 200e9,
    rho: float = 7850.0,
    sigma_y: float = 250e6,
    FS: float = 1.5,
    delta_allow: float = 0.01,
    x0: Optional[np.ndarray] = None,
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
) -> optimize.OptimizeResult:
    if x0 is None:
        x0 = np.array([0.05, 0.1])
    if bounds is None:
        bounds = [(0.01, 0.5), (0.01, 0.5)]
    cons = {
        "type": "ineq",
        "fun": lambda x: beam_constraints(x, L, q, E, sigma_y, FS, delta_allow),
    }
    res = optimize.minimize(
        beam_objective,
        x0,
        args=(L, rho),
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    return res


def genetic_algorithm(
    func: Callable[[np.ndarray], float],
    bounds: Sequence[Tuple[float, float]],
    cons_penalty: Optional[Callable[[np.ndarray], float]] = None,
    pop_size: int = 60,
    generations: int = 100,
    mutation_rate: float = 0.1,
    crossover_rate: float = 0.8,
    elitism: int = 2,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, float, List[float]]:
    rng = np.random.default_rng(seed)
    n_dim = len(bounds)
    lower = np.array([b[0] for b in bounds])
    upper = np.array([b[1] for b in bounds])

    def evaluate(x: np.ndarray) -> float:
        val = func(x)
        if cons_penalty is not None:
            val += cons_penalty(x)
        return float(val)

    pop = rng.uniform(lower, upper, size=(pop_size, n_dim))
    fitness = np.array([evaluate(ind) for ind in pop])
    history: List[float] = []

    for _ in range(generations):
        elite_idx = np.argsort(fitness)[:elitism]
        elites = pop[elite_idx].copy()
        new_pop: List[np.ndarray] = [elites[i] for i in range(elitism)]

        def tournament() -> np.ndarray:
            ixs = rng.choice(pop_size, size=3, replace=False)
            return pop[ixs[np.argmin(fitness[ixs])]]

        while len(new_pop) < pop_size:
            p1 = tournament()
            p2 = tournament()
            if rng.random() < crossover_rate:
                alpha = rng.random()
                c1 = alpha * p1 + (1.0 - alpha) * p2
                c2 = (1.0 - alpha) * p1 + alpha * p2
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                mask = rng.random(n_dim) < mutation_rate
                c[mask] += rng.normal(
                    0.0, 0.05 * (upper - lower), size=int(np.sum(mask))
                )
                c = np.clip(c, lower, upper)
                new_pop.append(c)
                if len(new_pop) >= pop_size:
                    break

        pop = np.array(new_pop[:pop_size])
        fitness = np.array([evaluate(ind) for ind in pop])
        history.append(float(np.min(fitness)))

    best_idx = int(np.argmin(fitness))
    return pop[best_idx], float(fitness[best_idx]), history


# ============================================================================
# Rotordynamics & Contact Mechanics
# ============================================================================

class JeffcottRotor:
    """Simple Jeffcott rotor with unbalance excitation."""

    def __init__(self, m: float, k: float, c: float, e: float) -> None:
        self.m = m
        self.k = k
        self.c = c
        self.e = e

    @property
    def wn(self) -> float:
        return float(np.sqrt(self.k / self.m))

    @property
    def zeta(self) -> float:
        return float(self.c / (2.0 * np.sqrt(self.m * self.k)))

    def unbalance_response(self, omega: np.ndarray) -> np.ndarray:
        X = (
            self.m
            * self.e
            * omega**2
            / np.sqrt((self.k - self.m * omega**2) ** 2 + (self.c * omega) ** 2)
        )
        return X

    def critical_speed(self) -> float:
        return self.wn


@dataclass
class HertzianContact:
    F: float
    R1: float
    R2: float
    E1: float
    nu1: float
    E2: float
    nu2: float

    @property
    def R_eff(self) -> float:
        return float(1.0 / (1.0 / self.R1 + 1.0 / self.R2))

    @property
    def E_star(self) -> float:
        return float(
            1.0
            / (
                (1.0 - self.nu1**2) / self.E1
                + (1.0 - self.nu2**2) / self.E2
            )
        )

    def contact_radius(self) -> float:
        return float(
            (3.0 * self.F * self.R_eff / (4.0 * self.E_star)) ** (1.0 / 3.0)
        )

    def max_pressure(self) -> float:
        a = self.contact_radius()
        return float(3.0 * self.F / (2.0 * np.pi * a**2))

    def max_shear_stress(self) -> float:
        return float(0.31 * self.max_pressure())


# ============================================================================
# Failure Theories
# ============================================================================

def failure_theory_fos(stress: StressState, Sut: float, Sy: float) -> Dict[str, float]:
    s1, _s2, s3 = stress.principal_stresses()[0]
    vm = stress.von_mises()
    tresca = stress.tresca()
    results: Dict[str, float] = {}
    results["rankine_tension"] = float(Sut / s1) if s1 > 0.0 else float("inf")
    results["rankine_compression"] = float(Sut / abs(s3)) if s3 < 0.0 else float("inf")
    results["von_mises"] = float(Sy / vm) if vm > 0.0 else float("inf")
    results["tresca"] = float(Sy / (2.0 * tresca)) if tresca > 0.0 else float("inf")
    return results


# ============================================================================
# Demonstration
# ============================================================================

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    # ------------------------------------------------------------------
    # 1. FEA: 2D Truss
    # ------------------------------------------------------------------
    print("=" * 70)
    print("1. Finite Element Analysis - 2D Truss")
    print("=" * 70)
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    elements = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
    truss = Truss2D(nodes, elements, E=200e9, A=1e-3)
    truss.add_force(2, fy=-10000.0)
    truss.fix(0, x=True, y=True)
    truss.fix(1, x=False, y=True)
    U = truss.solve()
    print("Nodal displacements [m]:\n", U.reshape(-1, 2))
    forces, stresses = truss.element_forces()
    print("Element axial forces [N]:", forces)
    print("Element stresses [Pa]:", stresses)
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    truss.plot_undeformed(ax=ax1)
    plt.tight_layout()

    # ------------------------------------------------------------------
    # 2. FEA: 2D Beam
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("2. Finite Element Analysis - 2D Euler-Bernoulli Beam")
    print("=" * 70)
    L_beam = 2.0
    nodes_b = np.array([[0.0, 0.0], [L_beam, 0.0]])
    elements_b = np.array([[0, 1]])
    beam = Beam2D(nodes_b, elements_b, E=200e9, I=1e-6, A=0.01)
    beam.add_force(1, fy=-5000.0)
    beam.fix(0, x=True, y=True, rot=True)
    U_b = beam.solve()
    tip_num = beam.tip_deflection(1)
    tip_ana = 5000.0 * L_beam**3 / (3.0 * 200e9 * 1e-6)
    print(f"Tip deflection (FEM):       {tip_num:.6e} m")
    print(f"Tip deflection (Euler-B.): {tip_ana:.6e} m")
    print(f"Error: {abs(tip_num - tip_ana) / abs(tip_ana) * 100:.3f} %")

    # ------------------------------------------------------------------
    # 3. Stress & Strain Transformations
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("3. Stress & Strain Transformations")
    print("=" * 70)
    stress = StressState(sx=120.0, sy=40.0, sz=0.0, txy=60.0)
    s1, s2, s3 = stress.principal_stresses()
    print(f"Principal stresses [MPa]: s1={s1:.2f}, s2={s2:.2f}, s3={s3:.2f}")
    print(f"Von Mises stress: {stress.von_mises():.2f} MPa")
    print(f"Max shear stress (Tresca): {stress.tresca():.2f} MPa")
    mohr = stress.mohr_circle_2d("xy")
    print(f"Mohr circle (xy): center={mohr['center']:.2f}, radius={mohr['radius']:.2f}")
    print(f"Principal (Mohr): s1={mohr['s1']:.2f}, s2={mohr['s2']:.2f}, theta_p={mohr['theta_p_deg']:.2f} deg")

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    theta = np.linspace(0, 2 * np.pi, 200)
    ax2.plot(
        mohr["center"] + mohr["radius"] * np.cos(theta),
        mohr["radius"] * np.sin(theta),
        "b-",
        lw=2,
    )
    ax2.plot([mohr["center"] - mohr["radius"], mohr["center"] + mohr["radius"]], [0, 0], "k--")
    ax2.plot(stress.sx, stress.txy, "ro", label="(sx, txy)")
    ax2.plot(stress.sy, -stress.txy, "go", label="(sy, -txy)")
    ax2.plot(mohr["s1"], 0, "m*", markersize=12, label="s1")
    ax2.plot(mohr["s2"], 0, "c*", markersize=12, label="s2")
    ax2.set_xlabel("Normal stress [MPa]")
    ax2.set_ylabel("Shear stress [MPa]")
    ax2.set_title("Mohr's Circle (2D)")
    ax2.grid(True)
    ax2.axis("equal")
    ax2.legend()
    plt.tight_layout()

    # ------------------------------------------------------------------
    # 4. Mechanical Vibrations
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("4. Mechanical Vibrations - SDOF & MDOF")
    print("=" * 70)
    sdof = SDOFSystem(m=10.0, k=1e5, c=100.0)
    print(f"SDOF: wn={sdof.wn:.2f} rad/s, zeta={sdof.zeta:.4f}, wd={sdof.wd:.2f} rad/s")
    t = np.linspace(0, 2.0, 500)
    x_free = sdof.free_response(t, x0=0.01, v0=0.0)
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.plot(t, x_free, "b-")
    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel("Displacement [m]")
    ax3.set_title("SDOF Free Vibration Response")
    ax3.grid(True)
    plt.tight_layout()

    omega = np.logspace(0, 3, 200)
    X_frf, _phase = sdof.harmonic_frf(omega, F0=100.0)
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.loglog(omega, X_frf, "r-")
    ax4.set_xlabel("Excitation frequency [rad/s]")
    ax4.set_ylabel("Displacement amplitude [m]")
    ax4.set_title("SDOF Frequency Response Function")
    ax4.grid(True, which="both")
    plt.tight_layout()

    M_mdof = np.diag([2.0, 1.0])
    K_mdof = np.array([[15000.0, -5000.0], [-5000.0, 5000.0]])
    mdof = MDOFSystem(M_mdof, K_mdof)
    wn_mdof, phi_mdof = mdof.modal_analysis()
    print(f"MDOF natural frequencies [rad/s]: {wn_mdof}")
    print("Mode shapes:\n", phi_mdof)

    F_vec = np.array([100.0, 0.0])
    X_mdof = mdof.harmonic_response(omega, F_vec)
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    ax5.loglog(omega, np.abs(X_mdof[0, :]), "b-", label="DOF 0")
    ax5.loglog(omega, np.abs(X_mdof[1, :]), "r--", label="DOF 1")
    ax5.set_xlabel("Frequency [rad/s]")
    ax5.set_ylabel("Response amplitude [m]")
    ax5.set_title("MDOF Frequency Response")
    ax5.grid(True, which="both")
    ax5.legend()
    plt.tight_layout()

    # ------------------------------------------------------------------
    # 5. Fatigue & Fracture Mechanics
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("5. Fatigue & Fracture Mechanics")
    print("=" * 70)
    sn = SNCurve(sigma_f_prime=900.0, b=-0.09, Se=250.0, Sut=600.0)
    fig6, ax6 = plt.subplots(figsize=(6, 4))
    sn.plot(ax=ax6)
    plt.tight_layout()

    sigma_m_vals = np.linspace(0, 600, 200)
    sigma_a_goodman = sn.Se * (1.0 - sigma_m_vals / sn.Sut)
    fig7, ax7 = plt.subplots(figsize=(6, 4))
    ax7.plot(sigma_m_vals, sigma_a_goodman, "k-", lw=2, label="Goodman line")
    ax7.fill_between(sigma_m_vals, 0, sigma_a_goodman, alpha=0.2, label="Safe domain")
    ax7.set_xlabel("Mean stress [MPa]")
    ax7.set_ylabel("Alternating stress [MPa]")
    ax7.set_title("Modified Goodman Diagram")
    ax7.grid(True)
    ax7.legend()
    plt.tight_layout()

    fos_g = goodman_fos(sigma_a=100.0, sigma_m=200.0, Se=sn.Se, Sut=sn.Sut)
    fos_gr = gerber_fos(sigma_a=100.0, sigma_m=200.0, Se=sn.Se, Sut=sn.Sut)
    print(f"Goodman FoS (sa=100, sm=200): {fos_g:.3f}")
    print(f"Gerber FoS  (sa=100, sm=200): {fos_gr:.3f}")

    paris = ParisLaw(C=1e-12, m=3.0, Y=1.12)
    a0 = 0.002
    ac = paris.critical_crack_size(sigma_max=200.0, K_ic=60.0)
    N_cycles = paris.cycles_to_crack(a0, ac, delta_sigma=200.0)
    print(f"Paris Law: critical crack size ac = {ac * 1000:.3f} mm")
    print(f"Cycles to crack growth {a0*1000:.2f} mm -> {ac*1000:.2f} mm: {N_cycles:.1e} cycles")

    # ------------------------------------------------------------------
    # 6. Structural Optimization
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("6. Structural Optimization - Beam Cross-Section")
    print("=" * 70)
    res_slsqp = optimize_beam_slsqp(
        L=2.0,
        q=10000.0,
        E=200e9,
        rho=7850.0,
        sigma_y=250e6,
        FS=1.6,
        delta_allow=0.005,
    )
    print("SLSQP result:")
    print(f"  b = {res_slsqp.x[0]*1000:.2f} mm, h = {res_slsqp.x[1]*1000:.2f} mm")
    print(f"  Objective (mass-proportional weight) = {res_slsqp.fun:.3f}")
    print(f"  Success: {res_slsqp.success} | {res_slsqp.message}")

    def beam_obj_ga(x: np.ndarray) -> float:
        return beam_objective(x, L=2.0, rho=7850.0)

    def beam_penalty(x: np.ndarray) -> float:
        cons = beam_constraints(
            x, L=2.0, q=10000.0, E=200e9, sigma_y=250e6, FS=1.6, delta_allow=0.005
        )
        penalty = 0.0
        for cval in cons:
            if cval < 0:
                penalty += 1e6 * abs(cval)
        return penalty

    best_ga, best_fit_ga, hist_ga = genetic_algorithm(
        func=beam_obj_ga,
        bounds=[(0.01, 0.2), (0.01, 0.4)],
        cons_penalty=beam_penalty,
        pop_size=40,
        generations=60,
        seed=42,
    )
    print("GA result:")
    print(f"  b = {best_ga[0]*1000:.2f} mm, h = {best_ga[1]*1000:.2f} mm")
    print(f"  Objective = {best_fit_ga:.3f}")

    fig8, ax8 = plt.subplots(figsize=(6, 4))
    ax8.plot(hist_ga, "k-")
    ax8.set_xlabel("Generation")
    ax8.set_ylabel("Best objective (with penalty)")
    ax8.set_title("GA Convergence")
    ax8.grid(True)
    plt.tight_layout()

    # ------------------------------------------------------------------
    # 7. Rotordynamics - Jeffcott Rotor
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("7. Rotordynamics - Jeffcott Rotor")
    print("=" * 70)
    rotor = JeffcottRotor(m=50.0, k=1e6, c=500.0, e=0.001)
    w_rotor = np.logspace(0, 3, 200)
    X_rotor = rotor.unbalance_response(w_rotor)
    fig9, ax9 = plt.subplots(figsize=(6, 4))
    ax9.loglog(w_rotor, X_rotor * 1000, "b-")
    ax9.axvline(rotor.wn, color="r", ls="--", label=f"Critical speed = {rotor.wn:.1f} rad/s")
    ax9.set_xlabel("Rotor speed [rad/s]")
    ax9.set_ylabel("Unbalance response amplitude [mm]")
    ax9.set_title("Jeffcott Rotor Unbalance Response")
    ax9.grid(True, which="both")
    ax9.legend()
    plt.tight_layout()
    print(f"Critical speed: {rotor.wn:.2f} rad/s ({rotor.wn*60/(2*np.pi):.1f} rpm)")

    # ------------------------------------------------------------------
    # 8. Hertzian Contact Mechanics
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("8. Contact Mechanics - Hertzian Sphere-Sphere")
    print("=" * 70)
    contact = HertzianContact(F=5000.0, R1=0.05, R2=0.075, E1=200e9, nu1=0.3, E2=200e9, nu2=0.3)
    a_contact = contact.contact_radius()
    p0 = contact.max_pressure()
    print(f"Effective radius R* = {contact.R_eff:.4f} m")
    print(f"Effective modulus E* = {contact.E_star/1e9:.2f} GPa")
    print(f"Contact radius a = {a_contact*1000:.3f} mm")
    print(f"Max contact pressure p0 = {p0/1e6:.2f} MPa")
    print(f"Approx max shear stress = {contact.max_shear_stress()/1e6:.2f} MPa")

    # ------------------------------------------------------------------
    # 9. Failure Theories
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("9. Failure Theories")
    print("=" * 70)
    stress_fail = StressState(sx=180.0, sy=-60.0, sz=0.0, txy=90.0)
    fos_dict = failure_theory_fos(stress_fail, Sut=400.0, Sy=280.0)
    print(f"Stress state: sx={stress_fail.sx}, sy={stress_fail.sy}, txy={stress_fail.txy} MPa")
    for key, val in fos_dict.items():
        print(f"  {key}: FoS = {val:.3f}")

    plt.show()