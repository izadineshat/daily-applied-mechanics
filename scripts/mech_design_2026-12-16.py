"""
mechanical_engineering_toolbox.py

Standalone production-ready Python script for applied mechanics and solid mechanics.
Covers:
  1. Finite Element Analysis (2D Truss, 2D Euler-Bernoulli Beam, 4-node Quad Plate)
  2. Stress & Strain Transformations (Mohr's circle, Von Mises, Tresca)
  3. Mechanical Vibrations (SDOF, MDOF modal analysis, state-space, time response)
  4. Fatigue & Fracture Mechanics (S-N Basquin, Goodman/Gerber, Paris' Law)
  5. Structural Optimization (Beam weight minimization: gradient & genetic algorithm)
  6. Rotordynamics (Jeffcott rotor), Contact Mechanics (Hertzian), Failure Theories

Standard library dependencies: numpy, scipy, matplotlib.
"""

import numpy as np
from scipy import linalg, integrate, optimize
from dataclasses import dataclass
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# 1. FINITE ELEMENT ANALYSIS
# ============================================================================

class Truss2D:
    """2D Truss Finite Element Solver (2 DOF per node: ux, uy)."""

    def __init__(self) -> None:
        self.nodes: List[Tuple[float, float]] = []
        self.elements: List[Dict] = []
        self.loads: Dict[int, np.ndarray] = {}
        self.constraints: Dict[int, Tuple[bool, bool]] = {}

    def add_node(self, x: float, y: float) -> int:
        self.nodes.append((x, y))
        return len(self.nodes) - 1

    def add_element(self, ni: int, nj: int, E: float, A: float) -> None:
        self.elements.append({"ni": ni, "nj": nj, "E": E, "A": A})

    def add_load(self, node: int, fx: float, fy: float) -> None:
        self.loads[node] = np.array([fx, fy], dtype=float)

    def fix_node(self, node: int, ux: bool = True, uy: bool = True) -> None:
        self.constraints[node] = (ux, uy)

    def _element_stiffness(self, E: float, A: float, xi: float, yi: float,
                           xj: float, yj: float) -> Tuple[np.ndarray, float, float, float]:
        L = np.hypot(xj - xi, yj - yi)
        c = (xj - xi) / L
        s = (yj - yi) / L
        # Local axial transformation: u_local = T * u_global
        T = np.array([[c, s, 0.0, 0.0],
                      [0.0, 0.0, c, s]], dtype=float)
        k_axial = (E * A / L) * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=float)
        K = T.T @ k_axial @ T
        return K, L, c, s

    def solve(self) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        n_nodes = len(self.nodes)
        n_dof = 2 * n_nodes
        K = np.zeros((n_dof, n_dof))
        F = np.zeros(n_dof)

        for elem in self.elements:
            ni, nj = elem["ni"], elem["nj"]
            xi, yi = self.nodes[ni]
            xj, yj = self.nodes[nj]
            Ke, _, _, _ = self._element_stiffness(elem["E"], elem["A"], xi, yi, xj, yj)
            dofs = [2 * ni, 2 * ni + 1, 2 * nj, 2 * nj + 1]
            for a in range(4):
                for b in range(4):
                    K[dofs[a], dofs[b]] += Ke[a, b]

        for node, load in self.loads.items():
            F[2 * node] += load[0]
            F[2 * node + 1] += load[1]

        fixed = np.zeros(n_dof, dtype=bool)
        for node, (ux, uy) in self.constraints.items():
            fixed[2 * node] = ux
            fixed[2 * node + 1] = uy

        free = ~fixed
        u = np.zeros(n_dof)
        if np.any(free):
            u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a='pos')

        reactions = K @ u - F
        reactions[~fixed] = 0.0

        stresses: List[Dict] = []
        for elem in self.elements:
            ni, nj = elem["ni"], elem["nj"]
            xi, yi = self.nodes[ni]
            xj, yj = self.nodes[nj]
            Ke, L, c, s = self._element_stiffness(elem["E"], elem["A"], xi, yi, xj, yj)
            dofs = [2 * ni, 2 * ni + 1, 2 * nj, 2 * nj + 1]
            u_e = u[dofs]
            u_li = c * u_e[0] + s * u_e[1]
            u_lj = c * u_e[2] + s * u_e[3]
            strain = (u_lj - u_li) / L
            stress = elem["E"] * strain
            forces = elem["A"] * stress
            stresses.append({
                "nodes": (ni, nj),
                "length": L,
                "strain": strain,
                "stress": stress,
                "axial_force": forces,
            })

        return u, reactions, stresses


class Beam2D:
    """2D Euler-Bernoulli Beam Finite Element Solver (3 DOF per node: ux, uy, rot_z)."""

    def __init__(self) -> None:
        self.nodes: List[Tuple[float, float]] = []
        self.elements: List[Dict] = []
        self.loads: Dict[int, Tuple[float, float, float]] = {}
        self.constraints: Dict[int, Tuple[bool, bool, bool]] = {}

    def add_node(self, x: float, y: float) -> int:
        self.nodes.append((x, y))
        return len(self.nodes) - 1

    def add_element(self, ni: int, nj: int, E: float, A: float, I: float) -> None:
        self.elements.append({"ni": ni, "nj": nj, "E": E, "A": A, "I": I})

    def add_load(self, node: int, fx: float, fy: float, mz: float = 0.0) -> None:
        self.loads[node] = (fx, fy, mz)

    def fix_node(self, node: int, ux: bool = True, uy: bool = True, rot: bool = True) -> None:
        self.constraints[node] = (ux, uy, rot)

    @staticmethod
    def _element_stiffness(E: float, A: float, I: float, L: float) -> np.ndarray:
        k = np.zeros((6, 6))
        k_ax = E * A / L
        k[0, 0] = k_ax; k[0, 3] = -k_ax; k[3, 0] = -k_ax; k[3, 3] = k_ax
        EI = E * I
        k[1, 1] = 12.0 * EI / L**3; k[1, 2] = 6.0 * EI / L**2
        k[1, 4] = -12.0 * EI / L**3; k[1, 5] = 6.0 * EI / L**2
        k[2, 1] = 6.0 * EI / L**2; k[2, 2] = 4.0 * EI / L
        k[2, 4] = -6.0 * EI / L**2; k[2, 5] = 2.0 * EI / L
        k[4, 1] = -12.0 * EI / L**3; k[4, 2] = -6.0 * EI / L**2
        k[4, 4] = 12.0 * EI / L**3; k[4, 5] = -6.0 * EI / L**2
        k[5, 1] = 6.0 * EI / L**2; k[5, 2] = 2.0 * EI / L
        k[5, 4] = -6.0 * EI / L**2; k[5, 5] = 4.0 * EI / L
        return k

    @staticmethod
    def _transformation_matrix(c: float, s: float) -> np.ndarray:
        R = np.array([[c, s, 0.0],
                      [-s, c, 0.0],
                      [0.0, 0.0, 1.0]], dtype=float)
        T = np.zeros((6, 6))
        T[0:3, 0:3] = R
        T[3:6, 3:6] = R
        return T

    def solve(self) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        n_nodes = len(self.nodes)
        n_dof = 3 * n_nodes
        K = np.zeros((n_dof, n_dof))
        F = np.zeros(n_dof)

        for elem in self.elements:
            ni, nj = elem["ni"], elem["nj"]
            xi, yi = self.nodes[ni]
            xj, yj = self.nodes[nj]
            L = np.hypot(xj - xi, yj - yi)
            c = (xj - xi) / L
            s = (yj - yi) / L
            ke = self._element_stiffness(elem["E"], elem["A"], elem["I"], L)
            T = self._transformation_matrix(c, s)
            Kg = T.T @ ke @ T
            dofs = [3 * ni, 3 * ni + 1, 3 * ni + 2, 3 * nj, 3 * nj + 1, 3 * nj + 2]
            for a in range(6):
                for b in range(6):
                    K[dofs[a], dofs[b]] += Kg[a, b]

        for node, (fx, fy, mz) in self.loads.items():
            F[3 * node] += fx
            F[3 * node + 1] += fy
            F[3 * node + 2] += mz

        fixed = np.zeros(n_dof, dtype=bool)
        for node, (ux, uy, rot) in self.constraints.items():
            fixed[3 * node] = ux
            fixed[3 * node + 1] = uy
            fixed[3 * node + 2] = rot

        free = ~fixed
        u = np.zeros(n_dof)
        if np.any(free):
            u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a='pos')

        reactions = K @ u - F
        reactions[~fixed] = 0.0

        results: List[Dict] = []
        for elem in self.elements:
            ni, nj = elem["ni"], elem["nj"]
            xi, yi = self.nodes[ni]
            xj, yj = self.nodes[nj]
            L = np.hypot(xj - xi, yj - yi)
            c = (xj - xi) / L
            s = (yj - yi) / L
            ke = self._element_stiffness(elem["E"], elem["A"], elem["I"], L)
            T = self._transformation_matrix(c, s)
            dofs = [3 * ni, 3 * ni + 1, 3 * ni + 2, 3 * nj, 3 * nj + 1, 3 * nj + 2]
            u_e = u[dofs]
            u_local = T @ u_e
            f_local = ke @ u_local
            results.append({
                "nodes": (ni, nj),
                "L": L,
                "local_forces": f_local,
                "axial_force": f_local[0],
                "shear_i": f_local[1],
                "moment_i": f_local[2],
                "axial_force_j": f_local[3],
                "shear_j": f_local[4],
                "moment_j": f_local[5],
            })
        return u, reactions, results


class PlateQuad4:
    """4-node Isoparametric Quadrilateral Plate / Plane Stress element (2 DOF per node)."""

    def __init__(self, thickness: float) -> None:
        self.thickness = thickness
        self.nodes: List[Tuple[float, float]] = []
        self.elements: List[Tuple[int, int, int, int, float, float]] = []
        self.loads: Dict[int, Tuple[float, float]] = {}
        self.constraints: Dict[int, Tuple[bool, bool]] = {}

    def add_node(self, x: float, y: float) -> int:
        self.nodes.append((x, y))
        return len(self.nodes) - 1

    def add_element(self, n0: int, n1: int, n2: int, n3: int, E: float, nu: float) -> None:
        self.elements.append((n0, n1, n2, n3, E, nu))

    def add_load(self, node: int, fx: float, fy: float) -> None:
        self.loads[node] = (fx, fy)

    def fix_node(self, node: int, ux: bool = True, uy: bool = True) -> None:
        self.constraints[node] = (ux, uy)

    @staticmethod
    def _shape_derivatives(xi: float, eta: float) -> Tuple[np.ndarray, np.ndarray]:
        dN_dxi = 0.25 * np.array([-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)])
        dN_deta = 0.25 * np.array([-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)])
        return dN_dxi, dN_deta

    def _element_stiffness(self, coords: np.ndarray, E: float, nu: float) -> np.ndarray:
        D = E / (1.0 - nu**2) * np.array([[1.0, nu, 0.0],
                                          [nu, 1.0, 0.0],
                                          [0.0, 0.0, (1.0 - nu) / 2.0]], dtype=float)
        Ke = np.zeros((8, 8))
        gauss = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
        for xi in gauss:
            for eta in gauss:
                dN_dxi, dN_deta = self._shape_derivatives(xi, eta)
                dN = np.vstack([dN_dxi, dN_deta])          # 2 x 4
                J = dN @ coords                            # 2 x 2
                detJ = np.linalg.det(J)
                if detJ <= 0.0:
                    continue
                dN_dxy = np.linalg.solve(J, dN)            # 2 x 4
                B = np.zeros((3, 8))
                for i in range(4):
                    B[0, 2 * i] = dN_dxy[0, i]
                    B[1, 2 * i + 1] = dN_dxy[1, i]
                    B[2, 2 * i] = dN_dxy[1, i]
                    B[2, 2 * i + 1] = dN_dxy[0, i]
                Ke += self.thickness * (B.T @ D @ B) * detJ
        return Ke

    def solve(self) -> Tuple[np.ndarray, np.ndarray]:
        n_nodes = len(self.nodes)
        n_dof = 2 * n_nodes
        K = np.zeros((n_dof, n_dof))
        F = np.zeros(n_dof)

        for elem in self.elements:
            n0, n1, n2, n3, E, nu = elem
            coords = np.array([self.nodes[n0], self.nodes[n1],
                               self.nodes[n2], self.nodes[n3]])
            Ke = self._element_stiffness(coords, E, nu)
            dofs = [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1,
                    2 * n2, 2 * n2 + 1, 2 * n3, 2 * n3 + 1]
            for a in range(8):
                for b in range(8):
                    K[dofs[a], dofs[b]] += Ke[a, b]

        for node, (fx, fy) in self.loads.items():
            F[2 * node] += fx
            F[2 * node + 1] += fy

        fixed = np.zeros(n_dof, dtype=bool)
        for node, (ux, uy) in self.constraints.items():
            fixed[2 * node] = ux
            fixed[2 * node + 1] = uy

        free = ~fixed
        u = np.zeros(n_dof)
        if np.any(free):
            u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a='pos')

        reactions = K @ u - F
        reactions[~fixed] = 0.0
        return u, reactions


# ============================================================================
# 2. STRESS & STRAIN TRANSFORMATIONS
# ============================================================================

@dataclass
class StressState2D:
    sx: float   # Normal stress x (Pa)
    sy: float   # Normal stress y (Pa)
    txy: float  # Shear stress xy (Pa)


def transform_stress_2d(state: StressState2D, theta_deg: float) -> StressState2D:
    """Transform 2D stress state by angle theta (degrees, CCW)."""
    theta = np.radians(theta_deg)
    c = np.cos(theta)
    s = np.sin(theta)
    T = np.array([[c**2, s**2, 2.0 * c * s],
                  [s**2, c**2, -2.0 * c * s],
                  [-c * s, c * s, c**2 - s**2]])
    sigma = np.array([state.sx, state.sy, state.txy])
    sig_prime = T @ sigma
    return StressState2D(sig_prime[0], sig_prime[1], sig_prime[2])


def mohrs_circle_2d(state: StressState2D) -> Dict[str, float]:
    """Mohr's circle parameters for a 2D stress state."""
    center = 0.5 * (state.sx + state.sy)
    radius = np.sqrt(((state.sx - state.sy) / 2.0)**2 + state.txy**2)
    s1 = center + radius
    s3 = center - radius
    theta_p = 0.5 * np.arctan2(2.0 * state.txy, state.sx - state.sy)
    return {
        "center": center,
        "radius": radius,
        "s1": s1,
        "s3": s3,
        "tau_max": radius,
        "theta_p_deg": np.degrees(theta_p),
    }


def von_mises_2d(state: StressState2D) -> float:
    """Von Mises equivalent stress for 2D plane stress."""
    return np.sqrt(state.sx**2 - state.sx * state.sy + state.sy**2 + 3.0 * state.txy**2)


def tresca_2d(state: StressState2D) -> float:
    """Tresca equivalent stress (max shear stress * 2) for 2D."""
    mc = mohrs_circle_2d(state)
    return mc["s1"] - mc["s3"]


def principal_stresses_3d(sx: float, sy: float, sz: float,
                          txy: float, tyz: float, txz: float) -> Tuple[float, float, float]:
    """Return principal stresses sorted sigma1 >= sigma2 >= sigma3."""
    S = np.array([[sx, txy, txz],
                  [txy, sy, tyz],
                  [txz, tyz, sz]], dtype=float)
    vals = linalg.eigvalsh(S)
    return tuple(vals[::-1])


def von_mises_3d(sx: float, sy: float, sz: float,
                 txy: float, tyz: float, txz: float) -> float:
    """Von Mises equivalent stress from 3D stress components."""
    s1, s2, s3 = principal_stresses_3d(sx, sy, sz, txy, tyz, txz)
    return np.sqrt(0.5 * ((s1 - s2)**2 + (s2 - s3)**2 + (s3 - s1)**2))


# ============================================================================
# 3. MECHANICAL VIBRATIONS
# ============================================================================

class SDOFVibration:
    """Single-Degree-of-Freedom vibration system."""

    def __init__(self, m: float, k: float, c: float = 0.0) -> None:
        self.m = m
        self.k = k
        self.c = c

    def natural_frequency(self) -> float:
        return np.sqrt(self.k / self.m)

    def critical_damping(self) -> float:
        return 2.0 * np.sqrt(self.m * self.k)

    def damping_ratio(self) -> float:
        return self.c / self.critical_damping()

    def damped_natural_frequency(self) -> float:
        zeta = self.damping_ratio()
        wn = self.natural_frequency()
        if zeta < 1.0:
            return wn * np.sqrt(1.0 - zeta**2)
        return 0.0

    def free_response(self, x0: float, v0: float, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Underdamped free response (approximation for critical/overdamped)."""
        zeta = self.damping_ratio()
        wn = self.natural_frequency()
        if zeta < 1.0:
            wd = self.damped_natural_frequency()
            x = np.exp(-zeta * wn * t) * (x0 * np.cos(wd * t) +
                                          (v0 + zeta * wn * x0) / wd * np.sin(wd * t))
        else:
            # Critically damped approximation
            x = (x0 + (v0 + wn * x0) * t) * np.exp(-wn * t)
        v = np.gradient(x, t) if t.size > 1 else np.zeros_like(x)
        return x, v

    def frequency_response(self, omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Magnitude and phase of displacement transmissibility to harmonic force."""
        wn = self.natural_frequency()
        zeta = self.damping_ratio()
        r = omega / wn
        mag = 1.0 / np.sqrt((1.0 - r**2)**2 + (2.0 * zeta * r)**2)
        phase = -np.arctan2(2.0 * zeta * r, 1.0 - r**2)
        return mag, phase


class MDOFVibration:
    """Multiple-Degree-of-Freedom vibration system."""

    def __init__(self, M: np.ndarray, K: np.ndarray, C: Optional[np.ndarray] = None) -> None:
        self.M = np.array(M, dtype=float)
        self.K = np.array(K, dtype=float)
        self.C = np.array(C, dtype=float) if C is not None else np.zeros_like(self.M)

    def modal_analysis(self, num_modes: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Solve generalized eigenproblem K phi = w^2 M phi, mass-normalized."""
        w2, phi = linalg.eigh(self.K, self.M)
        wn = np.sqrt(np.maximum(w2, 0.0))
        for i in range(phi.shape[1]):
            norm = np.sqrt(phi[:, i] @ self.M @ phi[:, i])
            phi[:, i] /= norm
        if num_modes is not None:
            wn = wn[:num_modes]
            phi = phi[:, :num_modes]
        return wn, phi

    def rayleigh_damping(self, xi1: float, xi2: float,
                         w1: float, w2: float) -> Tuple[float, float, np.ndarray]:
        """Compute Rayleigh damping coefficients alpha, beta for two target modes."""
        A_mat = np.array([[1.0 / (2.0 * w1), w1 / 2.0],
                          [1.0 / (2.0 * w2), w2 / 2.0]])
        b_vec = np.array([xi1, xi2])
        alpha, beta = linalg.solve(A_mat, b_vec)
        self.C = alpha * self.M + beta * self.K
        return alpha, beta, self.C

    def state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return A, B, C, D state-space matrices for output = displacement."""
        n = self.M.shape[0]
        Minv = linalg.inv(self.M)
        A = np.zeros((2 * n, 2 * n))
        A[0:n, n:2 * n] = np.eye(n)
        A[n:2 * n, 0:n] = -Minv @ self.K
        A[n:2 * n, n:2 * n] = -Minv @ self.C
        B = np.zeros((2 * n, n))
        B[n:2 * n, :] = Minv
        C_mat = np.zeros((n, 2 * n))
        C_mat[0:n, 0:n] = np.eye(n)
        D = np.zeros((n, n))
        return A, B, C_mat, D

    def time_response(self, t: np.ndarray, F_func: Callable[[float], np.ndarray],
                      x0: np.ndarray, v0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Numerical time integration via solve_ivp. F_func(t) returns force vector."""
        n = self.M.shape[0]
        state0 = np.concatenate([x0, v0])
        Minv = linalg.inv(self.M)

        def rhs(tt: float, y: np.ndarray) -> np.ndarray:
            u = y[:n]
            ud = y[n:]
            F = np.asarray(F_func(tt), dtype=float)
            udd = -Minv @ (self.C @ ud + self.K @ u - F)
            return np.concatenate([ud, udd])

        sol = integrate.solve_ivp(rhs, (t[0], t[-1]), state0, t_eval=t,
                                  method='RK45', rtol=1e-8, atol=1e-10)
        return sol.t, sol.y[:n, :], sol.y[n:, :]


# ============================================================================
# 4. FATIGUE & FRACTURE MECHANICS
# ============================================================================

class SNCurve:
    """Basquin S-N curve: sigma_a = sigma_f' * (2N)^b."""

    def __init__(self, sigma_f_prime: float, b: float) -> None:
        self.sigma_f_prime = sigma_f_prime
        self.b = b

    def stress_life(self, N: float) -> float:
        return self.sigma_f_prime * (2.0 * N) ** self.b

    def cycles_to_failure(self, sigma_a: float) -> float:
        if sigma_a <= 0.0:
            return np.inf
        return 0.5 * (sigma_a / self.sigma_f_prime) ** (1.0 / self.b)


def goodman_allowable(S_ut: float, S_e: float, sigma_m: float) -> float:
    """Goodman linear fatigue allowable alternating stress."""
    return S_e * (1.0 - sigma_m / S_ut)


def gerber_allowable(S_ut: float, S_e: float, sigma_m: float) -> float:
    """Gerber parabolic fatigue allowable alternating stress."""
    return S_e * (1.0 - (sigma_m / S_ut)**2)


def fatigue_safety_factor(S_ut: float, S_e: float, sigma_a: float,
                          sigma_m: float, theory: str = 'goodman') -> float:
    """Fatigue safety factor against yielding on Goodman/Gerber line."""
    if theory == 'goodman':
        return 1.0 / (sigma_a / S_e + sigma_m / S_ut)
    if theory == 'gerber':
        return 1.0 / (sigma_a / S_e + (sigma_m / S_ut)**2)
    raise ValueError(f"Unknown fatigue theory: {theory}")


def paris_law(delta_K: float, C: float, m: float) -> float:
    """Paris' Law crack growth rate da/dN = C (delta_K)^m."""
    return C * delta_K**m


def stress_intensity_factor_center_crack(sigma: float, a: float) -> float:
    """Mode-I stress intensity factor for a center crack in infinite plate."""
    return sigma * np.sqrt(np.pi * a)


def paris_cycles_to_failure(a_i: float, a_f: float, delta_sigma: float,
                            C: float, m: float,
                            geometry_factor: float = 1.0) -> float:
    """Integrate Paris' law to obtain cycles to grow crack from ai to af."""

    def integrand(a: float) -> float:
        dK = geometry_factor * delta_sigma * np.sqrt(np.pi * a)
        return 1.0 / paris_law(dK, C, m)

    N, _ = integrate.quad(integrand, a_i, a_f, epsabs=1e-12, epsrel=1e-10)
    return N


# ============================================================================
# 5. STRUCTURAL OPTIMIZATION
# ============================================================================

def beam_rect_objective(x: np.ndarray, L: float, rho: float) -> float:
    """Weight of rectangular beam cross-section."""
    b, h = x
    return rho * b * h * L


def beam_rect_constraints(x: np.ndarray, L: float, M_max: float,
                          delta_max: float, E: float, sigma_allow: float) -> np.ndarray:
    """Constraints: stress and deflection for cantilever with end moment M_max."""
    b, h = x
    I = b * h**3 / 12.0
    c = h / 2.0
    sigma = M_max * c / I
    P = M_max / L
    delta = P * L**3 / (3.0 * E * I)
    return np.array([sigma_allow - sigma, delta_max - delta])


def optimize_beam_gradient(L: float, M_max: float, delta_max: float,
                           E: float, rho: float, sigma_allow: float,
                           x0: Optional[np.ndarray] = None) -> optimize.OptimizeResult:
    """Gradient-based beam cross-section optimization using SLSQP."""
    if x0 is None:
        x0 = np.array([0.05, 0.1])
    cons = {'type': 'ineq',
            'fun': lambda x: beam_rect_constraints(x, L, M_max, delta_max, E, sigma_allow)}
    bounds = [(1e-3, 0.5), (1e-3, 0.5)]
    res = optimize.minimize(beam_rect_objective, x0, args=(L, rho),
                            method='SLSQP', bounds=bounds, constraints=cons)
    return res


def genetic_algorithm_beam(L: float, M_max: float, delta_max: float,
                           E: float, rho: float, sigma_allow: float,
                           pop_size: int = 30, generations: int = 50,
                           seed: int = 42) -> Tuple[np.ndarray, float]:
    """Simple real-coded genetic algorithm for beam cross-section minimization."""
    rng = np.random.default_rng(seed)
    pop = rng.uniform([0.01, 0.01], [0.3, 0.3], size=(pop_size, 2))

    def fitness(x: np.ndarray) -> float:
        b, h = x
        if b <= 0.0 or h <= 0.0:
            return 1e6
        I = b * h**3 / 12.0
        if I <= 0.0:
            return 1e6
        c = h / 2.0
        sigma = M_max * c / I
        P = M_max / L
        delta = P * L**3 / (3.0 * E * I)
        penalty = 0.0
        if sigma > sigma_allow:
            penalty += 1e6 * (sigma / sigma_allow - 1.0)
        if delta > delta_max:
            penalty += 1e6 * (delta / delta_max - 1.0)
        return rho * b * h * L + penalty

    for _ in range(generations):
        scores = np.array([fitness(ind) for ind in pop])
        order = np.argsort(scores)
        pop = pop[order]
        elites = pop[:2]
        new_pop = [elites[0], elites[1]]
        while len(new_pop) < pop_size:
            p1 = pop[rng.integers(pop_size // 2)]
            p2 = pop[rng.integers(pop_size // 2)]
            alpha = rng.random()
            child = alpha * p1 + (1.0 - alpha) * p2
            if rng.random() < 0.1:
                child += rng.normal(0.0, 0.01, size=2)
            child = np.clip(child, [0.01, 0.01], [0.3, 0.3])
            new_pop.append(child)
        pop = np.array(new_pop)

    scores = np.array([fitness(ind) for ind in pop])
    best_idx = int(np.argmin(scores))
    return pop[best_idx], scores[best_idx]


# ============================================================================
# 6. ROTORDYNAMICS / CONTACT MECHANICS / FAILURE THEORIES
# ============================================================================

class JeffcottRotor:
    """Simple Jeffcott rotor model for unbalanced response."""

    def __init__(self, m: float, k: float, c: float, e: float) -> None:
        self.m = m
        self.k = k
        self.c = c
        self.e = e

    def critical_speed(self) -> float:
        return np.sqrt(self.k / self.m)

    def unbalanced_response(self, omega: float) -> float:
        """Steady-state displacement amplitude due to rotor unbalance."""
        wn = self.critical_speed()
        return (self.m * self.e * omega**2 /
                np.sqrt((self.k - self.m * omega**2)**2 + (self.c * omega)**2))

    def time_response(self, t: np.ndarray, omega: float,
                      x0: float, y0: float, vx0: float, vy0: float
                      ) -> Tuple[np.ndarray, np.ndarray]:
        def rhs(tt: float, state: np.ndarray) -> np.ndarray:
            x, y, vx, vy = state
            fx = self.m * self.e * omega**2 * np.sin(omega * tt)
            fy = self.m * self.e * omega**2 * np.cos(omega * tt)
            ax = (fx - self.c * vx - self.k * x) / self.m
            ay = (fy - self.c * vy - self.k * y) / self.m
            return np.array([vx, vy, ax, ay])

        sol = integrate.solve_ivp(rhs, (t[0], t[-1]), [x0, y0, vx0, vy0],
                                  t_eval=t, rtol=1e-8, atol=1e-10)
        return sol.t, sol.y


def hertzian_contact_sphere(F: float, R: float, E1: float, nu1: float,
                            E2: float = 200e9, nu2: float = 0.3) -> Dict[str, float]:
    """Hertzian contact between a sphere and a flat surface (or sphere-sphere)."""
    inv_E = (1.0 - nu1**2) / E1 + (1.0 - nu2**2) / E2
    E_star = 1.0 / inv_E
    a = (3.0 * F * R / (4.0 * E_star)) ** (1.0 / 3.0)
    delta = a**2 / R
    p0 = 3.0 * F / (2.0 * np.pi * a**2)
    p_avg = F / (np.pi * a**2)
    tau_max = 0.31 * p0
    z_max_shear = 0.48 * a
    return {
        "effective_modulus": E_star,
        "contact_radius": a,
        "approach": delta,
        "max_pressure": p0,
        "avg_pressure": p_avg,
        "max_shear_stress": tau_max,
        "depth_max_shear": z_max_shear,
    }


def failure_evaluation(sx: float, sy: float, sz: float = 0.0,
                       txy: float = 0.0, tyz: float = 0.0, txz: float = 0.0,
                       Sy: float = 250e6, Sut: float = 400e6) -> Dict[str, float]:
    """Evaluate Von Mises, Tresca, and Max Principal failure criteria."""
    s1, s2, s3 = principal_stresses_3d(sx, sy, sz, txy, tyz, txz)
    vm = von_mises_3d(sx, sy, sz, txy, tyz, txz)
    tresca = s1 - s3
    return {
        "principal_stresses": (s1, s2, s3),
        "von_mises": vm,
        "tresca": tresca,
        "max_principal": s1,
        "vm_yield_safety": Sy / vm if vm > 0.0 else np.inf,
        "tresca_yield_safety": Sy / tresca if tresca > 0.0 else np.inf,
        "max_principal_ultimate_safety": Sut / s1 if s1 > 0.0 else np.inf,
    }


# ============================================================================
# DEMONSTRATION
# ============================================================================

def main() -> None:
    print("=" * 70)
    print("Mechanical Engineering Toolbox - Demonstration")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. FEA: 2D Truss
    # ------------------------------------------------------------------
    print("\n[1] 2D Truss Analysis")
    truss = Truss2D()
    n0 = truss.add_node(0.0, 0.0)
    n1 = truss.add_node(1.0, 0.0)
    n2 = truss.add_node(1.0, 1.0)
    truss.add_element(n0, n1, 200e9, 0.001)
    truss.add_element(n1, n2, 200e9, 0.001)
    truss.add_load(n2, 0.0, -10000.0)
    truss.fix_node(n0, True, True)
    truss.fix_node(n1, True, True)
    u, R, stresses = truss.solve()
    print(f"  Displacements at node 2: ux={u[4]:.4e} m, uy={u[5]:.4e} m")
    for s in stresses:
        print(f"  Element {s['nodes']}: stress={s['stress']:.2e} Pa, "
              f"axial_force={s['axial_force']:.2e} N")

    # ------------------------------------------------------------------
    # 2. Stress & Strain Transformations
    # ------------------------------------------------------------------
    print("\n[2] Stress & Strain Transformations")
    state = StressState2D(sx=80e6, sy=20e6, txy=40e6)
    mc = mohrs_circle_2d(state)
    vm = von_mises_2d(state)
    tresca = tresca_2d(state)
    print(f"  Sx={state.sx/1e6:.1f} MPa, Sy={state.sy/1e6:.1f} MPa, "
          f"Tau={state.txy/1e6:.1f} MPa")
    print(f"  Mohr: center={mc['center']/1e6:.1f} MPa, radius={mc['radius']/1e6:.1f} MPa")
    print(f"  Principal: s1={mc['s1']/1e6:.1f} MPa, s3={mc['s3']/1e6:.1f} MPa, "
          f"theta_p={mc['theta_p_deg']:.1f} deg")
    print(f"  Von Mises={vm/1e6:.1f} MPa, Tresca={tresca/1e6:.1f} MPa")

    # ------------------------------------------------------------------
    # 3. Mechanical Vibrations
    # ------------------------------------------------------------------
    print("\n[3] Mechanical Vibrations")
    sdof = SDOFVibration(m=10.0, k=1e5, c=100.0)
    print(f"  SDOF: wn={sdof.natural_frequency():.2f} rad/s, "
          f"zeta={sdof.damping_ratio():.4f}, wd={sdof.damped_natural_frequency():.2f} rad/s")
    w = np.linspace(0.0, 2.0 * sdof.natural_frequency(), 200)
    mag, _ = sdof.frequency_response(w)

    M_mat = np.diag([2.0, 1.0])
    K_mat = np.array([[3e4, -1e4], [-1e4, 1e4]])
    mdof = MDOFVibration(M_mat, K_mat)
    wn_mdof, phi_mdof = mdof.modal_analysis()
    print(f"  MDOF natural frequencies: {wn_mdof} rad/s")
    print(f"  Mode shapes:\n{phi_mdof}")

    # ------------------------------------------------------------------
    # 4. Fatigue & Fracture Mechanics
    # ------------------------------------------------------------------
    print("\n[4] Fatigue & Fracture Mechanics")
    sn = SNCurve(sigma_f_prime=1000e6, b=-0.09)
    N_cycles = 1e5
    sa = sn.stress_life(N_cycles)
    print(f"  S-N: at N={N_cycles:.0f} cycles, sigma_a={sa/1e6:.1f} MPa")

    Sut, Se, sm = 600e6, 200e6, 100e6
    sa_goodman = goodman_allowable(Sut, Se, sm)
    sa_gerber = gerber_allowable(Sut, Se, sm)
    print(f"  Goodman allowable sigma_a: {sa_goodman/1e6:.1f} MPa")
    print(f"  Gerber allowable sigma_a: {sa_gerber/1e6:.1f} MPa")

    C_paris, m_paris = 1e-11, 3.0
    da_dN = paris_law(20e6, C_paris, m_paris)
    print(f"  Paris da/dN at dK=20 MPa√m: {da_dN:.2e} m/cycle")
    N_paris = paris_cycles_to_failure(0.01, 0.05, 100e6, C_paris, m_paris,
                                      geometry_factor=1.12)
    print(f"  Paris cycles 10mm -> 50mm: {N_paris:.0f} cycles")

    # ------------------------------------------------------------------
    # 5. Structural Optimization
    # ------------------------------------------------------------------
    print("\n[5] Structural Optimization")
    L_opt, M_max_opt, d_max_opt = 1.0, 5000.0, 0.005
    E_opt, rho_opt, sigma_allow_opt = 200e9, 7850.0, 250e6
    res_grad = optimize_beam_gradient(L_opt, M_max_opt, d_max_opt,
                                      E_opt, rho_opt, sigma_allow_opt)
    print(f"  Gradient (SLSQP): b={res_grad.x[0]:.4f} m, h={res_grad.x[1]:.4f} m, "
          f"weight={res_grad.fun:.4f} N")
    b_ga, w_ga = genetic_algorithm_beam(L_opt, M_max_opt, d_max_opt,
                                        E_opt, rho_opt, sigma_allow_opt)
    print(f"  GA: b={b_ga[0]:.4f} m, h={b_ga[1]:.4f} m, weight={w_ga:.4f} N")

    # ------------------------------------------------------------------
    # 6. Rotordynamics - Jeffcott Rotor
    # ------------------------------------------------------------------
    print("\n[6] Rotordynamics - Jeffcott Rotor")
    rotor = JeffcottRotor(m=50.0, k=1e6, c=500.0, e=0.001)
    wc = rotor.critical_speed()
    print(f"  Critical speed: {wc:.1f} rad/s ({wc * 60.0 / (2.0 * np.pi):.1f} RPM)")
    om = np.linspace(0.0, 2.0 * wc, 200)
    X = np.array([rotor.unbalanced_response(wi) for wi in om])
    print(f"  Max response near critical: {X.max() * 1000.0:.2f} mm")

    # ------------------------------------------------------------------
    # 7. Contact Mechanics - Hertzian Sphere
    # ------------------------------------------------------------------
    print("\n[7] Contact Mechanics - Hertzian Sphere")
    contact = hertzian_contact_sphere(F=1000.0, R=0.05, E1=200e9, nu1=0.3,
                                      E2=200e9, nu2=0.3)
    print(f"  Contact radius: {contact['contact_radius'] * 1000.0:.2f} mm")
    print(f"  Max pressure: {contact['max_pressure'] / 1e6:.1f} MPa")
    print(f"  Max shear stress: {contact['max_shear_stress'] / 1e6:.1f} MPa at "
          f"depth {contact['depth_max_shear'] * 1000.0:.2f} mm")

    # ------------------------------------------------------------------
    # 8. Failure Theories
    # ------------------------------------------------------------------
    print("\n[8] Failure Theories")
    fail = failure_evaluation(sx=150e6, sy=50e6, sz=0.0, txy=60e6,
                              Sy=250e6, Sut=400e6)
    print(f"  Principal stresses: "
          f"{fail['principal_stresses'][0]/1e6:.1f}, "
          f"{fail['principal_stresses'][1]/1e6:.1f}, "
          f"{fail['principal_stresses'][2]/1e6:.1f} MPa")
    print(f"  Von Mises: {fail['von_mises']/1e6:.1f} MPa, "
          f"Safety (yield): {fail['vm_yield_safety']:.2f}")
    print(f"  Tresca: {fail['tresca']/1e6:.1f} MPa, "
          f"Safety (yield): {fail['tresca_yield_safety']:.2f}")

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    plt.figure(1)
    plt.plot(w, mag, 'b-', linewidth=2)
    plt.title("SDOF Frequency Response Magnitude")
    plt.xlabel("Frequency (rad/s)")
    plt.ylabel("Magnitude")
    plt.grid(True)

    plt.figure(2)
    plt.plot(om * 60.0 / (2.0 * np.pi), X * 1000.0, 'r-', linewidth=2)
    plt.title("Jeffcott Rotor Unbalanced Response")
    plt.xlabel("Speed (RPM)")
    plt.ylabel("Amplitude (mm)")
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    main()