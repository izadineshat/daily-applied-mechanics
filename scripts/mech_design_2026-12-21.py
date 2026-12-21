from __future__ import annotations

import numpy as np
from numpy.linalg import solve, eigvalsh
from scipy.linalg import eigh
from scipy.optimize import minimize, differential_evolution, NonlinearConstraint
from scipy.integrate import solve_ivp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# STRESS & STRAIN TRANSFORMATIONS (MOHR, VON MISES, TRESCA, FAILURE THEORIES)
# =============================================================================

class StressState2D:
    """Plane stress state (sx, sy, tau_xy) with transformations and failure metrics."""

    def __init__(self, sx: float, sy: float, tau_xy: float):
        self.sx = float(sx)
        self.sy = float(sy)
        self.tau_xy = float(tau_xy)

    def principal_stresses(self) -> tuple[float, float]:
        """Return (sigma_1, sigma_2), algebraically sorted."""
        avg = 0.5 * (self.sx + self.sy)
        radius = np.sqrt(((self.sx - self.sy) / 2.0) ** 2 + self.tau_xy ** 2)
        return avg + radius, avg - radius

    def principal_angle(self) -> float:
        """Orientation of sigma_1 from x-axis (radians)."""
        return 0.5 * np.arctan2(2.0 * self.tau_xy, self.sx - self.sy)

    def max_shear_stress(self) -> float:
        return np.sqrt(((self.sx - self.sy) / 2.0) ** 2 + self.tau_xy ** 2)

    def von_mises(self) -> float:
        return np.sqrt(
            self.sx ** 2 - self.sx * self.sy + self.sy ** 2 + 3.0 * self.tau_xy ** 2
        )

    def tresca(self) -> float:
        s1, s2 = self.principal_stresses()
        return max(abs(s1), abs(s2), abs(s1 - s2))

    def max_principal_stress(self) -> float:
        s1, _ = self.principal_stresses()
        return abs(s1)

    def transform(self, theta: float) -> StressState2D:
        """Stress state in axes rotated by theta (radians, CCW)."""
        c = np.cos(theta)
        s = np.sin(theta)
        sx_p = self.sx * c ** 2 + self.sy * s ** 2 + 2.0 * self.tau_xy * s * c
        sy_p = self.sx * s ** 2 + self.sy * c ** 2 - 2.0 * self.tau_xy * s * c
        tau_xy_p = (self.sy - self.sx) * s * c + self.tau_xy * (c ** 2 - s ** 2)
        return StressState2D(sx_p, sy_p, tau_xy_p)

    def mohr_circle(self) -> tuple[float, float]:
        """Return (center, radius) of Mohr's circle in normal/shear stress space."""
        center = 0.5 * (self.sx + self.sy)
        radius = self.max_shear_stress()
        return center, radius

    def plot_mohr(self, ax=None):
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5))
        center, radius = self.mohr_circle()
        s1, s2 = self.principal_stresses()
        theta = np.linspace(0.0, 2.0 * np.pi, 400)
        ax.plot(center + radius * np.cos(theta), radius * np.sin(theta), lw=2, label="Mohr's circle")
        ax.plot([self.sx, self.sy], [self.tau_xy, -self.tau_xy], "o", label="(sx, txy) / (sy, -txy)")
        ax.plot([s1, s2], [0.0, 0.0], "ro", label="Principal stresses")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("Normal stress (Pa)")
        ax.set_ylabel("Shear stress (Pa)")
        ax.set_title("Mohr's Circle - Plane Stress")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend()
        return ax


def principal_stresses_3d(sx, sy, sz, txy=0.0, tyz=0.0, txz=0.0) -> np.ndarray:
    """Principal stresses (descending) from a 3D stress tensor."""
    T = np.array(
        [[sx, txy, txz],
         [txy, sy, tyz],
         [txz, tyz, sz]],
        dtype=float,
    )
    vals = eigvalsh(T)
    return vals[::-1]


def von_mises_3d(sx, sy, sz, txy=0.0, tyz=0.0, txz=0.0) -> float:
    return float(
        np.sqrt(
            0.5
            * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
            + 3.0 * (txy ** 2 + tyz ** 2 + txz ** 2)
        )
    )


def tresca_3d(sx, sy, sz, txy=0.0, tyz=0.0, txz=0.0) -> float:
    s = principal_stresses_3d(sx, sy, sz, txy, tyz, txz)
    return float(s[0] - s[2])


# =============================================================================
# FINITE ELEMENT ANALYSIS: TRUSS, BEAM, PLATE (CST / QUAD4)
# =============================================================================

def truss_local_stiffness(E: float, A: float, L: float) -> np.ndarray:
    k = (E * A / L) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return k


def truss_transformation_matrix(c: float, s: float) -> np.ndarray:
    return np.array(
        [[c, s, 0.0, 0.0],
         [0.0, 0.0, c, s]],
        dtype=float,
    )


class TrussModel:
    """2D pin-jointed truss with axial DOFs only."""

    def __init__(self):
        self.nodes: dict[int, tuple[float, float]] = {}
        self.elements: list[tuple[int, int, float, float]] = []
        self.fixed: dict[int, list[bool]] = {}
        self.forces: dict[int, list[float]] = {}

    def add_node(self, nid: int, x: float, y: float):
        self.nodes[nid] = (float(x), float(y))

    def add_element(self, n1: int, n2: int, E: float, A: float):
        self.elements.append((n1, n2, float(E), float(A)))

    def fix_node(self, nid: int, dx: bool = True, dy: bool = True):
        self.fixed[nid] = [bool(dx), bool(dy)]

    def apply_force(self, nid: int, fx: float, fy: float):
        self.forces[nid] = [float(fx), float(fy)]

    def assemble(self):
        node_ids = list(self.nodes.keys())
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        ndof = 2 * len(node_ids)
        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)
        for n1, n2, E, A in self.elements:
            x1, y1 = self.nodes[n1]
            x2, y2 = self.nodes[n2]
            L = np.hypot(x2 - x1, y2 - y1)
            c = (x2 - x1) / L
            s = (y2 - y1) / L
            k_loc = truss_local_stiffness(E, A, L)
            T = truss_transformation_matrix(c, s)
            k_gl = T.T @ k_loc @ T
            dofs = [
                2 * id_to_idx[n1], 2 * id_to_idx[n1] + 1,
                2 * id_to_idx[n2], 2 * id_to_idx[n2] + 1,
            ]
            for i in range(4):
                for j in range(4):
                    K[dofs[i], dofs[j]] += k_gl[i, j]
        for nid, (fx, fy) in self.forces.items():
            i = id_to_idx[nid]
            F[2 * i] += fx
            F[2 * i + 1] += fy
        return K, F, id_to_idx

    def solve(self):
        K, F, id_to_idx = self.assemble()
        free = []
        fixed = []
        for nid, i in id_to_idx.items():
            fix = self.fixed.get(nid, [False, False])
            for j in range(2):
                dof = 2 * i + j
                if fix[j]:
                    fixed.append(dof)
                else:
                    free.append(dof)
        free = np.array(free, dtype=int)
        fixed = np.array(fixed, dtype=int)
        U = np.zeros(K.shape[0])
        if free.size:
            U[free] = solve(K[np.ix_(free, free)], F[free])
        R = K @ U - F
        return U, R, id_to_idx

    def element_forces(self, U, id_to_idx):
        results = []
        for n1, n2, E, A in self.elements:
            x1, y1 = self.nodes[n1]
            x2, y2 = self.nodes[n2]
            L = np.hypot(x2 - x1, y2 - y1)
            c = (x2 - x1) / L
            s = (y2 - y1) / L
            T = truss_transformation_matrix(c, s)
            dofs = [
                2 * id_to_idx[n1], 2 * id_to_idx[n1] + 1,
                2 * id_to_idx[n2], 2 * id_to_idx[n2] + 1,
            ]
            u_gl = U[dofs]
            u_loc = T @ u_gl
            N = E * A / L * (u_loc[1] - u_loc[0])
            results.append(
                {"nodes": (n1, n2), "length": L, "force": N, "stress": N / A}
            )
        return results


def beam_local_stiffness(E: float, A: float, I: float, L: float) -> np.ndarray:
    """6x6 Euler-Bernoulli beam stiffness (u, v, theta at each node)."""
    k = np.zeros((6, 6))
    k[0, 0] = E * A / L
    k[0, 3] = -E * A / L
    k[3, 0] = -E * A / L
    k[3, 3] = E * A / L
    fac = E * I / L ** 3
    kb = np.array(
        [
            [12.0, 6.0 * L, -12.0, 6.0 * L],
            [6.0 * L, 4.0 * L ** 2, -6.0 * L, 2.0 * L ** 2],
            [-12.0, -6.0 * L, 12.0, -6.0 * L],
            [6.0 * L, 2.0 * L ** 2, -6.0 * L, 4.0 * L ** 2],
        ]
    )
    idx = [1, 2, 4, 5]
    for i in range(4):
        for j in range(4):
            k[idx[i], idx[j]] = fac * kb[i, j]
    return k


def beam_transformation_matrix(c: float, s: float) -> np.ndarray:
    T = np.zeros((6, 6))
    R = np.array([[c, s], [-s, c]])
    T[0:2, 0:2] = R
    T[2, 2] = 1.0
    T[3:5, 3:5] = R
    T[5, 5] = 1.0
    return T


class BeamModel2D:
    """2D Euler-Bernoulli frame/beam model (3 DOFs/node: ux, uy, rotz)."""

    def __init__(self):
        self.nodes: dict[int, tuple[float, float]] = {}
        self.elements: list[tuple[int, int, float, float, float]] = []
        self.fixed: dict[int, list[bool]] = {}
        self.forces: dict[int, list[float]] = {}

    def add_node(self, nid: int, x: float, y: float):
        self.nodes[nid] = (float(x), float(y))

    def add_element(self, n1: int, n2: int, E: float, A: float, I: float):
        self.elements.append((n1, n2, float(E), float(A), float(I)))

    def fix_node(self, nid: int, ux: bool = True, uy: bool = True, rot: bool = True):
        self.fixed[nid] = [bool(ux), bool(uy), bool(rot)]

    def apply_force(self, nid: int, fx: float, fy: float, mz: float = 0.0):
        self.forces[nid] = [float(fx), float(fy), float(mz)]

    def assemble(self):
        node_ids = list(self.nodes.keys())
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        ndof = 3 * len(node_ids)
        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)
        for n1, n2, E, A, I in self.elements:
            x1, y1 = self.nodes[n1]
            x2, y2 = self.nodes[n2]
            L = np.hypot(x2 - x1, y2 - y1)
            c = (x2 - x1) / L
            s = (y2 - y1) / L
            k_loc = beam_local_stiffness(E, A, I, L)
            T = beam_transformation_matrix(c, s)
            k_gl = T.T @ k_loc @ T
            dofs = [
                3 * id_to_idx[n1], 3 * id_to_idx[n1] + 1, 3 * id_to_idx[n1] + 2,
                3 * id_to_idx[n2], 3 * id_to_idx[n2] + 1, 3 * id_to_idx[n2] + 2,
            ]
            for i in range(6):
                for j in range(6):
                    K[dofs[i], dofs[j]] += k_gl[i, j]
        for nid, (fx, fy, mz) in self.forces.items():
            i = id_to_idx[nid]
            F[3 * i] += fx
            F[3 * i + 1] += fy
            F[3 * i + 2] += mz
        return K, F, id_to_idx

    def solve(self):
        K, F, id_to_idx = self.assemble()
        free = []
        for nid, i in id_to_idx.items():
            fix = self.fixed.get(nid, [False, False, False])
            for j in range(3):
                if not fix[j]:
                    free.append(3 * i + j)
        free = np.array(free, dtype=int)
        U = np.zeros(K.shape[0])
        if free.size:
            U[free] = solve(K[np.ix_(free, free)], F[free])
        R = K @ U - F
        return U, R, id_to_idx


def cst_element_stiffness(E: float, nu: float, t: float, coords: np.ndarray) -> np.ndarray:
    """Constant Strain Triangle stiffness (plane stress), coords shape (3,2)."""
    x = coords[:, 0]
    y = coords[:, 1]
    A = 0.5 * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]))
    if abs(A) < 1e-14:
        raise ValueError("Degenerate CST element (zero area).")
    b = np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]])
    c = np.array([x[2] - x[1], x[0] - x[2], x[1] - x[0]])
    B = np.zeros((3, 6))
    for i in range(3):
        B[0, 2 * i] = b[i]
        B[1, 2 * i + 1] = c[i]
        B[2, 2 * i] = c[i]
        B[2, 2 * i + 1] = b[i]
    B /= (2.0 * A)
    D = E / (1.0 - nu ** 2) * np.array(
        [[1.0, nu, 0.0],
         [nu, 1.0, 0.0],
         [0.0, 0.0, (1.0 - nu) / 2.0]]
    )
    return t * A * (B.T @ D @ B)


def quad4_element_stiffness(E: float, nu: float, t: float, coords: np.ndarray) -> np.ndarray:
    """4-node bilinear quadrilateral plane stress stiffness with 2x2 Gauss integration."""
    D = E / (1.0 - nu ** 2) * np.array(
        [[1.0, nu, 0.0],
         [nu, 1.0, 0.0],
         [0.0, 0.0, (1.0 - nu) / 2.0]]
    )
    gauss_pts = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
    gauss_w = [1.0, 1.0]
    K = np.zeros((8, 8))
    for xi in gauss_pts:
        for eta in gauss_pts:
            dN_dxi = 0.25 * np.array(
                [-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)]
            )
            dN_deta = 0.25 * np.array(
                [-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)]
            )
            J = np.zeros((2, 2))
            for a in range(4):
                J[0, 0] += dN_dxi[a] * coords[a, 0]
                J[0, 1] += dN_dxi[a] * coords[a, 1]
                J[1, 0] += dN_deta[a] * coords[a, 0]
                J[1, 1] += dN_deta[a] * coords[a, 1]
            detJ = np.linalg.det(J)
            if detJ <= 0:
                raise ValueError("Non-positive Jacobian in Quad4 element.")
            dN_dx = np.linalg.inv(J) @ np.vstack([dN_dxi, dN_deta])
            B = np.zeros((3, 8))
            for a in range(4):
                B[0, 2 * a] = dN_dx[0, a]
                B[1, 2 * a + 1] = dN_dx[1, a]
                B[2, 2 * a] = dN_dx[1, a]
                B[2, 2 * a + 1] = dN_dx[0, a]
            for wi in gauss_w:
                for wj in gauss_w:
                    K += t * detJ * wi * wj * (B.T @ D @ B)
    return K


# =============================================================================
# MECHANICAL VIBRATIONS: SDOF / MDOF / STATE-SPACE
# =============================================================================

class SDOFSystem:
    def __init__(self, m: float = 1.0, c: float = 0.1, k: float = 1000.0):
        self.m = float(m)
        self.c = float(c)
        self.k = float(k)

    @property
    def wn(self) -> float:
        return np.sqrt(self.k / self.m)

    @property
    def zeta(self) -> float:
        return self.c / (2.0 * np.sqrt(self.k * self.m))

    @property
    def wd(self) -> float:
        return self.wn * np.sqrt(max(0.0, 1.0 - self.zeta ** 2))

    def simulate(self, t: np.ndarray, force_func=lambda tt: 0.0, x0=(0.0, 0.0)):
        """State [x, xdot]; force_func(t) -> external force."""

        def rhs(tt, x):
            F = float(force_func(tt))
            return [x[1], (F - self.c * x[1] - self.k * x[0]) / self.m]

        sol = solve_ivp(rhs, (t[0], t[-1]), x0, t_eval=t, rtol=1e-9, atol=1e-12)
        return sol.t, sol.y[0], sol.y[1]

    def frequency_response(self, omega: np.ndarray) -> np.ndarray:
        """Complex compliance X/F vs angular frequency."""
        k = self.k
        m = self.m
        c = self.c
        return 1.0 / (k - m * omega ** 2 + 1j * c * omega)


class MDOFSystem:
    def __init__(self, M: np.ndarray, C: np.ndarray, K: np.ndarray):
        self.M = np.array(M, dtype=float)
        self.C = np.array(C, dtype=float)
        self.K = np.array(K, dtype=float)

    def modal_analysis(self):
        """Undamped natural frequencies (rad/s) and mass-normalized mode shapes."""
        w2, phi = eigh(self.K, self.M)
        wn = np.sqrt(np.maximum(w2, 0.0))
        # Mass normalize: phi.T M phi = I
        for i in range(phi.shape[1]):
            norm = np.sqrt(phi[:, i] @ self.M @ phi[:, i])
            phi[:, i] /= norm
        return wn, phi

    def state_space(self):
        n = self.M.shape[0]
        Z = np.zeros((n, n))
        I = np.eye(n)
        A = np.block(
            [
                [Z, I],
                [-np.linalg.solve(self.M, self.K), -np.linalg.solve(self.M, self.C)],
            ]
        )
        B = np.block([[Z], [np.linalg.inv(self.M)]])
        C_out = np.block([[I, Z]])
        D = np.zeros((n, n))
        return A, B, C_out, D

    def simulate(self, t: np.ndarray, force_func, x0=None):
        n = self.M.shape[0]
        if x0 is None:
            x0 = np.zeros(2 * n)
        A, B, C_out, D = self.state_space()

        def rhs(tt, state):
            F = np.atleast_1d(np.array(force_func(tt), dtype=float))
            return A @ state + B @ F

        sol = solve_ivp(rhs, (t[0], t[-1]), x0, t_eval=t, rtol=1e-9, atol=1e-12)
        return sol.t, sol.y[:n], sol.y[n:]


def rayleigh_damping(M: np.ndarray, K: np.ndarray, zeta1: float, zeta2: float, w1: float, w2: float) -> np.ndarray:
    """Rayleigh damping C = alpha*M + beta*K matching damping ratios at w1, w2."""
    A_mat = np.array(
        [[1.0 / (2.0 * w1), w1 / 2.0],
         [1.0 / (2.0 * w2), w2 / 2.0]]
    )
    alpha, beta = solve(A_mat, np.array([zeta1, zeta2]))
    return alpha * M + beta * K


# =============================================================================
# FATIGUE & FRACTURE MECHANICS
# =============================================================================

class SNCurve:
    """Basquin S-N curve: sigma_a = sigma_f' * (2*N)^b."""

    def __init__(self, sigma_f_prime: float = 900e6, b: float = -0.09):
        self.sigma_f_prime = float(sigma_f_prime)
        self.b = float(b)

    def stress(self, cycles: float) -> float:
        N = max(float(cycles), 1e-6)
        return self.sigma_f_prime * (2.0 * N) ** self.b

    def cycles(self, stress: float) -> float:
        return 0.5 * (stress / self.sigma_f_prime) ** (1.0 / self.b)


class FatigueCriteria:
    def __init__(self, Se: float, Sut: float, Sy: float):
        self.Se = float(Se)
        self.Sut = float(Sut)
        self.Sy = float(Sy)

    def goodman_n(self, sigma_a: float, sigma_m: float) -> float:
        dmg = sigma_a / self.Se + sigma_m / self.Sut
        return 1.0 / dmg if dmg > 0 else np.inf

    def gerber_n(self, sigma_a: float, sigma_m: float) -> float:
        dmg = sigma_a / self.Se + (sigma_m / self.Sut) ** 2
        return 1.0 / dmg if dmg > 0 else np.inf

    def yielding_n(self, sigma_a: float, sigma_m: float) -> float:
        dmg = (sigma_a + sigma_m) / self.Sy
        return 1.0 / dmg if dmg > 0 else np.inf

    def plot_diagram(self, ax=None, sigma_m_max=None):
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5))
        if sigma_m_max is None:
            sigma_m_max = self.Sut * 1.1
        sm = np.linspace(0.0, sigma_m_max, 200)
        sa_goodman = self.Se * (1.0 - sm / self.Sut)
        sa_gerber = self.Se * (1.0 - (sm / self.Sut) ** 2)
        sa_yield = self.Sy - sm
        ax.plot(sm, sa_goodman, label="Goodman")
        ax.plot(sm, sa_gerber, label="Gerber")
        ax.plot(sm, np.clip(sa_yield, 0, None), label="Yield (Langer)")
        ax.set_xlabel("Mean stress (Pa)")
        ax.set_ylabel("Alternating stress (Pa)")
        ax.set_title("Fatigue Failure Diagrams")
        ax.grid(True, alpha=0.3)
        ax.legend()
        return ax


class ParisLaw:
    def __init__(self, C: float = 1.0e-12, m: float = 3.0):
        self.C = float(C)
        self.m = float(m)

    def da_dN(self, delta_K: float) -> float:
        return self.C * delta_K ** self.m

    def cycles_to_grow(self, a0: float, ac: float, delta_K: float) -> float:
        if delta_K <= 0 or ac <= a0:
            return np.inf
        if abs(self.m - 1.0) < 1e-12:
            return np.log(ac / a0) / (self.C * delta_K)
        return (ac ** (1.0 - self.m) - a0 ** (1.0 - self.m)) / (
            self.C * delta_K ** self.m * (1.0 - self.m)
        )


# =============================================================================
# STRUCTURAL OPTIMIZATION: BEAM CROSS-SECTION WEIGHT MINIMIZATION
# =============================================================================

class RectangularSection:
    def __init__(self, b: float, h: float):
        self.b = float(b)
        self.h = float(h)

    @property
    def area(self) -> float:
        return self.b * self.h

    @property
    def inertia(self) -> float:
        return self.b * self.h ** 3 / 12.0

    @property
    def c(self) -> float:
        return self.h / 2.0


def beam_weight_objective(x, L: float, rho: float) -> float:
    b, h = x
    return rho * b * h * L


def beam_nl_constraints(x, L: float, P: float, E: float, Sy: float, delta_max: float, fs: float = 1.5):
    b, h = x
    I = b * h ** 3 / 12.0
    stress = 6.0 * P * L / (b * h ** 2)  # M*c/I, M=P*L
    deflection = P * L ** 3 / (3.0 * E * I)
    return np.array(
        [Sy / fs - stress, delta_max - deflection, b - 1e-4, h - 1e-4]
    )


def optimize_beam_gradient(L, P, E, Sy, delta_max, rho, x0=None, fs=1.5):
    if x0 is None:
        x0 = np.array([0.04, 0.08])
    bounds = [(1e-3, 0.2), (1e-3, 0.4)]
    nlc = NonlinearConstraint(
        lambda x: beam_nl_constraints(x, L, P, E, Sy, delta_max, fs), 0.0, np.inf
    )
    res = minimize(
        beam_weight_objective,
        x0,
        args=(L, rho),
        method="SLSQP",
        bounds=bounds,
        constraints=(nlc,),
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return res


def optimize_beam_ga(L, P, E, Sy, delta_max, rho, fs=1.5):
    bounds = [(1e-3, 0.2), (1e-3, 0.4)]
    nlc = NonlinearConstraint(
        lambda x: beam_nl_constraints(x, L, P, E, Sy, delta_max, fs), 0.0, np.inf
    )
    res = differential_evolution(
        beam_weight_objective,
        bounds,
        args=(L, rho),
        constraints=(nlc,),
        tol=1e-9,
        polish=True,
        seed=42,
        workers=1,
        maxiter=300,
        popsize=25,
    )
    return res


# =============================================================================
# ROTORDYNAMICS & CONTACT MECHANICS
# =============================================================================

class JeffcottRotor:
    def __init__(self, m: float = 10.0, k: float = 1.0e6, c: float = 500.0, e: float = 0.001):
        self.m = float(m)
        self.k = float(k)
        self.c = float(c)
        self.e = float(e)

    @property
    def critical_speed(self) -> float:
        return np.sqrt(self.k / self.m)

    def unbalance_response(self, omega: float) -> tuple[float, float]:
        """Steady-state displacement amplitude and phase (rad) due to rotor unbalance."""
        denom = np.sqrt((self.k - self.m * omega ** 2) ** 2 + (self.c * omega) ** 2)
        X = self.m * self.e * omega ** 2 / denom
        phase = np.arctan2(self.c * omega, self.k - self.m * omega ** 2)
        return X, phase


def hertzian_contact_sphere(F: float, R: float, E1: float, nu1: float, E2: float, nu2: float):
    """Hertzian point contact: sphere (R) against elastic half-space/plane."""
    inv_E_star = (1.0 - nu1 ** 2) / E1 + (1.0 - nu2 ** 2) / E2
    E_star = 1.0 / inv_E_star
    a = (3.0 * F * R / (4.0 * E_star)) ** (1.0 / 3.0)
    p0 = 3.0 * F / (2.0 * np.pi * a ** 2)
    tau_max = 0.31 * p0
    z_max = 0.48 * a
    return a, p0, tau_max, z_max, E_star


# =============================================================================
# DEMONSTRATION
# =============================================================================

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    print("=" * 72)
    print("MECHANICAL ENGINEERING ANALYSIS TOOLBOX - DEMONSTRATION")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Stress / strain transformations & failure theories
    # ------------------------------------------------------------------
    ss = StressState2D(sx=120e6, sy=40e6, tau_xy=50e6)
    s1, s2 = ss.principal_stresses()
    print("\n[1] Plane Stress State")
    print(f"  sigma_x={ss.sx:.1e} Pa, sigma_y={ss.sy:.1e} Pa, tau_xy={ss.tau_xy:.1e} Pa")
    print(f"  Principal stresses: s1={s1:.3e} Pa, s2={s2:.3e} Pa")
    print(f"  von Mises = {ss.von_mises():.3e} Pa | Tresca = {ss.tresca():.3e} Pa")
    print(f"  Max shear = {ss.max_shear_stress():.3e} Pa | Principal angle = {np.degrees(ss.principal_angle()):.2f} deg")

    ax = ss.plot_mohr()
    ax.figure.savefig("mohr_circle.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)

    # 3D example
    s3d = principal_stresses_3d(100e6, 50e6, -20e6, txy=30e6)
    print(f"  3D principals: {s3d}")
    print(f"  3D von Mises = {von_mises_3d(100e6, 50e6, -20e6, txy=30e6):.3e} Pa")

    # ------------------------------------------------------------------
    # 2. FEA: 2D truss
    # ------------------------------------------------------------------
    print("\n[2] 2D Truss FEA")
    truss = TrussModel()
    truss.add_node(1, 0.0, 0.0)
    truss.add_node(2, 3.0, 0.0)
    truss.add_node(3, 3.0, 4.0)
    truss.add_node(4, 0.0, 4.0)
    truss.add_element(1, 2, 210e9, 2.0e-4)
    truss.add_element(2, 3, 210e9, 2.0e-4)
    truss.add_element(3, 4, 210e9, 2.0e-4)
    truss.add_element(4, 1, 210e9, 2.0e-4)
    truss.add_element(1, 3, 210e9, 1.5e-4)
    truss.fix_node(1, True, True)
    truss.fix_node(4, True, True)
    truss.apply_force(2, 0.0, -50e3)
    truss.apply_force(3, 0.0, -50e3)
    U, R, idx = truss.solve()
    print("  Displacements (ux, uy) per node:")
    for nid, i in idx.items():
        print(f"    Node {nid}: ux={U[2*i]: .4e} m, uy={U[2*i+1]: .4e} m")
    for ef in truss.element_forces(U, idx):
        print(f"    Elem {ef['nodes']}: N={ef['force']:.2e} N, stress={ef['stress']:.2e} Pa")

    # ------------------------------------------------------------------
    # 3. FEA: 2D beam (cantilever with end load)
    # ------------------------------------------------------------------
    print("\n[3] 2D Beam FEA (cantilever)")
    beam = BeamModel2D()
    beam.add_node(1, 0.0, 0.0)
    beam.add_node(2, 1.0, 0.0)
    E = 210e9
    A = 5.0e-4
    I = 1.0e-8
    beam.add_element(1, 2, E, A, I)
    beam.fix_node(1, True, True, True)
    beam.apply_force(2, 0.0, -10e3, 0.0)
    U, R, idx = beam.solve()
    tip_uy = U[3 * idx[2] + 1]
    tip_rot = U[3 * idx[2] + 2]
    analytic_uy = -10e3 * 1.0 ** 3 / (3 * E * I)
    print(f"  Tip displacement FEA: {tip_uy:.6e} m")
    print(f"  Tip displacement theory: {analytic_uy:.6e} m")
    print(f"  Tip rotation: {tip_rot:.6e} rad")

    # ------------------------------------------------------------------
    # 4. Vibrations: SDOF frequency response
    # ------------------------------------------------------------------
    print("\n[4] SDOF Vibration")
    sdof = SDOFSystem(m=50.0, c=200.0, k=2.0e6)
    print(f"  wn={sdof.wn:.2f} rad/s, zeta={sdof.zeta:.4f}, wd={sdof.wd:.2f} rad/s")
    w = np.logspace(0, 3, 400)
    H = sdof.frequency_response(w)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(w, np.abs(H), lw=2)
    ax.axvline(sdof.wn, color="r", ls="--", label="Natural frequency")
    ax.set_xlabel("Angular frequency (rad/s)")
    ax.set_ylabel("|X/F| (m/N)")
    ax.set_title("SDOF Frequency Response")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.savefig("sdof_frequency_response.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Vibrations: MDOF modal analysis (2-DOF spring-mass)
    # ------------------------------------------------------------------
    print("\n[5] 2-DOF MDOF Modal Analysis")
    M = np.array([[2.0, 0.0], [0.0, 1.0]])
    K = np.array([[3000.0, -1000.0], [-1000.0, 1000.0]])
    C = rayleigh_damping(M, K, zeta1=0.02, zeta2=0.02, w1=20.0, w2=60.0)
    mdof = MDOFSystem(M, C, K)
    wn, phi = mdof.modal_analysis()
    print(f"  Natural frequencies: {wn} rad/s")
    print("  Mode shapes (columns):")
    print(phi)

    # ------------------------------------------------------------------
    # 6. Fatigue & fracture
    # ------------------------------------------------------------------
    print("\n[6] Fatigue & Fracture")
    sn = SNCurve(sigma_f_prime=1000e6, b=-0.1)
    for N in [1e3, 1e5, 1e7]:
        print(f"  N={N:.0e} cycles -> sigma_a={sn.stress(N):.2e} Pa")
    print(f"  Reversals for 400 MPa: {sn.cycles(400e6):.2e} cycles")

    crit = FatigueCriteria(Se=300e6, Sut=600e6, Sy=480e6)
    sa, sm = 150e6, 100e6
    print(f"  Goodman n = {crit.goodman_n(sa, sm):.3f}")
    print(f"  Gerber  n = {crit.gerber_n(sa, sm):.3f}")
    print(f"  Yield   n = {crit.yielding_n(sa, sm):.3f}")
    fig, ax = plt.subplots(figsize=(6, 5))
    crit.plot_diagram(ax=ax)
    ax.plot(sm, sa, "ko", label=f"({sm:.1e}, {sa:.1e})")
    ax.legend()
    fig.savefig("fatigue_diagram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    paris = ParisLaw(C=2.0e-12, m=3.0)
    N_paris = paris.cycles_to_grow(a0=0.005, ac=0.02, delta_K=15e6)
    print(f"  Paris cycles 5mm -> 20mm at dK=15 MPa√m: {N_paris:.2e} cycles")

    # ------------------------------------------------------------------
    # 7. Structural optimization
    # ------------------------------------------------------------------
    print("\n[7] Beam Cross-Section Optimization")
    Lb = 1.0
    Pb = 20e3
    Eb = 210e9
    Syb = 300e6
    delta_max = 0.004
    rho_b = 7850.0

    res_grad = optimize_beam_gradient(Lb, Pb, Eb, Syb, delta_max, rho_b)
    print("  Gradient-based (SLSQP):")
    print(f"    b={res_grad.x[0]:.5f} m, h={res_grad.x[1]:.5f} m, weight={res_grad.fun:.4f} N/m")
    print(f"    success={res_grad.success}, msg={res_grad.message}")

    res_ga = optimize_beam_ga(Lb, Pb, Eb, Syb, delta_max, rho_b)
    print("  Genetic algorithm (differential evolution):")
    print(f"    b={res_ga.x[0]:.5f} m, h={res_ga.x[1]:.5f} m, weight={res_ga.fun:.4f} N/m")

    # ------------------------------------------------------------------
    # 8. Rotordynamics: Jeffcott rotor
    # ------------------------------------------------------------------
    print("\n[8] Jeffcott Rotor")
    rotor = JeffcottRotor(m=25.0, k=5.0e6, c=1000.0, e=0.0005)
    print(f"  Critical speed: {rotor.critical_speed:.2f} rad/s ({rotor.critical_speed*60/(2*np.pi):.1f} rpm)")
    om_range = np.linspace(0.1, 2.0 * rotor.critical_speed, 200)
    X_arr = np.array([rotor.unbalance_response(om)[0] for om in om_range])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(om_range, X_arr * 1e3, lw=2)
    ax.axvline(rotor.critical_speed, color="r", ls="--", label="Critical speed")
    ax.set_xlabel("Rotor speed (rad/s)")
    ax.set_ylabel("Unbalance response amplitude (mm)")
    ax.set_title("Jeffcott Rotor Unbalance Response")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig("jeffcott_rotor.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 9. Contact mechanics: Hertzian sphere contact
    # ------------------------------------------------------------------
    print("\n[9] Hertzian Contact (steel sphere on steel plate)")
    F_contact = 5000.0
    R_contact = 0.02
    E_steel = 210e9
    nu_steel = 0.3
    a, p0, tau_max, z_max, E_star = hertzian_contact_sphere(
        F_contact, R_contact, E_steel, nu_steel, E_steel, nu_steel
    )
    print(f"  Contact radius: {a*1e3:.4f} mm")
    print(f"  Max pressure:   {p0/1e6:.2f} MPa")
    print(f"  Max shear:      {tau_max/1e6:.2f} MPa at depth {z_max*1e3:.4f} mm")
    print(f"  Effective modulus: {E_star/1e9:.2f} GPa")

    print("\n" + "=" * 72)
    print("All demonstrations complete. Figures saved to working directory.")
    print("=" * 72)