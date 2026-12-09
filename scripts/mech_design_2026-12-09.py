import numpy as np
from scipy import linalg, optimize, integrate
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional, Callable, Sequence

# -----------------------------------------------------------------------------
# 1. FINITE ELEMENT ANALYSIS (2D Truss / 2D Euler-Bernoulli Beam / CST Plate)
# -----------------------------------------------------------------------------

def truss_element_stiffness(x1: float, y1: float,
                            x2: float, y2: float,
                            E: float, A: float) -> Tuple[np.ndarray, float, float, float]:
    """
    2D truss element stiffness matrix in global coordinates.

    Returns
    -------
    k_g : (4,4) ndarray
        Global stiffness matrix.
    L : float
        Element length.
    c, s : float
        Direction cosines.
    """
    dx = x2 - x1
    dy = y2 - y1
    L = np.hypot(dx, dy)
    if L == 0.0:
        raise ValueError("Truss element has zero length.")
    c = dx / L
    s = dy / L

    k_local = (E * A / L) * np.array([[1.0, -1.0],
                                      [-1.0, 1.0]])
    T = np.array([[c, s, 0.0, 0.0],
                  [0.0, 0.0, c, s]])  # global -> local DOF map
    k_g = T.T @ k_local @ T
    return k_g, L, c, s


def assemble_truss(nodes: Sequence[Tuple[float, float]],
                   elements: Sequence[Tuple[int, int]],
                   E: float,
                   A: float,
                   forces: Dict[int, Tuple[float, float]],
                   fixed_dofs: Sequence[int]):
    """
    Assemble and solve a linear elastic 2D truss.

    Parameters
    ----------
    nodes : list of (x, y)
    elements : list of (node_i, node_j)
    E : Young's modulus (Pa)
    A : Cross-sectional area (m^2)
    forces : {node_index: (Fx, Fy)}
    fixed_dofs : list of constrained global DOF indices

    Returns
    -------
    u : (ndof,) ndarray
        Nodal displacement vector.
    R : (ndof,) ndarray
        Reaction force vector (K @ u - F).
    K : (ndof, ndof) ndarray
        Global stiffness matrix.
    F : (ndof,) ndarray
        Global force vector.
    """
    n_nodes = len(nodes)
    ndof = 2 * n_nodes
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)

    for (i, j) in elements:
        x1, y1 = nodes[i]
        x2, y2 = nodes[j]
        ke, _, _, _ = truss_element_stiffness(x1, y1, x2, y2, E, A)
        dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += ke[a, b]

    for node, (fx, fy) in forces.items():
        F[2 * node] += fx
        F[2 * node + 1] += fy

    all_dofs = np.arange(ndof)
    fixed = np.asarray(list(fixed_dofs), dtype=int)
    free = np.setdiff1d(all_dofs, fixed)

    u = np.zeros(ndof)
    if free.size > 0:
        u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a='pos')
    R = K @ u - F
    return u, R, K, F


def truss_element_forces(nodes: Sequence[Tuple[float, float]],
                         elements: Sequence[Tuple[int, int]],
                         u: np.ndarray,
                         E: float,
                         A: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute axial stress and force for each truss element from displacements.
    """
    stresses = []
    forces = []
    for (i, j) in elements:
        x1, y1 = nodes[i]
        x2, y2 = nodes[j]
        dx = x2 - x1
        dy = y2 - y1
        L = np.hypot(dx, dy)
        c = dx / L
        s = dy / L
        T = np.array([[c, s, 0.0, 0.0],
                      [0.0, 0.0, c, s]])
        dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        ue = u[dofs]
        uloc = T @ ue
        strain = (uloc[1] - uloc[0]) / L
        stress = E * strain
        force = stress * A
        stresses.append(stress)
        forces.append(force)
    return np.array(stresses), np.array(forces)


def beam_element_stiffness(x1: float, y1: float,
                           x2: float, y2: float,
                           E: float, I: float,
                           A: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """
    2D Euler-Bernoulli beam element stiffness matrix (6 DOFs).
    DOF order per node: [ux, uy, theta_z].

    Returns
    -------
    k_g : (6,6) ndarray
        Global stiffness matrix.
    L : float
        Element length.
    """
    dx = x2 - x1
    dy = y2 - y1
    L = np.hypot(dx, dy)
    if L == 0.0:
        raise ValueError("Beam element has zero length.")
    c = dx / L
    s = dy / L

    k = np.zeros((6, 6))
    if A is not None:
        axial = E * A / L
        k[0, 0] = axial
        k[0, 3] = -axial
        k[3, 0] = -axial
        k[3, 3] = axial

    EI = E * I
    k[1, 1] = 12.0 * EI / L**3
    k[1, 2] = 6.0 * EI / L**2
    k[1, 4] = -12.0 * EI / L**3
    k[1, 5] = 6.0 * EI / L**2

    k[2, 1] = 6.0 * EI / L**2
    k[2, 2] = 4.0 * EI / L
    k[2, 4] = -6.0 * EI / L**2
    k[2, 5] = 2.0 * EI / L

    k[4, 1] = -12.0 * EI / L**3
    k[4, 2] = -6.0 * EI / L**2
    k[4, 4] = 12.0 * EI / L**3
    k[4, 5] = -6.0 * EI / L**2

    k[5, 1] = 6.0 * EI / L**2
    k[5, 2] = 2.0 * EI / L
    k[5, 4] = -6.0 * EI / L**2
    k[5, 5] = 4.0 * EI / L

    # Enforce symmetry
    k = np.triu(k) + np.triu(k, 1).T

    # Transformation: global -> local DOFs
    T = np.zeros((6, 6))
    T[0:2, 0:2] = np.array([[c, s], [-s, c]])
    T[2, 2] = 1.0
    T[3:5, 3:5] = np.array([[c, s], [-s, c]])
    T[5, 5] = 1.0

    k_g = T.T @ k @ T
    return k_g, L


def assemble_beam(nodes: Sequence[Tuple[float, float]],
                  elements: Sequence[Tuple[int, int]],
                  E: float,
                  I: float,
                  A: Optional[float] = None,
                  forces: Optional[Dict[int, Tuple[float, float, float]]] = None,
                  fixed_dofs: Optional[Sequence[int]] = None):
    """
    Assemble and solve a linear elastic 2D beam frame.
    DOFs per node: 3 (ux, uy, rotation).
    """
    if forces is None:
        forces = {}
    if fixed_dofs is None:
        fixed_dofs = []

    n_nodes = len(nodes)
    ndof = 3 * n_nodes
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)

    for (i, j) in elements:
        x1, y1 = nodes[i]
        x2, y2 = nodes[j]
        ke, _ = beam_element_stiffness(x1, y1, x2, y2, E, I, A)
        dofs = [3 * i, 3 * i + 1, 3 * i + 2,
                3 * j, 3 * j + 1, 3 * j + 2]
        for a in range(6):
            for b in range(6):
                K[dofs[a], dofs[b]] += ke[a, b]

    for node, (fx, fy, mz) in forces.items():
        F[3 * node] += fx
        F[3 * node + 1] += fy
        F[3 * node + 2] += mz

    all_dofs = np.arange(ndof)
    fixed = np.asarray(list(fixed_dofs), dtype=int)
    free = np.setdiff1d(all_dofs, fixed)

    u = np.zeros(ndof)
    if free.size > 0:
        u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a='pos')
    R = K @ u - F
    return u, R, K, F


def cst_element_stiffness(x1: float, y1: float,
                          x2: float, y2: float,
                          x3: float, y3: float,
                          E: float, nu: float,
                          t: float) -> np.ndarray:
    """
    Constant Strain Triangle (CST) plate element stiffness (plane stress).
    Returns 6x6 stiffness matrix for DOFs [u1,v1,u2,v2,u3,v3].
    """
    detJ = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    if detJ == 0.0:
        raise ValueError("CST element has zero area.")
    Area = 0.5 * detJ

    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])

    B = np.zeros((3, 6))
    for i in range(3):
        B[0, 2 * i] = b[i]
        B[1, 2 * i + 1] = c[i]
        B[2, 2 * i] = c[i]
        B[2, 2 * i + 1] = b[i]
    B /= (2.0 * Area)

    D = E / (1.0 - nu**2) * np.array([[1.0, nu, 0.0],
                                      [nu, 1.0, 0.0],
                                      [0.0, 0.0, (1.0 - nu) / 2.0]])

    ke = t * Area * (B.T @ D @ B)
    return ke


# -----------------------------------------------------------------------------
# 2. STRESS & STRAIN TRANSFORMATIONS (Mohr's Circle, Von Mises, Tresca)
# -----------------------------------------------------------------------------

class StressState:
    """
    Represent a 3D stress state and compute failure-related quantities.
    """

    def __init__(self,
                 sx: float,
                 sy: float,
                 tau_xy: float,
                 sz: float = 0.0,
                 tau_yz: float = 0.0,
                 tau_zx: float = 0.0):
        self.sx = sx
        self.sy = sy
        self.sz = sz
        self.tau_xy = tau_xy
        self.tau_yz = tau_yz
        self.tau_zx = tau_zx

    def tensor(self) -> np.ndarray:
        return np.array([
            [self.sx, self.tau_xy, self.tau_zx],
            [self.tau_xy, self.sy, self.tau_yz],
            [self.tau_yz, self.tau_zx, self.sz]
        ])

    def principal_stresses(self) -> np.ndarray:
        """Return principal stresses sorted descending: s1 >= s2 >= s3."""
        vals = np.linalg.eigvalsh(self.tensor())
        return np.sort(vals)[::-1]

    def von_mises(self) -> float:
        s = self.principal_stresses()
        return np.sqrt(0.5 * ((s[0] - s[1])**2 +
                              (s[1] - s[2])**2 +
                              (s[2] - s[0])**2))

    def tresca(self) -> float:
        """Tresca equivalent stress = s_max - s_min."""
        s = self.principal_stresses()
        return s[0] - s[2]

    def max_shear_stress(self) -> float:
        s = self.principal_stresses()
        return 0.5 * (s[0] - s[2])

    def mohr_circle_2d(self):
        """
        2D Mohr's circle parameters for the (sx, sy, tau_xy) state.

        Returns
        -------
        center : float
        radius : float
        theta_p : float
            Principal plane angle (rad) from x-axis.
        s1, s2 : float
            In-plane principal stresses.
        """
        center = 0.5 * (self.sx + self.sy)
        radius = np.sqrt(0.25 * (self.sx - self.sy)**2 + self.tau_xy**2)
        s1 = center + radius
        s2 = center - radius
        theta_p = 0.5 * np.arctan2(2.0 * self.tau_xy, self.sx - self.sy)
        return center, radius, theta_p, s1, s2

    def transform(self, theta: float) -> Tuple[float, float, float]:
        """Transform stresses to axes rotated by theta (rad)."""
        c = np.cos(theta)
        s = np.sin(theta)
        sx_t = (self.sx * c**2 + self.sy * s**2 +
                2.0 * self.tau_xy * s * c)
        sy_t = (self.sx * s**2 + self.sy * c**2 -
                2.0 * self.tau_xy * s * c)
        tau_t = ((self.sy - self.sx) * s * c +
                 self.tau_xy * (c**2 - s**2))
        return sx_t, sy_t, tau_t


# -----------------------------------------------------------------------------
# 3. MECHANICAL VIBRATIONS (SDOF / MDOF / State-Space)
# -----------------------------------------------------------------------------

class SDOFSystem:
    """Single-degree-of-freedom damped oscillator."""

    def __init__(self, m: float, k: float, c: float = 0.0):
        self.m = m
        self.k = k
        self.c = c
        self.wn = np.sqrt(k / m)
        self.zeta = c / (2.0 * np.sqrt(m * k))

    def frequency_response(self, omega: float,
                           F0: float = 1.0) -> Tuple[float, float]:
        """Steady-state amplitude and phase for harmonic force F0 sin(w t)."""
        denom = np.sqrt((self.k - self.m * omega**2)**2 +
                        (self.c * omega)**2)
        X = F0 / denom
        phi = np.arctan2(self.c * omega, self.k - self.m * omega**2)
        return X, phi

    def magnification_factor(self, omega: float) -> float:
        r = omega / self.wn
        return 1.0 / np.sqrt((1.0 - r**2)**2 +
                             (2.0 * self.zeta * r)**2)

    def transmissibility(self, omega: float) -> float:
        r = omega / self.wn
        return (np.sqrt(1.0 + (2.0 * self.zeta * r)**2) /
                np.sqrt((1.0 - r**2)**2 + (2.0 * self.zeta * r)**2))

    def time_response(self,
                      t: np.ndarray,
                      x0: float = 0.0,
                      v0: float = 0.0,
                      F_func: Optional[Callable[[float], float]] = None):
        """Transient response via state-space integration."""

        def ode(tau, y):
            x, v = y
            F = 0.0 if F_func is None else F_func(tau)
            dxdt = v
            dvdt = (F - self.c * v - self.k * x) / self.m
            return [dxdt, dvdt]

        sol = integrate.solve_ivp(ode,
                                  [t[0], t[-1]],
                                  [x0, v0],
                                  t_eval=t,
                                  rtol=1e-9,
                                  atol=1e-12)
        return sol.t, sol.y[0], sol.y[1]


class MDOFSystem:
    """Multi-degree-of-freedom damped vibration system."""

    def __init__(self, M: np.ndarray,
                 C: np.ndarray,
                 K: np.ndarray):
        self.M = np.array(M, dtype=float)
        self.C = np.array(C, dtype=float)
        self.K = np.array(K, dtype=float)
        self.ndof = self.M.shape[0]

    def modal_analysis(self):
        """
        Undamped modal analysis: solve K phi = w^2 M phi.
        Returns natural frequencies (rad/s) and mass-normalized mode shapes.
        """
        w2, phi = linalg.eigh(self.K, self.M)
        wn = np.sqrt(np.maximum(w2, 0.0))
        # Mass-normalize each mode: phi_i^T M phi_i = 1
        for i in range(self.ndof):
            norm = np.sqrt(phi[:, i] @ self.M @ phi[:, i])
            if norm > 1e-12:
                phi[:, i] /= norm
        return wn, phi

    def state_space(self):
        """
        Convert second-order M xdd + C xd + K x = F to first-order form.
        Returns A, B, C_mat, D.
        """
        n = self.ndof
        M_inv = linalg.inv(self.M)
        A = np.zeros((2 * n, 2 * n))
        A[0:n, n:2 * n] = np.eye(n)
        A[n:2 * n, 0:n] = -M_inv @ self.K
        A[n:2 * n, n:2 * n] = -M_inv @ self.C
        B = np.zeros((2 * n, n))
        B[n:2 * n, :] = M_inv
        C_mat = np.zeros((n, 2 * n))
        C_mat[:, 0:n] = np.eye(n)
        D = np.zeros((n, n))
        return A, B, C_mat, D

    def frequency_response(self, omega: float,
                           f_vec: np.ndarray) -> np.ndarray:
        """Direct frequency response: X = (-w^2 M + i w C + K)^-1 F."""
        Z = -omega**2 * self.M + 1j * omega * self.C + self.K
        return linalg.solve(Z, np.array(f_vec, dtype=complex))


# -----------------------------------------------------------------------------
# 4. FATIGUE & FRACTURE MECHANICS (S-N, Goodman/Gerber, Paris Law)
# -----------------------------------------------------------------------------

def basquin_life(sigma_a: float,
                 sigma_f: float,
                 b: float) -> float:
    """
    Estimate cycles to failure from Basquin's law:
    sigma_a = sigma_f * (2N)^b.
    """
    if sigma_a <= 0 or sigma_f <= 0:
        return np.inf
    return 0.5 * (sigma_a / sigma_f)**(1.0 / b)


def goodman_safety_factor(sigma_a: float,
                          sigma_m: float,
                          Se: float,
                          Sut: float) -> float:
    """Goodman linear fatigue safety factor."""
    denom = sigma_a / Se + sigma_m / Sut
    if denom <= 0:
        return np.inf
    return 1.0 / denom


def gerber_safety_factor(sigma_a: float,
                         sigma_m: float,
                         Se: float,
                         Sut: float) -> float:
    """Gerber parabolic fatigue safety factor."""
    a = (sigma_m / Sut)**2
    b = sigma_a / Se
    if a == 0:
        return Se / sigma_a if sigma_a > 0 else np.inf
    # Solve a*n^2 + b*n - 1 = 0 for positive n
    disc = b**2 + 4.0 * a
    if disc < 0:
        return 0.0
    n = (-b + np.sqrt(disc)) / (2.0 * a)
    return n if n > 0 else 0.0


def paris_cycles_to_failure(a0: float,
                            ac: float,
                            C: float,
                            m: float,
                            delta_sigma: float,
                            Y: float = 1.0) -> float:
    """
    Integrate Paris' law da/dN = C (delta_K)^m with
    delta_K = Y * delta_sigma * sqrt(pi * a).
    Returns number of cycles to grow crack from a0 to ac.
    """
    if a0 <= 0 or ac <= a0 or C <= 0 or delta_sigma <= 0:
        return np.inf
    coeff = C * (Y * delta_sigma * np.sqrt(np.pi))**m
    if abs(m - 2.0) < 1e-9:
        return (1.0 / coeff) * np.log(ac / a0)
    else:
        return ((ac**(1.0 - m / 2.0) - a0**(1.0 - m / 2.0)) /
                ((1.0 - m / 2.0) * coeff))


# -----------------------------------------------------------------------------
# 5. STRUCTURAL OPTIMIZATION (Beam Cross-Section: SLSQP & Differential Evolution)
# -----------------------------------------------------------------------------

def beam_rectangle_weight(h: np.ndarray,
                          L: float,
                          b: float,
                          rho: float) -> float:
    """Weight of rectangular beam cross-section (width b fixed, height h variable)."""
    return rho * b * h[0] * L


def beam_rectangle_constraints(L: float,
                               P: float,
                               E: float,
                               b: float,
                               sigma_allow: float,
                               delta_allow: float):
    """Return constraint functions for bending stress and deflection."""

    def stress_con(h):
        h = h[0]
        sigma = 6.0 * P * L / (b * h**2)  # cantilever end load
        return sigma_allow - sigma

    def deflection_con(h):
        h = h[0]
        delta = 4.0 * P * L**3 / (E * b * h**3)  # cantilever end load
        return delta_allow - delta

    return stress_con, deflection_con


def optimize_beam_slsqp(L: float,
                        P: float,
                        E: float,
                        rho: float,
                        b: float,
                        sigma_allow: float,
                        delta_allow: float,
                        h0: float = 0.05,
                        h_bounds: Tuple[float, float] = (0.01, 1.0)):
    """Gradient-based (SLSQP) weight minimization."""
    con_stress, con_deflect = beam_rectangle_constraints(
        L, P, E, b, sigma_allow, delta_allow)
    constraints = [{'type': 'ineq', 'fun': con_stress},
                   {'type': 'ineq', 'fun': con_deflect}]
    res = optimize.minimize(
        beam_rectangle_weight,
        x0=[h0],
        args=(L, b, rho),
        bounds=[h_bounds],
        constraints=constraints,
        method='SLSQP',
        options={'ftol': 1e-12, 'disp': False}
    )
    return res


def optimize_beam_de(L: float,
                     P: float,
                     E: float,
                     rho: float,
                     b: float,
                     sigma_allow: float,
                     delta_allow: float,
                     h_bounds: Tuple[float, float] = (0.01, 1.0)):
    """Global (differential evolution) weight minimization with constraints."""

    def con(h):
        h = h[0]
        sigma = 6.0 * P * L / (b * h**2)
        delta = 4.0 * P * L**3 / (E * b * h**3)
        return np.array([sigma_allow - sigma,
                         delta_allow - delta])

    nlc = optimize.NonlinearConstraint(con, 0.0, np.inf)
    res = optimize.differential_evolution(
        beam_rectangle_weight,
        [h_bounds],
        args=(L, b, rho),
        constraints=(nlc,),
        tol=1e-9,
        polish=True,
        updating='immediate',
        workers=1
    )
    return res


# -----------------------------------------------------------------------------
# 6. ROTORDYNAMICS (Jeffcott Rotor)
# -----------------------------------------------------------------------------

class JeffcottRotor:
    """Simple Jeffcott rotor model for unbalance response."""

    def __init__(self, m: float, k: float, c: float, e: float):
        self.m = m
        self.k = k
        self.c = c
        self.e = e
        self.wn = np.sqrt(k / m)
        self.zeta = c / (2.0 * np.sqrt(m * k))

    def critical_speed(self) -> float:
        return self.wn

    def steady_state_amplitude(self, omega: float) -> float:
        """Steady-state orbit radius due to rotating unbalance."""
        F = self.m * self.e * omega**2
        denom = np.sqrt((self.k - self.m * omega**2)**2 +
                        (self.c * omega)**2)
        return F / denom

    def phase_angle(self, omega: float) -> float:
        return np.arctan2(self.c * omega, self.k - self.m * omega**2)


# -----------------------------------------------------------------------------
# 7. CONTACT MECHANICS (Hertzian Sphere-on-Flat)
# -----------------------------------------------------------------------------

def hertz_contact_sphere_flat(F: float,
                              R: float,
                              E1: float,
                              nu1: float,
                              E2: float,
                              nu2: float):
    """
    Hertzian contact between a sphere and a flat surface.

    Returns
    -------
    E_star : float
        Effective elastic modulus (Pa)
    a : float
        Contact radius (m)
    p0 : float
        Maximum contact pressure (Pa)
    p_mean : float
        Mean contact pressure (Pa)
    delta : float
        Normal approach / deformation (m)
    """
    inv_E_star = ((1.0 - nu1**2) / E1 +
                  (1.0 - nu2**2) / E2)
    E_star = 1.0 / inv_E_star
    a = (3.0 * F * R / (4.0 * E_star))**(1.0 / 3.0)
    p0 = 3.0 * F / (2.0 * np.pi * a**2)
    p_mean = F / (np.pi * a**2)
    delta = a**2 / R
    return E_star, a, p0, p_mean, delta


# -----------------------------------------------------------------------------
# 8. FAILURE THEORIES (Rankine, Tresca, Von Mises)
# -----------------------------------------------------------------------------

def failure_safety_factors(sx: float,
                           sy: float,
                           tau_xy: float,
                           Sy: float,
                           Sut: float,
                           sz: float = 0.0) -> Dict[str, float]:
    """
    Compute factors of safety for common static failure theories.

    Parameters
    ----------
    sx, sy, tau_xy : in-plane stress components (Pa)
    Sy : yield strength (Pa)
    Sut : ultimate tensile strength (Pa)
    sz : out-of-plane normal stress (Pa), default 0 (plane stress)

    Returns
    -------
    dict with principal stresses, equivalent stresses, and FoS values.
    """
    state = StressState(sx, sy, tau_xy, sz=sz)
    s = state.principal_stresses()
    s1, s2, s3 = s
    vm = state.von_mises()
    tresca = state.tresca()

    s_max_abs = max(abs(s1), abs(s3))
    fs_rankine_ult = Sut / s_max_abs if s_max_abs > 0 else np.inf
    fs_rankine_yield = Sy / s_max_abs if s_max_abs > 0 else np.inf
    fs_tresca = Sy / tresca if tresca > 0 else np.inf
    fs_vm = Sy / vm if vm > 0 else np.inf

    return {
        'principal_stresses': s,
        's1': s1,
        's2': s2,
        's3': s3,
        'von_mises': vm,
        'tresca': tresca,
        'max_shear': state.max_shear_stress(),
        'fs_rankine_ultimate': fs_rankine_ult,
        'fs_rankine_yield': fs_rankine_yield,
        'fs_tresca': fs_tresca,
        'fs_von_mises': fs_vm,
    }


# -----------------------------------------------------------------------------
# DEMONSTRATION & PLOTTING
# -----------------------------------------------------------------------------

def _demo_truss():
    print("\n========== 1. FINITE ELEMENT: 2D TRUSS ==========")
    nodes = [(0.0, 0.0), (1.0, 0.0)]
    elements = [(0, 1)]
    E = 200e9       # Pa (steel)
    A = 0.001       # m^2
    forces = {1: (1000.0, 0.0)}   # N at node 1
    fixed_dofs = [0, 1]           # fix node 0

    u, R, K, F = assemble_truss(nodes, elements, E, A, forces, fixed_dofs)
    stresses, forces_el = truss_element_forces(nodes, elements, u, E, A)

    print(f"Displacements u = {np.round(u, 6)} m")
    print(f"Reactions     R = {np.round(R, 6)} N")
    print(f"Element stress= {stresses[0]:.3e} Pa")
    print(f"Element force = {forces_el[0]:.3e} N")


def _demo_beam():
    print("\n========== 2. FINITE ELEMENT: 2D BEAM ==========")
    L = 1.0
    nodes = [(0.0, 0.0), (L, 0.0)]
    elements = [(0, 1)]
    E = 200e9
    I = 1e-6
    A = 0.01
    forces = {1: (0.0, -1000.0, 0.0)}  # end load
    fixed_dofs = [0, 1, 2]             # cantilever

    u, R, K, F = assemble_beam(nodes, elements, E, I, A, forces, fixed_dofs)
    tip_v = u[3 * 1 + 1]
    tip_theta = u[3 * 1 + 2]
    analytic_v = -1000.0 * L**3 / (3.0 * E * I)
    print(f"Tip displacement v = {tip_v:.6e} m (analytic {analytic_v:.6e} m)")
    print(f"Tip rotation     = {tip_theta:.6e} rad")
    print(f"Reactions        = {np.round(R, 6)}")


def _demo_stress_mohr():
    print("\n========== 3. STRESS TRANSFORMATIONS / MOHR ==========")
    sx, sy, tau = 100e6, 40e6, 50e6
    state = StressState(sx, sy, tau)
    center, radius, theta_p, s1, s2 = state.mohr_circle_2d()
    print(f"Principal stresses: s1 = {s1/1e6:.2f} MPa, s2 = {s2/1e6:.2f} MPa")
    print(f"Principal angle   : {np.degrees(theta_p):.2f} deg")
    print(f"Von Mises         : {state.von_mises()/1e6:.2f} MPa")
    print(f"Tresca equiv.     : {state.tresca()/1e6:.2f} MPa")

    # Plot Mohr's circle
    plt.figure()
    theta = np.linspace(0, np.pi, 200)
    circle_x = center + radius * np.cos(theta)
    circle_y = radius * np.sin(theta)
    plt.plot(circle_x, circle_y, label="Mohr's circle")
    plt.plot([sx, sy], [tau, -tau], 'o', label='Stress points')
    plt.plot([center], [0], 'kx', label='Center')
    plt.axhline(0, color='gray', lw=0.5)
    plt.axvline(0, color='gray', lw=0.5)
    plt.xlabel(r'Normal stress $\sigma$ (Pa)')
    plt.ylabel(r'Shear stress $\tau$ (Pa)')
    plt.axis('equal')
    plt.title("Mohr's Circle")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.close()


def _demo_vibrations():
    print("\n========== 4. VIBRATIONS: SDOF & MDOF ==========")
    # SDOF frequency response
    sdof = SDOFSystem(m=1.0, k=10000.0, c=20.0)
    omegas = np.linspace(0, 200, 400)
    amps = []
    for w in omegas:
        X, _ = sdof.frequency_response(w, F0=1.0)
        amps.append(X)

    plt.figure()
    plt.plot(omegas, amps, label='Amplitude')
    plt.axvline(sdof.wn, color='r', ls='--', label=f'$\\omega_n$ = {sdof.wn:.1f} rad/s')
    plt.xlabel('Excitation frequency (rad/s)')
    plt.ylabel('Steady-state amplitude (m, F0=1 N)')
    plt.title('SDOF Frequency Response')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.close()

    # Transient SDOF
    t = np.linspace(0, 2, 500)
    _, x, _ = sdof.time_response(t, x0=0.01, v0=0.0)
    plt.figure()
    plt.plot(t, x)
    plt.xlabel('Time (s)')
    plt.ylabel('Displacement (m)')
    plt.title('SDOF Free Response (x0 = 0.01 m)')
    plt.grid(True, alpha=0.3)
    plt.close()

    # MDOF modal analysis
    M = np.diag([1.0, 1.0])
    K = np.array([[2000.0, -1000.0], [-1000.0, 2000.0]])
    C = 0.1 * M + 0.0001 * K
    mdof = MDOFSystem(M, C, K)
    wn, phi = mdof.modal_analysis()
    print(f"Natural frequencies: {wn} rad/s")
    print(f"Mode shapes (mass-normalized):\n{np.round(phi, 4)}")

    # Plot mode shapes
    plt.figure()
    dofs = np.arange(mdof.ndof)
    plt.stem(dofs, phi[:, 0], linefmt='b-', markerfmt='bo', label='Mode 1')
    plt.stem(dofs + 0.15, phi[:, 1], linefmt='r-', markerfmt='ro', label='Mode 2')
    plt.xlabel('DOF index')
    plt.ylabel('Normalized mode component')
    plt.title('MDOF Mode Shapes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.close()


def _demo_fatigue():
    print("\n========== 5. FATIGUE & FRACTURE ==========")
    Sut = 600e6
    Se = 300e6
    Sy = 480e6
    sigma_a = 150e6
    sigma_m = 100e6

    n_goodman = goodman_safety_factor(sigma_a, sigma_m, Se, Sut)
    n_gerber = gerber_safety_factor(sigma_a, sigma_m, Se, Sut)
    print(f"Goodman safety factor: {n_goodman:.3f}")
    print(f"Gerber safety factor : {n_gerber:.3f}")

    # Goodman / Gerber diagram
    sm_range = np.linspace(0, Sut, 200)
    sa_goodman = Se * (1.0 - sm_range / Sut)
    sa_gerber = Se * (1.0 - (sm_range / Sut)**2)

    plt.figure()
    plt.plot(sm_range / 1e6, sa_goodman / 1e6, 'b-', label='Goodman')
    plt.plot(sm_range / 1e6, sa_gerber / 1e6, 'r--', label='Gerber')
    plt.plot([sigma_m / 1e6], [sigma_a / 1e6], 'ko', label='Operating point')
    plt.xlabel('Mean stress $\\sigma_m$ (MPa)')
    plt.ylabel('Alternating stress $\\sigma_a$ (MPa)')
    plt.title('Fatigue Diagrams')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.close()

    # Paris law
    C = 1e-12
    m = 3.0
    delta_sigma = 100e6
    a0 = 1e-3
    ac = 1e-2
    N = paris_cycles_to_failure(a0, ac, C, m, delta_sigma, Y=1.0)
    print(f"Paris law cycles to failure (a0={a0} m -> ac={ac} m): {N:.2e} cycles")


def _demo_optimization():
    print("\n========== 6. STRUCTURAL OPTIMIZATION ==========")
    L = 1.0
    P = 10000.0
    E = 200e9
    rho = 7850.0
    b = 0.05
    sigma_allow = 200e6
    delta_allow = 0.005

    res_slsqp = optimize_beam_slsqp(L, P, E, rho, b,
                                    sigma_allow, delta_allow,
                                    h0=0.05)
    res_de = optimize_beam_de(L, P, E, rho, b,
                              sigma_allow, delta_allow)

    print(f"SLSQP  : h = {res_slsqp.x[0]:.5f} m, weight = {res_slsqp.fun:.4f} N, success = {res_slsqp.success}")
    print(f"D.E.   : h = {res_de.x[0]:.5f} m, weight = {res_de.fun:.4f} N, success = {res_de.success}")


def _demo_rotor():
    print("\n========== 7. ROTORDYNAMICS: JEFFCOTT ROTOR ==========")
    m = 10.0
    k = 1.0e6
    c = 100.0
    e = 0.001
    rotor = JeffcottRotor(m, k, c, e)
    print(f"Critical speed : {rotor.critical_speed():.1f} rad/s ({rotor.critical_speed()*60/(2*np.pi):.1f} rpm)")

    w_range = np.linspace(0, 2 * rotor.wn, 400)
    amps = [rotor.steady_state_amplitude(w) for w in w_range]
    amps = np.array(amps)

    plt.figure()
    plt.plot(w_range, amps * 1e3, label='Unbalance response')
    plt.axvline(rotor.wn, color='r', ls='--', label='Critical speed')
    plt.xlabel('Rotor speed $\\omega$ (rad/s)')
    plt.ylabel('Steady-state amplitude (mm)')
    plt.title('Jeffcott Rotor Unbalance Response')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.close()


def _demo_contact():
    print("\n========== 8. CONTACT MECHANICS: HERTZ ==========")
    F = 1000.0
    R = 0.05
    E1 = E2 = 200e9
    nu1 = nu2 = 0.3
    E_star, a, p0, p_mean, delta = hertz_contact_sphere_flat(F, R, E1, nu1, E2, nu2)
    print(f"Effective modulus : {E_star/1e9:.2f} GPa")
    print(f"Contact radius    : {a*1e3:.3f} mm")
    print(f"Max pressure      : {p0/1e6:.2f} MPa")
    print(f"Mean pressure     : {p_mean/1e6:.2f} MPa")
    print(f| delta if False else "")  # placeholder removed below


def _demo_failure():
    print("\n========== 9. FAILURE THEORIES ==========")
    sx, sy, tau = 150e6, 50e6, 40e6
    Sy = 300e6
    Sut = 500e6
    res = failure_safety_factors(sx, sy, tau, Sy, Sut)
    print(f"Principal stresses: {np.round(res['principal_stresses']/1e6, 2)} MPa")
    print(f"Von Mises stress  : {res['von_mises']/1e6:.2f} MPa")
    print(f"Tresca stress     : {res['tresca']/1e6:.2f} MPa")
    print(f"FoS (Rankine ult) : {res['fs_rankine_ultimate']:.3f}")
    print(f"FoS (Rankine yield): {res['fs_rankine_yield']:.3f}")
    print(f"FoS (Tresca)      : {res['fs_tresca']:.3f}")
    print(f"FoS (Von Mises)   : {res['fs_von_mises']:.3f}")


if __name__ == '__main__':
    # Avoid GUI backend issues in headless environments
    plt.switch_backend('Agg')

    _demo_truss()
    _demo_beam()
    _demo_stress_mohr()
    _demo_vibrations()
    _demo_fatigue()
    _demo_optimization()
    _demo_rotor()
    _demo_contact()
    _demo_failure()

    print("\nAll demonstrations completed. Figures were generated and closed (Agg backend).")