import numpy as np
from scipy import linalg, optimize, integrate
from scipy.signal import StateSpace, lsim
import matplotlib.pyplot as plt

# ============================================================================
# Mechanical Engineering Toolkit
# Finite Element Analysis / Stress Transformations / Vibrations / Fatigue /
# Optimization / Rotordynamics / Contact / Failure Theories
# ============================================================================

# --------------------------------------------------------------------------
# 1. Finite Element Analysis (2D Truss, 2D Beam, 2D Plane Stress CST Plate)
# --------------------------------------------------------------------------

class TrussModel2D:
    """2D pin-jointed truss finite element model.

    Degrees of freedom per node: [u_x, u_y].
    """

    def __init__(self):
        self.nodes = {}
        self.elements = []
        self._next_id = 0

    def add_node(self, x, y):
        nid = self._next_id
        self.nodes[nid] = (float(x), float(y))
        self._next_id += 1
        return nid

    def add_element(self, ni, nj, E, A):
        self.elements.append({"i": ni, "j": nj, "E": float(E), "A": float(A)})

    def _element_stiffness(self, el):
        xi, yi = self.nodes[el["i"]]
        xj, yj = self.nodes[el["j"]]
        dx = xj - xi
        dy = yj - yi
        L = np.hypot(dx, dy)
        c = dx / L
        s = dy / L
        k = el["E"] * el["A"] / L * np.array([
            [c * c, c * s, -c * c, -c * s],
            [c * s, s * s, -c * s, -s * s],
            [-c * c, -c * s, c * c, c * s],
            [-c * s, -s * s, c * s, s * s],
        ])
        dofs = [2 * el["i"], 2 * el["i"] + 1, 2 * el["j"], 2 * el["j"] + 1]
        return k, dofs

    def assemble(self):
        ndof = 2 * len(self.nodes)
        K = np.zeros((ndof, ndof))
        for el in self.elements:
            k, dofs = self._element_stiffness(el)
            for a in range(4):
                for b in range(4):
                    K[dofs[a], dofs[b]] += k[a, b]
        return K

    def solve(self, force_dict, fixed_dict):
        """Solve the truss system.

        force_dict: {node_id: (f_x, f_y)}
        fixed_dict: {node_id: (fix_x, fix_y)}  True = constrained
        Returns: u, reactions, fixed_bool_array
        """
        ndof = 2 * len(self.nodes)
        F = np.zeros(ndof)
        for nid, (fx, fy) in force_dict.items():
            F[2 * nid] = fx
            F[2 * nid + 1] = fy

        fixed = np.zeros(ndof, dtype=bool)
        for nid, (fix_x, fix_y) in fixed_dict.items():
            fixed[2 * nid] = fix_x
            fixed[2 * nid + 1] = fix_y

        free = ~fixed
        K = self.assemble()
        u = np.zeros(ndof)
        u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a="pos")
        R = K @ u - F
        return u, R, fixed

    def element_forces(self, u):
        """Return axial force in each element (positive = tension)."""
        forces = []
        for el in self.elements:
            _, dofs = self._element_stiffness(el)
            ue = u[dofs]
            xi, yi = self.nodes[el["i"]]
            xj, yj = self.nodes[el["j"]]
            dx = xj - xi
            dy = yj - yi
            L = np.hypot(dx, dy)
            c = dx / L
            s = dy / L
            u_local_i = c * ue[0] + s * ue[1]
            u_local_j = c * ue[2] + s * ue[3]
            N = el["E"] * el["A"] / L * (u_local_j - u_local_i)
            forces.append(N)
        return np.array(forces)


class BeamModel2D:
    """2D Euler-Bernoulli beam finite element model.

    Degrees of freedom per node: [u_x, u_y, theta_z].
    """

    def __init__(self):
        self.nodes = {}
        self.elements = []
        self._next_id = 0

    def add_node(self, x, y):
        nid = self._next_id
        self.nodes[nid] = (float(x), float(y))
        self._next_id += 1
        return nid

    def add_element(self, ni, nj, E, A, I):
        self.elements.append({"i": ni, "j": nj, "E": float(E), "A": float(A), "I": float(I)})

    def _element_stiffness(self, el):
        xi, yi = self.nodes[el["i"]]
        xj, yj = self.nodes[el["j"]]
        dx = xj - xi
        dy = yj - yi
        L = np.hypot(dx, dy)
        c = dx / L
        s = dy / L
        E = el["E"]
        A = el["A"]
        I = el["I"]

        k_local = np.zeros((6, 6))
        k_local[0, 0] = E * A / L
        k_local[0, 3] = -E * A / L
        k_local[3, 0] = -E * A / L
        k_local[3, 3] = E * A / L

        k_local[1, 1] = 12.0 * E * I / L ** 3
        k_local[1, 2] = 6.0 * E * I / L ** 2
        k_local[1, 4] = -12.0 * E * I / L ** 3
        k_local[1, 5] = 6.0 * E * I / L ** 2

        k_local[2, 1] = 6.0 * E * I / L ** 2
        k_local[2, 2] = 4.0 * E * I / L
        k_local[2, 4] = -6.0 * E * I / L ** 2
        k_local[2, 5] = 2.0 * E * I / L

        k_local[4, 1] = -12.0 * E * I / L ** 3
        k_local[4, 2] = -6.0 * E * I / L ** 2
        k_local[4, 4] = 12.0 * E * I / L ** 3
        k_local[4, 5] = -6.0 * E * I / L ** 2

        k_local[5, 1] = 6.0 * E * I / L ** 2
        k_local[5, 2] = 2.0 * E * I / L
        k_local[5, 4] = -6.0 * E * I / L ** 2
        k_local[5, 5] = 4.0 * E * I / L

        T = np.zeros((6, 6))
        T[0, 0] = c
        T[0, 1] = s
        T[1, 0] = -s
        T[1, 1] = c
        T[2, 2] = 1.0
        T[3, 3] = c
        T[3, 4] = s
        T[4, 3] = -s
        T[4, 4] = c
        T[5, 5] = 1.0

        k_global = T.T @ k_local @ T
        dofs = [3 * el["i"], 3 * el["i"] + 1, 3 * el["i"] + 2,
                3 * el["j"], 3 * el["j"] + 1, 3 * el["j"] + 2]
        return k_global, dofs

    def assemble(self):
        ndof = 3 * len(self.nodes)
        K = np.zeros((ndof, ndof))
        for el in self.elements:
            kg, dofs = self._element_stiffness(el)
            for a in range(6):
                for b in range(6):
                    K[dofs[a], dofs[b]] += kg[a, b]
        return K

    def solve(self, force_dict, fixed_dict):
        ndof = 3 * len(self.nodes)
        F = np.zeros(ndof)
        for nid, (fx, fy, mz) in force_dict.items():
            F[3 * nid] = fx
            F[3 * nid + 1] = fy
            F[3 * nid + 2] = mz

        fixed = np.zeros(ndof, dtype=bool)
        for nid, (fix_x, fix_y, fix_m) in fixed_dict.items():
            fixed[3 * nid] = fix_x
            fixed[3 * nid + 1] = fix_y
            fixed[3 * nid + 2] = fix_m

        free = ~fixed
        K = self.assemble()
        u = np.zeros(ndof)
        u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a="pos")
        R = K @ u - F
        return u, R, fixed


class PlateModel2D:
    """Constant Strain Triangle (CST) plane stress element model.

    Degrees of freedom per node: [u_x, u_y].
    """

    def __init__(self, E, nu, thickness):
        self.E = float(E)
        self.nu = float(nu)
        self.t = float(thickness)
        self.nodes = {}
        self.elements = []
        self._next_id = 0

    def add_node(self, x, y):
        nid = self._next_id
        self.nodes[nid] = (float(x), float(y))
        self._next_id += 1
        return nid

    def add_element(self, n1, n2, n3):
        self.elements.append((int(n1), int(n2), int(n3)))

    def _element_stiffness(self, el):
        n1, n2, n3 = el
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]
        x3, y3 = self.nodes[n3]

        A2 = x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)
        if abs(A2) < 1e-14:
            raise ValueError("Degenerate triangular element with zero area.")

        b = np.array([y2 - y3, y3 - y1, y1 - y2])
        c = np.array([x3 - x2, x1 - x3, x2 - x1])

        B = np.array([
            [b[0], 0.0, b[1], 0.0, b[2], 0.0],
            [0.0, c[0], 0.0, c[1], 0.0, c[2]],
            [c[0], b[0], c[1], b[1], c[2], b[2]],
        ]) / A2

        D = self.E / (1.0 - self.nu ** 2) * np.array([
            [1.0, self.nu, 0.0],
            [self.nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - self.nu) / 2.0],
        ])

        area = abs(A2) / 2.0
        k = self.t * area * (B.T @ D @ B)
        dofs = []
        for n in el:
            dofs.extend([2 * n, 2 * n + 1])
        return k, dofs

    def assemble(self):
        ndof = 2 * len(self.nodes)
        K = np.zeros((ndof, ndof))
        for el in self.elements:
            k, dofs = self._element_stiffness(el)
            for a in range(6):
                for b in range(6):
                    K[dofs[a], dofs[b]] += k[a, b]
        return K

    def solve(self, force_dict, fixed_dict):
        ndof = 2 * len(self.nodes)
        F = np.zeros(ndof)
        for nid, (fx, fy) in force_dict.items():
            F[2 * nid] = fx
            F[2 * nid + 1] = fy

        fixed = np.zeros(ndof, dtype=bool)
        for nid, (fix_x, fix_y) in fixed_dict.items():
            fixed[2 * nid] = fix_x
            fixed[2 * nid + 1] = fix_y

        free = ~fixed
        K = self.assemble()
        u = np.zeros(ndof)
        u[free] = linalg.solve(K[np.ix_(free, free)], F[free], assume_a="pos")
        R = K @ u - F
        return u, R, fixed


# --------------------------------------------------------------------------
# 2. Stress & Strain Transformations (Mohr's Circle, Von Mises, Tresca)
# --------------------------------------------------------------------------

class StressState2D:
    """2D plane stress state: sigma_x, sigma_y, tau_xy."""

    def __init__(self, sx, sy, tau_xy):
        self.sx = float(sx)
        self.sy = float(sy)
        self.tau = float(tau_xy)

    def principal(self):
        """Return (sigma_1, sigma_2, max_shear_in_plane, center)."""
        avg = (self.sx + self.sy) / 2.0
        R = np.sqrt(((self.sx - self.sy) / 2.0) ** 2 + self.tau ** 2)
        return avg + R, avg - R, R, avg

    def max_shear_plane(self):
        _, _, R, _ = self.principal()
        return R

    def von_mises(self):
        """Von Mises equivalent stress for plane stress (sigma_z = 0)."""
        s1, s2, _, _ = self.principal()
        return np.sqrt(s1 ** 2 - s1 * s2 + s2 ** 2)

    def tresca(self):
        """Maximum shear stress (Tresca) considering sigma_z = 0."""
        s1, s2, _, _ = self.principal()
        s_sorted = np.sort([s1, s2, 0.0])
        return 0.5 * (s_sorted[2] - s_sorted[0])

    def transform(self, theta_deg):
        """Stress transformation by angle theta (degrees, CCW)."""
        theta = np.radians(theta_deg)
        c = np.cos(theta)
        s = np.sin(theta)
        c2 = np.cos(2.0 * theta)
        s2 = np.sin(2.0 * theta)
        sx_p = (self.sx + self.sy) / 2.0 + (self.sx - self.sy) / 2.0 * c2 + self.tau * s2
        sy_p = (self.sx + self.sy) / 2.0 - (self.sx - self.sy) / 2.0 * c2 - self.tau * s2
        tau_p = -(self.sx - self.sy) / 2.0 * s2 + self.tau * c2
        return sx_p, sy_p, tau_p

    def mohr_circle(self):
        s1, s2, R, C = self.principal()
        return C, R, s1, s2


def von_mises_3d(s1, s2, s3):
    return np.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2))


def tresca_tau_max(s1, s2, s3):
    ss = np.sort([s1, s2, s3])
    return 0.5 * (ss[2] - ss[0])


def mohr_coulomb_fs(s1, s3, cohesion, friction_angle_rad):
    """Factor of safety for Mohr-Coulomb failure criterion."""
    sinp = np.sin(friction_angle_rad)
    denom = 1.0 - sinp
    if abs(denom) < 1e-12:
        return np.inf
    s1_fail = s3 * (1.0 + sinp) / denom + 2.0 * cohesion * np.cos(friction_angle_rad) / denom
    return s1_fail / s1 if s1 > 0 else np.inf


# --------------------------------------------------------------------------
# 3. Mechanical Vibrations (SDOF, MDOF, State-Space)
# --------------------------------------------------------------------------

class SDOFSystem:
    """Single-degree-of-freedom spring-mass-damper system."""

    def __init__(self, m, k, c=0.0):
        self.m = float(m)
        self.k = float(k)
        self.c = float(c)
        self.wn = np.sqrt(self.k / self.m)
        self.zeta = self.c / (2.0 * np.sqrt(self.m * self.k))
        self.wd = self.wn * np.sqrt(max(0.0, 1.0 - self.zeta ** 2))

    def free_response(self, t, x0=0.0, v0=0.0):
        t = np.asarray(t, dtype=float)
        z = self.zeta
        wn = self.wn
        if z < 1.0:
            wd = self.wd
            x = np.exp(-z * wn * t) * (x0 * np.cos(wd * t) +
                                     (v0 + z * wn * x0) / wd * np.sin(wd * t))
        elif abs(z - 1.0) < 1e-12:
            x = np.exp(-wn * t) * (x0 + (v0 + wn * x0) * t)
        else:
            lam1 = -z * wn + wn * np.sqrt(z * z - 1.0)
            lam2 = -z * wn - wn * np.sqrt(z * z - 1.0)
            A = (v0 - lam2 * x0) / (lam1 - lam2)
            B = x0 - A
            x = A * np.exp(lam1 * t) + B * np.exp(lam2 * t)
        return x

    def frequency_response(self, omega):
        omega = np.asarray(omega, dtype=float)
        return 1.0 / (self.k - self.m * omega ** 2 + 1j * self.c * omega)

    def resonant_frequency(self):
        if self.zeta < 1.0 / np.sqrt(2.0):
            return self.wn * np.sqrt(1.0 - 2.0 * self.zeta ** 2)
        return 0.0


class MDOFSystem:
    """Multi-degree-of-freedom vibrating system with optional viscous damping."""

    def __init__(self, M, K, C=None):
        self.M = np.array(M, dtype=float)
        self.K = np.array(K, dtype=float)
        self.C = np.array(C, dtype=float) if C is not None else np.zeros_like(self.M)
        self.n = self.M.shape[0]
        self.wn = None
        self.phi = None

    def modal_analysis(self):
        """Generalized eigenproblem: K phi = omega^2 M phi. Mass-normalized modes."""
        w2, phi = linalg.eigh(self.K, self.M)
        idx = np.argsort(w2)
        w2 = w2[idx]
        phi = phi[:, idx]
        for i in range(self.n):
            m_modal = phi[:, i] @ self.M @ phi[:, i]
            phi[:, i] /= np.sqrt(m_modal)
        self.wn = np.sqrt(np.maximum(w2, 0.0))
        self.phi = phi
        return self.wn, self.phi

    def state_space(self, input_dof=0):
        inv_M = linalg.inv(self.M)
        A = np.zeros((2 * self.n, 2 * self.n))
        A[:self.n, self.n:] = np.eye(self.n)
        A[self.n:, :self.n] = -inv_M @ self.K
        A[self.n:, self.n:] = -inv_M @ self.C
        B = np.zeros((2 * self.n, 1))
        B[self.n:, 0] = inv_M[:, input_dof]
        Cmat = np.hstack([np.eye(self.n), np.zeros((self.n, self.n))])
        D = np.zeros((self.n, 1))
        return StateSpace(A, B, Cmat, D)

    def damped_response(self, t, input_dof=0, x0=None, v0=None):
        ss = self.state_space(input_dof)
        X0 = np.zeros(2 * self.n)
        if x0 is not None:
            X0[:self.n] = np.asarray(x0, dtype=float)
        if v0 is not None:
            X0[self.n:] = np.asarray(v0, dtype=float)
        t = np.asarray(t, dtype=float)
        U = np.ones((len(t), 1))
        tout, yout, _ = lsim(ss, U, t, X0=X0)
        return tout, yout


# --------------------------------------------------------------------------
# 4. Fatigue & Fracture Mechanics (S-N, Goodman/Gerber, Paris' Law)
# --------------------------------------------------------------------------

def basquin_stress_life(N, sigma_fp, b):
    """Basquin equation: stress amplitude vs reversals-to-failure N."""
    return sigma_fp * (2.0 * N) ** b


def basquin_life(sigma_a, sigma_fp, b):
    """Solve cycles-to-failure N for a given stress amplitude."""
    if sigma_a <= 0:
        return np.inf
    return 0.5 * (sigma_a / sigma_fp) ** (1.0 / b)


def goodman_allowable(sigma_m, Sut, Se):
    """Goodman linear mean stress correction: allowable alternating stress."""
    if sigma_m >= Sut:
        return 0.0
    return Se * (1.0 - sigma_m / Sut)


def goodman_fos(sigma_a, sigma_m, Sut, Se):
    denom = sigma_a / Se + sigma_m / Sut
    return 1.0 / denom if denom > 0 else np.inf


def gerber_allowable(sigma_m, Sut, Se):
    """Gerber parabolic mean stress correction: allowable alternating stress."""
    ratio = sigma_m / Sut
    if abs(ratio) >= 1.0:
        return 0.0
    return Se * (1.0 - ratio ** 2)


class ParisLaw:
    """Fatigue crack growth: da/dN = C (Delta K)^m."""

    def __init__(self, C, m):
        self.C = float(C)
        self.m = float(m)

    def delta_k(self, delta_sigma, a, Y=1.0):
        return Y * delta_sigma * np.sqrt(np.pi * a)

    def growth_rate(self, delta_sigma, a, Y=1.0):
        return self.C * (self.delta_k(delta_sigma, a, Y)) ** self.m

    def cycles_to_grow(self, a0, ac, delta_sigma, Y=1.0):
        if ac <= a0:
            return 0.0
        f = lambda a: 1.0 / self.growth_rate(delta_sigma, a, Y)
        N, _ = integrate.quad(f, a0, ac, epsabs=1e-12, epsrel=1e-10, limit=200)
        return N


# --------------------------------------------------------------------------
# 5. Structural Optimization (Beam Cross-Section Weight Minimization)
# --------------------------------------------------------------------------

def beam_objective_and_constraints(x, L, P, E, rho, sigma_allow, delta_allow,
                                   FS_buckling=2.0):
    """Rectangular cantilever beam: minimize weight subject to stress,
    deflection, and buckling constraints.

    x = [width b, height h]
    Returns: weight, constraint_vector (g <= 0 required)
    """
    b, h = x
    if b <= 0 or h <= 0:
        return 1e12, np.array([1e12, 1e12, 1e12])

    weight = rho * b * h * L
    I = b * h ** 3 / 12.0
    c = h / 2.0

    sigma_max = P * L * c / I                     # bending stress at fixed end
    delta_max = P * L ** 3 / (3.0 * E * I)        # tip deflection
    P_cr = np.pi ** 2 * E * I / L ** 2            # Euler buckling load

    g1 = sigma_max / sigma_allow - 1.0
    g2 = delta_max / delta_allow - 1.0
    g3 = P / (P_cr / FS_buckling) - 1.0
    return weight, np.array([g1, g2, g3])


def optimize_beam_gradient(x0, L, P, E, rho, sigma_allow, delta_allow,
                           FS_buckling=2.0):
    def obj(x):
        return beam_objective_and_constraints(x, L, P, E, rho, sigma_allow,
                                              delta_allow, FS_buckling)[0]

    cons = [
        {"type": "ineq",
         "fun": (lambda i: lambda x: -beam_objective_and_constraints(
             x, L, P, E, rho, sigma_allow, delta_allow, FS_buckling)[1][i])(i)}
        for i in range(3)
    ]
    res = optimize.minimize(
        obj, x0, method="SLSQP",
        bounds=[(1e-4, 0.5), (1e-4, 0.5)],
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 500}
    )
    return res


def optimize_beam_ga(L, P, E, rho, sigma_allow, delta_allow,
                     FS_buckling=2.0):
    def penalized(x):
        w, g = beam_objective_and_constraints(x, L, P, E, rho, sigma_allow,
                                              delta_allow, FS_buckling)
        return w + 1e8 * np.sum(np.maximum(g, 0.0) ** 2)

    res = optimize.differential_evolution(
        penalized, [(1e-4, 0.2), (1e-4, 0.2)],
        tol=1e-10, polish=True, seed=42, maxiter=200, popsize=15
    )
    return res


# --------------------------------------------------------------------------
# 6. Rotordynamics / Contact Mechanics / Additional Failure Theories
# --------------------------------------------------------------------------

class JeffcottRotor:
    """Simple Jeffcott rotor with unbalance."""

    def __init__(self, m, k, c, unbalance_mass, eccentricity):
        self.m = float(m)
        self.k = float(k)
        self.c = float(c)
        self.mu = float(unbalance_mass)
        self.e = float(eccentricity)

    def critical_speed(self):
        return np.sqrt(self.k / self.m)

    def unbalance_response(self, omega):
        omega = np.asarray(omega, dtype=float)
        F_unbalance = self.mu * self.e * omega ** 2
        denom = np.sqrt((self.k - self.m * omega ** 2) ** 2 +
                        (self.c * omega) ** 2)
        return F_unbalance / denom


def hertzian_contact_sphere(R1, R2, E1, E2, nu1, nu2, F):
    """Hertzian point contact between two elastic spheres."""
    R_eff = 1.0 / (1.0 / R1 + 1.0 / R2)
    E_eff = 1.0 / ((1.0 - nu1 ** 2) / E1 + (1.0 - nu2 ** 2) / E2)
    a = (3.0 * F * R_eff / (4.0 * E_eff)) ** (1.0 / 3.0)
    p0 = 3.0 * F / (2.0 * np.pi * a ** 2)
    p_avg = F / (np.pi * a ** 2)
    return {
        "R_eff": R_eff,
        "E_eff": E_eff,
        "contact_radius": a,
        "max_pressure": p0,
        "avg_pressure": p_avg,
        "max_shear_depth": 0.48 * a,
        "max_shear_stress": 0.31 * p0,
    }


# --------------------------------------------------------------------------
# Demonstration / Main
# --------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("Mechanical Engineering Toolkit - Demonstration")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Finite Element Analysis
    # ------------------------------------------------------------------
    print("\n--- 1. Finite Element Analysis ---")

    # 2D Truss example: simple triangular truss, steel
    truss = TrussModel2D()
    n0 = truss.add_node(0.0, 0.0)
    n1 = truss.add_node(1.0, 0.0)
    n2 = truss.add_node(0.5, 0.8)
    for ni, nj in [(n0, n1), (n1, n2), (n2, n0)]:
        truss.add_element(ni, nj, 200e9, 1e-4)  # E=200 GPa, A=100 mm^2

    u_truss, R_truss, fixed_truss = truss.solve(
        {n2: (0.0, -10000.0)},
        {n0: (True, True), n1: (False, True)}
    )
    axial_forces = truss.element_forces(u_truss)
    print("Truss nodal displacements (m):")
    for nid in truss.nodes:
        print(f"  Node {nid}: ux={u_truss[2*nid]:.6e}, uy={u_truss[2*nid+1]:.6e}")
    print("Truss reactions (N):")
    for nid in truss.nodes:
        if fixed_truss[2 * nid] or fixed_truss[2 * nid + 1]:
            print(f"  Node {nid}: Rx={R_truss[2*nid]:.6e}, Ry={R_truss[2*nid+1]:.6e}")
    print("Truss axial forces (N):", np.round(axial_forces, 4))

    # Plot truss undeformed/deformed
    plt.figure(figsize=(7, 5))
    scale = 500.0
    for ni, nj in [(n0, n1), (n1, n2), (n2, n0)]:
        x = [truss.nodes[ni][0], truss.nodes[nj][0]]
        y = [truss.nodes[ni][1], truss.nodes[nj][1]]
        plt.plot(x, y, "k-", lw=2, alpha=0.4)
        xd = [truss.nodes[ni][0] + scale * u_truss[2 * ni],
              truss.nodes[nj][0] + scale * u_truss[2 * nj]]
        yd = [truss.nodes[ni][1] + scale * u_truss[2 * ni + 1],
              truss.nodes[nj][1] + scale * u_truss[2 * nj + 1]]
        plt.plot(xd, yd, "r--", lw=1.5)
    plt.title("2D Truss: Undeformed (black) vs Deformed (red, exaggerated)")
    plt.axis("equal")
    plt.grid(True)

    # 2D Beam example: cantilever, two elements
    beam = BeamModel2D()
    b0 = beam.add_node(0.0, 0.0)
    b1 = beam.add_node(1.0, 0.0)
    b2 = beam.add_node(2.0, 0.0)
    for ni, nj in [(b0, b1), (b1, b2)]:
        beam.add_element(ni, nj, 200e9, 0.01, 1e-6)  # E, A, I

    u_beam, R_beam, fixed_beam = beam.solve(
        {b2: (-5000.0, 0.0, 0.0)},
        {b0: (True, True, True)}
    )
    tip_deflection = u_beam[3 * b2 + 1]
    analytical = -5000.0 * 2.0 ** 3 / (3.0 * 200e9 * 1e-6)
    print("\nBeam tip deflection (m):", tip_deflection)
    print("Beam analytical deflection (m):", analytical)
    print("Relative error (%):",
          abs(tip_deflection - analytical) / abs(analytical) * 100.0)

    # CST Plate example: single triangular element
    plate = PlateModel2D(70e9, 0.33, 0.01)  # Aluminum
    p0 = plate.add_node(0.0, 0.0)
    p1 = plate.add_node(1.0, 0.0)
    p2 = plate.add_node(0.0, 1.0)
    plate.add_element(p0, p1, p2)
    u_plate, R_plate, fixed_plate = plate.solve(
        {p2: (0.0, -1000.0)},
        {p0: (True, True), p1: (True, False)}
    )
    print("\nPlate displacement at loaded node (m):",
          u_plate[2 * p2], u_plate[2 * p2 + 1])

    # ------------------------------------------------------------------
    # 2. Stress & Strain Transformations
    # ------------------------------------------------------------------
    print("\n--- 2. Stress & Strain Transformations ---")
    stress = StressState2D(50e6, 20e6, 30e6)  # Pa
    s1, s2, R_mohr, C_mohr = stress.principal()
    print(f"Principal stresses: s1={s1/1e6:.2f} MPa, s2={s2/1e6:.2f} MPa")
    print(f"Von Mises: {stress.von_mises()/1e6:.2f} MPa")
    print(f"Tresca max shear: {stress.tresca()/1e6:.2f} MPa")

    # Mohr's circle plot
    theta = np.linspace(0.0, np.pi, 200)
    sx_circle = []
    tau_circle = []
    for th in theta:
        sx_p, _, tau_p = stress.transform(np.degrees(th))
        sx_circle.append(sx_p)
        tau_circle.append(tau_p)
    plt.figure(figsize=(6, 5))
    plt.plot(sx_circle / 1e6, tau_circle / 1e6, "b-", label="Mohr circle")
    plt.plot([C_mohr / 1e6], [0], "ko")
    plt.plot([s1 / 1e6, s2 / 1e6], [0, 0], "r+", markersize=12, label="Principals")
    plt.plot([C_mohr / 1e6 - R_mohr / 1e6, C_mohr / 1e6 + R_mohr / 1e6],
             [0, 0], "k--", alpha=0.5)
    plt.xlabel("Normal stress (MPa)")
    plt.ylabel("Shear stress (MPa)")
    plt.title("Mohr's Circle - 2D Stress State")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    # 3D failure theories example
    s1_3d, s2_3d, s3_3d = 200e6, 50e6, -50e6
    print(f"\n3D Von Mises: {von_mises_3d(s1_3d, s2_3d, s3_3d)/1e6:.2f} MPa")
    print(f"3D Tresca tau_max: {tresca_tau_max(s1_3d, s2_3d, s3_3d)/1e6:.2f} MPa")
    print(f"Mohr-Coulomb FS (c=50 MPa, phi=30 deg): "
          f"{mohr_coulomb_fs(s1_3d, s3_3d, 50e6, np.radians(30)):.3f}")

    # ------------------------------------------------------------------
    # 3. Mechanical Vibrations
    # ------------------------------------------------------------------
    print("\n--- 3. Mechanical Vibrations ---")

    # SDOF free vibration and frequency response
    sdof = SDOFSystem(m=100.0, k=1e5, c=200.0)
    t = np.linspace(0, 10, 1000)
    x_resp = sdof.free_response(t, x0=0.01, v0=0.0)
    print(f"SDOF: wn={sdof.wn:.2f} rad/s, zeta={sdof.zeta:.4f}, "
          f"wd={sdof.wd:.2f} rad/s")
    print(f"SDOF resonant frequency: {sdof.resonant_frequency():.2f} rad/s")

    omega = np.linspace(0, 200, 500)
    H = sdof.frequency_response(omega)

    plt.figure(figsize=(7, 4))
    plt.plot(t, x_resp)
    plt.title("SDOF Free Vibration Response")
    plt.xlabel("Time (s)")
    plt.ylabel("Displacement (m)")
    plt.grid(True)

    plt.figure(figsize=(7, 4))
    plt.plot(omega, np.abs(H))
    plt.axvline(sdof.wn, color="r", linestyle="--", label="Natural frequency")
    plt.title("SDOF Frequency Response Magnitude")
    plt.xlabel("Excitation frequency (rad/s)")
    plt.ylabel("|H(omega)| (m/N)")
    plt.grid(True)
    plt.legend()

    # MDOF modal analysis and state-space response
    M_mat = np.diag([10.0, 10.0, 10.0])
    K_mat = np.array([[2e5, -1e5, 0.0],
                      [-1e5, 2e5, -1e5],
                      [0.0, -1e5, 1e5]])
    mdof = MDOFSystem(M_mat, K_mat)
    wn_modes, phi_modes = mdof.modal_analysis()
    print("\nMDOF natural frequencies (rad/s):", np.round(wn_modes, 3))
    print("MDOF mode shapes (mass-normalized):")
    print(np.round(phi_modes, 4))

    plt.figure(figsize=(7, 4))
    for i in range(3):
        plt.plot(phi_modes[:, i], np.arange(3), marker="o",
                 label=f"Mode {i+1} (wn={wn_modes[i]:.1f})")
    plt.gca().invert_yaxis()
    plt.xlabel("Mode shape component")
    plt.ylabel("DOF")
    plt.title("MDOF Mode Shapes")
    plt.grid(True)
    plt.legend()

    ss_sys = mdof.state_space(input_dof=0)
    t_sim = np.linspace(0, 5, 500)
    t_out, y_out = lsim(ss_sys, np.ones((len(t_sim), 1)), t_sim)
    plt.figure(figsize=(7, 4))
    plt.plot(t_out, y_out[:, 0])
    plt.title("MDOF State-Space Step Response (DOF 0)")
    plt.xlabel("Time (s)")
    plt.ylabel("Displacement (m)")
    plt.grid(True)

    # ------------------------------------------------------------------
    # 4. Fatigue & Fracture Mechanics
    # ------------------------------------------------------------------
    print("\n--- 4. Fatigue & Fracture Mechanics ---")

    # S-N curve (Basquin)
    N_cycles = np.logspace(3, 7, 200)
    sigma_fp = 900e6
    b_exp = -0.085
    sigma_a_sn = basquin_stress_life(N_cycles, sigma_fp, b_exp)

    plt.figure(figsize=(7, 4))
    plt.semilogx(N_cycles, sigma_a_sn / 1e6)
    plt.title("S-N Curve (Basquin)")
    plt.xlabel("Cycles to failure N")
    plt.ylabel("Stress amplitude (MPa)")
    plt.grid(True)

    # Goodman / Gerber diagram
    Sut = 600e6
    Se = 300e6
    sigma_m_range = np.linspace(0, Sut, 200)
    sa_goodman = goodman_allowable(sigma_m_range, Sut, Se)
    sa_gerber = gerber_allowable(sigma_m_range, Sut, Se)

    plt.figure(figsize=(7, 5))
    plt.plot(sigma_m_range / 1e6, sa_goodman / 1e6, "r-", label="Goodman")
    plt.plot(sigma_m_range / 1e6, sa_gerber / 1e6, "g--", label="Gerber")
    plt.plot([Sut / 1e6], [0], "ko")
    plt.plot([0], [Se / 1e6], "ko")
    plt.xlabel("Mean stress (MPa)")
    plt.ylabel("Allowable alternating stress (MPa)")
    plt.title("Mean Stress Correction Diagrams")
    plt.grid(True)
    plt.legend()

    # Paris' law crack growth
    paris = ParisLaw(C=2e-12, m=3.0)
    a0 = 0.002
    ac = 0.020
    delta_sigma = 80e6
    Y = 1.12
    a_values = np.linspace(a0, ac, 40)
    N_values = np.array([paris.cycles_to_grow(a0, a, delta_sigma, Y)
                         for a in a_values])
    total_N = paris.cycles_to_grow(a0, ac, delta_sigma, Y)
    print(f"Paris: cycles to grow crack {a0*1000:.2f} mm -> {ac*1000:.2f} mm: "
          f"{total_N:.1f} cycles")

    plt.figure(figsize=(7, 4))
    plt.plot(N_values, a_values * 1000)
    plt.title("Paris Law Crack Growth")
    plt.xlabel("Cycles N")
    plt.ylabel("Crack length a (mm)")
    plt.grid(True)

    # ------------------------------------------------------------------
    # 5. Structural Optimization
    # ------------------------------------------------------------------
    print("\n--- 5. Structural Optimization ---")

    opt_params = dict(
        L=1.0, P=10000.0, E=200e9, rho=7850.0,
        sigma_allow=200e6, delta_allow=0.01, FS_buckling=2.0
    )

    res_grad = optimize_beam_gradient(np.array([0.05, 0.1]), **opt_params)
    res_ga = optimize_beam_ga(**opt_params)

    print("Gradient-based (SLSQP):")
    print(f"  b={res_grad.x[0]:.5f} m, h={res_grad.x[1]:.5f} m, "
          f"weight={res_grad.fun:.4f} kg, success={res_grad.success}")
    w_g, con_g = beam_objective_and_constraints(res_grad.x, **opt_params)
    print(f"  Constraints g: {np.round(con_g, 6)}")

    print("Genetic Algorithm (differential evolution):")
    print(f"  b={res_ga.x[0]:.5f} m, h={res_ga.x[1]:.5f} m, "
          f"weight={res_ga.fun:.4f} kg")
    w_ga, con_ga = beam_objective_and_constraints(res_ga.x, **opt_params)
    print(f"  Constraints g: {np.round(con_ga, 6)}")

    # ------------------------------------------------------------------
    # 6. Rotordynamics / Contact Mechanics
    # ------------------------------------------------------------------
    print("\n--- 6. Rotordynamics & Contact Mechanics ---")

    rotor = JeffcottRotor(m=50.0, k=1e6, c=500.0,
                          unbalance_mass=0.01, eccentricity=0.001)
    w_rotor = np.linspace(1, 300, 400)
    X_rotor = rotor.unbalance_response(w_rotor)
    wc = rotor.critical_speed()
    print(f"Jeffcott rotor critical speed: {wc:.2f} rad/s ({wc*60/(2*np.pi):.1f} RPM)")

    plt.figure(figsize=(7, 4))
    plt.plot(w_rotor, X_rotor * 1000)
    plt.axvline(wc, color="r", linestyle="--",
                label=f"Critical speed = {wc:.1f} rad/s")
    plt.title("Jeffcott Rotor Unbalance Response")
    plt.xlabel("Rotor speed (rad/s)")
    plt.ylabel("Steady-state displacement amplitude (mm)")
    plt.grid(True)
    plt.legend()

    contact = hertzian_contact_sphere(
        R1=0.05, R2=0.05, E1=200e9, E2=200e9,
        nu1=0.3, nu2=0.3, F=10000.0
    )
    print("Hertzian contact (two steel spheres, F=10 kN):")
    for key, val in contact.items():
        print(f"  {key}: {val:.6e}")

    # ------------------------------------------------------------------
    # Show all figures
    # ------------------------------------------------------------------
    print("\n--- All demonstrations complete ---")
    plt.show()


if __name__ == "__main__":
    main()