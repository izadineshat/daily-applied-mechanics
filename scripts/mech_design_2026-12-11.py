import numpy as np
from typing import Tuple, Dict, List, Optional, Callable
from scipy.linalg import eigh, inv, expm
from scipy.optimize import minimize, differential_evolution
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


class ElementStiffness:
    """Classical finite element stiffness matrices for 1D truss/beam and 2D CST elements."""

    @staticmethod
    def truss_local(E: float, A: float, L: float) -> np.ndarray:
        """Local stiffness matrix for a 2-node truss element (axial DOFs only)."""
        k = (E * A / L) * np.array([[1.0, -1.0], [-1.0, 1.0]])
        return k

    @staticmethod
    def truss_transformation(theta: float) -> np.ndarray:
        """Transformation matrix from local to global coordinates for a 2D truss element."""
        c = np.cos(theta)
        s = np.sin(theta)
        T = np.array([[c, s, 0.0, 0.0],
                      [0.0, 0.0, c, s]])
        return T

    @staticmethod
    def truss_global(E: float, A: float, L: float, theta: float) -> np.ndarray:
        """Global 4x4 stiffness matrix for a 2D truss element."""
        k_local = ElementStiffness.truss_local(E, A, L)
        T = ElementStiffness.truss_transformation(theta)
        return T.T @ k_local @ T

    @staticmethod
    def beam_local(E: float, I: float, L: float) -> np.ndarray:
        """Euler-Bernoulli beam element stiffness (DOFs: [v1, th1, v2, th2])."""
        k = (E * I / L ** 3) * np.array([
            [12.0, 6.0 * L, -12.0, 6.0 * L],
            [6.0 * L, 4.0 * L ** 2, -6.0 * L, 2.0 * L ** 2],
            [-12.0, -6.0 * L, 12.0, -6.0 * L],
            [6.0 * L, 2.0 * L ** 2, -6.0 * L, 4.0 * L ** 2]
        ])
        return k

    @staticmethod
    def cst_triangle(E: float, nu: float, t: float, nodes: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """
        Constant Strain Triangle (CST) element stiffness for plane stress.
        nodes: (3, 2) array [[x1,y1],[x2,y2],[x3,y3]].
        Returns: k (6x6), area, B (3x6), D (3x3).
        """
        D = E / (1.0 - nu ** 2) * np.array([[1.0, nu, 0.0],
                                            [nu, 1.0, 0.0],
                                            [0.0, 0.0, (1.0 - nu) / 2.0]])
        x = nodes[:, 0]
        y = nodes[:, 1]
        A = 0.5 * np.linalg.det(np.array([[1.0, x[0], y[0]],
                                          [1.0, x[1], y[1]],
                                          [1.0, x[2], y[2]]]))
        b = np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]])
        c = np.array([x[2] - x[1], x[0] - x[2], x[1] - x[0]])
        B = np.zeros((3, 6))
        for i in range(3):
            B[0, 2 * i] = b[i]
            B[1, 2 * i + 1] = c[i]
            B[2, 2 * i] = c[i]
            B[2, 2 * i + 1] = b[i]
        B = B / (2.0 * A)
        k = t * A * (B.T @ D @ B)
        return k, A, B, D


class StressStrain:
    """Stress/strain transformations, Mohr's circle, and failure theories."""

    @staticmethod
    def transform_2d(sx: float, sy: float, tau_xy: float, theta_deg: float) -> Tuple[float, float, float]:
        """Transform 2D plane stress by angle theta (degrees, CCW)."""
        theta = np.radians(theta_deg)
        c = np.cos(theta)
        s = np.sin(theta)
        sxp = sx * c ** 2 + sy * s ** 2 + 2.0 * tau_xy * s * c
        syp = sx * s ** 2 + sy * c ** 2 - 2.0 * tau_xy * s * c
        taup = (sy - sx) * s * c + tau_xy * (c ** 2 - s ** 2)
        return sxp, syp, taup

    @staticmethod
    def principal_2d(sx: float, sy: float, tau_xy: float) -> Tuple[float, float, float, float]:
        """Return principal stresses, max in-plane shear, and principal angle (rad)."""
        avg = (sx + sy) / 2.0
        R = np.sqrt(((sx - sy) / 2.0) ** 2 + tau_xy ** 2)
        s1 = avg + R
        s2 = avg - R
        tau_max = R
        theta_p = 0.5 * np.arctan2(2.0 * tau_xy, sx - sy)
        return s1, s2, tau_max, theta_p

    @staticmethod
    def von_mises_3d(sx: float, sy: float, sz: float,
                     tau_xy: float = 0.0, tau_yz: float = 0.0, tau_zx: float = 0.0) -> float:
        """Von Mises equivalent stress from 3D stress components."""
        vm = np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2
                            + 6.0 * (tau_xy ** 2 + tau_yz ** 2 + tau_zx ** 2)))
        return vm

    @staticmethod
    def principal_3d(sx: float, sy: float, sz: float,
                     tau_xy: float, tau_yz: float, tau_zx: float) -> Tuple[float, float, float]:
        """Return ordered principal stresses s1 >= s2 >= s3."""
        S = np.array([[sx, tau_xy, tau_zx],
                      [tau_xy, sy, tau_yz],
                      [tau_zx, tau_yz, sz]])
        vals = np.linalg.eigvalsh(S)  # ascending
        s1, s2, s3 = vals[::-1]
        return s1, s2, s3

    @staticmethod
    def mohr_circle_2d(sx: float, sy: float, tau_xy: float,
                       n_points: int = 200) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """Mohr's circle parameters and circle coordinates for 2D stress."""
        center = (sx + sy) / 2.0
        radius = np.sqrt(((sx - sy) / 2.0) ** 2 + tau_xy ** 2)
        theta = np.linspace(0.0, 2.0 * np.pi, n_points)
        sigma = center + radius * np.cos(theta)
        tau = radius * np.sin(theta)
        return center, radius, sigma, tau

    @staticmethod
    def failure_theories(sx: float, sy: float, sz: float,
                         tau_xy: float, tau_yz: float, tau_zx: float,
                         Sy: float) -> Dict[str, float]:
        """
        Evaluate Rankine (max principal), Tresca (max shear), and Von Mises
        factors of safety against yield strength Sy.
        """
        s1, s2, s3 = StressStrain.principal_3d(sx, sy, sz, tau_xy, tau_yz, tau_zx)
        vm = StressStrain.von_mises_3d(sx, sy, sz, tau_xy, tau_yz, tau_zx)
        tau_max_tresca = (s1 - s3) / 2.0

        fs_rankine = Sy / max(abs(s1), abs(s3)) if max(abs(s1), abs(s3)) != 0 else np.inf
        fs_tresca = Sy / (2.0 * tau_max_tresca) if tau_max_tresca != 0 else np.inf
        fs_vm = Sy / vm if vm != 0 else np.inf

        return {
            's1': s1, 's2': s2, 's3': s3,
            'von_mises': vm,
            'tresca_tau_max': tau_max_tresca,
            'fs_rankine': fs_rankine,
            'fs_tresca': fs_tresca,
            'fs_von_mises': fs_vm
        }


class Vibrations:
    """Mechanical vibrations: SDOF/MDOF, modal analysis, state-space, FRF."""

    @staticmethod
    def sdofo_natural_freq(m: float, k: float) -> float:
        """Undamped natural frequency (rad/s) of a SDOF system."""
        return np.sqrt(k / m)

    @staticmethod
    def sdof_damping_ratio(m: float, c: float, k: float) -> float:
        """Viscous damping ratio zeta = c / (2*sqrt(m*k))."""
        return c / (2.0 * np.sqrt(m * k))

    @staticmethod
    def sdof_response(m: float, c: float, k: float, x0: float, v0: float, t: np.ndarray) -> np.ndarray:
        """Time response of a damped SDOF oscillator via state-space integration."""
        def rhs(tt, y):
            return [y[1], (-c * y[1] - k * y[0]) / m]
        sol = solve_ivp(rhs, (t[0], t[-1]), [x0, v0], t_eval=t, rtol=1e-9, atol=1e-12)
        return sol.y[0]

    @staticmethod
    def modal_analysis(M: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized eigenanalysis: K phi = omega^2 M phi. Returns wn (rad/s) and mode shapes."""
        w2, Phi = eigh(K, M)
        wn = np.sqrt(np.maximum(w2, 0.0))
        return wn, Phi

    @staticmethod
    def state_space_matrices(M: np.ndarray, C: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble first-order state-space A, B for [x; xdot] dot = A [x; xdot] + B F."""
        n = M.shape[0]
        Minv = inv(M)
        A = np.zeros((2 * n, 2 * n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -Minv @ K
        A[n:, n:] = -Minv @ C
        B = np.zeros((2 * n, n))
        B[n:, :] = Minv
        return A, B

    @staticmethod
    def mdof_response(M: np.ndarray, C: np.ndarray, K: np.ndarray,
                      F_func: Callable[[float], np.ndarray],
                      t_span: Tuple[float, float],
                      x0: np.ndarray, v0: np.ndarray,
                      t_eval: Optional[np.ndarray] = None,
                      max_step: Optional[float] = None) -> object:
        """Numerical transient response of MDOF system using solve_ivp."""
        n = M.shape[0]
        y0 = np.concatenate([x0, v0])

        def rhs(t, y):
            x = y[:n]
            v = y[n:]
            F = np.atleast_1d(F_func(t)).astype(float)
            if F.shape[0] != n:
                F_full = np.zeros(n)
                F_full[0] = F[0]
            else:
                F_full = F
            a = inv(M) @ (F_full - C @ v - K @ x)
            return np.concatenate([v, a])

        sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval, max_step=max_step,
                        rtol=1e-8, atol=1e-10)
        return sol

    @staticmethod
    def frequency_response(M: np.ndarray, C: np.ndarray, K: np.ndarray,
                           omega: np.ndarray, force_dof: int = 0) -> np.ndarray:
        """Magnitude of receptance FRF at force_dof due to unit harmonic force."""
        n = M.shape[0]
        F = np.zeros(n, dtype=complex)
        F[force_dof] = 1.0 + 0.0j
        X = np.zeros(omega.shape, dtype=complex)
        for i, w in enumerate(omega):
            Z = -w ** 2 * M + 1j * w * C + K
            X[i] = np.linalg.solve(Z, F)[force_dof]
        return np.abs(X)


class FatigueFracture:
    """Fatigue life estimation, mean stress corrections, and crack growth (Paris law)."""

    @staticmethod
    def basquin_stress_life(N: float, sigma_f_prime: float, b: float) -> float:
        """Basquin stress-life relation: sigma_a = sigma_f' * (2N)^b."""
        return sigma_f_prime * (2.0 * N) ** b

    @staticmethod
    def sn_points(N_range: List[float], sigma_f_prime: float, b: float) -> List[float]:
        """Generate S-N curve points (allowable stress amplitude vs cycles)."""
        return [FatigueFracture.basquin_stress_life(N, sigma_f_prime, b) for N in N_range]

    @staticmethod
    def goodman_factor(Sut: float, Se: float, sigma_m: float, sigma_a: float) -> Tuple[float, float]:
        """
        Goodman mean stress correction.
        Returns safety factor n and damage parameter D = sigma_a/Se + sigma_m/Sut.
        Failure when D >= 1/n.
        """
        D = sigma_a / Se + sigma_m / Sut
        n = 1.0 / D if D != 0 else np.inf
        return n, D

    @staticmethod
    def gerber_factor(Sut: float, Se: float, sigma_m: float, sigma_a: float) -> Tuple[float, float]:
        """Gerber parabola: D = sigma_a/Se + (sigma_m/Sut)^2."""
        D = sigma_a / Se + (sigma_m / Sut) ** 2
        n = 1.0 / D if D != 0 else np.inf
        return n, D

    @staticmethod
    def paris_law(C: float, m: float, delta_K_start: float, delta_K_end: float,
                  a_i: float, a_c: float, sigma: float, Y: float = 1.12) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """
        Integrate Paris' law da/dN = C (delta K)^m with delta K = Y sigma sqrt(pi a).
        Returns total cycles, crack array, delta K array, da/dN array.
        """
        a = np.linspace(a_i, a_c, 2000)
        delta_K = Y * sigma * np.sqrt(np.pi * a)
        da_dN = C * delta_K ** m
        integrand = 1.0 / da_dN
        N_total = np.trapz(integrand, a)
        return N_total, a, delta_K, da_dN


class StructuralOptimization:
    """Structural sizing optimization: beam cross-section weight minimization."""

    @staticmethod
    def cantilever_weight(areas: np.ndarray, lengths: np.ndarray, densities: np.ndarray) -> float:
        """Total weight of discretized beam segments."""
        return float(np.sum(areas * lengths * densities))

    @staticmethod
    def axial_stress(loads: np.ndarray, areas: np.ndarray) -> np.ndarray:
        """Axial stress magnitude = P / A."""
        return np.abs(loads) / areas

    @staticmethod
    def objective_penalty(x: np.ndarray, lengths: np.ndarray, densities: np.ndarray,
                          E: float, loads: np.ndarray, allowable_stress: float,
                          penalty_factor: float = 1e6) -> float:
        """Weight plus quadratic penalty for stress constraint violations."""
        weight = StructuralOptimization.cantilever_weight(x, lengths, densities)
        stress = StructuralOptimization.axial_stress(loads, x)
        violation = np.maximum(0.0, stress - allowable_stress)
        penalty = penalty_factor * np.sum(violation ** 2)
        return weight + penalty

    @staticmethod
    def gradient_descent(x0: np.ndarray, lengths: np.ndarray, densities: np.ndarray,
                         E: float, loads: np.ndarray, allowable_stress: float,
                         lr: float = 1e-3, max_iter: int = 2000, tol: float = 1e-7) -> np.ndarray:
        """Simple numerical-gradient descent with lower bound on area."""
        x = x0.copy().astype(float)
        h = 1e-6
        for _ in range(max_iter):
            grad = np.zeros_like(x)
            for j in range(len(x)):
                xp = x.copy(); xp[j] += h
                xm = x.copy(); xm[j] -= h
                fp = StructuralOptimization.objective_penalty(xp, lengths, densities, E, loads, allowable_stress)
                fm = StructuralOptimization.objective_penalty(xm, lengths, densities, E, loads, allowable_stress)
                grad[j] = (fp - fm) / (2.0 * h)
            x_new = x - lr * grad
            x_new = np.maximum(x_new, 1e-6)  # strictly positive area
            if np.linalg.norm(x_new - x) < tol:
                x = x_new
                break
            x = x_new
        return x

    @staticmethod
    def genetic_algorithm(objective_func: Callable[[np.ndarray], float],
                          bounds: List[Tuple[float, float]],
                          pop_size: int = 60, generations: int = 120,
                          mutation_rate: float = 0.1, seed: Optional[int] = None) -> Tuple[np.ndarray, float]:
        """Minimal real-coded genetic algorithm with tournament selection."""
        if seed is not None:
            np.random.seed(seed)
        dim = len(bounds)
        lower = np.array([b[0] for b in bounds])
        upper = np.array([b[1] for b in bounds])
        pop = np.random.uniform(lower, upper, size=(pop_size, dim))
        fitness = np.array([objective_func(ind) for ind in pop])

        for _ in range(generations):
            new_pop = np.empty_like(pop)
            # Tournament selection
            for i in range(pop_size):
                idx = np.random.choice(pop_size, size=3, replace=False)
                winner = idx[np.argmin(fitness[idx])]
                new_pop[i] = pop[winner]
            # Blend crossover
            for i in range(0, pop_size - 1, 2):
                alpha = np.random.rand(dim)
                child1 = alpha * new_pop[i] + (1.0 - alpha) * new_pop[i + 1]
                child2 = alpha * new_pop[i + 1] + (1.0 - alpha) * new_pop[i]
                new_pop[i] = child1
                new_pop[i + 1] = child2
            # Mutation
            for i in range(pop_size):
                for j in range(dim):
                    if np.random.rand() < mutation_rate:
                        new_pop[i, j] = np.random.uniform(lower[j], upper[j])
            pop = np.clip(new_pop, lower, upper)
            fitness = np.array([objective_func(ind) for ind in pop])

        best_idx = int(np.argmin(fitness))
        return pop[best_idx], float(fitness[best_idx])

    @staticmethod
    def scipy_slsqp(x0: np.ndarray, bounds: List[Tuple[float, float]],
                    lengths: np.ndarray, densities: np.ndarray, E: float,
                    loads: np.ndarray, allowable_stress: float):
        """Gradient-based constrained optimization using scipy SLSQP."""
        cons = [{'type': 'ineq',
                 'fun': lambda x: allowable_stress - StructuralOptimization.axial_stress(loads, x)}]
        res = minimize(StructuralOptimization.objective_penalty, x0,
                       args=(lengths, densities, E, loads, allowable_stress),
                       bounds=bounds, constraints=cons, method='SLSQP',
                       options={'ftol': 1e-9, 'maxiter': 500})
        return res.x, res.fun, res


class Rotordynamics:
    """Simple Jeffcott rotor and critical speed calculations."""

    @staticmethod
    def critical_speed(k: float, m: float) -> float:
        """Undamped critical speed (rad/s) = sqrt(k/m)."""
        return np.sqrt(k / m)

    @staticmethod
    def jeffcott_unbalance_response(m: float, k: float, c: float,
                                    eccentricity: float,
                                    omega_range: np.ndarray) -> np.ndarray:
        """Steady-state unbalance response amplitude vs rotor speed."""
        X = np.zeros_like(omega_range, dtype=float)
        for i, w in enumerate(omega_range):
            denom = np.sqrt((k - m * w ** 2) ** 2 + (c * w) ** 2)
            X[i] = m * eccentricity * w ** 2 / denom if denom != 0 else np.inf
        return X


class ContactMechanics:
    """Hertzian contact stress calculations."""

    @staticmethod
    def hertzian_sphere_sphere(F: float, R1: float, R2: float,
                               E1: float, nu1: float, E2: float, nu2: float
                               ) -> Tuple[float, float, float]:
        """
        Hertzian contact between two spheres.
        Returns contact radius a, max pressure p_max, approx max shear stress tau_max.
        """
        R = 1.0 / (1.0 / R1 + 1.0 / R2)
        E_eff = 1.0 / ((1.0 - nu1 ** 2) / E1 + (1.0 - nu2 ** 2) / E2)
        a = (3.0 * F * R / (4.0 * E_eff)) ** (1.0 / 3.0)
        p_max = 3.0 * F / (2.0 * np.pi * a ** 2)
        tau_max = 0.31 * p_max  # occurs at approx z = 0.48a
        return a, p_max, tau_max

    @staticmethod
    def hertzian_cylinder_cylinder(F_per_length: float, R1: float, R2: float,
                                   E1: float, nu1: float, E2: float, nu2: float
                                   ) -> Tuple[float, float]:
        """Hertzian line contact between two cylinders. Returns half-width b and max pressure."""
        R = 1.0 / (1.0 / R1 + 1.0 / R2)
        E_eff = 1.0 / ((1.0 - nu1 ** 2) / E1 + (1.0 - nu2 ** 2) / E2)
        b = np.sqrt(4.0 * F_per_length * R / (np.pi * E_eff))
        p_max = 2.0 * F_per_length / (np.pi * b)
        return b, p_max


class FEASolver:
    """Direct stiffness method assembler and solver for small structural models."""

    def __init__(self, num_nodes: int, ndof_per_node: int):
        self.num_nodes = num_nodes
        self.ndof = ndof_per_node
        self.total_dof = num_nodes * ndof_per_node
        self.K = np.zeros((self.total_dof, self.total_dof))
        self.F = np.zeros(self.total_dof)
        self.bc_dofs: List[int] = []
        self.bc_vals: List[float] = []

    def add_element(self, element_dofs: List[int], k_local: np.ndarray):
        """Assemble element stiffness into global matrix."""
        for i, gi in enumerate(element_dofs):
            for j, gj in enumerate(element_dofs):
                self.K[gi, gj] += k_local[i, j]

    def add_force(self, dof: int, value: float):
        """Add nodal force at a global degree of freedom."""
        self.F[dof] += value

    def apply_bc(self, dofs: List[int], values: List[float]):
        """Prescribe displacement boundary conditions (penalty-free direct substitution)."""
        self.bc_dofs.extend(dofs)
        self.bc_vals.extend(values)

    def solve(self) -> np.ndarray:
        """Apply BCs and solve K U = F."""
        K = self.K.copy()
        F = self.F.copy()
        for dof, val in zip(self.bc_dofs, self.bc_vals):
            K[dof, :] = 0.0
            K[:, dof] = 0.0
            K[dof, dof] = 1.0
            F[dof] = val
        U = np.linalg.solve(K, F)
        return U


# ----------------------------------------------------------------------
# Demonstration routines
# ----------------------------------------------------------------------
def demo_fem_truss():
    print("\n=== FEM: 2-Bar Planar Truss ===")
    E = 200e9          # Pa (steel)
    A = 5e-4           # m^2 (500 mm^2)
    L = 1.0            # m
    # Joint 1 at (0,0), Joint 2 at (L,0), Joint 3 at (L,L)
    # Bar 1-2 horizontal, Bar 2-3 vertical, load at joint 2 vertical downward
    solver = FEASolver(num_nodes=3, ndof_per_node=2)  # [ux, uy] per node

    # Bar 1-2: global dofs [0,1,2,3], theta=0
    k1 = ElementStiffness.truss_global(E, A, L, 0.0)
    solver.add_element([0, 1, 2, 3], k1)

    # Bar 2-3: global dofs [2,3,4,5], theta=90 deg
    k2 = ElementStiffness.truss_global(E, A, L, np.pi / 2.0)
    solver.add_element([2, 3, 4, 5], k2)

    # Boundary conditions: joint 1 fixed (ux=0, uy=0), joint 3 fixed (ux=0, uy=0)
    solver.apply_bc([0, 1, 4, 5], [0.0, 0.0, 0.0, 0.0])
    # Load: 10 kN downward at joint 2 (uy, dof=3)
    solver.add_force(3, -10e3)

    U = solver.solve()
    print("Nodal displacements [ux1, uy1, ux2, uy2, ux3, uy3] (m):")
    print(np.round(U, 6))
    print(f"Max displacement magnitude: {np.max(np.abs(U)):.6e} m")


def demo_stress_strain():
    print("\n=== Stress & Strain Transformation / Failure Theories ===")
    sx, sy, tau_xy = 120e6, 40e6, 60e6   # Pa
    Sy = 250e6                            # Pa yield strength
    theta = 30.0                          # degrees

    sxp, syp, taup = StressStrain.transform_2d(sx, sy, tau_xy, theta)
    s1, s2, tau_max, theta_p = StressStrain.principal_2d(sx, sy, tau_xy)
    vm = StressStrain.von_mises_3d(sx, sy, 0.0, tau_xy, 0.0, 0.0)
    results = StressStrain.failure_theories(sx, sy, 0.0, tau_xy, 0.0, 0.0, Sy)

    print(f"Transformed stresses at theta={theta} deg: sx'={sxp/1e6:.2f} MPa, "
          f"sy'={syp/1e6:.2f} MPa, tau'={taup/1e6:.2f} MPa")
    print(f"Principal stresses: s1={s1/1e6:.2f} MPa, s2={s2/1e6:.2f} MPa")
    print(f"Max in-plane shear: {tau_max/1e6:.2f} MPa at theta_p={np.degrees(theta_p):.2f} deg")
    print(f"Von Mises stress: {vm/1e6:.2f} MPa")
    print(f"FOS Rankine: {results['fs_rankine']:.3f}, Tresca: {results['fs_tresca']:.3f}, VM: {results['fs_von_mises']:.3f}")

    # Plot Mohr's circle
    center, radius, sigma, tau = StressStrain.mohr_circle_2d(sx, sy, tau_xy)
    plt.figure(figsize=(6, 5))
    plt.plot(sigma / 1e6, tau / 1e6, label="Mohr's Circle")
    plt.plot([sx / 1e6, sy / 1e6], [tau_xy / 1e6, -tau_xy / 1e6], 'ro-', label="Stress points")
    plt.axhline(0, color='k', linewidth=0.5)
    plt.axvline(center / 1e6, color='k', linestyle='--', linewidth=0.5, label="Center")
    plt.xlabel("Normal Stress (MPa)")
    plt.ylabel("Shear Stress (MPa)")
    plt.title("Mohr's Circle - 2D Stress")
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()


def demo_vibrations():
    print("\n=== Mechanical Vibrations: SDOF & MDOF ===")
    # SDOF
    m, c, k = 10.0, 40.0, 20000.0
    wn = Vibrations.sdofo_natural_freq(m, k)
    zeta = Vibrations.sdof_damping_ratio(m, c, k)
    print(f"SDOF: wn={wn:.2f} rad/s, zeta={zeta:.4f}")
    t = np.linspace(0, 2.0, 500)
    x = Vibrations.sdof_response(m, c, k, x0=0.01, v0=0.0, t=t)
    plt.figure()
    plt.plot(t, x)
    plt.xlabel("Time (s)")
    plt.ylabel("Displacement (m)")
    plt.title("SDOF Damped Free Response")
    plt.grid(True)
    plt.tight_layout()

    # MDOF modal analysis: 2-story shear building
    M = np.diag([2.0e3, 2.0e3])                 # kg
    K = np.array([[3.0e6, -1.5e6], [-1.5e6, 1.5e6]])  # N/m
    wn, Phi = Vibrations.modal_analysis(M, K)
    print("MDOF Natural Frequencies (rad/s):", np.round(wn, 3))
    print("Mode shapes:\n", np.round(Phi, 3))

    # Frequency response
    omega = np.logspace(0, 4, 400)
    frf = Vibrations.frequency_response(M, np.zeros_like(M), K, omega, force_dof=0)
    plt.figure()
    plt.semilogx(omega, frf)
    plt.xlabel("Frequency (rad/s)")
    plt.ylabel("Receptance Magnitude (m/N)")
    plt.title("MDOF Frequency Response (DOF 0)")
    plt.grid(True, which='both')
    plt.tight_layout()


def demo_fatigue():
    print("\n=== Fatigue & Fracture Mechanics ===")
    # S-N curve (Basquin)
    Ns = [1e3, 1e4, 1e5, 1e6, 1e7]
    sigma_f_prime = 900e6   # Pa
    b = -0.085
    sa = FatigueFracture.sn_points(Ns, sigma_f_prime, b)
    plt.figure()
    plt.loglog(Ns, np.array(sa) / 1e6, 'o-')
    plt.xlabel("Cycles to Failure N")
    plt.ylabel("Stress Amplitude (MPa)")
    plt.title("Basquin S-N Curve (Steel)")
    plt.grid(True, which='both')
    plt.tight_layout()

    # Goodman / Gerber
    Sut = 600e6; Se = 280e6
    sigma_m = 100e6; sigma_a = 120e6
    n_g, D_g = FatigueFracture.goodman_factor(Sut, Se, sigma_m, sigma_a)
    n_ge, D_ge = FatigueFracture.gerber_factor(Sut, Se, sigma_m, sigma_a)
    print(f"Goodman: n={n_g:.3f}, D={D_g:.4f}")
    print(f"Gerber:  n={n_ge:.3f}, D={D_ge:.4f}")

    # Paris law crack growth
    C = 1.5e-12; m_paris = 3.0
    sigma = 150e6; Y = 1.12
    a_i = 0.001; a_c = 0.02
    N_total, a, dK, da_dN = FatigueFracture.paris_law(C, m_paris, 0, 0, a_i, a_c, sigma, Y)
    print(f"Paris Law: cycles to grow crack {a_i*1000:.2f} mm -> {a_c*1000:.2f} mm : {N_total:.1f} cycles")
    plt.figure()
    plt.semilogy(a * 1000, da_dN)
    plt.xlabel("Crack length a (mm)")
    plt.ylabel("da/dN (m/cycle)")
    plt.title("Paris' Law Crack Growth Rate")
    plt.grid(True, which='both')
    plt.tight_layout()


def demo_optimization():
    print("\n=== Structural Optimization: Beam Cross-Section ===")
    # 5-segment cantilever, tip load distributed as nodal forces
    n_seg = 5
    lengths = np.full(n_seg, 0.2)          # m
    densities = np.full(n_seg, 7850.0)     # kg/m^3 (steel)
    E = 200e9
    loads = np.full(n_seg, 5000.0)         # N axial conservative load
    allowable_stress = 150e6               # Pa

    x0 = np.full(n_seg, 1e-3)              # initial area 1000 mm^2
    bounds = [(1e-5, 5e-3) for _ in range(n_seg)]

    # Gradient descent
    x_gd = StructuralOptimization.gradient_descent(x0, lengths, densities, E, loads,
                                                   allowable_stress, lr=1e-2, max_iter=1000)
    w_gd = StructuralOptimization.cantilever_weight(x_gd, lengths, densities)
    stress_gd = StructuralOptimization.axial_stress(loads, x_gd) / 1e6

    # SLSQP
    x_sqp, f_sqp, res_sqp = StructuralOptimization.scipy_slsqp(x0, bounds, lengths, densities,
                                                               E, loads, allowable_stress)
    stress_sqp = StructuralOptimization.axial_stress(loads, x_sqp) / 1e6

    print("Gradient Descent Areas (mm^2):", np.round(x_gd * 1e6, 2), "Weight (kg):", round(w_gd, 4))
    print("SLSQP Areas (mm^2):", np.round(x_sqp * 1e6, 2), "Weight (kg):", round(f_sqp, 4))
    print("Max stress GD (MPa):", np.round(stress_gd, 2), "| SLSQP:", np.round(stress_sqp, 2))

    plt.figure()
    x_axis = np.arange(n_seg)
    plt.bar(x_axis - 0.2, x_gd * 1e6, width=0.4, label="Gradient Descent")
    plt.bar(x_axis + 0.2, x_sqp * 1e6, width=0.4, label="SLSQP")
    plt.xlabel("Segment")
    plt.ylabel("Cross-sectional Area (mm^2)")
    plt.title("Optimized Beam Areas")
    plt.legend()
    plt.grid(True, axis='y')
    plt.tight_layout()


def demo_rotor():
    print("\n=== Rotordynamics: Jeffcott Rotor ===")
    m = 50.0           # kg
    k = 2.0e6          # N/m
    c = 500.0          # Ns/m
    e = 0.0005         # m eccentricity
    w_crit = Rotordynamics.critical_speed(k, m)
    print(f"Critical speed: {w_crit:.1f} rad/s ({w_crit*60/(2*np.pi):.1f} RPM)")

    omega = np.linspace(0, 1.5 * w_crit, 400)
    X = Rotordynamics.jeffcott_unbalance_response(m, k, c, e, omega)
    plt.figure()
    plt.plot(omega * 60 / (2 * np.pi), X * 1e3)
    plt.axvline(w_crit * 60 / (2 * np.pi), color='r', linestyle='--', label='Critical Speed')
    plt.xlabel("Rotor Speed (RPM)")
    plt.ylabel("Unbalance Response Amplitude (mm)")
    plt.title("Jeffcott Rotor Frequency Response")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()


def demo_contact():
    print("\n=== Contact Mechanics: Hertzian Contact ===")
    F = 10e3           # N
    R1 = R2 = 0.05     # m
    E1 = E2 = 200e9    # Pa
    nu1 = nu2 = 0.3
    a, p_max, tau_max = ContactMechanics.hertzian_sphere_sphere(F, R1, R2, E1, nu1, E2, nu2)
    print(f"Sphere-Sphere: contact radius a={a*1e3:.3f} mm, p_max={p_max/1e6:.2f} MPa, "
          f"tau_max~{tau_max/1e6:.2f} MPa")

    # Cylinder line contact
    F_per_len = 50e3   # N/m
    b, p_max_cyl = ContactMechanics.hertzian_cylinder_cylinder(F_per_len, R1, R2, E1, nu1, E2, nu2)
    print(f"Cylinder-Cylinder: half-width b={b*1e3:.3f} mm, p_max={p_max_cyl/1e6:.2f} MPa")


# ----------------------------------------------------------------------
# Main execution
# ----------------------------------------------------------------------
if __name__ == '__main__':
    np.set_printoptions(precision=4, suppress=True)

    demo_fem_truss()
    demo_stress_strain()
    demo_vibrations()
    demo_fatigue()
    demo_optimization()
    demo_rotor()
    demo_contact()

    print("\n=== All demonstrations complete. Close plots to exit. ===")
    plt.show()