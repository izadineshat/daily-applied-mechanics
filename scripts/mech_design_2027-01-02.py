import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig, solve_ivp
from scipy.integrate import odeint
import warnings
warnings.filterwarnings('ignore')

# ==============================
# Structural Elements
# ==============================
class TrussMember:
    """1D truss member stiffness matrix (local)."""
    def __init__(self, area: float, E: float, length: float):
        self.A = area
        self.E = E
        self.L = length
        self.k = self.E * self.A / self.L  # axial stiffness

    def local_stiffness(self):
        """Return 2x2 local stiffness matrix."""
        return np.array([[self.k, -self.k],
                         [-self.k, self.k]])

class BeamElement:
    """2-node Euler-Bernoulli beam element (2D plane)."""
    def __init__(self, area: float, E: float, I: float, length: float):
        self.A = area
        self.E = E
        self.I = I
        self.L = length
        self.EI = self.E * self.I
        self.k_axial = self.E * self.A / self.L
        self.k_bend = 12 * self.EI / self.L**3

    def local_stiffness(self):
        """Return 4x4 local stiffness matrix (deflection & rotation DOFs)."""
        k = np.zeros((4, 4))
        k[0, 0] = 4 * self.EI / self.L**3
        k[0, 2] = 6 * self.EI / self.L**3
        k[2, 0] = 6 * self.EI / self.L**3
        k[2, 2] = 4 * self.EI / self.L**3
        k[1, 1] = self.k_axial
        k[3, 3] = self.k_axial
        return k

class PlateElement:
    """Simple isotropic plate bending stiffness (D) for a rectangular element."""
    def __init__(self, D: float, length: float, width: float):
        self.D = D
        self.L = length
        self.b = width
        self.k = 4 * self.D / self.L**3  # simplified bending stiffness

    def local_stiffness(self):
        """Return 2x2 stiffness for vertical displacement DOF."""
        return np.array([[self.k]])

# ==============================
# Stress & Strain Transformations
# ==============================
class StressState:
    """General 2D stress state."""
    def __init__(self, sigma_x: float, sigma_y: float, tau_xy: float):
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.tau_xy = tau_xy

    def transformed_stresses(self, theta: float):
        """Rotate stress state by angle theta (radians)."""
        c, s = np.cos(theta), np.sin(theta)
        sigma_x_ = self.sigma_x * c**2 + self.sigma_y * s**2 + 2 * self.tau_xy * s * c
        sigma_y_ = self.sigma_x * s**2 + self.sigma_y * c**2 - 2 * self.tau_xy * s * c
        tau_xy_ = (self.sigma_y - self.sigma_x) * s * c + self.tau_xy * (c**2 - s**2)
        return StressState(sigma_x_, sigma_y_, tau_xy_)

    @property
    def principal_stresses(self):
        """Return (sigma1, sigma2) principal stresses."""
        avg = (self.sigma_x + self.sigma_y) / 2
        r = np.sqrt(((self.sigma_x - self.sigma_y) / 2)**2 + self.tau_xy**2)
        return avg + r, avg - r

    @property
    def von_mises(self) -> float:
        """Von Mises equivalent stress."""
        return np.sqrt(self.sigma_x**2 + self.sigma_y**2 - self.sigma_x * self.sigma_y + 3 * self.tau_xy**2)

    @property
    def tresca(self) -> float:
        """Maximum shear stress (Tresca)."""
        return (self.sigma_x - self.sigma_y) / 2 if abs(self.sigma_x - self.sigma_y) > abs(2 * self.tau_xy) else abs(self.tau_xy)

# ==============================
# Mechanical Vibrations
# ==============================
class SDOF:
    """Single Degree of Freedom system."""
    def __init__(self, m: float, k: float, c: float = 0.0):
        self.m = m
        self.k = k
        self.c = c

    @property
    def omega_n(self) -> float:
        return np.sqrt(self.k / self.m)

    @property
    def zeta(self) -> float:
        return self.c / (2 * np.sqrt(self.m * self.k))

    def natural_frequency(self) -> float:
        return self.omega_n / (2 * np.pi)

    def damped_natural_frequency(self) -> float:
        if self.zeta >= 1:
            return 0.0
        return self.omega_n * np.sqrt(1 - self.zeta**2)

    def state_space(self):
        """Return state-space matrices A, B, C, D."""
        A = np.array([[0, 1],
                      [-self.k / self.m, -self.c / self.m]])
        B = np.array([[0],
                      [1 / self.m]])
        C = np.array([[1, 0]])
        D = np.array([[0]])
        return A, B, C, D

    def solve_transient(self, x0, v0, t_span, method='odeint'):
        """Solve ODE using scipy.integrate.odeint."""
        def rhs(state, t):
            x, v = state
            dxdt = v
            dvdt = (-self.c / self.m) * v - (self.k / self.m) * x
            return [dxdt, dvdt]

        sol = odeint(rhs, x0 + [v0], t_span)
        return sol[:, 0], sol[:, 1]

class MDOF:
    """Multi-Degree of Freedom system (modal analysis)."""
    def __init__(self, M: np.ndarray, K: np.ndarray):
        self.M = M
        self.K = K
        self.n = M.shape[0]

    def natural_frequencies(self):
        """Return undamped natural frequencies (Hz)."""
        w_sq, _ = eig(self.K, self.M)
        w_sq = np.real(w_sq)
        w_sq = np.where(w_sq > 0, w_sq, 0)
        w = np.sqrt(w_sq)
        return w / (2 * np.pi)

    def damping_matrix(self, alpha: float = 0.0, beta: float = 0.0):
        """Construct Rayleigh damping matrix."""
        n = self.n
        C = alpha * self.M + beta * self.K
        return C

    def solve_damped(self, f: np.ndarray, c: np.ndarray, t_span, x0=None):
        """Solve damped MDOF using modal superposition."""
        if x0 is None:
            x0 = np.zeros(self.n)
        if c is None:
            c = np.zeros(self.n)

        # Compute eigenvectors and eigenvalues
        w_sq, Phi = eig(self.K, self.M)
        w_sq = np.real(w_sq)
        w_sq = np.where(w_sq > 0, w_sq, 0)
        w = np.sqrt(w_sq)
        Phi = np.real(Phi)

        # Damping matrix in modal coordinates
        C_hat = np.linalg.inv(self.M) @ self.damping_matrix()
        # Project C_hat to modal coordinates
        C_hat_diag = np.zeros(self.n)
        for i in range(self.n):
            C_hat_diag[i] = np.dot(Phi[:, i].T, C_hat @ Phi[:, i])

        def rhs(t, y):
            # y = [x; v] (2n states)
            x = y[:self.n]
            v = y[self.n:]
            x_ddot = np.linalg.solve(self.M, -self.c * v - self.K @ x + f)
            return np.concatenate([v, x_ddot])

        t = np.linspace(t_span[0], t_span[1], 500)
        sol = solve_ivp(rhs, t_span, np.concatenate([x0, c]), method='RK45')
        return sol.t, sol.y[:self.n, :]

# ==============================
# Fatigue & Fracture Mechanics
# ==============================
class Fatigue:
    """Basquin's law for high-cycle fatigue."""
    def __init__(self, K_prime: float, b: float):
        self.K_prime = K_prime
        self.b = b

    def stress_amplitude_from_cycles(self, N: float) -> float:
        """Return stress amplitude corresponding to N cycles."""
        return self.K_prime * N**self.b

    def cycles_to_failure(self, sigma_a: float) -> float:
        """Return N_f for given stress amplitude."""
        if sigma_a <= 0:
            return np.inf
        return (self.K_prime / sigma_a)**(1 / self.b)

class ParisLaw:
    """Paris' law for crack growth."""
    def __init__(self, C: float, m: float):
        self.C = C
        self.m = m

    def da_dn(self, delta_k: float) -> float:
        return self.C * (delta_k)**self.m

    def life_to_crack(self, a0: float, a_final: float, N0: float = 0) -> float:
        """Integrate Paris' law from N0 to N_f to reach a_final."""
        def integrand(N, a):
            delta_k = self._delta_k_from_a(a)
            return self.C * (delta_k)**self.m / self._dN_da(N, a)
        # Simple numerical integration using scipy (not shown for brevity)
        # Placeholder: return approximate life
        return 1e6  # placeholder

    def _delta_k_from_a(self, a):
        # Simplified stress intensity factor for a central crack
        return 1.12 * a**0.5  # placeholder

    def _dN_da(self, a):
        return 2 * a  # placeholder

# ==============================
# Structural Optimization
# ==============================
class BeamCrossSection:
    """Rectangular or I-beam cross-section with geometric properties."""
    def __init__(self, b: float, h: float, t: float, type_: str = 'rect'):
        self.b = b
        self.h = h
        self.t = t
        self.type = type_
        self.A = self._area()
        self.I = self._moment_of_inertia()
        self.W = self.I / (h / 2)  # section modulus

    def _area(self):
        if self.type == 'rect':
            return self.b * self.h
        elif self.type == 'I':
            return self.b * self.h + 2 * self.t * (self.h + 2 * self.t)
        return 0.0

    def _moment_of_inertia(self):
        if self.type == 'rect':
            return self.b * self.h**3 / 12
        elif self.type == 'I':
            return self.b * self.h**3 / 12 + 2 * self.t * (self.h + 2 * self.t)**3 / 12
        return 0.0

def weight_objective(cross_section: BeamCrossSection, length: float, rho: float) -> float:
    """Objective: minimize weight = mass * length."""
    return cross_section.A * rho * length

def stress_check(cross_section: BeamCrossSection, sigma_allow: float, P: float, L: float) -> bool:
    """Check if stress from load P does not exceed allowable."""
    sigma = P * L / cross_section.W  # simplified bending stress
    return sigma <= sigma_allow

def genetic_algorithm(cross_section_pop, generations: int, P: float, L: float,
                     sigma_allow: float, rho: float) -> BeamCrossSection:
    """Simple GA to minimize weight while satisfying stress constraint."""
    for _ in range(generations):
        # Evaluate fitness
        weights = [weight_objective(cs, L, rho) for cs in cross_section_pop]
        feasible = [cs for cs, ok in zip(cross_section_pop, 
                     [stress_check(cs, sigma_allow, P, L) for cs in cross_section_pop]) 
                     if ok]
        if not feasible:
            continue
        # Select best feasible
        best_idx = np.argmin(weights)
        best_cs = feasible[best_idx]
        # Generate new population (simple mutation)
        new_pop = []
        for cs in cross_section_pop:
            if np.random.rand() < 0.2:  # 20% mutation
                if cs.type == 'rect':
                    cs = BeamCrossSection(cs.b * 1.05, cs.h, cs.t, 'rect')
                else:
                    cs = BeamCrossSection(cs.b, cs.h * 1.05, cs.t, 'I')
            new_pop.append(cs)
        cross_section_pop = new_pop
    return best_cs

# ==============================
# Rotordynamics (Jeffcott rotor)
# ==============================
class JeffcottRotor:
    """Simple Jeffcott rotor with two bearings."""
    def __init__(self, m: float, k: float, c: float, L: float, 
                 bearing_stiffness: float = 1e6, bearing_damping: float = 1e4):
        self.m = m
        self.k = k
        self.c = c
        self.L = L
        self.kb = bearing_stiffness
        self.cb = bearing_damping

    @property
    def shaft_stiffness(self):
        return 3.0 * self.k / self.L**3  # simplified

    def natural_freq(self):
        return np.sqrt(self.k / self.m) / (2 * np.pi)

    def critical_speed(self):
        # Approximate critical speed using added bearing stiffness
        k_total = self.k + 2 * self.kb
        return np.sqrt(k_total / self.m) / (2 * np.pi)

# ==============================
# Main Demonstration
# ==============================
def main():
    # ---- Truss Example ----
    L = 10.0
    A = 0.01
    E = 210e9  # Pa
    member = TrussMember(A, E, L)
    k_local = member.local_stiffness()
    print("Truss member local stiffness matrix:\n", k_local)

    # ---- Beam Example ----
    L_beam = 5.0
    A_beam = 0.005
    E_beam = 210e9
    I_beam = 8.5e-8
    beam = BeamElement(A_beam, E_beam, I_beam, L_beam)
    k_beam_local = beam.local_stiffness()
    print("\nBeam element local stiffness matrix (4x4):\n", k_beam_local)

    # ---- Stress Transformation ----
    sigma_state = StressState(100e6, 50e6, 20e6)  # Pa
    theta = np.radians(30)
    sigma_rot = sigma_state.transformed_stresses(theta)
    print(f"\nRotated stresses at {np.degrees(theta)}°: sigma_x={sigma_rot.sigma_x:.2e} Pa, "
          f"sigma_y={sigma_rot.sigma_y:.2e} Pa, tau_xy={sigma_rot.tau_xy:.2e} Pa")
    print("Principal stresses:", sigma_rot.principal_stresses)
    print("Von Mises:", sigma_rot.von_mises)
    print("Tresca:", sigma_rot.tresca)

    # ---- SDOF Vibration ----
    m_sdof = 10.0
    k_sdof = 200.0
    c_sdof = 2.0
    sdof = SDOF(m_sdof, k_sdof, c_sdof)
    print("\nSDOF natural frequency (Hz):", sdof.natural_frequency())
    print("Damping ratio:", sdof.zeta)
    t_span = (0, 5)
    x0, v0 = 0.1, 0.0
    x, v = sdof.solve_transient(x0, v0, t_span)
    # Plot (optional)
    # plt.plot(t_span, x, label='Displacement')
    # plt.xlabel('Time (s)')
    # plt.ylabel('Displacement (m)')
    # plt.legend()
    # plt.show()

    # ---- MDOF Modal Analysis ----
    M = np.diag([10, 15, 20])  # kg
    K = np.array([[200, -50, 0],
                  [-50, 150, -50],
                  [0, -50, 100]]) * 1e3  # N/m
    mdof = MDOF(M, K)
    print("\nMDOF natural frequencies (Hz):", mdof.natural_frequencies())
    f = np.zeros(3)  # no external force
    t_span = (0, 2)
    x0 = np.zeros(3)
    c = np.zeros(3)
    t, X = mdof.solve_damped(f, c, t_span, x0)
    # plt.plot(t, X[:,0], label='DOF 1')
    # plt.legend()
    # plt.show()

    # ---- Fatigue Example ----
    fatigue = Fatigue(K_prime=5e8, b=-0.12)  # MPa^-1, cycles^-1
    sigma_a = 150e6  # Pa
    N_f = fatigue.cycles_to_failure(sigma_a)
    print(f"\nFatigue life for sigma_a={sigma_a/1e6:.2f} MPa: {N_f:.0e} cycles")

    # ---- Paris' Law Example ----
    paris = ParisLaw(C=6e-11, m=3.0)  # mm^3/ (N*sqrt(m)) * s
    a0 = 5.0  # mm
    a_final = 10.0  # mm
    N_life = paris.life_to_crack(a0, a_final)
    print(f"\nParis' law predicted crack growth life: {N_life:.0e} cycles")

    # ---- Structural Optimization ----
    L_opt = 3.0  # m
    P_load = 5000.0  # N
    sigma_allow = 150e6  # Pa
    rho = 7850.0  # kg/m3 (steel)
    # Define initial population
    pop_size = 20
    pop = [BeamCrossSection(b=0.1, h=0.2, t=0.01, type_='rect') for _ in range(pop_size)]
    best_cs = genetic_algorithm(pop, generations=50, P=P_load, L=L_opt,
                               sigma_allow=sigma_allow, rho=rho)
    print(f"\nOptimized cross-section: b={best_cs.b:.3f} m, h={best_cs.h:.3f} m, t={best_cs.t:.3f} m, type={best_cs.type}, weight={weight_objective(best_cs, L_opt, rho):.2f} kg")

    # ---- Jeffcott Rotor ----
    rotor = JeffcottRotor(m=2.0, k=5e4, c=0.5, L=0.5)
    print(f"\nJeffcott rotor natural frequency (Hz): {rotor.natural_freq():.2f}")
    print(f"Critical speed (Hz): {rotor.critical_speed():.2f}")

if __name__ == '__main__':
    main()