import numpy as np
from scipy.linalg import eigh
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Material constants (example values for structural steel)
E_STEEL = 210e9          # Pa
NU_STEEL = 0.3
RHO_STEEL = 7850.0       # kg/m^3

# ----------------------------------------------------------------------
# Geometry and transformation helpers
# ----------------------------------------------------------------------
def direction_cosine(theta: float) -> np.ndarray:
    """2D direction cosine matrix for angle theta (radians)."""
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, s], [-s, c]])

def transform_stress(sigma: np.ndarray, theta: float) -> np.ndarray:
    """
    Transform a 2D stress tensor by angle theta (radians).
    sigma = [[σx, τxy], [τxy, σy]]
    """
    T = direction_cosine(theta)
    sigma_xx = T[0, 0]**2 * sigma[0, 0] + T[0, 1]**2 * sigma[1, 1] + 2 * T[0, 0] * T[1, 1] * sigma[0, 1]
    sigma_yy = T[1, 0]**2 * sigma[0, 0] + T[1, 1]**2 * sigma[1, 1] + 2 * T[0, 0] * T[1, 1] * sigma[0, 1]
    tau_xy = (T[0, 0] * T[1, 0] * (sigma[0, 0] - sigma[1, 1]) +
              (T[0, 0] * T[1, 1] + T[1, 0] * T[1, 1]) * sigma[0, 1])
    return np.array([[sigma_xx, tau_xy], [tau_xy, sigma_yy]])

def von_mises(sigma: np.ndarray) -> float:
    """Von Mises stress for 2D plane stress."""
    s1 = sigma[0, 0]
    s2 = sigma[1, 1]
    tau = sigma[0, 1]
    return np.sqrt(s1**2 + s2**2 - s1 * s2 + 3 * tau**2)

def tresc_check(sigma: np.ndarray, sigma_y: float) -> bool:
    """Tresca equivalent stress check."""
    max_diff = max(abs(sigma[0, 0] - sigma[1, 1]),
                   abs(sigma[0, 0] + sigma[1, 1]),
                   2 * abs(sigma[0, 1]))
    return max_diff <= sigma_y + 1e-9

# ----------------------------------------------------------------------
# Finite Element – 1D axial bar element
# ----------------------------------------------------------------------
class BarElement:
    """Euler‑Bernoulli 1D axial bar element."""
    def __init__(self, node_i, node_j, area, E):
        self.node_i = node_i
        self.node_j = node_j
        self.area = area
        self.E = E
        self.L = np.linalg.norm(node_j - node_i)

    @property
    def k(self) -> float:
        """Axial stiffness."""
        return self.E * self.area / self.L

    def global_stiffness(self) -> np.ndarray:
        """4×4 global stiffness matrix for the two nodes (2 DOFs each)."""
        k_val = self.k
        L = self.L
        n = np.zeros((4, 4))
        n[0, 0] = k_val
        n[1, 1] = k_val
        n[0, 1] = -k_val
        n[1, 0] = -k_val
        return n

# ----------------------------------------------------------------------
# Truss assembly (2D)
# ----------------------------------------------------------------------
class Truss:
    """Simple 2D truss solver."""
    def __init__(self, nodes: np.ndarray):
        """
        nodes: (N,2) array of node coordinates.
        """
        self.nodes = nodes
        self.elements = []  # list of (i, j) node indices

    def add_element(self, i: int, j: int):
        self.elements.append((i, j))

    def assemble(self) -> np.ndarray:
        N = len(self.nodes)
        dof = 2 * N
        K = np.zeros((dof, dof))
        for i, j in self.elements:
            ke = BarElement(self.nodes[i], self.nodes[j], area=1.0, E=E_STEEL).global_stiffness()
            dof_map = np.array([2*i, 2*i+1, 2*j, 2*j+1])
            K[np.ix_(dof_map, dof_map)] += ke
        return K

    def solve(self, F: np.ndarray) -> np.ndarray:
        """
        F: external force vector of size 2*N (one per DOF).
        Returns displacement vector u of size 2*N.
        """
        K = self.assemble()
        u = np.linalg.solve(K, F)
        return u

# ----------------------------------------------------------------------
# Vibration – SDOF damped system
# ----------------------------------------------------------------------
class SDOF:
    """Damped SDOF oscillator."""
    def __init__(self, m: float, k: float, c: float):
        self.m = m
        self.k = k
        self.c = c

    def natural_frequency(self) -> float:
        return np.sqrt(self.k / self.m)

    def damping_ratio(self) -> float:
        return self.c / (2 * np.sqrt(self.m * self.k))

    def solve(self, x0: float, v0: float, t_span: tuple):
        """Solve ODE m·ẍ + c·ẋ + k·x = 0."""
        def ode(t, y):
            x, v = y
            dx = v
            dv = (-self.c / self.m) * v - (self.k / self.m) * x
            return [dx, dv]

        sol = solve_ivp(ode, t_span, [x0, v0], method='RK45')
        return sol

# ----------------------------------------------------------------------
# Vibration – MDOF modal analysis
# ----------------------------------------------------------------------
class MDOF:
    """Linear MDOF system for modal analysis."""
    def __init__(self, M: np.ndarray, K: np.ndarray):
        self.M = M
        self.K = K

    def natural_frequencies(self) -> np.ndarray:
        """Return undamped natural frequencies (rad/s)."""
        w_sq, _ = eigh(self.K, self.M)
        return np.sqrt(np.real(w_sq))

    def mode_shapes(self) -> np.ndarray:
        """Return modal matrix (columns are mode shapes)."""
        w_sq, V = eigh(self.K, self.M)
        return V

# ----------------------------------------------------------------------
# Fatigue and fracture mechanics
# ----------------------------------------------------------------------
class Fatigue:
    """Basquin’s S‑N curve for high‑cycle fatigue."""
    def __init__(self, sigma_f: float, b: float):
        self.sigma_f = sigma_f
        self.b = b

    def cycles_to_failure(self, sigma_a: float) -> float:
        """Return number of cycles to failure for stress amplitude sigma_a."""
        if sigma_a <= 0:
            return np.inf
        return (self.sigma_f / sigma_a) ** (1.0 / self.b) / 2.0

def goodman_check(sigma_a: float, sigma_m: float,
                  sigma_ut: float, sigma_f: float) -> bool:
    """Goodman fatigue criterion."""
    return sigma_a / sigma_f + sigma_m / sigma_ut <= 1.0 + 1e-9

class Paris:
    """Paris law for crack growth."""
    def __init__(self, C: float, m: float):
        self.C = C
        self.m = m

    def da_dn(self, delta_k: float) -> float:
        """Rate of crack growth da/dN."""
        return self.C * (delta_k ** self.m)

# ----------------------------------------------------------------------
# Structural optimization – beam weight minimization
# ----------------------------------------------------------------------
class BeamOptimizer:
    """Minimize weight of a simply supported beam with a central point load."""
    def __init__(self, length: float, load: float,
                 sigma_allow: float, rho: float, E: float):
        self.L = length
        self.M = load * length / 2.0          # bending moment at mid‑span
        self.sigma_allow = sigma_allow
        self.rho = rho
        self.E = E

    def section_modulus(self, b: float, t: float) -> float:
        """Rectangular section modulus Z = b·t²/6."""
        return b * t**2 / 6.0

    def weight(self, b: float, t: float) -> float:
        """Mass (kg) of the beam."""
        return self.rho * b * t * self.L

    def residual(self, vars: np.ndarray) -> float:
        """Constraint residual: Z - M/σ_allow ≥ 0."""
        b, t = vars
        Z = self.section_modulus(b, t)
        return Z - self.M / self.sigma_allow

    def optimize(self) -> tuple:
        """Simple SLSQP optimization."""
        def obj(vars):
            b, t = vars
            return self.weight(b, t)

        cons = {'type': 'ineq', 'fun': self.residual}
        x0 = np.array([1.0, 0.1])          # initial guess
        bounds = [(0.01, None), (None, None)]

        res = minimize(obj, x0, method='SLSQP', bounds=bounds,
                       constraints=cons, options={'ftol': 1e-9})
        return res.x, res.fun

# ----------------------------------------------------------------------
# Rotordynamics – Jeffcott rotor (critical speed)
# ----------------------------------------------------------------------
class JeffcottRotor:
    """Simple Jeffcott rotor for critical speed estimation."""
    def __init__(self, m: float, r: float, k: float, c: float):
        self.m = m
        self.r = r
        self.k = k
        self.c = c

    def critical_speed_hz(self) -> float:
        """First critical speed in Hz."""
        omega_n = np.sqrt(self.k / self.m)          # rad/s
        return omega_n / (2 * np.pi)                # Hz

# ----------------------------------------------------------------------
# Demonstration / main block
# ----------------------------------------------------------------------
if __name__ == '__main__':
    # ---- 1D axial bar example ----
    node1 = np.array([0.0, 0.0])
    node2 = np.array([1.0, 0.0])
    bar = BarElement(node1, node2, area=0.01, E=E_STEEL)
    K_bar = bar.global_stiffness()
    F_bar = np.array([1000.0, 0.0, 0.0, 0.0])   # 1000 N axial load at node 1
    u_bar = np.linalg.solve(K_bar, F_bar)
    print("Axial displacement at load point (m):", u_bar[0])

    # ---- Stress transformation example ----
    sigma_orig = np.array([[250e6, 50e6],
                           [50e6, 150e6]])   # Pa
    theta_deg = 30
    sigma_trans = transform_stress(sigma_orig, np.radians(theta_deg))
    vm_stress = von_mises(sigma_trans)
    print(f"Transformed von Mises stress: {vm_stress/1e6:.2f} MPa")
    print("Tresca criterion satisfied:", tresc_check(sigma_trans, 250e6))

    # ---- SDOF damped vibration ----
    m_sdof = 10.0
    k_sdof = 2000.0
    c_sdof = 10.0
    sdof = SDOF(m_sdof, k_sdof, c_sdof)
    print("Natural frequency (Hz):", sdof.natural_frequency() / (2*np.pi))
    print("Damping ratio:", sdof.damping_ratio())
    sol_sdof = sdof.solve(x0=0.1, v0=0.0, t_span=(0, 5))
    plt.figure()
    plt.plot(sol_sdof.t, sol_sdof.y[0])
    plt.title("SDOF displacement vs. time")
    plt.xlabel("Time (s)")
    plt.ylabel("Displacement (m)")
    plt.grid(True)

    # ---- MDOF modal analysis ----
    M_mdof = np.diag([10.0, 15.0])
    K_mdof = np.array([[2000.0, -500.0],
                       [-500.0, 1500.0]])
    mdof = MDOF(M_mdof, K_mdof)
    wns = mdof.natural_frequencies()
    print("MDOF natural frequencies (Hz):", wns / (2*np.pi))
    V_mdof = mdof.mode_shapes()
    print("First mode shape vector:", V_mdof[:, 0])

    # ---- Fatigue life calculation ----
    sigma_f_fat = 500e6          # Pa
    b_fat = -0.1                 # Basquin exponent
    fatigue_life = Fatigue(sigma_f_fat, b_fat)
    sigma_a = 150e6
    N_fat = fatigue_life.cycles_to_failure(sigma_a)
    print("Cycles to failure:", N_fat)

    # Goodman check
    sigma_m_good = 80e6
    sigma_ut_good = 400e6
    sigma_f_good = 300e6
    goodman_ok = goodman_check(sigma_a, sigma_m_good,
                               sigma_ut_good, sigma_f_good)
    print("Goodman criterion satisfied:", goodman_ok)

    # Paris law example
    C_paris = 6e-11
    m_paris = 3.0
    delta_k_paris = 150e6
    da_dn_paris = Paris(C_paris, m_paris).da_dn(delta_k_paris)
    print("Paris da/dN:", da_dn_paris)

    # ---- Structural optimization example ----
    opt = BeamOptimizer(length=2.0, load=50000.0,
                         sigma_allow=250e6, rho=RHO_STEEL, E=E_STEEL)
    vars_opt, weight_opt = opt.optimize()
    print("Optimized width (m):", vars_opt[0])
    print("Optimized thickness (m):", vars_opt[1])
    print("Optimized weight (kg):", weight_opt)

    # ---- Jeffcott rotor critical speed ----
    rotor = JeffcottRotor(m=2.0, r=0.05, k=1e5, c=20.0)
    crit_hz = rotor.critical_speed_hz()
    print("Jeffcott critical speed (Hz):", crit_hz)

    # ---- Plot first three mode shapes ----
    plt.figure()
    for i in range(min(3, V_mdof.shape[1])):
        plt.plot(V_mdof[:, i], label=f'Mode {i+1}')
    plt.xlabel('DOF index')
    plt.ylabel('Orthogonal vector')
    plt.title('MDOF mode shapes')
    plt.legend()
    plt.grid(True)
    plt.show()