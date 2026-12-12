import numpy as np
from scipy.linalg import eigh
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, DifferentialEvolution
import matplotlib.pyplot as plt

# ==================== Material Properties ====================
class Material:
    """Linear elastic material model."""
    def __init__(self, E, nu, rho):
        self.E = E          # Young's modulus (Pa)
        self.nu = nu        # Poisson's ratio
        self.rho = rho      # Density (kg/m^3)
        self.G = E / (2 * (1 + nu))  # Shear modulus

    @property
    def E_mod(self):
        return self.E

# ==================== Truss Analysis ====================
class TrussMember:
    """Axial truss member."""
    def __init__(self, node_i, node_j, area, material):
        self.node_i = node_i
        self.node_j = node_j
        self.area = area
        self.material = material

    def length(self):
        return np.linalg.norm(self.node_i.position - self.node_j.position)

    def direction_cosine(self):
        L = self.length()
        vec = self.node_j.position - self.node_i.position
        return vec / L

    def stiffness(self):
        L = self.length()
        A = self.area
        E = self.material.E
        return (A * E / L) * np.outer(self.direction_cosine(), self.direction_cosine())

class Truss:
    """Assembly of truss elements and global stiffness."""
    def __init__(self):
        self.nodes = []      # list of Node objects
        self.members = []    # list of TrussMember objects

    class Node:
        def __init__(self, coords):
            self.coords = np.array(coords, dtype=float)  # 2D position

    def add_node(self, coords):
        self.nodes.append(self.Node(coords))

    def add_member(self, i, j, area, material):
        self.members.append(TrussMember(self.nodes[i], self.nodes[j], area, material))

    def global_stiffness(self):
        n_nodes = len(self.nodes)
        K = np.zeros((2 * n_nodes, 2 * n_nodes))
        for mem in self.members:
            k_e = mem.stiffness()
            dof_map = [2 * mem.node_i, 2 * mem.node_i + 1,
                       2 * mem.node_j, 2 * mem.node_j + 1]
            for a in range(4):
                for b in range(4):
                    K[dof_map[a], dof_map[b]] += k_e[a, b]
        return K

    def solve(self, loads):
        """Solves K*u = F for displacements u given nodal loads (force vector)."""
        K = self.global_stiffness()
        F = np.zeros(2 * len(self.nodes))
        for i, (node, f_vec) in enumerate(loads):
            F[2 * i] += f_vec[0]
            F[2 * i + 1] += f_vec[1]
        u = np.linalg.solve(K, F)
        return u

# ==================== Beam (Euler-Bernoulli) ====================
class BeamElement:
    """Two-node Euler-Bernoulli beam element (v, theta) DOFs."""
    def __init__(self, node_i, node_j, area, material, moment_of_inertia):
        self.node_i = node_i
        self.node_j = node_j
        self.area = area
        self.material = material
        self.I = moment_of_inertia

    def length(self):
        return np.linalg.norm(self.node_i.position - self.node_j.position)

    def direction_cosine(self):
        L = self.length()
        vec = self.node_j.position - self.node_i.position
        return vec / L

    def element_stiffness(self):
        L = self.length()
        E = self.material.E
        k_axial = (self.area * E / L) * np.outer(self.direction_cosine(), self.direction_cosine())
        # Bending part
        factor = (self.I * self.material.E) / (L**3)
        k_bend = factor * np.array([
            [12, 6*L, -12, 6*L],
            [6*L, 4*L**2, -6*L, 2*L**2],
            [-12, -6*L, 12, -6*L],
            [-6*L, 2*L**2, -6*L, 4*L**2]
        ])
        # Assemble in local coordinates (axial + bending)
        k_local = np.zeros((4, 4))
        k_local[:2, :2] = k_axial
        k_local[:2, 2:] += k_bend[:2, :]
        k_local[2:, :2] += k_bend[2:, :]
        k_local[2:, 2:] += k_bend[2:, :]
        return k_local

class Beam:
    """Assembly of beam elements and global stiffness."""
    def __init__(self):
        self.nodes = []      # list of Node objects (same as Truss)
        self.elements = []   # list of BeamElement objects

    def add_node(self, coords):
        self.nodes.append(self.Node(coords))

    def add_element(self, i, j, area, material, I):
        self.elements.append(BeamElement(self.nodes[i], self.nodes[j], area, material, I))

    def global_stiffness(self):
        n_nodes = len(self.nodes)
        K = np.zeros((2 * n_nodes, 2 * n_nodes))
        for elem in self.elements:
            k_e = elem.element_stiffness()
            dof_map = [2 * elem.node_i, 2 * elem.node_i + 1,
                       2 * elem.node_j, 2 * elem.node_j + 1]
            for a in range(4):
                for b in range(4):
                    K[dof_map[a], dof_map[b]] += k_e[a, b]
        return K

    def solve(self, loads):
        K = self.global_stiffness()
        F = np.zeros(2 * len(self.nodes))
        for i, (node, f_vec) in enumerate(loads):
            F[2 * i] += f_vec[0]
            F[2 * i + 1] += f_vec[1]
        u = np.linalg.solve(K, F)
        return u

    class Node:
        def __init__(self, coords):
            self.coords = np.array(coords, dtype=float)

# ==================== Stress Transformations ====================
def stress_transformation(sigma_x, sigma_y, tau_xy, theta):
    """Transform stress state by angle theta (radians) using tensor transformation."""
    c = np.cos(theta)
    s = np.sin(theta)
    sigma_x_ = sigma_x * c**2 + sigma_y * s**2 + 2 * tau_xy * s * c
    sigma_y_ = sigma_x * s**2 + sigma_y * c**2 - 2 * tau_xy * s * c
    tau_xy_ = (sigma_y - sigma_x) * s * c + tau_xy * (c**2 - s**2)
    return sigma_x_, sigma_y_, tau_xy_

class StressState:
    """Container for plane stress/strain state."""
    def __init__(self, sigma_x, sigma_y, tau_xy):
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.tau_xy = tau_xy

    def von_mises(self):
        return np.sqrt(self.sigma_x**2 + self.sigma_y**2 - self.sigma_x * self.sigma_y + 3 * self.tau_xy**2)

    def max_shear(self):
        """Tresca: maximum shear stress."""
        return np.sqrt((self.sigma_x - self.sigma_y)**2 + 4 * self.tau_xy**2) / 2

    def principal_stresses(self):
        """Return principal stresses sigma1, sigma2."""
        avg = (self.sigma_x + self.sigma_y) / 2
        rad = np.sqrt(((self.sigma_x - self.sigma_y) / 2)**2 + self.tau_xy**2)
        return avg + rad, avg - rad

# ==================== Mechanical Vibrations ====================
class SDOF:
    """SDOF damped vibration system."""
    def __init__(self, m, k, c):
        self.m = m      # mass (kg)
        self.k = k      # stiffness (N/m)
        self.c = c      # damping coefficient (Ns/m)

    def natural_frequency(self):
        return np.sqrt(self.k / self.m) / (2 * np.pi)

    def damped_frequency(self):
        zeta = self.c / (2 * np.sqrt(self.m * self.k))
        if zeta >= 1:
            return 0.0
        return self.natural_frequency() * np.sqrt(1 - zeta**2)

    def state_space(self):
        """Return A, B, C, D matrices for state-space representation."""
        zeta = self.c / (2 * np.sqrt(self.m * self.k))
        omega_n = np.sqrt(self.k / self.m)
        A = np.array([[0, 1],
                      [-self.k / self.m, -self.c / self.m]])
        B = np.array([[0],
                      [1 / self.m]])
        C = np.array([[1, 0]])
        D = np.array([[0]])
        return A, B, C, D

    def simulate(self, u0, v0, t_span, dt=0.001):
        """Simulate response using ODE solver."""
        A, B, C, D = self.state_space()
        def rhs(t, y):
            return A @ y + B * u0
        sol = solve_ivp(rhs, t_span, y0=[u0, v0], t_eval=np.arange(0, t_span[-1], dt), method='RK45')
        return sol.t, sol.y[0]

class MDOF:
    """Linear MDOF system for modal analysis."""
    def __init__(self, M, K):
        self.M = M      # mass matrix
        self.K = K      # stiffness matrix

    def natural_frequencies(self):
        w_sq, _ = eigh(self.K, self.M)
        w_sq = np.real(w_sq)
        w_sq[w_sq < 0] = 0
        return np.sqrt(w_sq)

    def mode_shapes(self):
        w_sq, W = eigh(self.K, self.M)
        W = np.real(W)
        return W

# ==================== Fatigue & Fracture Mechanics ====================
class FatigueLife:
    """S-N curve based fatigue life estimation."""
    def __init__(self, stress_amplitudes, cycles_to_failure):
        """
        stress_amplitudes: array of stress amplitudes (Pa)
        cycles_to_failure: array of cycles to failure corresponding to each amplitude
        """
        self.stress_amplitudes = np.array(stress_amplitudes)
        self.cycles = np.array(cycles_to_failure)

    def life_at_stress(self, sigma_a):
        """Linear interpolation on log-log scale."""
        idx = np.searchsorted(self.stress_amplitudes, sigma_a)
        if idx == 0:
            return self.cycles[0]
        if idx >= len(self.stress_amplitudes):
            return self.cycles[-1]
        # log-log interpolation
        p1, p2 = self.stress_amplitudes[idx-1], self.stress_amplitudes[idx]
        c1, c2 = self.cycles[idx-1], self.cycles[idx]
        return c1 * (p2 / p1)**((np.log(c2/c1) / np.log(p2/p1)) * (np.log(sigma_a/p1) / np.log(p2/p1)) + 1)

class GoodmanLimit:
    """Goodman failure criterion for fatigue."""
    def __init__(self, sigma_f_prime, sigma_ut):
        self.sigma_f_prime = sigma_f_prime   # fatigue strength coefficient (Pa)
        self.sigma_ut = sigma_ut            # ultimate tensile strength (Pa)

    def allowable_stress(self, sigma_a, sigma_m):
        """Return allowable alternating stress for given mean stress."""
        return self.sigma_f_prime * (1 - sigma_m / self.sigma_ut)

# ==================== Structural Optimization ====================
class BeamOptimizer:
    """Weight minimization of a rectangular beam subject to deflection constraint."""
    def __init__(self, length, load, E, nu, rho):
        self.L = length
        self.load = load          # force vector [Fx, Fy] at node(s)
        self.E = E
        self.nu = nu
        self.rho = rho
        self.b = 0.05            # initial width (m)
        self.h = 0.1             # initial height (m)

    def cross_section_properties(self):
        A = self.b * self.h
        I = self.b * self.h**3 / 12.0
        return A, I

    def deflection(self, b, h):
        A, I = self.cross_section_properties()
        # Simple simply supported beam with central point load
        F = self.load[0]
        return (F * self.L**3) / (48 * self.E * I)

    def weight(self, b, h):
        A, _ = self.cross_section_properties()
        return self.rho * A * self.L

    def objective(self, vars):
        b, h = vars
        return self.weight(b, h)

    def constraint(self, vars):
        b, h = vars
        return 1.0 - self.deflection(b, h)   # requirement: deflection <= 1 (normalized)

    def solve(self):
        res = minimize(self.objective,
                       x0=[self.b, self.h],
                       constraints={'type': 'ineq', 'fun': self.constraint},
                       bounds=[(0.01, None), (0.01, None)],
                       method='SLSQP')
        return res.x, res.success

# ==================== Rotor Dynamics (Jeffcott) ====================
class JeffcottRotor:
    """Simple Jeffcott rotor model for critical speed."""
    def __init__(self, m, k, c, omega_r):
        self.m = m      # mass (kg)
        self.k = k      # shaft stiffness (N/m)
        self.c = c      # damping (Ns/m)
        self.omega_r = omega_r  # rotational speed (rad/s)

    def critical_speed(self):
        return np.sqrt(self.k / self.m)

    def frequency_ratio(self):
        return self.omega_r / self.critical_speed()

# ==================== Main Demonstration ====================
def main():
    print("=== Mechanical Engineering Toolbox Demo ===")

    # ------------------- 1. Truss Example -------------------
    print("\n--- Truss Analysis ---")
    # Define nodes
    n1 = Truss.Node([0.0, 0.0])
    n2 = Truss.Node([3.0, 0.0])
    n3 = Truss.Node([3.0, 4.0])
    truss = Truss()
    truss.add_node(n1); truss.add_node(n2); truss.add_node(n3)
    steel = Material(210e9, 0.3, 7850)
    # Member 1: n1-n2
    truss.add_member(0, 1, area=0.01, material=steel)
    # Member 2: n2-n3 (vertical)
    truss.add_member(1, 2, area=0.01, material=steel)
    # Load: horizontal force at n3
    loads = [(2, (0.0, -5000.0))]  # node index 2, force vector
    u = truss.solve(loads)
    print("Truss displacements (m):", u[:4])

    # ------------------- 2. Beam Example -------------------
    print("\n--- Beam Analysis ---")
    beam = Beam()
    b1 = Beam.Node([0.0, 0.0])
    b2 = Beam.Node([4.0, 0.0])
    beam.add_node(b1); beam.add_node(b2)
    beam_mat = Material(200e9, 0.3, 7850)
    # Element properties
    area = 0.02
    I = 8.33e-6  # rectangular 0.1m x 0.05m
    beam.add_element(0, 1, area, beam_mat, I)
    # Uniform load w = 1000 N/m over length
    w = 1000.0
    # Convert to equivalent nodal forces: at ends: -wL/2 each
    F = w * beam.L / 2.0
    loads_beam = [(0, (-F, 0)), (1, (F, 0))]
    u_beam = beam.solve(loads_beam)
    # Extract deflection at midspan (node 0.5)
    mid_disp = np.interp(2.0, beam.nodes[0].coords[0], u_beam[0:2])[0]
    print(f"Mid-span deflection (m): {mid_disp:.6e}")

    # Stress transformation example
    sigma_x = 150e6   # Pa
    sigma_y = 50e6
    tau_xy = 20e6
    theta = np.radians(30)
    s_x, s_y, t_xy = stress_transformation(sigma_x, sigma_y, tau_xy, theta)
    stress = StressState(s_x, s_y, t_xy)
    print(f"Transformed sigma_x: {s_x/1e6:.2f} MPa, sigma_y: {s_y/1e6:.2f} MPa, tau: {t_xy/1e6:.2f} MPa")
    print(f"Von Mises stress: {stress.von_mises()/1e6:.2f} MPa")
    print(f"Tresca max shear: {stress.max_shear()/1e6:.2f} MPa")
    s1, s2 = stress.principal_stresses()
    print(f"Principal stresses: {s1/1e6:.2f} MPa, {s2/1e6:.2f} MPa")

    # ------------------- 3. SDOF Damped Vibration -------------------
    print("\n--- SDOF Damped Vibration ---")
    m = 10.0          # kg
    k = 5000.0        # N/m
    c = 10.0          # Ns/m
    sdof = SDOF(m, k, c)
    t_span = np.linspace(0, 5, 5000)
    u0, v0 = 0.1, 0.0
    t, y = sdof.simulate(u0, v0, t_span)
    plt.figure(figsize=(8,4))
    plt.plot(t, y, label='Displacement')
    plt.title('SDOF Damped Response')
    plt.xlabel('Time (s)')
    plt.ylabel('Displacement (m)')
    plt.legend()
    plt.grid(True)

    # ------------------- 4. MDOF Modal Analysis -------------------
    print("\n--- MDOF Modal Analysis ---")
    M = np.diag([10, 20, 15])          # kg
    K = np.array([[10000, -5000, 0],
                  [-5000, 15000, -5000],
                  [0, -5000, 8000]])  # N/m
    mdof = MDOF(M, K)
    wns = mdof.natural_frequencies()
    print("Natural frequencies (Hz):", wns / (2*np.pi))
    W = mdof.mode_shapes()
    plt.figure(figsize=(6,3))
    for i in range(W.shape[1]):
        plt.plot(W[:, i], marker='o')
    plt.title('Mode Shapes')
    plt.xlabel('DOF')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # ------------------- 5. Fatigue Life -------------------
    print("\n--- Fatigue Life Estimation ---")
    # Basquin relation: sigma_a = sigma_f' * (2N)^b
    sigma_f_prime = 300e6   # Pa
    b_exponent = -0.12
    # Generate synthetic S-N data
    N = np.logspace(4, 7, 100)
    sigma_a = sigma_f_prime * (2 * N) ** b_exponent
    cycles_to_failure = N.copy()
    fatigue = FatigueLife(sigma_a, cycles_to_failure)
    sigma_test = 150e6
    life = fatigue.life_at_stress(sigma_test)
    print(f"Estimated cycles to failure at {sigma_test/1e6:.1f} MPa: {life:.2e}")

    # Goodman check
    sigma_f_prime = 300e6
    sigma_ut = 450e6
    goodman = GoodmanLimit(sigma_f_prime, sigma_ut)
    sigma_a = 150e6
    sigma_m = 50e6
    allowable = goodman.allowable_stress(sigma_a, sigma_m)
    print(f"Allowable alternating stress (Goodman): {allowable/1e6:.1f} MPa")

    # ------------------- 6. Structural Optimization -------------------
    print("\n--- Structural Optimization ---")
    optimizer = BeamOptimizer(length=4.0, load=[1000.0, 0.0], E=200e9, nu=0.3, rho=7850)
    x0 = [0.05, 0.1]   # initial b, h
    res = optimizer.solve()
    b_opt, h_opt = res.x
    print(f"Optimized width (m): {b_opt:.4f}")
    print(f"Optimized height (m): {h_opt:.4f}")
    print(f"Optimized weight (kg): {optimizer.weight(b_opt, h_opt):.2f}")

    # ------------------- 7. Rotor Critical Speed -------------------
    print("\n--- Jeffcott Rotor Critical Speed ---")
    rotor = JeffcottRotor(m=2.0, k=80000.0, c=2.0, omega_r=1500.0)
    cs = rotor.critical_speed()
    fr = rotor.frequency_ratio()
    print(f"Critical speed: {cs/np.pi:.1f} Hz")
    print(f"Operating frequency ratio: {fr:.2f}")

    # Show all plots
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()