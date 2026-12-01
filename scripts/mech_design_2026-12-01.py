import numpy as np
from numpy.linalg import solve, eig, norm
from scipy.linalg import block_diag
from scipy.integrate import solve_ivp, odeint
from scipy.optimize import minimize, Bounds, LinearConstraint
import matplotlib.pyplot as plt

# ==================== Finite Element Analysis ====================

class TrussMember:
    """1D truss member stiffness."""
    def __init__(self, node_i, node_j, area, area_vector):
        """
        Parameters
        ----------
        node_i, node_j : int
            Indices of the nodes connected by the member.
        area : float
            Cross-sectional area (m^2).
        area_vector : np.ndarray
            Vector from node_i to node_j (m).
        """
        self.node_i = node_i
        self.node_j = node_j
        self.area = area
        self.A = area_vector / np.linalg.norm(area_vector)  # unit direction
        self.L = np.linalg.norm(area_vector)
        self.k = (self.E * self.area) / self.L if hasattr(self, 'E') else 1.0

    @property
    def E(self):
        """Young's modulus (Pa). Default for steel."""
        return 200e9

    def local_stiffness(self):
        """Return 4x4 local stiffness matrix in global DOF order."""
        c = self.A[0]
        s = self.A[1]
        k_val = self.k
        K = np.array([[k_val*c*c, k_val*c*s, -k_val*c*c, -k_val*c*s],
                      [k_val*c*s, k_val*s*s, -k_val*c*s, -k_val*s*s],
                      [-k_val*c*c, -k_val*c*s, k_val*c*c, k_val*c*s],
                      [-k_val*c*s, -k_val*s*s, k_val*c*c, k_val*s*s]])
        return K

class TrussAssembly:
    """Assemble global stiffness matrix for a 2D truss."""
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        self.global_K = None
        self.dof_map = {}  # node -> (dof_index, dof_type)
        self.f = np.zeros(num_nodes * 2)

    def add_member(self, member):
        """Add a TrussMember to the assembly."""
        i = member.node_i
        j = member.node_j
        # map each node's 2 DOFs (x, y) to global indices
        dof_i = self._get_dof_index(i, 'x')
        dof_j = self._get_dof_index(i, 'y')
        # Actually we need separate indices for each node's x and y DOFs.
        # Simplify: each node has 2 DOFs, so global index = node*2 + direction (0=x,1=y)
        dof_i = i * 2
        dof_j = j * 2
        K_local = member.local_stiffness()
        # Assemble into global matrix
        if self.global_K is None:
            self.global_K = np.zeros((self.num_nodes * 2, self.num_nodes * 2))
        self.global_K[dof_i:dof_i+2, dof_i:dof_i+2] += K_local[0:2, 0:2]
        self.global_K[dof_j:dof_j+2, dof_j:dof_j+2] += K_local[2:4, 2:4]
        self.global_K[dof_i:dof_i+2, dof_j:dof_j+2] += K_local[0:2, 2:4]
        self.global_K[dof_j:dof_j+2, dof_i:dof_i+2] += K_local[2:4, 0:2]

    def apply_load(self, node, fx, fy):
        """Apply external force at a node."""
        idx_x = node * 2
        idx_y = node * 2 + 1
        self.f[idx_x] += fx
        self.f[idx_y] += fy

    def solve(self):
        """Solve global system KU = F."""
        U = solve(self.global_K, self.f)
        return U

    def _get_dof_index(self, node, direction):
        """Return global DOF index for a node and direction."""
        return node * 2 + (0 if direction == 'x' else 1)

# ==================== Stress & Strain Transformations ====================

def stress_transformation(sx, sy, tau, theta_deg):
    """
    Transform plane stress components from global to rotated coordinate system.
    theta_deg: angle from global x-axis to new x' axis (counter-clockwise).
    Returns (sx_prime, sy_prime, tau_prime).
    """
    theta = np.radians(theta_deg)
    c = np.cos(theta)
    s = np.sin(theta)
    sx_prime = sx * c * c + sy * s * s + 2 * tau * c * s
    sy_prime = sx * s * s + sy * c * c - 2 * tau * c * s
    tau_prime = (sy - sx) * c * s + tau * (c * c - s * s)
    return sx_prime, sy_prime, tau_prime

def mohrs_circle(sx, sy, tau):
    """
    Compute center and radius of Mohr's circle and return principal stresses
    and maximum shear stress.
    """
    center = (sx + sy) / 2.0
    radius = np.sqrt(((sx - sy) / 2.0) ** 2 + tau ** 2)
    sigma1 = center + radius
    sigma2 = center - radius
    max_shear = radius
    return sigma1, sigma2, max_shear, center

def von_mises(sx, sy, tau):
    """Von Mises equivalent stress."""
    return np.sqrt(sx**2 + sy**2 - sx*sy + 3*tau**2)

def tresca(sx, sy, tau):
    """Tresca equivalent stress (maximum shear stress)."""
    return np.max([sx - sy, sy - tau, tau - sx]) / 2.0

# ==================== Mechanical Vibrations ====================

class SDOF:
    """Damped SDOF system."""
    def __init__(self, m, c, k, x0=0.0, v0=0.0):
        """
        Parameters
        ----------
        m : float
            Mass (kg)
        c : float
            Damping coefficient (Ns/m)
        k : float
            Stiffness (N/m)
        x0, v0 : float
            Initial displacement and velocity.
        """
        self.m = m
        self.c = c
        self.k = k
        self.x0 = x0
        self.v0 = v0

    def equations(self, t, y):
        """State vector derivative: y = [x, v]."""
        x, v = y
        dxdt = v
        dvdt = (-self.c / self.m) * v - (self.k / self.m) * x
        return [dxdt, dvdt]

    def solve(self, t_span=(0, 10), npts=200):
        """Solve ODE and return time, displacement."""
        y0 = [self.x0, self.v0]
        t_eval = np.linspace(t_span[0], t_span[1], npts)
        sol = solve_ivp(self.equations, t_span, y0, t_eval=t_eval, method='RK45')
        return sol.t, sol.y[0]

    def plot_response(self):
        t, x = self.solve()
        plt.figure()
        plt.plot(t, x, label='Displacement')
        plt.xlabel('Time (s)')
        plt.ylabel('x (m)')
        plt.title('SDOF Damped Response')
        plt.grid(True)
        plt.legend()
        plt.show()

class MDOF:
    """Linear MDOF system with proportional damping."""
    def __init__(self, M, K, C=None):
        """
        Parameters
        ----------
        M : (n,n) ndarray
            Mass matrix
        K : (n,n) ndarray
            Stiffness matrix
        C : (n,n) ndarray, optional
            Damping matrix (default proportional: C = a*M + b*K)
        """
        self.M = M
        self.K = K
        self.n = M.shape[0]
        if C is None:
            a, b = 0.1, 0.01  # typical proportional damping ratios
            C = a * M + b * K
        self.C = C

    def natural_frequencies(self):
        """Return undamped natural frequencies (rad/s) and mode shapes."""
        # Solve generalized eigenvalue problem K phi = omega^2 M phi
        w_sq, Phi = eig(np.linalg.solve(self.M, self.K))
        w = np.sqrt(np.real(w_sq))
        # Sort by frequency
        idx = np.argsort(w)
        w = w[idx]
        Phi = Phi[:, idx]
        return w, Phi

    def damped_frequencies(self):
        """Compute damped natural frequencies."""
        # Assuming proportional damping, use state-space formulation
        # Build state matrix A = [[0, I], [-M^-1 K, -M^-1 C]]
        M_inv = np.linalg.inv(self.M)
        A = block_diag(np.zeros((self.n, self.n)), np.eye(self.n))
        A = np.vstack([np.hstack([np.zeros((self.n, self.n)), np.eye(self.n)]),
                       np.hstack([-M_inv @ self.K, -M_inv @ self.C])])
        w_d, V = eig(A)
        w_d = np.real(w_d[w_d.imag == 0])  # filter real parts
        return w_d

    def modal_analysis(self):
        """Perform modal analysis and return frequencies and mode shapes."""
        w, Phi = self.natural_frequencies()
        w_d = self.damped_frequencies()
        return w, w_d, Phi

    def plot_modes(self):
        w, w_d, Phi = self.modal_analysis()
        n = self.n
        plt.figure(figsize=(8, 4))
        for i in range(n):
            plt.subplot(1, n, i+1)
            plt.plot(Phi[:, i])
            plt.title(f'Mode {i+1} (ω={w[i]:.1f} rad/s)')
            plt.xlabel('DOF')
            plt.ylabel('Amplitude')
        plt.suptitle('MDOF Modal Shapes')
        plt.tight_layout()
        plt.show()

# ==================== Fatigue & Fracture Mechanics ====================

def basquin_curve(N_f, sigma_f_prime, b):
    """
    Basquin's law: sigma_a = sigma_f' * N^b
    Returns sigma_a (stress amplitude) for given cycles to failure N_f.
    """
    return sigma_f_prime * (N_f ** b)

def goodman_lifetime(N, sigma_a, sigma_fy, sigma_sy):
    """
    Goodman line: sigma_a / sigma_fy + sigma_a / sigma_sy = 1
    Compute allowable cycles N for given stress amplitude sigma_a.
    """
    if sigma_a >= sigma_fy:
        return 0.0
    return 1.0 / (sigma_a / sigma_fy + sigma_a / sigma_sy)

def paris_law(N, C, m, K_range, alpha=0.5):
    """
    Paris' law: da/dN = C * (Delta K)^m
    Integrate from N0 to N to estimate cycles to failure.
    """
    # Simple integration using trapezoidal rule
    dN = np.diff(N)
    da_dN = C * (K_range ** m)
    N_cycles = np.cumsum(dN)
    return N_cycles[-1]  # approximate total cycles

# ==================== Structural Optimization ====================

def beam_weight(section, length, load):
    """
    Compute axial weight of a beam given rectangular cross-section.
    section: dict with 'b' (width), 'h' (height) in meters.
    Returns weight (kg) assuming steel density 7850 kg/m3.
    """
    rho = 7850.0
    area = section['b'] * section['h']
    volume = area * length
    return rho * volume

def optimize_beam(load, length, material_density=7850.0):
    """
    Minimize beam weight while keeping stress below allowable.
    Uses simple rectangular cross-section optimization.
    """
    def objective(params):
        b, h = params
        if b <= 0 or h <= 0:
            return 1e6
        area = b * h
        stress = load * length / area
        if stress > 0.8 * material_density * 9.81:  # 80% of yield approx
            return 1e6
        weight = material_density * area * length
        return weight

    # Initial guess
    b0, h0 = 0.05, 0.1
    bounds = Bounds((0.01, 0.01), (0.2, 0.5))
    res = minimize(objective, x0=[b0, h0], bounds=bounds, method='L-BFGS-B')
    return res.x, res.fun

# ==================== Rotordynamics ====================

class JeffcottRotor:
    """Simple Jeffcott rotor model."""
    def __init__(self, m, k, c):
        """
        Parameters
        ----------
        m : float
            Mass (kg)
        k : float
            Bearing stiffness (N/m)
        c : float
            Damping coefficient (Ns/m)
        """
        self.m = m
        self.k = k
        self.c = c

    def critical_speed(self):
        """Undamped natural frequency (rad/s)."""
        return np.sqrt(self.k / self.m)

    def damped_natural_frequency(self):
        """Damped natural frequency (rad/s)."""
        zeta = self.c / (2 * np.sqrt(self.m * self.k))
        return self.critical_speed() * np.sqrt(1 - zeta**2)

# ==================== Contact Mechanics ====================

def contact_pressure(load, area):
    """Average contact pressure (Pa)."""
    return load / area if area > 0 else np.inf

# ==================== Main Demonstration ====================

if __name__ == '__main__':
    # ---- Truss example ----
    print("=== Truss Example ===")
    assembly = TrussAssembly(num_nodes=3)
    # Define members (node_i, node_j, area, vector)
    members = [
        TrussMember(0, 1, 0.01, np.array([1.0, 0.0])),
        TrussMember(1, 2, 0.01, np.array([-0.5, np.sqrt(3)/2])),
        TrussMember(2, 0, 0.01, np.array([0.5, np.sqrt(3)/2])),
    ]
    for m in members:
        assembly.add_member(m)
    # Apply loads
    assembly.apply_load(0, -1000.0, 0.0)  # 1000 N horizontal load at node 0
    U = assembly.solve()
    print("Displacements (m):", U[:6])

    # ---- Stress transformation example ----
    print("\n=== Stress Transformation Example ===")
    sx, sy, tau = 120.0, 80.0, 50.0  # MPa
    theta = 30
    sx_p, sy_p, tau_p = stress_transformation(sx, sy, tau, theta)
    sigma1, sigma2, max_shear, center = mohrs_circle(sx, sy, tau)
    vm = von_mises(sx, sy, tau)
    tc = tresca(sx, sy, tau)
    print(f"Global stresses (MPa): sx={sx}, sy={sy}, tau={tau}")
    print(f"Rotated ({theta}°): sx'={sx_p:.2f}, sy'={sy_p:.2f}, tau'={tau_p:.2f}")
    print(f"Mohr's circle: sigma1={sigma1:.2f}, sigma2={sigma2:.2f}, max shear={max_shear:.2f}")
    print(f"Von Mises={vm:.2f} MPa, Tresca={tc:.2f} MPa")

    # ---- SDOF damped response ----
    print("\n=== SDOF Damped Response ===")
    sdof = SDOF(m=1.0, c=0.1, k=100.0, x0=0.1, v0=0.0)
    sdof.plot_response()

    # ---- MDOF modal analysis ----
    print("\n=== MDOF Modal Analysis ===")
    M = np.diag([1.0, 2.0])  # masses
    K = np.array([[10.0, -5.0], [-5.0, 10.0]])  # stiffness
    mdof = MDOF(M, K)
    w, w_d, Phi = mdof.modal_analysis()
    print("Natural frequencies (rad/s):", w)
    print("Damped frequencies (rad/s):", w_d)
    mdof.plot_modes()

    # ---- Fatigue example ----
    print("\n=== Fatigue Example ===")
    sigma_f_prime = 500.0  # MPa
    b = -0.12
    N_f = basquin_curve(N_f=1e6, sigma_f_prime=sigma_f_prime, b=b)
    print(f"Estimated fatigue life for sigma_a=200 MPa: {N_f:.0e} cycles")
    N_allow = goodman_lifetime(N=1e6, sigma_a=200.0, sigma_fy=350.0, sigma_sy=250.0)
    print(f"Goodman allowable cycles: {N_allow:.0e}")

    # ---- Paris' law example ----
    print("\n=== Paris' Law Example ===")
    C = 6e-11
    m = 3.0
    K_range = 50.0  # MPa√m
    cycles = paris_law(N=np.arange(1, 1000), C=C, m=m, K_range=K_range)
    print(f"Estimated cycles to failure: {cycles[-1]:.0f}")

    # ---- Beam weight optimization ----
    print("\n=== Beam Weight Optimization ===")
    load = 5000.0  # N
    length = 2.0  # m
    x_opt, weight = optimize_beam(load, length)
    print(f"Optimal width (m): {x_opt[0]:.4f}")
    print(f"Optimal height (m): {x_opt[1]:.4f}")
    print(f"Resulting weight (kg): {weight:.1f}")

    # ---- Jeffcott rotor ----
    print("\n=== Jeffcott Rotor ===")
    rotor = JeffcottRotor(m=2.0, k=1e6, c=0.5)
    print(f"Critical speed (rad/s): {rotor.critical_speed():.1f}")
    print(f"Damped natural frequency (rad/s): {rotor.damped_natural_frequency():.1f}")

    # ---- Contact pressure example ----
    print("\n=== Contact Pressure Example ===")
    load = 10000.0  # N
    area = 0.02  # m^2
    p = contact_pressure(load, area)
    print(f"Contact pressure: {p:.1f} Pa")

    plt.show()
```