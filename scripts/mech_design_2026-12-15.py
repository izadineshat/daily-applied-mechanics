import numpy as np
from scipy.linalg import eigh
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# Material constants (SI units)
# ----------------------------------------------------------------------
E_STEEL = 210e9          # Young's modulus, Pa
NU_STEEL = 0.3           # Poisson's ratio
RHO_STEEL = 7850.0       # Density, kg/m^3

# ----------------------------------------------------------------------
# Stress state and transformations
# ----------------------------------------------------------------------
class StressState:
    """
    Container for plane stress components (sigma_x, sigma_y, tau_xy).
    Provides transformation to rotated coordinate system and failure criteria.
    """
    def __init__(self, sigma_x: float, sigma_y: float, tau_xy: float):
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.tau_xy = tau_xy

    def transform(self, theta: float) -> 'StressState':
        """
        Rotate stress state by angle theta (radians) counter‑clockwise.
        Returns new StressState in rotated coordinates.
        """
        c = np.cos(theta)
        s = np.sin(theta)
        sigma_x_prime = self.sigma_x * c**2 + self.sigma_y * s**2 + 2 * self.tau_xy * s * c
        sigma_y_prime = self.sigma_x * s**2 + self.sigma_y * c**2 - 2 * self.tau_xy * s * c
        tau_xy_prime = (self.sigma_y - self.sigma_x) * s * c + self.tau_xy * (c**2 - s**2)
        return StressState(sigma_x_prime, sigma_y_prime, tau_xy_prime)

    @property
    def principal_stresses(self) -> np.ndarray:
        """
        Compute eigenvalues of the 2x2 stress matrix.
        Returns array [sigma1, sigma2] sorted descending.
        """
        a = self.sigma_x + self.sigma_y
        b = self.sigma_x * self.sigma_y - self.tau_xy**2
        disc = np.sqrt((self.sigma_x - self.sigma_y)**2 + 4 * self.tau_xy**2)
        sigma1 = (a + disc) / 2.0
        sigma2 = (a - disc) / 2.0
        return np.array([sigma1, sigma2])

    def von_mises(self) -> float:
        """Von Mises equivalent stress for plane stress."""
        s1, s2 = self.principal_stresses
        return np.sqrt(s1**2 + s2**2 - s1 * s2)

    def tresca(self) -> float:
        """Tresca equivalent stress (max shear stress * 2)."""
        s1, s2 = self.principal_stresses
        return 2 * np.max(np.abs(s1 - s2))

    def mohr_circle(self):
        """
        Returns center and radius of Mohr's circle.
        Center = (sigma_x + sigma_y)/2, Radius = sqrt(((sigma_x - sigma_y)/2)**2 + tau_xy**2)
        """
        center = 0.5 * (self.sigma_x + self.sigma_y)
        radius = np.sqrt(((self.sigma_x - self.sigma_y) / 2.0)**2 + self.tau_xy**2)
        return center, radius


# ----------------------------------------------------------------------
# Finite Element Elements
# ----------------------------------------------------------------------
class TrussElement:
    """
    2-node truss element stiffness matrix in global coordinates.
    """
    def __init__(self, node_i, node_j, area: float, E: float):
        self.node_i = node_i
        self.node_j = node_j
        self.area = area
        self.E = E
        self.L = np.linalg.norm(node_j - node_i)
        self.cos_theta = (node_j[0] - node_i[0]) / self.L
        self.sin_theta = (node_j[1] - node_i[1]) / self.L

    def stiffness(self) -> np.ndarray:
        """4x4 element stiffness matrix."""
        k = self.E * self.area / self.L
        C = np.array([[self.cos_theta**2, self.cos_theta * self.sin_theta, -self.cos_theta**2, -self.cos_theta * self.sin_theta],
                      [self.cos_theta * self.sin_theta, self.sin_theta**2, -self.cos_theta * self.sin_theta, -self.sin_theta**2],
                      [-self.cos_theta**2, -self.cos_theta * self.sin_theta, self.cos_theta**2, self.cos_theta * self.sin_theta],
                      [-self.cos_theta * self.sin_theta, -self.sin_theta**2, -self.cos_theta * self.sin_theta, self.sin_theta**2]])
        return k * C


class BeamElement:
    """
    2-node Euler-Bernoulli beam element (deflection, rotation) in 2D.
    DOF order: [v_i, theta_i, v_j, theta_j].
    """
    def __init__(self, node_i, node_j, E: float, I: float, L: float):
        self.node_i = node_i
        self.node_j = node_j
        self.E = E
        self.I = I
        self.L = L

    def stiffness(self) -> np.ndarray:
        """4x4 element stiffness matrix."""
        # Pre‑compute constants
        k = self.E * self.I / (4 * self.L**3)
        # Coordinates
        xi = self.node_i
        xj = self.node_j
        # Functions
        def h(x):
            return (xj[0] - x[0]) / self.L
        def dh(x):
            return np.array([1.0, 0.0]) / self.L
        # Assemble
        K = np.zeros((4, 4))
        for i, j in enumerate([xi, xj]):
            for p, q in enumerate([xi, xj]):
                # Shape functions
                N_i_v = h(j) * (1 - h(j))**2
                N_i_t = (j - xj[0]) * (1 - h(j))**2
                N_j_v = h(i) * (1 - h(i))**2
                N_j_t = (xi - xj[0]) * (1 - h(i))**2
                # Derivatives
                dN_i_v = dh(j) * (1 - h(j))**2 - 2 * h(j) * (1 - h(j)) * dh(j)
                dN_i_t = dh(j) * (1 - h(j))**2
                dN_j_v = dh(i) * (1 - h(i))**2
                dN_j_t = dh(i) * (1 - h(i))**2
                # Stiffness contributions
                K[2*i + 0, 2*j + 0] += k * N_i_v * N_j_v
                K[2*i + 0, 2*j + 1] += k * N_i_v * N_j_t
                K[2*i + 1, 2*j + 0] += k * N_i_t * N_j_v
                K[2*i + 1, 2*j + 1] += k * N_i_t * N_j_t
        return K


class PlateElement:
    """
    Simple plate bending stiffness D = E*h^3 / (12*(1-nu^2)).
    Returns D and a basic 4-node plate stiffness (simplified).
    """
    def __init__(self, thickness: float, E: float, nu: float):
        self.D = E * thickness**3 / (12 * (1 - nu**2))

    def stiffness_matrix(self, nodes: np.ndarray) -> np.ndarray:
        """
        Very simplified 4-node square plate stiffness.
        nodes: 4x2 array of node coordinates (x,y).
        Returns 8x8 matrix (deflection DOFs only).
        """
        # Use central difference approximations for demonstration
        # This is a placeholder; real plate FEM is far more involved.
        n_nodes = len(nodes)
        K = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes):
            for j in range(n_nodes):
                # Simple diagonal stiffness based on distance
                dist = np.linalg.norm(nodes[i] - nodes[j])
                if dist > 0:
                    K[i, j] = self.D / dist
        return K


# ----------------------------------------------------------------------
# Vibration Analysis
# ----------------------------------------------------------------------
class VibrationSDOF:
    """
    Single-degree-of-freedom damped system.
    """
    def __init__(self, m: float, k: float, c: float = 0.0):
        self.m = m
        self.k = k
        self.c = c

    @property
    def natural_frequency(self) -> float:
        """Undamped natural frequency (rad/s)."""
        return np.sqrt(self.k / self.m)

    @property
    def damping_ratio(self) -> float:
        """Critical damping ratio."""
        return self.c / (2 * np.sqrt(self.m * self.k))

    def damped_frequency(self) -> float:
        """Damped natural frequency (rad/s)."""
        zeta = self.damping_ratio
        if zeta >= 1:
            return 0.0
        return self.natural_frequency * np.sqrt(1 - zeta**2)

    def response(self, x0: float, v0: float, t: np.ndarray) -> np.ndarray:
        """
        Analytical response for underdamped case.
        Returns displacement at each time step.
        """
        zeta = self.damping_ratio
        omega_d = self.damped_frequency()
        if zeta >= 1:
            # Critically or over‑damped: use exponential formulation (simplified)
            alpha1 = (v0 + zeta * self.natural_frequency * x0) / (self.natural_frequency * (1 - zeta**2) if zeta != 1 else 1)
            alpha2 = x0 - alpha1
            return (alpha1 + alpha2 * np.exp(-self.natural_frequency * (zeta - 1) * t)) * np.exp(-self.natural_frequency * zeta * t)
        else:
            omega_n = self.natural_frequency
            x_t = (x0 * np.cos(omega_d * t) + (v0 + zeta * omega_n * x0) / omega_d * np.sin(omega_d * t)) * np.exp(-zeta * omega_n * t)
            return x_t


class VibrationMDOF:
    """
    Multi-degree-of-freedom vibration analysis.
    Provides modal analysis (eigenvalues) and state‑space simulation.
    """
    def __init__(self, M: np.ndarray, K: np.ndarray, C: np.ndarray = None):
        self.M = M
        self.K = K
        self.C = C if C is not None else np.zeros_like(M)

    def modal_analysis(self):
        """Return natural frequencies (rad/s) and modal matrix."""
        # Solve generalized eigenvalue problem K phi = omega^2 M phi
        w_sq, Phi = eigh(self.K, self.M)
        w = np.sqrt(np.maximum(w_sq, 0))
        return w, Phi

    def state_space(self, x0: np.ndarray, v0: np.ndarray, t: np.ndarray):
        """
        Simulate using state‑space formulation.
        Returns displacement and velocity at each time step.
        """
        n = len(x0)
        A = np.block([
            [np.zeros((n, n)), np.eye(n)],
            [-self.K, -self.C]
        ])
        B = np.block([[np.zeros((n, n)), np.zeros((n, n))],
                      [np.eye(n), np.zeros((n, n))]])
        X = np.zeros((n, len(t)))
        V = np.zeros((n, len(t)))
        X[:, 0] = x0
        V[:, 0] = v0
        dt = t[1] - t[0] if len(t) > 1 else 1.0
        for i in range(1, len(t)):
            X[:, i] = X[:, i-1] + V[:, i-1] * dt
            V[:, i] = V[:, i-1] + (A @ X[:, i-1] + B @ np.zeros(n)) * dt
        return X, V


# ----------------------------------------------------------------------
# Fatigue and Fracture Mechanics
# ----------------------------------------------------------------------
class FatigueLife:
    """
    Basquin's law for high‑cycle fatigue.
    sigma_a = sigma_f' * (2N)^b
    """
    def __init__(self, sigma_f_prime: float, b: float):
        self.sigma_f_prime = sigma_f_prime
        self.b = b

    def cycles_to_failure(self, sigma_a: float) -> float:
        """Return number of cycles to failure for given stress amplitude."""
        if sigma_a <= 0:
            return np.inf
        N = (sigma_a / self.sigma_f_prime) ** (1.0 / self.b)
        return N


class GoodmanDiagram:
    """
    Goodman line: sigma_a = sigma_f * (1 - sigma_m / sigma_ult)
    """
    def __init__(self, sigma_f: float, sigma_ult: float):
        self.sigma_f = sigma_f
        self.sigma_ult = sigma_ult

    def safety_factor(self, sigma_a: float, sigma_m: float) -> float:
        """Safety factor based on Goodman criterion."""
        if sigma_a <= 0 or sigma_m <= 0:
            return np.inf
        sigma_a_goodman = self.sigma_f * (1 - sigma_m / self.sigma_ult)
        return sigma_a / sigma_a_goodman


# ----------------------------------------------------------------------
# Structural Optimization
# ----------------------------------------------------------------------
def beam_weight(b: float, h: float, L: float, rho: float) -> float:
    """Weight of a rectangular beam."""
    return rho * b * h * L


def max_bending_moment(w: float, L: float) -> float:
    """Maximum bending moment for simply supported beam with uniform load w."""
    return w * L**2 / 8.0


def max_stress(b: float, h: float, M: float) -> float:
    """Maximum normal stress (sigma = M / Z, Z = b*h**2/6)."""
    Z = b * h**2 / 6.0
    return M / Z


def beam_design_objective(x, L=1.0, w=100.0, sigma_allow=250e6, rho=RHO_STEEL):
    """
    Objective: minimize weight.
    Variables x = [b, h] (width, height) in meters.
    Constraints: stress <= sigma_allow.
    """
    b, h = x
    if b <= 0 or h <= 0:
        return 1e6  # infeasible
    M = max_bending_moment(w, L)
    sigma = max_stress(b, h, M)
    if sigma > sigma_allow:
        return 1e6  # penalize infeasible
    return beam_weight(b, h, L, rho)


def optimize_beam():
    """Run structural optimization using differential evolution."""
    L = 1.0          # m
    w = 100.0        # N/m
    sigma_allow = 250e6  # Pa
    bounds = [(0.01, 0.5), (0.01, 0.5)]  # b, h limits (m)
    result = differential_evolution(beam_design_objective, bounds,
                                    args=(L, w, sigma_allow, RHO_STEEL),
                                    seed=42, polish=True, disp=False)
    b_opt, h_opt = result.x
    weight_opt = beam_weight(b_opt, h_opt, L, RHO_STEEL)
    sigma_opt = max_stress(b_opt, h_opt, max_bending_moment(w, L))
    print(f"Optimized beam: b={b_opt:.4f} m, h={h_opt:.4f} m")
    print(f"Weight = {weight_opt:.2f} kg, stress = {sigma_opt/1e6:.2f} MPa")
    return b_opt, h_opt


# ----------------------------------------------------------------------
# Rotor Dynamics (whirling shaft)
# ----------------------------------------------------------------------
class RotorDynamics:
    """
    Simple whirling shaft model for a simply supported shaft.
    """
    def __init__(self, E: float, I: float, m: float, L: float):
        self.E = E
        self.I = I
        self.m = m
        self.L = L

    @property
    def first_natural_frequency(self) -> float:
        """First natural frequency (rad/s) for simply supported shaft."""
        return (np.pi**2) * np.sqrt(self.E * self.I / (self.m * self.L**4))


# ----------------------------------------------------------------------
# Contact Mechanics (Hertzian contact between two cylinders)
# ----------------------------------------------------------------------
def hertzian_contact(R1: float, R2: float, P: float) -> float:
    """
    Compute contact pressure (not full contact area) for two cylinders.
    Returns maximum pressure (Pa).
    """
    # Reduced radius
    R = 1.0 / (1.0 / R1 + 1.0 / R2)
    # Contact radius a = sqrt(4*R*P/(pi*E'))
    # For simplicity assume E' = E (steel) and Poisson ratio negligible.
    E_prime = E_STEEL
    a = np.sqrt(4 * R * P / (np.pi * E_prime))
    # Maximum pressure p0 = 2P / (pi*a**2)
    p0 = 2 * P / (np.pi * a**2) if a > 0 else 0.0
    return p0


# ----------------------------------------------------------------------
# Failure Theories (simple wrapper)
# ----------------------------------------------------------------------
class FailureTheories:
    """
    Provides safety factor based on various failure criteria.
    """
    def __init__(self, sigma_ult: float, sigma_y: float):
        self.sigma_ult = sigma_ult
        self.sigma_y = sigma_y

    def von_mises_safety(self, stress_state: StressState) -> float:
        sigma_eq = stress_state.von_mises()
        return self.sigma_y / sigma_eq

    def tresca_safety(self, stress_state: StressState) -> float:
        sigma_tresca = stress_state.tresca()
        return self.sigma_y / sigma_tresca

    def maximum_normal_stress(self, sigma_x: float, sigma_y: float, tau_xy: float) -> float:
        # Simple maximum normal stress (principal stress)
        s1, _ = StressState(sigma_x, sigma_y, tau_xy).principal_stresses
        return self.sigma_y / s1


# ----------------------------------------------------------------------
# Main demonstration
# ----------------------------------------------------------------------
if __name__ == '__main__':
    # ---- Truss example ----
    # Define nodes
    n1 = np.array([0.0, 0.0])
    n2 = np.array([1.0, 0.0])
    n3 = np.array([1.0, 1.0])
    n4 = np.array([0.0, 1.0])

    # Truss members
    member12 = TrussElement(n1, n2, area=0.01, E=E_STEEL)
    member23 = TrussElement(n2, n3, area=0.01, E=E_STEEL)
    member34 = TrussElement(n3, n4, area=0.01, E=E_STEEL)
    member41 = TrussElement(n4, n1, area=0.01, E=E_STEEL)

    # Assemble global stiffness (simplified)
    dof = 8  # 4 nodes * 2 DOF
    Kglobal = np.zeros((dof, dof))
    for elem in [member12, member23, member34, member41]:
        k_elem = elem.stiffness()
        dof_map = [2*elem.node_i[0], 2*elem.node_i[1], 2*elem.node_j[0], 2*elem.node_j[1]]
        for i in range(4):
            for j in range(4):
                Kglobal[dof_map[i], dof_map[j]] += k_elem[i, j]

    # Apply a vertical load at node 2 (node index 1)
    F = np.zeros(dof)
    F[2] = -1000.0  # N (downward)
    # Simple constraint: fix node 1 (DOFs 0,1) and node 4 (DOFs 6,7)
    free_dofs = [2, 3, 4, 5]
    Kff = Kglobal[np.ix_(free_dofs, free_dofs)]
    Ff = F[free_dofs]
    u = np.linalg.solve(Kff, Ff)
    u_full = np.zeros(dof)
    u_full[free_dofs] = u
    print("Truss displacement vector (m):", u_full)

    # ---- Beam example ----
    L_beam = 2.0  # m
    w_load = 5000.0  # N/m
    # Simple simply supported beam
    node_i = np.array([0.0, 0.0])
    node_j = np.array([L_beam, 0.0])
    I_val = 1e-4  # m^4 (rectangular b=0.1, h=0.2 -> I = b*h**3/12)
    beam = BeamElement(node_i, node_j, E=E_STEEL, I=I_val, L=L_beam)
    K_beam = beam.stiffness()
    print("Beam element stiffness matrix shape:", K_beam.shape)

    # ---- Stress transformation example ----
    sigma_state = StressState(sigma_x=120e6, sigma_y=60e6, tau_xy=30e6)  # Pa
    theta_deg = 30
    sigma_rot = sigma_state.transform(np.deg2rad(theta_deg))
    print(f"Rotated stress state (theta={theta_deg}°): sigma_x'={sigma_rot.sigma_x/1e6:.2f} MPa, "
          f"sigma_y'={sigma_rot.sigma_y/1e6:.2f} MPa, tau_xy'={sigma_rot.tau_xy/1e6:.2f} MPa")
    vm = sigma_rot.von_mises()
    tc = sigma_rot.tresca()
    print(f"Von Mises = {vm/1e6:.2f} MPa, Tresca = {tc/1e6:.2f} MPa")
    center, rad = sigma_state.mohr_circle()
    print(f"Mohr's circle: center = {center/1e6:.2f} MPa, radius = {rad/1e6:.2f} MPa")

    # ---- Vibration SDOF example ----
    m_sdof = 10.0  # kg
    k_sdof = 5000.0  # N/m
    c_sdof = 10.0    # Ns/m
    vib_sdof = VibrationSDOF(m_sdof, k_sdof, c_sdof)
    t = np.linspace(0, 2, 200)
    u_sdof = vib_sdof.response(x0=0.01, v0=0.0, t=t)
    plt.figure(figsize=(8, 4))
    plt.plot(t, u_sdof, label='SDOF displacement')
    plt.title('SDOF Damped Response')
    plt.xlabel('Time (s)')
    plt.ylabel('Displacement (m)')
    plt.legend()
    plt.grid(True)

    # ---- MDOF example ----
    M_mdof = np.array([[10., 0.],
                       [0., 15.]])
    K_mdof = np.array([[200., -50.],
                       [-50., 100.]])
    vib_mdof = VibrationMDOF(M_mdof, K_mdof)
    w, Phi = vib_mdof.modal_analysis()
    print("MDOF natural frequencies (rad/s):", w)
    # Simple time integration (placeholder)
    t_mdof = np.array([0.0, 0.1, 0.2])
    x0 = np.array([0.01, 0.0])
    v0 = np.array([0.0, 0.0])
    X, V = vib_mdof.state_space(x0, v0, t_mdof)
    print("MDOF displacement at t=0.2:", X[:, -1])

    # ---- Fatigue example ----
    sigma_f_prime = 500e6   # Pa (fatigue strength)
    b_exponent = -0.12
    fatigue = FatigueLife(sigma_f_prime, b_exponent)
    sigma_a_test = 80e6
    N_f = fatigue.cycles_to_failure(sigma_a_test)
    print(f"Cycles to failure for sigma_a={sigma_a_test/1e6:.2f} MPa: {N_f:.0e}")

    # Goodman diagram safety factor
    sigma_f_goodman = 300e6
    sigma_ult = 450e6
    goodman = GoodmanDiagram(sigma_f_goodman, sigma_ult)
    sigma_a = 80e6
    sigma_m = 60e6
    sf_goodman = goodman.safety_factor(sigma_a, sigma_m)
    print(f"Goodman safety factor (sigma_a={sigma_a/1e6:.2f} MPa, sigma_m={sigma_m/1e6:.2f} MPa): {sf_goodman:.2f}")

    # ---- Structural optimization ----
    optimize_beam()

    # ---- Rotor dynamics example ----
    E_rot = E_STEEL
    I_rot = 1e-6  # m^4 (thin shaft)
    m_rot = 2.0   # kg (mass at midspan)
    L_rot = 1.0   # m
    rotor = RotorDynamics(E_rot, I_rot, m_rot, L_rot)
    print(f"Rotor first natural frequency (rad/s): {rotor.first_natural_frequency:.2f}")
    print(f"First natural frequency (Hz): {rotor.first_natural_frequency/(2*np.pi):.2f}")

    # ---- Contact mechanics example ----
    R1 = 0.05  # m
    R2 = 0.07
    P_load = 5000.0  # N
    p_max = hertzian_contact(R1, R2, P_load)
    print(f"Hertzian maximum contact pressure: {p_max/1e6:.2f} MPa")

    # ---- Failure theories example ----
    failure = FailureTheories(sigma_ult=450e6, sigma_y=250e6)
    sf_vm = failure.von_mises_safety(sigma_state)
    sf_tresca = failure.tresca_safety(sigma_state)
    print(f"Von Mises safety factor: {sf_vm:.2f}")
    print(f"Tresca safety factor: {sf_tresca:.2f}")

    plt.show()
```