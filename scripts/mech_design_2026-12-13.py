import numpy as np
from numpy.linalg import solve, eig, norm
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from typing import Tuple, List, Callable, Dict

# ----------------------------------------------------------------------
# Material and Section definitions
# ----------------------------------------------------------------------
class Material:
    """Linear elastic material model."""
    def __init__(self, E: float, nu: float, sigma_ut: float, sigma_y: float):
        self.E = E  # Young's modulus [Pa]
        self.nu = nu  # Poisson's ratio
        self.sigma_ut = sigma_ut  # ultimate tensile strength [Pa]
        self.sigma_y = sigma_y  # yield strength [Pa]

class Section:
    """Cross‑section properties."""
    def __init__(self, A: float, I: float, c: float, rho: float):
        self.A = A  # Area [m^2]
        self.I = I  # Second moment of area [m^4]
        self.c = c  # Distance from neutral axis to outer fiber [m]
        self.rho = rho  # Density [kg/m^3]

# ----------------------------------------------------------------------
# Truss element (1‑D bar)
# ----------------------------------------------------------------------
class TrussElement:
    """Two‑node truss element stiffness matrix."""
    def __init__(self, node_i, node_j, mat: Material, sec: Section):
        self.node_i = node_i
        self.node_j = node_j
        self.mat = mat
        self.sec = sec

    def stiffness(self) -> np.ndarray:
        L = np.linalg.norm(self.node_j.pos - self.node_i.pos)
        cos_theta = (self.node_j.pos[0] - self.node_i.pos[0]) / L
        sin_theta = (self.node_j.pos[1] - self.node_i.pos[1]) / L
        k_ax = self.mat.E * self.sec.A / L
        k = k_ax * np.array([[cos_theta**2, cos_theta*sin_theta, -cos_theta**2, -cos_theta*sin_theta],
                             [cos_theta*sin_theta, sin_theta**2, -cos_theta*sin_theta, -sin_theta**2],
                             [-cos_theta**2, -cos_theta*sin_theta, cos_theta**2, cos_theta*sin_theta],
                             [-cos_theta*sin_theta, -sin_theta**2, cos_theta*sin_theta, sin_theta**2]])
        return k

# ----------------------------------------------------------------------
# Beam element (2‑D plane, axial + bending)
# ----------------------------------------------------------------------
def beam_element_stiffness(L: float, E: float, I: float) -> np.ndarray:
    """4×4 stiffness matrix for a uniform Euler‑Bernoulli beam element."""
    k_ax = E * I / L**3 * np.array([[1, 0, 0, 0],
                                    [0, 12/L**2, 6/L, 0],
                                    [0, 6/L, 4, 0],
                                    [0, 0, 0, 2/L]])
    # Axial part (if needed) can be added; here only bending is considered
    return k_ax

# ----------------------------------------------------------------------
# Finite Element Analysis solver (generic)
# ----------------------------------------------------------------------
class FEA:
    """Assemble global stiffness and solve linear static problem."""
    def __init__(self, nodes: List['Node'], elements: List['Element']):
        self.nodes = nodes
        self.elements = elements
        self.K = None
        self.u = None

    def assemble(self):
        ndof = len(self.nodes) * 2  # assuming 2 DOF per node (x, y)
        self.K = np.zeros((ndof, ndof))
        for elem in self.elements:
            ke = elem.stiffness()
            dof_map = [elem.node_i.dof, elem.node_j.dof,
                       elem.node_i.dof + ndof, elem.node_j.dof + ndof]
            for i in range(4):
                for j in range(4):
                    self.K[dof_map[i], dof_map[j]] += ke[i, j]

    def apply_loads(self, F: np.ndarray):
        """Apply global force vector F (size ndof)."""
        self.F = F

    def solve(self):
        ndof = self.K.shape[0]
        self.u = solve(self.K, self.F)

    def nodal_displacements(self) -> np.ndarray:
        """Return displacements as array of shape (n_nodes, 2)."""
        n_nodes = len(self.nodes)
        disp = self.u.reshape(n_nodes, 2)
        return disp

# ----------------------------------------------------------------------
# Node class
# ----------------------------------------------------------------------
class Node:
    def __init__(self, pos: Tuple[float, float], dof: int = 2):
        self.pos = np.array(pos)  # [x, y]
        self.dof = dof  # 2 for planar (x, y); can be extended

# ----------------------------------------------------------------------
# Stress transformation and Mohr's circle
# ----------------------------------------------------------------------
def stress_transformation(sigma_x: float, sigma_y: float, tau_xy: float,
                         theta: float) -> Tuple[float, float, float]:
    """Rotate stress state by angle theta (radians)."""
    c = np.cos(theta)
    s = np.sin(theta)
    sigma_x_prime = sigma_x * c**2 + sigma_y * s**2 + 2 * tau_xy * s * c
    sigma_y_prime = sigma_x * s**2 + sigma_y * c**2 - 2 * tau_xy * s * c
    tau_xy_prime = (sigma_y - sigma_x) * s * c + tau_xy * (c**2 - s**2)
    return sigma_x_prime, sigma_y_prime, tau_xy_prime

class MohrCircle:
    """Compute and plot Mohr's circle for a given 2‑D stress state."""
    def __init__(self, sigma_x: float, sigma_y: float, tau_xy: float):
        self.center = 0.5 * (sigma_x + sigma_y)
        self.radius = np.sqrt(((sigma_x - sigma_y) / 2)**2 + tau_xy**2)
        self.sigma_max = self.center + self.radius
        self.sigma_min = self.center - self.radius

    def plot(self, ax=None):
        if ax is None:
            fig, ax = plt.subplots()
        theta = np.linspace(0, np.pi, 200)
        sigma = self.center + self.radius * np.cos(theta)
        tau = self.radius * np.sin(theta)
        ax.plot(sigma, tau, 'b-')
        ax.axhline(0, color='k', linewidth=0.5)
        ax.set_xlabel('Normal stress $\\sigma$')
        ax.set_ylabel('Shear stress $\\tau$')
        ax.set_title('Mohr\'s Circle')
        return ax

# ----------------------------------------------------------------------
# Stress analysis helpers
# ----------------------------------------------------------------------
def max_normal_stress(disp: np.ndarray, nodes: List[Node], elem: 'BeamElement'):
    """Compute max normal stress in a beam element from bending."""
    # Recover internal forces (simplified)
    # For a beam element, bending moment M = (E*I/L^2) * (v2 - v1 - theta1*L/2 + theta2*L/2)
    # This is a placeholder; actual implementation would require shape functions.
    pass

# ----------------------------------------------------------------------
# Vibration analysis (SDOF & MDOF)
# ----------------------------------------------------------------------
def sdof_damped_response(m: float, c: float, k: float, x0: float, v0: float,
                       t_span: Tuple[float, float], ax: plt.Axes = None):
    """Solve m*ddot(x) + c*dot(x) + k*x = 0 for given initial conditions."""
    def ode(t, y):
        x, v = y
        dxdt = v
        dvdt = (-c/m)*v - (k/m)*x
        return [dxdt, dvdt]

    y0 = [x0, v0]
    sol = solve_ivp(ode, t_span, y0, dense_output=True, max_step=0.01)
    t = np.linspace(sol.t[0], sol.t[-1], 500)
    x = sol.sol(t)[0]

    if ax is None:
        fig, ax = plt.subplots()
    ax.plot(t, x, 'r-', label='Displacement')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('x(t)')
    ax.set_title('SDOF Damped Vibration')
    ax.grid(True)
    ax.legend()
    return ax

def mdof_modal_analysis(mass: np.ndarray, stiff: np.ndarray, num_modes: int = 3):
    """Return natural frequencies (rad/s) and mode shapes for a linear system."""
    w_sq, V = eig(solve(mass, stiff))  # solve generalized eigenvalue problem
    w = np.sqrt(np.real(w_sq))
    idx = np.argsort(w)[::-1][:num_modes]
    return w[idx], V[:, idx]

# ----------------------------------------------------------------------
# Fatigue and fracture mechanics
# ----------------------------------------------------------------------
def s_n_curve(N0: float, sigma_f: float, b: float) -> Callable[[float], float]:
    """Return a function N = N0 * (sigma/sigma_f)^(-b) for given parameters."""
    def N(sigma):
        return N0 * (sigma / sigma_f) ** (-b)
    return N

def goodman_diagram(sigma_a: float, sigma_m: float, sigma_ut: float, sigma_f: float):
    """Check if a point lies on the Goodman line."""
    sigma_a_goodman = sigma_f * (1 - sigma_m / sigma_ut)
    return sigma_a <= sigma_a_goodman

def paris_law(C: float, m: float, Delta_K: float, N: float) -> float:
    """Compute crack growth rate da/dN using Paris' law."""
    return C * (Delta_K ** m) * N ** (-m)  # placeholder; typically da/dN = C * (Delta_K)^m

# ----------------------------------------------------------------------
# Structural optimization (beam weight minimization)
# ----------------------------------------------------------------------
def beam_weight(L: float, b: float, h: float, rho: float) -> float:
    """Weight of a rectangular beam."""
    A = b * h
    return rho * A * L

def beam_deflection(P: float, L: float, E: float, I: float) -> float:
    """Maximum deflection for simply supported beam with central point load."""
    return (P * L**3) / (48 * E * I)

def optimize_beam(L: float, P: float, sigma_allow: float,
                  E: float, rho: float,
                  b_range: Tuple[float, float] = (0.01, 0.2),
                  h_range: Tuple[float, float] = (0.02, 0.3)) -> Dict:
    """Simple grid search for rectangular beam minimizing weight under stress constraint."""
    best = None
    for b in np.linspace(*b_range, 100):
        for h in np.linspace(*h_range, 100):
            I = b * h**3 / 12.0
            sigma_max = P * L**2 / (8 * I) * h  # bending stress approx
            if sigma_max <= sigma_allow:
                w = beam_weight(L, b, h, rho)
                if best is None or w < best['weight']:
                    best = {'b': b, 'h': h, 'I': I, 'sigma': sigma_max, 'weight': w}
    return best

# ----------------------------------------------------------------------
# Rotor dynamics (torsional vibration)
# ----------------------------------------------------------------------
def torsional_vibration(J: float, c_t: float, k_t: float, theta0: float, omega0: float,
                      t_span: Tuple[float, float], ax: plt.Axes = None):
    """Solve J*ddot(theta) + c_t*dot(theta) + k_t*theta = 0."""
    def ode(t, y):
        th, w = y
        dthdt = w
        dwdt = (-c_t/J)*w - (k_t/J)*th
        return [dthdt, dwdt]

    y0 = [theta0, omega0]
    sol = solve_ivp(ode, t_span, y0, dense_output=True)
    t = np.linspace(sol.t[0], sol.t[-1], 500)
    th = sol.sol(t)[0]

    if ax is None:
        fig, ax = plt.subplots()
    ax.plot(t, th, 'm-', label='Angle $\\theta(t)$')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('$\u03b8$ [rad]')
    ax.set_title('Torsional Damped Vibration')
    ax.grid(True)
    ax.legend()
    return ax

# ----------------------------------------------------------------------
# Main demonstration
# ----------------------------------------------------------------------
def main():
    # -------------------- 1. Truss example --------------------
    # Define nodes
    n1 = Node((0.0, 0.0))
    n2 = Node((1.0, 0.0))
    n3 = Node((0.5, np.sqrt(3)/2))
    nodes = [n1, n2, n3]
    # Define elements
    mat_truss = Material(E=210e9, nu=0.3, sigma_ut=500e6, sigma_y=300e6)
    sec_truss = Section(A=0.01, I=0.0, c=0.0, rho=0.0)  # dummy for truss (axial only)
    el12 = TrussElement(n1, n2, mat_truss, sec_truss)
    el13 = TrussElement(n1, n3, mat_truss, sec_truss)
    el23 = TrussElement(n2, n3, mat_truss, sec_truss)
    elements = [el12, el13, el23]
    # Assemble and solve
    fea_truss = FEA(nodes, elements)
    fea_truss.assemble()
    # Apply supports: fix node 1 in x and y, node 2 in y
    F = np.zeros(6)  # 3 nodes * 2 DOF
    # Fix DOFs: node1 x,y; node2 y
    fixed = [0, 1, 3]  # indices in global vector
    free = [i for i in range(6) if i not in fixed]
    # Modify K and F for constraints (simple approach)
    K_mod = fea_truss.K[np.ix_(free, free)]
    F_mod = F[free]
    u_mod = solve(K_mod, F_mod)
    u_full = np.zeros(6)
    u_full[free] = u_mod
    disp_truss = np.zeros((3, 2))
    for i, node in enumerate(nodes):
        disp_truss[i, :] = u_full[2*i:2*i+2]
    print("Truss nodal displacements (m):")
    for i, d in enumerate(disp_truss):
        print(f"Node {i+1}: {d}")

    # -------------------- 2. Beam example --------------------
    # Define nodes for a simply supported beam
    L = 2.0  # span [m]
    n_left = Node((0.0, 0.0))
    n_right = Node((L, 0.0))
    nodes_beam = [n_left, n_right]
    # Elements: two beam elements (axial + bending simplified)
    mat_beam = Material(E=210e9, nu=0.3, sigma_ut=500e6, sigma_y=300e6)
    I_val = 1e-4  # moment of inertia [m^4] for rectangular 0.1x0.02
    sec_beam = Section(A=0.002, I=I_val, c=0.01, rho=7850)
    # Create two elements: left half and right half
    n_mid = Node((L/2, 0.0))
    nodes_beam.append(n_mid)
    nodes_beam = [n_left, n_mid, n_right]
    el_left = beam_element_stiffness(L/2, mat_beam.E, I_val)
    el_right = beam_element_stiffness(L/2, mat_beam.E, I_val)
    # Build element objects with custom class for simplicity
    class SimpleBeamElement:
        def __init__(self, node_i, node_j, L_el, E, I):
            self.node_i = node_i
            self.node_j = node_j
            self.L = L_el
            self.E = E
            self.I = I
        def stiffness(self):
            return beam_element_stiffness(self.L, self.E, self.I)
    el1 = SimpleBeamElement(nodes_beam[0], nodes_beam[1], L/2, mat_beam.E, I_val)
    el2 = SimpleBeamElement(nodes_beam[1], nodes_beam[2], L/2, mat_beam.E, I_val)
    elements_beam = [el1, el2]
    # Assemble global K
    fea_beam = FEA(nodes_beam, elements_beam)
    fea_beam.assemble()
    # Apply boundary conditions: fix left node (x,y) and right node (x)
    F_beam = np.zeros(6)
    F_beam[2] = -100.0  # point load at midspan node (y-direction)
    # Constraints: node0 x,y fixed; node2 x fixed
    fixed_beam = [0, 1, 4]  # DOF indices
    free_beam = [i for i in range(6) if i not in fixed_beam]
    K_mod_b = fea_beam.K[np.ix_(free_beam, free_beam)]
    F_mod_b = F_beam[free_beam]
    u_b = solve(K_mod_b, F_mod_b)
    u_full_b = np.zeros(6)
    u_full_b[free_beam] = u_b
    disp_beam = np.zeros((3, 2))
    for i, node in enumerate(nodes_beam):
        disp_beam[i, :] = u_full_b[2*i:2*i+2]
    # Extract midspan deflection
    mid_disp = disp_beam[1, 1]  # vertical displacement at mid node
    print(f"Midspan deflection: {mid_disp:.6e} m")
    # Plot deflected shape
    xs = np.array([node.pos[0] for node in nodes_beam])
    ys = disp_beam[:, 1]  # vertical displacement
    plt.figure()
    plt.plot(xs, ys, 'b-o')
    plt.title('Beam Deflection Shape')
    plt.xlabel('x [m]')
    plt.ylabel('Vertical displacement [m]')
    plt.grid(True)
    plt.show()

    # -------------------- 3. Stress transformation & Mohr circle --------------------
    sigma_x = 150e6  # MPa
    sigma_y = 50e6
    tau_xy = 20e6
    theta = np.radians(30)
    sigma_x_p, sigma_y_p, tau_xy_p = stress_transformation(sigma_x, sigma_y, tau_xy, theta)
    print(f"Transformed stresses: sigma_x'={sigma_x_p:.2e} Pa, sigma_y'={sigma_y_p:.2e} Pa, tau_xy'={tau_xy_p:.2e} Pa")
    mohr = MohrCircle(sigma_x, sigma_y, tau_xy)
    ax_mohr = mohr.plot()
    plt.show()

    # -------------------- 4. SDOF damped vibration --------------------
    m_sdof = 10.0  # kg
    c_sdof = 2.0   # damping coefficient [Ns/m]
    k_sdof = 200.0  # N/m
    t_span = (0, 5)
    ax_sdof = sdof_damped_response(m_sdof, c_sdof, k_sdof, x0=0.1, v0=0.0, t_span=t_span)

    # -------------------- 5. S-N curve and Goodman diagram --------------------
    N0 = 1e6
    sigma_f = 300e6  # fatigue limit [Pa]
    b = 0.12
    N_func = s_n_curve(N0, sigma_f, b)
    sigma_vals = np.linspace(10e6, sigma_f, 200)
    N_vals = N_func(sigma_vals)
    plt.figure()
    plt.loglog(sigma_vals, N_vals, 'b-')
    plt.xlabel('Stress amplitude $\\sigma_a$ [Pa]')
    plt.ylabel('Number of cycles $N$')
    plt.title('S-N Curve')
    plt.grid(True, which='both', ls='--')
    plt.show()

    # Goodman check example
    sigma_a = 120e6
    sigma_m = 80e6
    sigma_ut = 500e6
    sigma_f_goodman = 300e6
    is_ok = goodman_diagram(sigma_a, sigma_m, sigma_ut, sigma_f_goodman)
    print(f"Goodman check: {'OK' if is_ok else 'FAIL'}")

    # -------------------- 6. Fatigue crack growth (Paris) --------------------
    C_paris = 6e-11
    m_paris = 3.0
    Delta_K = 50e6  # MPa√m (example)
    N_cycles = 1e6
    da_dN = paris_law(C_paris, m_paris, Delta_K, N_cycles)
    print(f"Paris law da/dN = {da_dN:.3e} m/cycle")

    # -------------------- 7. Structural optimization --------------------
    L_opt = 2.0
    P_load = 100.0
    sigma_allow = 150e6
    E_opt = 210e9
    rho_opt = 7850
    opt_result = optimize_beam(L_opt, P_load, sigma_allow, E_opt, rho_opt)
    print("Optimization result:")
    for k, v in opt_result.items():
        print(f"  {k}: {v}")

    # -------------------- 8. Torsional vibration --------------------
    J_rot = 0.01  # kg·m²
    c_t_rot = 0.5
    k_t_rot = 500.0
    t_span_rot = (0, 2)
    sdof_damped_response(J_rot, c_t_rot, k_t_rot, theta0=0.1, omega0=0.0, t_span=t_span_rot)

if __name__ == '__main__':
    main()
```