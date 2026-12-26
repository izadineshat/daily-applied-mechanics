#!/usr/bin/env python3
"""MECHANICAL ENGINEERING TOOLKIT — Applied Mechanics / Solid Mechanics / Applied Design.

Provides modules for:
- Stress & Strain Transformations (Mohr's circle, Von Mises, Tresca)
- Finite Element Analysis (1D truss, 2D beam stiffness matrices)
- Mechanical Vibrations (SDOF/MDOF damped, state-space)
- Fatigue & Fracture Mechanics (S-N curves, Goodman/Gerber, Paris' Law)
- Structural Optimization (beam cross-section weight minimization)
- Rotordynamics / Failure Theories
"""
import numpy as np
from scipy import linalg, optimize
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# 1. STRESS & STRAIN TRANSFORMATIONS
# -----------------------------------------------------------------------------
def plane_stress_transform(sigma_x, sigma_y, tau_xy, theta_deg):
    """Transform plane stress components to a coordinate system rotated by theta (degrees).
    Returns (sigma_x_local, sigma_y_local, tau_xy_local).
    """
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    sigma_xl = sigma_x * c**2 + sigma_y * s**2 + 2 * tau_xy * c * s
    sigma_yl = sigma_x * s**2 + sigma_y * c**2 - 2 * tau_xy * c * s
    tau_xyl = -(sigma_x - sigma_y) * c * s + tau_xy * (c**2 - s**2)
    return float(sigma_xl), float(sigma_yl), float(tau_xyl)


def mohrs_circle(sigma_x, sigma_y, tau_xy):
    """Compute Mohr's circle center, radius, principal stresses, and max shear stress.
    Returns (center, radius, sigma_1, sigma_3, tau_max).
    """
    center = (sigma_x + sigma_y) / 2.0
    radius = np.sqrt(((sigma_x - sigma_y) / 2.0)**2 + tau_xy**2)
    sigma_1 = center + radius
    sigma_3 = center - radius
    return float(center), float(radius), float(sigma_1), float(sigma_3), float(radius)


def von_mises_stress(sigma_x, sigma_y, sigma_z=0.0, tau_xy=0.0, tau_xz=0.0, tau_yz=0.0):
    """Von Mises equivalent stress for general 3D stress state."""
    return float(np.sqrt(
        sigma_x**2 + sigma_y**2 + sigma_z**2
        - sigma_x*sigma_y - sigma_y*sigma_z - sigma_z*sigma_x
        + 3.0*(tau_xy**2 + tau_xz**2 + tau_yz**2)
    ))


def tresca_max_shear(sigma_x, sigma_y, sigma_z=0.0, tau_xy=0.0, tau_xz=0.0, tau_yz=0.0):
    """Tresca maximum shear stress criterion."""
    sigmas = np.array([sigma_x, sigma_y, sigma_z])
    return float((np.max(sigmas) - np.min(sigmas)) / 2.0)


# -----------------------------------------------------------------------------
# 2. FINITE ELEMENT ANALYSIS (1D Truss & 2D Euler-Bernoulli Beam)
# -----------------------------------------------------------------------------
def truss_stiffness(A, E, L):
    """1D truss element stiffness matrix: k = (A*E/L) * [[1, -1], [-1, 1]]"""
    k = (A * E / L) * np.array([[1, -1], [-1, 1]], dtype=float)
    return k


def beam_stiffness_2d(E, I, L, A=None):
    """2D Euler-Bernoulli beam element stiffness matrix (6x6).
    DOF ordering: [u_x1, u_y1, theta_z1, u_x2, u_y2, theta_z2].
    Includes axial (AE/L) and bending (EI/L^3) deformation.
    """
    if A is None:
        A = 1.0
    # Axial submatrix (DOF 0 and 3)
    k_axial = (E * A / L) * np.array([[1, -1], [-1, 1]], dtype=float)
    # Bending submatrix (DOF 1,2,4,5) — factor EI/L^3
    factor = E * I / L**3
    k_bend = factor * np.array([
        12,     6*L, -12,     6*L,
        6*L,   4*L**2, -6*L,   2*L**2,
       -12,    -6*L,  12,    -6*L,
        6*L,    2*L**2, -6*L,   4*L**2
    ], dtype=float)
    # Assemble 6x6 matrix K
    K = np.zeros((6, 6), dtype=float)
    # Axial terms
    K[0, 0] = k_axial[0, 0]; K[0, 3] = k_axial[0, 1]
    K[3, 0] = k_axial[1, 0]; K[3, 3] = k_axial[1, 1]
    # Bending terms — map indices [1,2,4,5] -> k_bend rows/cols 0..3
    bend_idx = [1, 2, 4, 5]
    for i, row in enumerate(bend_idx):
        for j, col in enumerate(bend_idx):
            K[row, col] = k_bend[i, j]
    return K


# -----------------------------------------------------------------------------
# 3. MECHANICAL VIBRATIONS
# -----------------------------------------------------------------------------
def sdof_damped_response(m, c, k, F0, omega, t_max=10.0, dt=0.001):
    """SDOF damped forced response: m*x'' + c*x' + k*x = F0*cos(omega*t).
    Uses scipy solve_ivp for numerical integration.
    Returns (t, x, xdot).
    """
    def ode(t, y):
        x, v = y
        F = F0 * np.cos(omega * t)
        dxdt = v
        dvdt = (F - c*v - k*x) / m
        return [dxdt, dvdt]

    y0 = [0.0, 0.0]
    t_span = (0, t_max)
    n_steps = max(1, int(t_max / dt))
    t_eval = np.linspace(0, t_max, n_steps + 1)
    sol = solve_ivp(ode, t_span, y0, method='RK45', t_eval=t_eval)
    return sol.t, sol.y[0, :], sol.y[1, :]


def state_space_sdof(m, c, k):
    """Return A, B, C, D state-space matrices for SDOF.
    State vector: [x, xdot]^T. Input: force F. Output: displacement x.
    """
    A = np.array([[0.0, 1.0], [-k/m, -c/m]], dtype=float)
    B = np.array([[0.0], [1.0/m]], dtype=float)
    C = np.array([[1.0, 0.0]], dtype=float)
    D = np.array([[0.0]], dtype=float)
    return A, B, C, D


def mdof_modal_analysis(K, M):
    """Undamped modal analysis: solve generalized eigenvalue problem K phi = lambda M phi.
    Returns natural frequencies omega_n (rad/s) in ascending order and mode shape matrix phis.
    """
    eigenvalues, eigenvectors = linalg.eig(K, M)
    idx = np.argsort(np.real(eigenvalues))
    omega_sq = np.real(eigenvalues[idx])
    omega_n = np.sqrt(np.maximum(omega_sq, 0.0))
    phis = eigenvectors[:, idx]
    return omega_n, phis


# -----------------------------------------------------------------------------
# 4. FATIGUE & FRACTURE MECHANICS
# -----------------------------------------------------------------------------
def s_n_curve(stress_ref, cycles_ref=1000, m_sn=3.0):
    """Basic S-N curve model: stress amplitude = A * cycles^(-1/m).
    Calibrated so that at cycles=cycles_ref, stress=stress_ref.
    Returns a function stress(cycles).
    """
    A = stress_ref * cycles_ref**(1.0 / m_sn)
    return lambda cycles: A * np.power(np.maximum(cycles, 1e-12), -1.0 / m_sn)


def goodman_factor(sigma_a, sigma_m, sigma_ult, sigma_y):
    """Goodman factor of safety N.
    Criterion: sigma_a/N + sigma_m/sigma_y = 1  =>  N = sigma_a / (1 - sigma_m/sigma_y)
    Returns N <= 0 if already violating yield.
    """
    if sigma_m >= sigma_y:
        return 0.0
    N = sigma_a / (1.0 - sigma_m / sigma_y)
    return float(N if N > 0 else 0.0)


def gerber_factor(sigma_a, sigma_m, sigma_ult):
    """Gerber factor of safety N.
    Criterion: sigma_a/N + (sigma_m/sigma_ult)^2 = 1  =>  N = sigma_a / (sigma_ult * (1 - (sigma_m/sigma_ult)^2))
    """
    denom = sigma_ult * (1.0 - (sigma_m / sigma_ult)**2)
    if denom <= 0:
        return 0.0
    N = sigma_a / denom
    return float(N if N > 0 else 0.0)


def paris_cycles(a0, a_final, sigma_max, sigma_min, C, m, Y=1.0):
    """Integrate Paris' Law da/dN = C * (Delta K)^m for constant amplitude.
    Delta K = Y * (sigma_max - sigma_min) * sqrt(pi * a).
    Returns total cycles N to grow from a0 to a_final.
    Uses numerical integration via scipy solve_ivp.
    """
    Delta_sigma = sigma_max - sigma_min
    def da_dN(a):
        return C * (Y * Delta_sigma * np.sqrt(np.pi * a))**m

    def ode_N(a):
        if da_dN(a) == 0:
            return 0.0
        return 1.0 / da_dN(a)

    sol = solve_ivp(ode_N, (a0, a_final), [0.0], method='RK45', t_eval=[a_final])
    if sol.success:
        return float(sol.y[0, -1])
    else:
        raise RuntimeError("Paris integration failed.")


# -----------------------------------------------------------------------------
# 5. STRUCTURAL OPTIMIZATION — Beam Cross-Section Weight Minimization
# -----------------------------------------------------------------------------
def beam_weight_minimization(L, E, sigma_allow, F, w_max, rho=7850.0, g=9.81):
    """Minimize beam cross-section weight for a simply supported beam with central point load.
    Design variables: width b, height h.
    Objective: minimize weight = rho * A * L * g (Newtons).
    Constraints: sigma_max <= sigma_allow, deflection delta <= w_max.
    Uses scipy.optimize.minimize (L-BFGS-B).
    Returns (weight_N, sigma_max, delta, b_opt, h_opt).
    """
    def objective(vars):
        b, h = vars
        if b <= 0 or h <= 0:
            return 1e12
        A_cs = b * h
        I_cs = b * h**3 / 12.0
        M = F * L / 4.0  # central point load, max moment
        sigma = M * (h / 2.0) / I_cs
        delta = F * L**3 / (48.0 * E * I_cs)
        penalty = 0.0
        if sigma > sigma_allow:
            penalty += 1e4 * (sigma / sigma_allow - 1.0)**2
        if delta > w_max:
            penalty += 1e4 * (delta / w_max - 1.0)**2
        return rho * A_cs * g + penalty

    b0, h0 = 0.05, 0.1
    bounds = [(1e-3, None), (1e-3, None)]
    result = optimize.minimize(objective, [b0, h0], bounds=bounds, method='L-BFGS-B', tol=1e-6)
    if result.success:
        b_opt, h_opt = result.x
        A_opt = b_opt * h_opt
        I_opt = b_opt * h_opt**3 / 12.0
        M = F * L / 4.0
        sigma_opt = M * (h_opt / 2.0) / I_opt
        delta_opt = F * L**3 / (48.0 * E * I_opt)
        weight_opt = rho * A_opt * g
        return weight_opt, sigma_opt, delta_opt, b_opt, h_opt
    else:
        raise RuntimeError("Optimization failed: " + result.message)


# -----------------------------------------------------------------------------
# 6. ROTORDYNAMICS / CONTACT MECHANICS / FAILURE THEORIES
# -----------------------------------------------------------------------------
def whirling_speeds(M, K):
    """Compute critical (whirling) speeds for a 2-DOF rotor system.
    M and K are 2x2 mass and stiffness matrices.
    Returns sorted natural frequencies (rad/s) corresponding to forward/backward whirl.
    """
    if M.shape != (2, 2) or K.shape != (2, 2):
        raise ValueError("M and K must be 2x2 matrices.")
    eigenvalues, _ = linalg.eig(K, M)
    omega = np.sqrt(np.real(eigenvalues))
    return np.sort(omega)


def failure_theory_check(sigma_x, sigma_y, tau_xy, theory='von_mises'):
    """Check 2D failure using selected failure theory given plane stress components.
    theories: 'von_mises', 'max_shear' (Tresca), 'max_normal'.
    Returns equivalent stress or max shear value (MPa).
    """
    if theory in ('von_mises', 'distortion_energy'):
        return von_mises_stress(sigma_x, sigma_y, tau_xy=tau_xy)
    elif theory == 'max_shear':
        center = (sigma_x + sigma_y) / 2.0
        radius = np.sqrt(((sigma_x - sigma_y) / 2.0)**2 + tau_xy**2)
        sigma1 = center + radius
        sigma3 = center - radius
        return float((sigma1 - sigma3) / 2.0)
    elif theory == 'max_normal':
        center = (sigma_x + sigma_y) / 2.0
        radius = np.sqrt(((sigma_x - sigma_y) / 2.0)**2 + tau_xy**2)
        sigma1 = center + radius
        return float(sigma1)
    else:
        raise ValueError(f"Unknown failure theory: {theory}")


# -----------------------------------------------------------------------------
# MAIN DEMONSTRATION BLOCK
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore')

    print("=== MECHANICAL ENGINEERING TOOLKIT DEMONSTRATION ===\n")

    # --- 1. Stress & Strain Transformations ---
    print("1. Stress & Strain Transformations")
    sigma_x, sigma_y, tau_xy = 100.0, 50.0, 30.0  # MPa
    theta = 30.0
    sxl, syl, txyl = plane_stress_transform(sigma_x, sigma_y, tau_xy, theta)
    print(f"   Transformed stresses at {theta}°: sigma_x'={sxl:.2f}, sigma_y'={syl:.2f}, tau_xy'={txyl:.2f} MPa")

    center, radius, sigma_1, sigma_3, tau_max = mohrs_circle(sigma_x, sigma_y, tau_xy)
    print(f"   Mohr's circle: center={center:.2f}, radius={radius:.2f}, sigma_1={sigma_1:.2f}, sigma_3={sigma_3:.2f}, tau_max={tau_max:.2f} MPa")

    vm = von_mises_stress(sigma_x, sigma_y, tau_xy=tau_xy)
    print(f"   Von Mises stress: {vm:.2f} MPa")
    tc = tresca_max_shear(sigma_x, sigma_y, tau_xy=tau_xy)
    print(f"   Tresca max shear: {tc:.2f} MPa\n")

    # --- 2. Finite Element Analysis ---
    print("2. Finite Element Analysis")
    A, E, L = 0.001, 210e9, 2.0  # m^2, Pa, m
    k_truss = truss_stiffness(A, E, L)
    print(f"   1D Truss stiffness matrix:\n{k_truss}")

    I_beam = 1e-6  # m^4
    K_beam = beam_stiffness_2d(E, I_beam, L)
    print(f"   2D Beam stiffness matrix (6x6):\n{K_beam}")

    # --- 3. Mechanical Vibrations ---
    print("3. Mechanical Vibrations")
    m, c, k = 10.0, 20.0, 2000.0  # kg, Ns/m, N/m
    F0, omega = 50.0, 20.0  # N, rad/s
    t, x, xdot = sdof_damped_response(m, c, k, F0, omega, t_max=0.5, dt=1e-3)
    plt.figure()
    plt.plot(t, x, label='displacement x(t)', color='blue')
    plt.title('SDOF Damped Forced Response')
    plt.xlabel('time (s)'); plt.ylabel('displacement (m)')
    plt.legend(); plt.grid(True)

    A_ss, B_ss, C_ss, D_ss = state_space_sdof(m, c, k)
    print(f"   State-space A matrix:\n{A_ss}")

    K_mdof = np.array([[12e6, 0], [0, 8e6]])
    M_mdof = np.array([[50.0, 0], [0, 50.0]])
    omega_n, phis = mdof_modal_analysis(K_mdof, M_mdof)
    print(f"   MDOF natural frequencies (rad/s): {omega_n}")
    print(f"   Mode shapes:\n{phis}\n")

    # --- 4. Fatigue & Fracture Mechanics ---
    print("4. Fatigue & Fracture Mechanics")
    s_n = s_n_curve(250.0, cycles_ref=1000, m_sn=3.0)
    stress_at_1e6 = s_n(1e6)
    print(f"   S-N curve: at 1e6 cycles, stress = {stress_at_1e6:.2f} MPa")

    N_goodman = goodman_factor(150.0, 100.0, sigma_ult=600.0, sigma_y=500.0)
    print(f"   Goodman factor of safety N = {N_goodman:.3f}")

    N_gerber = gerber_factor(150.0, 100.0, sigma_ult=600.0)
    print(f"   Gerber factor of safety N = {N_gerber:.3f}")

    a0, a_final = 0.001, 0.01  # m
    C_paris, m_paris = 1e-10, 3.0
    N_paris = paris_cycles(a0, a_final, sigma_max=400.0, sigma_min=100.0, C=C_paris, m=m_paris)
    print(f"   Paris law cycles to grow crack from {a0:.3} to {a_final:.3} m: {N_paris:.0f}\n")

    # --- 5. Structural Optimization ---
    print("5. Structural Optimization")
    L_beam, E_beam = 4.0, 210e9
    F_load, w_allow = 10000.0, 0.01  # N, m
    weight_min, sigma_opt, delta_opt, b_opt, h_opt = beam_weight_minimization(
        L_beam, E_beam, sigma_allow=250e6, F=F_load, w_max=w_allow)
    print(f"   Optimal width b = {b_opt:.4f} m, height h = {h_opt:.4f} m")
    print(f"   Minimum weight = {weight_min:.2f} N, sigma_max = {sigma_opt/1e6:.2f} MPa, delta = {delta_opt:.6f} m\n")

    # --- 6. Failure Theories ---
    print("6. Failure Theories")
    sigma_x, sigma_y, tau_xy = 300.0, 150.0, 100.0  # MPa
    vm = von_mises_stress(sigma_x, sigma_y, tau_xy=tau_xy)
    print(f"   Von Mises equivalent stress: {vm:.2f} MPa")
    tc = tresca_max_shear(sigma_x, sigma_y, tau_xy=tau_xy)
    print(f"   Tresca max shear: {tc:.2f} MPa")
    ft_vm = failure_theory_check(sigma_x, sigma_y, tau_xy, theory='von_mises')
    print(f"   Failure theory (von Mises): {ft_vm:.2f} MPa")
    ft_ts = failure_theory_check(sigma_x, sigma_y, tau_xy, theory='max_shear')
    print(f"   Failure theory (Tresca max shear): {ft_ts:.2f} MPa")
    ft_mn = failure_theory_check(sigma_x, sigma_y, tau_xy, theory='max_normal')
    print(f"   Failure theory (Max normal): {ft_mn:.2f} MPa\n")

    # Campbell diagram speeds example
    M_rotor = np.array([[500, 0], [0, 500]])
    K_rotor = np.array([[2000e6, 0], [0, 8000e6]])
    crit_speeds = whirling_speeds(M_rotor, K_rotor)
    print(f"   Rotor critical speeds (rad/s): {crit_speeds}\n")

    plt.show()
    print("=== Demonstration Complete ===")