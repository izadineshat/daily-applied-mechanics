#!/usr/bin/env python3
""" Mechanical Engineering Computational Toolkit
    Covers: FEA, Stress/Strain Transformations, Vibrations, Fatigue,
            Structural Optimization, Rotordynamics, Contact Mechanics,
            and Failure Theories.
    Dependencies: numpy, scipy, matplotlib
"""

import math
import numpy as np
from scipy import linalg, optimize, integrate
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Finite Element Analysis (1D Truss & 2D/3D Beam)
# -----------------------------------------------------------------------------

def truss_stiffness_global(E: float, A: float, L: float, 
                           node_i: np.ndarray, node_j: np.ndarray,
                           coords: np.ndarray) -> np.ndarray:
    """Assemble 2D truss global stiffness matrix.
    
    Parameters
    ----------
    E : float
        Young's modulus [Pa]
    A : float
        Cross-sectional area [m^2]
    L : float
        Element length [m]
    node_i, node_j : np.ndarray
        Global node indices (0-based)
    coords : np.ndarray (nnodes, 2)
        Nodal x,y coordinates [m]
        
    Returns
    -------
    K : np.ndarray (2*nnodes, 2*nnodes)
        Global stiffness matrix [N/m]
    """
    nnodes = coords.shape[0]
    dx = coords[node_j, 0] - coords[node_i, 0]
    dy = coords[node_j, 1] - coords[node_i, 1]
    c = dx / L
    s = dy / L
    k_local = (E / L) * A * np.array([[c, s, -c, -s],
                                       [s, c, -s, -c],
                                       [-c, -s, c, s],
                                       [-s, -c, s, c]])
    # Transformation to global: dof map [2*i, 2*i+1, 2*j, 2*j+1]
    dofs = np.zeros(2 * nnodes, dtype=int)
    dofs[2 * node_i : 2 * node_i + 2] = [2 * node_i, 2 * node_i + 1]
    dofs[2 * node_j : 2 * node_j + 2] = [2 * node_j, 2 * node_j + 1]
    K = np.zeros((2 * nnodes, 2 * nnodes))
    for gi, local_idx in enumerate(dofs):
        for gj, local_idx2 in enumerate(dofs):
            K[gi, gj] = k_local[gi, gj]
    return K


def beam_element_stiffness(E: float, I: float, A: float, L: float) -> np.ndarray:
    """Euler-Bernoulli 2-node beam element stiffness (6x6).
    
    DOF order: [ux_i, uy_i, theta_i, ux_j, uy_j, theta_j]
    """
    factor = E * I / L**3
    k = factor * np.array([
        [12,  6*L, -12,  6*L],
        [ 6*L, 4*L**2, -6*L,  2*L**2],
        [-12, -6*L,  12, -6*L],
        [ 6*L, 2*L**2, -6*L,  4*L**2],
        [       0,          0,       0,       0],
        [       0,          0,       0,       0]
    ])
    # Axial contribution (often omitted in pure bending, added separately)
    k_axial = E * A / L
    k[0, 0] += k_axial
    k[3, 3] += k_axial
    k[0, 3] -= k_axial
    k[3, 0] -= k_axial
    return k


def assemble_beam_stiffness(E: float, I: float, A: float,
                            nodes: np.ndarray, elements: list) -> np.ndarray:
    """Assemble global beam stiffness matrix.
    
    nodes : (nnodes, 2) x,y coords
    elements : list of (i, j) node indices (0-based)
    """
    nnodes = nodes.shape[0]
    K = np.zeros((3 * nnodes, 3 * nnodes))  # ux, uy, theta per node
    for i, j in elements:
        L = np.hypot(nodes[j, 0] - nodes[i, 0], nodes[j, 1] - nodes[i, 1])
        ke = beam_element_stiffness(E, I, A, L)
        dofs = np.array([3 * i, 3 * i + 1, 3 * i + 2,
                         3 * j, 3 * j + 1, 3 * j + 2])
        # Add to global
        for gi in range(6):
            for gj in range(6):
                K[dofs[gi], dofs[gj]] += ke[gi, gj]
    return K


# -----------------------------------------------------------------------------
# Stress & Strain Transformations
# -----------------------------------------------------------------------------

def transform_stress_2d(sx: float, sy: float, tau_xy: float, theta_deg: float):
    """Transform plane stress state by angle theta (counter-clockwise).
    
    Returns (sx_, sy_, tau_xy_)
    """
    theta = np.deg2rad(theta_deg)
    c = np.cos(theta)
    s = np.sin(theta)
    sx_ = sx * c**2 + sy * s**2 + 2 * tau_xy * s * c
    sy_ = sx * s**2 + sy * c**2 - 2 * tau_xy * s * c
    tau_xy_ = (sy - sx) * s * c + tau_xy * (c**2 - s**2)
    return sx_, sy_, tau_xy_


def mohr_circle_2d(sx: float, sy: float, tau_xy: float):
    """Compute Mohr's circle parameters for plane stress.
    
    Returns (center, radius, sigma1, sigma2, theta_p_deg)
    where sigma1 >= sigma2, theta_p is angle to sigma1 from x-face.
    """
    center = (sx + sy) / 2
    radius = np.hypot((sx - sy) / 2, tau_xy)
    sigma1 = center + radius
    sigma2 = center - radius
    theta_p_rad = 0.5 * np.arctan2(tau_xy, (sx - sy)) if abs(sx - sy) > 1e-12 else np.pi / 4
    theta_p_deg = np.rad2deg(theta_p_rad)
    return center, radius, sigma1, sigma2, theta_p_deg


def von_mises_2d(sx: float, sy: float, tau_xy: float) -> float:
    """Von Mises equivalent stress for plane stress."""
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3 * tau_xy**2)


def tresca_2d(sx: float, sy: float, tau_xy: float) -> float:
    """Tresca (max shear) equivalent stress."""
    sigma1, sigma2 = 0.5 * (sx + sy) + np.hypot((sx - sy) / 2, tau_xy), \
                     0.5 * (sx - sy) - np.hypot((sx - sy) / 2, tau_xy)
    # Actually compute principal properly:
    R = np.hypot((sx - sy) / 2, tau_xy)
    sigma_max = 0.5 * (sx + sy) + R
    sigma_min = 0.5 * (sx + sy) - R
    return sigma_max - sigma_min


# -----------------------------------------------------------------------------
# Mechanical Vibrations
# -----------------------------------------------------------------------------

def sdof_undamped_response(m: float, k: float, F0: float, wp: float, 
                           t_final: float = 10.0, dt: float = 0.01):
    """Undamped SDOF harmonic response: m*x'' + k*x = F0*cos(wp*t)
    
    Returns t, x arrays.
    """
    omega_n = np.sqrt(k / m)
    zeta = 0.0
    # Steady-state amplitude
    X = F0 / k / np.sqrt((1 - (wp / omega_n)**2)**2)
    t = np.arange(0, t_final, dt)
    phi = np.arctan2(0, 1)  # phase 0 for cos force
    x = X * np.cos(wp * t - phi)
    return t, x


def sdof_damped_response(m: float, c: float, k: float, F0: float, wp: float,
                         t_final: float = 10.0, dt: float = 0.01):
    """Damped SDOF response (under/over/critically damped handled by scipy).
    
    m*x'' + c*x' + k*x = F0*cos(wp*t)
    Returns t, x.
    """
    omega_n = np.sqrt(k / m)
    zeta = c / (2 * np.sqrt(m * k))
    # State-space form for solve_ivp
    def ode(t, y):
        x, v = y
        F = F0 * np.cos(wp * t)
        xdot = v
        vdot = (F - c * v - k * x) / m
        return [xdot, vdot]
    
    t_span = (0, t_final)
    y0 = [0.0, 0.0]  # start from rest
    sol = integrate.solve_ivp(ode, t_span, y0, max_step=dt, 
                              t_eval=np.arange(0, t_final, dt))
    return sol.t, sol.y[0]


def modal_analysis_2dof(K: np.ndarray, M: np.ndarray):
    """Modal analysis for 2-DOF system: solve (K - w^2 M) phi = 0.
    
    Returns natural frequencies [rad/s] and mode shapes.
    """
    # scipy.linalg.eigh handles symmetric generalized eigenvalue problem
    eigenvalues, eigenvectors = linalg.eigh(K, M)
    frequencies = np.sqrt(np.abs(eigenvalues))  # rad/s
    # Sort by frequency
    idx = np.argsort(frequencies)
    freq = frequencies[idx]
    phi = eigenvectors[:, idx]
    return freq, phi


# -----------------------------------------------------------------------------
# Fatigue & Fracture Mechanics
# -----------------------------------------------------------------------------

def s_n_curve(log_N_to_fail: np.ndarray, log_S: np.ndarray, S_max: float):
    """Fit simple S-N curve: log10(N) = a - b * log10(S/S_max)
    Returns a, b coefficients.
    """
    A = np.vstack([np.ones_like(log_S), -log_S]).T
    coeff, _, _, _ = np.linalg.lstsq(A, log_N_to_fail, rcond=None)
    a, b = coeff[0], coeff[1]
    return a, b


def goodman_criterion(sigma_a: float, sigma_m: float, Sut: float) -> float:
    """Goodman line: sigma_a/Sut + sigma_m/Sut = 1/n -> safety factor n.
    Assumes Sut = ultimate tensile strength, and mean stress limit also Sut
    (simplified; typically sigma_m/Sut for compressive positive sign convention).
    """
    if Sut <= 0:
        raise ValueError("Sut must be positive")
    n = 1.0 / (sigma_a / Sut + sigma_m / Sut)
    return n


def gerber_criterion(sigma_a: float, sigma_m: float, Sut: float) -> float:
    """Gerber parabola: sigma_a/Sut + (sigma_m/Sut)^2 = 1/n"""
    if Sut <= 0:
        raise ValueError("Sut must be positive")
    n = 1.0 / (sigma_a / Sut + (sigma_m / Sut)**2)
    return n


def paris_law_da_dN(delta_K: float, C: float = 1e-12, m: float = 3.0) -> float:
    """Paris' Law: da/dN = C * (Delta K)^m
    
    Parameters
    ----------
    delta_K : float
        Stress intensity factor range [MPa*m^0.5] or [Pa*m^0.5]
    C, m : float
        Material constants
        
    Returns
    -------
    da_dN : float
        Crack growth per cycle [m/cycle]
    """
    return C * delta_K ** m


def fatigue_life_paris(a0: float, a_c: float, delta_sigma: float, 
                       R: float, geometry_factor: float = 1.0,
                       C: float = 1e-12, m: float = 3.0) -> float:
    """Estimate fatigue cycles to failure using Paris law with constant amplitude.
    
    K = Y * sigma * sqrt(pi * a)
    da/dN = C * (Y * delta_sigma * sqrt(pi * a))^m
    N = integral from a0 to a_c of da / (C * (Y * delta_sigma * sqrt(pi * a))^m)
    
    For m != 1, analytical integral exists. Using simple numerical quadrature here.
    """
    Y = geometry_factor
    a = a0
    N = 0.0
    da = (a_c - a0) / 1000  # sub-steps
    while a < a_c:
        delta_K = Y * delta_sigma * np.sqrt(np.pi * a)
        da_dN = paris_law_da_dN(delta_K, C, m)
        if da_dN <= 0:
            break
        a += da
        N += da / da_dN
    return N


# -----------------------------------------------------------------------------
# Structural Optimization (Beam Weight Minimization)
# -----------------------------------------------------------------------------

def beam_weight_minimization(L: float = 1.0, load: float = 1000.0,
                             E: float = 210e9, rho: float = 7800,
                             sigma_allow: float = 250e6,
                             delta_allow: float = 0.01,
                             method: str = 'SLSQP') -> dict:
    """Minimize weight of a cantilever beam with rectangular cross-section
    (height h, width b) under end load F, fixed at x=0.
    
    Constraints:
    - Max bending stress <= sigma_allow
    - Max deflection <= delta_allow
    
    Variables: h, b (both > 0)
    Weight = rho * h * b * L
    """
    def objective(vars_):
        h, b = vars_
        return rho * h * b * L  # weight [N] (actually mass * g, but we minimize mass)
    
    # Stress constraint: sigma_max = 6*F*L/(h*b^2) for rectangular section, 
    # wait correct: sigma = M*y/I = (F*L)*(h/2)/(b*h^3/12) = 6*F*L/(b*h^2)
    def constraint_stress(vars_):
        h, b = vars_
        sigma = 6 * load * L / (b * h**2)
        return sigma_allow - sigma  # >= 0
    
    # Deflection constraint: delta_max = F*L**3/(3*E*I), I = b*h**3/12
    # delta = 4*F*L**3/(E*b*h**3) >= 0
    def constraint_deflection(vars_):
        h, b = vars_
        delta = 4 * load * L**3 / (E * b * h**3)
        return delta_allow - delta  # >= 0
    
    cons = [
        {'type': 'ineq', 'fun': constraint_stress},
        {'type': 'ineq', 'fun': constraint_deflection},
    ]
    bounds = [(0.001, None), (0.001, None)]  # h, b lower bounds
    
    x0 = [0.05, 0.05]  # initial guess
    res = optimize.minimize(objective, x0, method=method,
                            bounds=bounds, constraints=cons,
                            options={'ftol': 1e-12, 'maxiter': 1000})
    
    h_opt, b_opt = res.x
    weight = rho * h_opt * b_opt * L
    sigma_max = 6 * load * L / (b_opt * h_opt**2)
    delta_max = 4 * load * L**3 / (E * b_opt * h_opt**3)
    
    return {
        'height': h_opt,
        'width': b_opt,
        'weight': weight,
        'max_stress': sigma_max,
        'max_deflection': delta_max,
        'success': res.success,
        'message': res.message
    }


# -----------------------------------------------------------------------------
# Rotordynamics & Contact Mechanics
# -----------------------------------------------------------------------------

def critical_speed(k: float, m: float) -> float:
    """First critical speed (rad/s) for a simple SDOF rotor system."""
    return np.sqrt(k / m)


def hertz_contact_pressure(F: float, R: float, E_mod: float = 210e9,
                           nu: float = 0.3) -> dict:
    """Hertzian contact between sphere and flat.
    
    a = contact radius
    p0 = maximum contact pressure
    delta = approach
    
    E' = E / (1 - nu^2) for flat, combined for two bodies simplified here.
    """
    E_prime = E_mod / (1 - nu**2)
    a = (3 * F * R / (4 * E_prime)) ** (1.0 / 3.0)
    p0 = 3 * F / (2 * np.pi * a**2)
    delta = a**2 / R
    return {'contact_radius': a, 'max_pressure': p0, 'approach': delta}


def failure_theory_von_mises(sx: float, sy: float, tau_xy: float) -> float:
    """Return von Mises equivalent stress."""
    return von_mises_2d(sx, sy, tau_xy)


def failure_theory_tresca(sx: float, sy: float, tau_xy: float) -> float:
    """Return Tresca equivalent stress."""
    return tresca_2d(sx, sy, tau_xy)


# -----------------------------------------------------------------------------
# Main Demo / Execution Block
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 60)
    print("MECHANICAL ENGINEERING TOOLKIT DEMONSTRATION")
    print("=" * 60)
    
    # --- 1. FEA: 2-BAR TRUSS ---
    print("\n[1] Truss Element Global Stiffness Assembly")
    E, A, L = 210e9, 1e-4, 1.0
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.866]])  # equilateral triangle
    K = truss_stiffness_global(E, A, L, 0, 1, coords)
    K += truss_stiffness_global(E, A, L, 1, 2, coords)
    K += truss_stiffness_global(E, A, L, 0, 2, coords)
    print(f"Global stiffness matrix shape: {K.shape}")
    print(f"Sample K[0,0] = {K[0,0]:.3e} N/m")
    
    # --- 2. Stress Transformation ---
    print("\n[2] Stress & Strain Transformation")
    sx, sy, tau = 100e6, 50e6, 30e6  # Pa
    thetas = [0, 30, 45, 60, 90]
    print(f"Original state: sigma_x={sx/1e6:.1f} MPa, sigma_y={sy/1e6:.1f} MPa, tau_xy={tau/1e6:.1f} MPa")
    for th in thetas:
        sx_t, sy_t, tau_t = transform_stress_2d(sx, sy, tau, th)
        vm = von_mises_2d(sx_t, sy_t, tau_t)
        tc = tresca_2d(sx_t, sy_t, tau_t)
        print(f"  theta={th:3d}°: sigma_x'={sx_t/1e6:8.2f} MPa, sigma_y'={sy_t/1e6:8.2f} MPa, "
              f"tau_xy'={tau_t/1e6:6.2f} MPa, von_Mises={vm/1e6:6.2f} MPa, "
              f"Tresca={tc/1e6:6.2f} MPa")
    # Mohr's circle
    c, r, s1, s2, th_p = mohr_circle_2d(sx, sy, tau)
    print(f"  Mohr: center={c/1e6:.2f} MPa, radius={r/1e6:.2f} MPa, "
          f"sigma1={s1/1e6:.2f} MPa, sigma2={s2/1e6:.2f} MPa, theta_p={th_p:.2f}°")
    
    # --- 3. Mechanical Vibrations ---
    print("\n[3] Mechanical Vibrations")
    m, c, k = 10.0, 5.0, 2000.0  # kg, Ns/m, N/m
    F0, wp = 100.0, 20.0  # N, rad/s
    t, x = sdof_damped_response(m, c, k, F0, wp, t_final=5.0)
    print(f"SDOF damped response: t range [{t[0]:.2f}, {t[-1]:.2f}] s, "
          f"first 3 displacements: {x[:3]:.6f} m")
    
    # 2-DOF modal analysis
    K2 = np.array([[2e6, -1e6], [-1e6, 2e6]])
    M2 = np.array([[1000.0, 0.0], [0.0, 1000.0]])
    freq, phi = modal_analysis_2dof(K2, M2)
    print(f"MDOF natural frequencies: {freq:.3f} rad/s ({freq/np.pi:.3f} Hz)")
    print("Mode shapes:\n", np.round(phi, 4))
    
    # --- 4. Fatigue ---
    print("\n[4] Fatigue & Fracture Mechanics")
    # S-N curve fit (toy data)
    log_N = np.array([3.0, 5.0, 7.0, 9.0])  # log10 cycles
    log_S = np.array([1200, 900, 700, 550])  # MPa
    a, b = s_n_curve(log_N, log_S, S_max=1300)
    print(f"S-N fit: log10(N) = {a:.3f} - {b:.3f} * log10(S/S_max)")
    
    # Goodman & Gerber
    sigma_a, sigma_m = 200e6, 100e6  # Pa
    Sut = 500e6
    n_goodman = goodman_criterion(sigma_a, sigma_m, Sut)
    n_gerber = gerber_criterion(sigma_a, sigma_m, Sut)
    print(f"Goodman safety factor n = {n_goodman:.3f}")
    print(f"Gerber  safety factor n = {n_gerber:.3f}")
    
    # Paris law crack growth
    da_dN = paris_law_da_dN(delta_K=50.0, C=1e-12, m=3.0)
    print(f"Paris law da/dN (Delta K=50): {da_dN:.3e} m/cycle")
    
    # Fatigue life estimate
    N_life = fatigue_life_paris(a0=1e-3, a_c=10e-3, delta_sigma=300e6,
                                 R=0.1, geometry_factor=1.0,
                                 C=1e-12, m=3.0)
    print(f"Estimated fatigue cycles to failure: {N_life:.1e}")
    
    # --- 5. Structural Optimization ---
    print("\n[5] Structural Optimization (Beam Weight Minimization)")
    result = beam_weight_minimization(L=2.0, load=5000.0, E=210e9,
                                       rho=7800, sigma_allow=250e6,
                                       delta_allow=0.02)
    print(f"Optimal height: {result['height']:.5f} m")
    print(f"Optimal width:  {result['width']:.5f} m")
    print(f"Minimized weight: {result['weight']:.1f} N (mass ~ {result['weight']/9.81:.3f} kg)")
    print(f"Max stress: {result['max_stress']/1e6:.2f} MPa (allow: {result['max_stress']/1e6:.2f} vs 250)")
    print(f"Max deflection: {result['max_deflection']*1000:.4f} mm (allow: 20 mm)")
    
    # --- 6. Rotordynamics / Contact / Failure ---
    print("\n[6] Rotordynamics, Contact & Failure Theories")
    omega_nat = critical_speed(20000.0, 50.0)
    print(f"Critical speed omega_n = {omega_nat:.2f} rad/s ({omega_nat/2/np.pi:.2f} Hz)")
    
    # Hertz contact
    hc = hertz_contact_pressure(F=5000.0, R=0.05, E_mod=210e9)
    print(f"Hertz contact: a={hc['contact_radius']*1e3:.3f} mm, "
          f"p0={hc['max_pressure']/1e6:.1f} MPa, delta={hc['approach']*1e3:.3f} mm")
    
    # Failure theories comparison
    sx, sy, tau = 150e6, 80e6, 60e6
    vm = failure_theory_von_mises(sx, sy, tau)
    tc = failure_theory_tresca(sx, sy, tau)
    print(f"Failure theories for sigma_x={sx/1e6:.1f}, sigma_y={sy/1e6:.1f}, tau_xy={tau/1e6:.1f} MPa:")
    print(f"  Von Mises: {vm/1e6:.2f} MPa")
    print(f"  Tresca:    {tc/1e6:.2f} MPa")
    
    # Plot SDOF response
    plt.figure(figsize=(8, 3))
    plt.subplot(1, 2, 1)
    plt.plot(t, x, 'b-', linewidth=0.8)
    plt.title('SDOF Damped Response')
    plt.xlabel('Time [s]'); plt.ylabel('Displacement [m]')
    plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.hist([vm/1e6, tc/1e6], bins=5, label=['Von Mises', 'Tresca'], alpha=0.7)
    plt.title('Stress Distribution Comparison')
    plt.xlabel('Equivalent Stress [MPa]')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\nDemo complete.")