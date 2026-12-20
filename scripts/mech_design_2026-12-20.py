import numpy as np
from scipy import linalg, optimize
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Finite Element Analysis (1D Truss & 2D/3D Beam Euler-Bernoulli)
# -----------------------------------------------------------------------------

class TrussElement:
    """1D truss element for axial stiffness and nodal response."""
    def __init__(self, E: float, A: float, L: float):
        self.E = E
        self.A = A
        self.L = L
        self.k = np.array([[self.E * self.A / self.L, -self.E * self.A / self.L],
                           [-self.E * self.A / self.L,  self.E * self.A / self.L]])


class BeamElement:
    """Euler-Bernoulli beam element 4x4 local stiffness matrix (w, theta DOFs per node)."""
    @staticmethod
    def stiffness(E: float, I: float, L: float) -> np.ndarray:
        k = (E * I / L**3) * np.array([
            [12, 6*L, -12,  6*L],
            [6*L, 4*L**2, -6*L, 2*L**2],
            [-12, -6*L,  12, -6*L],
            [6*L, 2*L**2, -6*L, 4*L**2]
        ])
        return k


# -----------------------------------------------------------------------------
# Stress & Strain Transformations, Mohr's Circle, Failure Theories
# -----------------------------------------------------------------------------

def transform_stresses(sigma_x: float, sigma_y: float, tau_xy: float, theta: float) -> dict:
    """Transform plane stress state to an orientation theta (degrees)."""
    theta_rad = np.deg2rad(theta)
    c = np.cos(theta_rad)
    s = np.sin(theta_rad)
    sigma_x_t = sigma_x * c**2 + sigma_y * s**2 + 2 * tau_xy * c * s
    sigma_y_t = sigma_x * s**2 + sigma_y * c**2 - 2 * tau_xy * c * s
    tau_xy_t = -(sigma_x - sigma_y) * c * s + tau_xy * (c**2 - s**2)
    return {"sigma_x": sigma_x_t, "sigma_y": sigma_y_t, "tau_xy": tau_xy_t}


def mohr_circle_data(sigma_x: float, sigma_y: float, tau_xy: float) -> dict:
    """Return Mohr's circle center and radius for plane stress coordinates."""
    center = (sigma_x + sigma_y) / 2.0
    radius = np.sqrt(((sigma_x - sigma_y) / 2.0)**2 + tau_xy**2)
    return {"center": center, "radius": radius}


def _principal_stresses(sigma_x: float, sigma_y: float, tau_xy: float) -> tuple:
    """Compute eigenvalues (principal stresses) for plane stress state."""
    avg = (sigma_x + sigma_y) / 2.0
    diff = (sigma_x - sigma_y) / 2.0
    r = np.sqrt(diff**2 + tau_xy**2)
    return avg + r, avg - r


def failure_criteria_2d(sigma_x: float, sigma_y: float, tau_xy: float) -> dict:
    """Von Mises, Tresca, and Max-Normal stress criteria for plane stress."""
    sigma1, sigma2 = _principal_stresses(sigma_x, sigma_y, tau_xy)
    von_mises = np.sqrt(sigma_x**2 - sigma_x*sigma_y + sigma_y**2 + 3*tau_xy**2)
    tresca = sigma1 - sigma2
    max_normal = max(abs(sigma1), abs(sigma2))
    return {
        "von_mises": von_mises,
        "tresca": tresca,
        "principal_1": sigma1,
        "principal_2": sigma2,
        "max_normal": max_normal
    }


# -----------------------------------------------------------------------------
# Mechanical Vibrations (SDOF/MDOF, State-Space)
# -----------------------------------------------------------------------------

def sdof_response(m: float, c: float, k: float, F0: float, omega_force: float,
                  t_max: float = 10.0, dt: float = 0.01) -> dict:
    """Harmonic damped SDOF response: m*x'' + c*x' + k*x = F0*sin(omega*t).
    Returns time history and steady-state amplitude."""
    t = np.arange(0, t_max, dt)
    wn = np.sqrt(k / m)
    zeta = c / (2.0 * np.sqrt(m * k))
    r = omega_force / wn
    # Magnification factor
    D = 1.0 / np.sqrt((1.0 - r**2)**2 + (2.0*zeta*r)**2)
    X_amp = (F0 / k) * D
    phi = np.arctan2(2.0*zeta*r, 1.0 - r**2)
    x = X_amp * np.sin(omega_force * t - phi)
    return {"time": t, "displacement": x, "steady_amp": X_amp, "omega_n": wn, "zeta": zeta}


def mdof_modal_analysis(K: np.ndarray, M: np.ndarray) -> dict:
    """Undamped modal analysis: solve (K - w^2 M) phi = 0.
    Returns natural frequencies in Hz and mode shapes."""
    eigvals, eigvecs = linalg.eigh(K, M)
    natural_freqs = np.sqrt(np.abs(eigvals)) / (2.0 * np.pi)
    # Sort by frequency
    idx = np.argsort(natural_freqs)
    return {
        "natural_frequencies_Hz": natural_freqs[idx],
        "mode_shapes": eigvecs[:, idx]
    }


def state_space(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray) -> dict:
    """Return state-space system description (A, B, C, D matrices)."""
    return {"A": A, "B": B, "C": C, "D": D}


# -----------------------------------------------------------------------------
# Fatigue & Fracture Mechanics (S-N, Goodman/Gerber, Paris' Law)
# -----------------------------------------------------------------------------

def s_n_curve(stress_amp: float, sigma_f_prime: float, b: float) -> float:
    """Basquin's law: sigma_a = sigma_f_prime * N^b.
    Returns cycles to failure N given stress amplitude."""
    if stress_amp <= 0 or sigma_f_prime <= 0 or b == 0:
        return float('inf')
    N = (stress_amp / sigma_f_prime) ** (1.0 / b)
    return float(N)


def goodman_check(sigma_a: float, sigma_m: float, sigma_ut: float, sigma_y: float) -> dict:
    """Goodman failure criterion: sigma_a/sigma_e + sigma_m/sigma_ut <= 1.
    sigma_e approximated as 0.5*sigma_ut for steels."""
    sigma_e = 0.5 * sigma_ut
    ratio = sigma_a / sigma_e + sigma_m / sigma_ut
    return {"safe": ratio <= 1.0, "ratio": ratio, "sigma_e": sigma_e}


def gerber_check(sigma_a: float, sigma_m: float, sigma_ut: float, sigma_y: float) -> dict:
    """Gerber failure criterion (parabolic): sigma_a/sigma_e + (sigma_m/sigma_ut)^2 <= 1."""
    sigma_e = 0.5 * sigma_ut
    ratio = sigma_a / sigma_e + (sigma_m / sigma_ut) ** 2
    return {"safe": ratio <= 1.0, "ratio": ratio, "sigma_e": sigma_e}


def paris_law_cycles(a0: float, ac: float, C: float, m: float, delta_K_factor: float) -> float:
    """Integrate Paris' law da/dN = C * (delta_K * sqrt(a))^m.
    delta_K_factor: Y*Delta_sigma*sqrt(pi) such that Delta K = delta_K_factor * sqrt(a).
    Returns total cycles for crack growth from a0 to ac."""
    if C <= 0 or m < 0:
        return float('inf')
    if m == 2.0:
        N = np.log(ac / a0) / (C * delta_K_factor**2)
    else:
        N = (2.0 / (C * delta_K_factor**m * (2.0 - m))) * (ac**((2.0 - m) / 2.0) - a0**((2.0 - m) / 2.0))
    return float(max(N, 0.0))


# -----------------------------------------------------------------------------
# Structural Optimization (Beam Cross-Section Weight Minimization)
# -----------------------------------------------------------------------------

def beam_weight_minimization(L: float, E: float, F: float, allowable_deflection: float = None,
                             I_min: float = 1e-8, I_max: float = 1e-2) -> dict:
    """Minimize beam moment of inertia (weight proxy) for simply supported beam with
    central point load F, subject to deflection constraint.
    Weight proportional to I for constant area material."""
    if allowable_deflection is None:
        allowable_deflection = L / 250.0  # typical code limit

    def objective(I):
        return I

    def constraint(I):
        delta = F * L**3 / (48.0 * E * I)
        return allowable_deflection - delta

    cons = {"type": "ineq", "fun": constraint}
    bounds = (I_min, I_max)
    res = optimize.minimize(objective, x0=(I_min + I_max) / 2.0, bounds=bounds, constraints=cons)
    I_opt = res.x[0]
    delta_opt = F * L**3 / (48.0 * E * I_opt)
    return {
        "optimal_I": I_opt,
        "max_deflection": delta_opt,
        "weight_proportional": I_opt,
        "optimization_success": res.success,
        "message": res.message
    }


# -----------------------------------------------------------------------------
# Rotordynamics (Simple Jeffcott Rotor)
# -----------------------------------------------------------------------------

def jeffcott_rotor(m: float, k: float, c: float, omega: float, omega_n: float = None) -> dict:
    """Simple Jeffcott rotor whirl response at angular speed omega.
    Returns whirl ratio and amplitude magnification."""
    if omega_n is None:
        omega_n = np.sqrt(k / m)
    r = omega / omega_n
    zeta = c / (2.0 * m * omega_n)
    denom = np.sqrt((1.0 - r**2)**2 + (2.0*zeta*r)**2)
    amplitude_ratio = 1.0 / denom if denom > 0 else float('inf')
    return {"whirl_ratio": r, "damping_ratio": zeta, "amplitude_ratio": amplitude_ratio}


# -----------------------------------------------------------------------------
# Contact Mechanics (Hertz Contact Simplified for Sphere-Sphere)
# -----------------------------------------------------------------------------

def hertz_contact(R1: float, R2: float, E1: float, E2: float, F: float,
                  nu1: float = 0.3, nu2: float = 0.3) -> dict:
    """Hertzian contact for two spherical bodies.
    Returns contact radius, approach, and maximum contact pressure."""
    # Equivalent radius
    R_eq = 1.0 / (1.0 / R1 + 1.0 / R2) if (R1 > 0 and R2 > 0) else float('inf')
    # Equivalent elastic modulus
    E_eq = ((1.0 - nu1**2) / E1 + (1.0 - nu2**2) / E2) ** -1.0
    # Contact radius (sphere-sphere)
    a = (3.0 * F * R_eq / (4.0 * E_eq)) ** (1.0 / 3.0)
    # Approach (approximate)
    delta = a**2 / R_eq if R_eq > 0 else 0.0
    # Maximum contact pressure
    p0 = 3.0 * F / (np.pi * a**2) if a > 0 else 0.0
    return {"contact_radius": a, "approach": delta, "max_pressure": p0,
            "equivalent_radius": R_eq, "equivalent_modulus": E_eq}


# -----------------------------------------------------------------------------
# Main Execution Block
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Mechanical Engineering Toolkit Demo ===\n")

    # 1. Beam element stiffness matrix
    print("1. Beam Element Stiffness Matrix (Euler-Bernoulli)")
    K = BeamElement.stiffness(E=210e9, I=1e-6, L=2.0)
    print(f"   4x4 Stiffness Matrix shape: {K.shape}\n")

    # 2. Stress transformation & failure criteria
    print("2. Stress Transformation & Failure Criteria")
    sigma = transform_stresses(sigma_x=100e6, sigma_y=50e6, tau_xy=30e6, theta=30)
    print(f"   Transformed stresses @ 30°: {sigma}")
    fc = failure_criteria_2d(sigma_x=100e6, sigma_y=50e6, tau_xy=30e6)
    print(f"   Failure Criteria: Von Mises={fc['von_mises']:.1f} Pa, "
          f"Tresca={fc['tresca']:.1f} Pa, Max Normal={fc['max_normal']:.1f} Pa\n")

    # 3. MDOF modal analysis
    print("3. MDOF Modal Analysis")
    n = 4
    K_mat = np.array([[12, -6, -6, 0],
                      [-6, 12, 0, -6],
                      [-6, 0, 12, -6],
                      [0, -6, -6, 12]], dtype=float)
    M_mat = np.eye(n) * 2.0
    modal = mdof_modal_analysis(K_mat, M_mat)
    print(f"   Natural frequencies: {modal['natural_frequencies_Hz']:.2f} Hz\n")

    # 4. SDOF harmonic response
    print("4. SDOF Damped Harmonic Response")
    resp = sdof_response(m=2.0, c=0.5, k=200.0, F0=10.0, omega_force=5.0, t_max=5.0)
    print(f"   Steady-state amplitude: {resp['steady_amp']:.4f} m, "
          f"omega_n={resp['omega_n']:.1f} rad/s, zeta={resp['zeta']:.3f}\n")

    # 5. Fatigue & Fracture
    print("5. Fatigue & Fracture Mechanics")
    N = s_n_curve(stress_amp=250e6, sigma_f_prime=1000e6, b=-0.12)
    print(f"   S-N life (Basquin): N = {N:.0f} cycles")
    gc = goodman_check(sigma_a=150e6, sigma_m=100e6, sigma_ut=600e6, sigma_y=500e6)
    print(f"   Goodman safety ratio: {gc['ratio']:.3f} {'SAFE' if gc['safe'] else 'FAIL'}")
    ger = gerber_check(sigma_a=150e6, sigma_m=100e6, sigma_ut=600e6, sigma_y=500e6)
    print(f"   Gerber safety ratio: {ger['ratio']:.3f} {'SAFE' if ger['safe'] else 'FAIL'}\n")

    # 6. Structural optimization
    print("6. Beam Cross-Section Weight Minimization")
    opt = beam_weight_minimization(L=2.0, E=210e9, F=5000.0, allowable_deflection=0.001)
    print(f"   Optimal I: {opt['optimal_I']:.2e} m^4, "
          f"Max deflection: {opt['max_deflection']:.6f} m, "
          f"Weight proxy: {opt['weight_proportional']:.2e}\n")

    # 7. Rotordynamics
    print("7. Jeffcott Rotor Whirl Response")
    rotor = jeffcott_rotor(m=50.0, k=2e6, c=500.0, omega=120.0)
    print(f"   Whirl ratio: {rotor['whirl_ratio']:.3f}, Amplitude ratio: {rotor['amplitude_ratio']:.3f}\n")

    # 8. Hertz contact mechanics
    print("8. Hertz Contact Mechanics")
    contact = hertz_contact(R1=0.05, R2=0.05, E1=210e9, E2=210e9, F=500.0)
    print(f"   Contact radius: {contact['contact_radius']*1e3:.2f} mm, "
          f"Max pressure: {contact['max_pressure']/1e6:.1f} MPa, "
          f"Approach: {contact['approach']*1e3:.2f} mm\n")

    # 9. Mohr's circle quick print
    print("9. Mohr's Circle Data")
    mc = mohr_circle_data(sigma_x=100e6, sigma_y=50e6, tau_xy=30e6)
    print(f"   Circle center: {mc['center']/1e6:.1f} MPa, Radius: {mc['radius']/1e6:.1f} MPa\n")

    # 10. Quick matplotlib demo (save figure)
    print("10. Matplotlib Quick Plot Demo")
    try:
        plt.figure(figsize=(6, 4))
        plt.plot(resp['time'][:50], resp['displacement'][:50], label='SDOF response')
        plt.title('SDOF Harmonic Response (first 50 pts)')
        plt.xlabel('Time [s]')
        plt.ylabel('Displacement [m]')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig('/tmp/sdof_demo.png')
        plt.close()
        print("   Figure saved to /tmp/sdof_demo.png\n")
    except Exception as e:
        print(f"   Plot skipped: {e}\n")

    print("=== Demo Complete ===")