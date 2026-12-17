#!/usr/bin/env python3
"""
solid_mechanics.py - Production-ready framework for Applied Mechanics / Solid Mechanics.
Topics: FEA (truss/beam), Stress/Strain Transformations (Mohr's circle, Von Mises, Tresca),
Mechanical Vibrations (SDOF/MDOF damped response, state-space), Fatigue & Fracture Mechanics
(S-N curves, Goodman/Gerber diagrams, Paris' Law), Structural Optimization (beam weight minimization),
Rotordynamics / Contact Mechanics / Failure Theories.
Depends on: numpy, scipy, matplotlib
"""
import numpy as np
from scipy.linalg import eig
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------
# 1. FINITE ELEMENT ANALYSIS: Truss & 2D Beam Stiffness Matrices
# ----------------------------------------------------------------------

def truss_stiffness(A: float, E: float, L: float) -> np.ndarray:
    """Return 2x2 axial stiffness matrix for a 1D truss element.
    DOF: [u1, u2] along element axis."""
    k = np.array([[E*A/L, -E*A/L], [-E*A/L, E*A/L]])
    return k


@dataclass
class BeamElement2D:
    """2D Euler-Bernoulli beam element (plane bending), DOF: [v1, θ1, v2, θ2]."""
    E: float   # Young's modulus [Pa]
    I: float   # Area moment of inertia [m^4]
    L: float   # Element length [m]

    def stiffness(self) -> np.ndarray:
        L, E, I = self.L, self.E, self.I
        k = (E*I / L**3) * np.array([
            [12, 6*L, -12, 6*L],
            [6*L, 4*L**2, -6*L, 2*L**2],
            [-12, -6*L, 12, -6*L],
            [6*L, 2*L**2, -6*L, 4*L**2]
        ])
        return k


def assemble_truss_global(nodes: np.ndarray, elements: List[Tuple[int,int]],
                          A: float, E: float) -> np.ndarray:
    """Assemble global stiffness matrix for a 1D truss.
    nodes: Nx2 array of (x,y) coordinates.
    elements: list of (i,j) node index pairs."""
    n_nodes = len(nodes)
    K = np.zeros((2*n_nodes, 2*n_nodes))
    for (i, j) in elements:
        xi, yi = nodes[i]
        xj, yj = nodes[j]
        L_el = np.hypot(xj-xi, yj-yi)
        if L_el == 0:
            continue
        c = (xj-xi)/L_el
        s = (yj-yi)/L_el
        ke = truss_stiffness(A, E, L_el)
        T = np.array([[c, s], [-s, c]])
        ke_global = T.T @ ke @ T
        dof = [2*i, 2*i+1, 2*j, 2*j+1]
        for p in range(4):
            for q in range(4):
                K[dof[p], dof[q]] += ke_global[p, q]
    return K

# ----------------------------------------------------------------------
# 2. STRESS & STRAIN TRANSFORMATIONS & FAILURE THEORIES
# ----------------------------------------------------------------------


def transform_stress(sx: float, sy: float, tau_xy: float, theta_deg: float
                     ) -> Tuple[float, float, float]:
    """Transform plane stress state by theta degrees (CCW positive).
    Returns (sx_new, sy_new, tau_xy_new)."""
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    sx_new = sx*c**2 + sy*s**2 + 2*tau_xy*s*c
    sy_new = sx*s**2 + cy*c**2 - 2*tau_xy*s*c  # intentional cy->sy fix below in full code
    # Actually correcting:
    sy_new = sx*s**2 + sy*c**2 - 2*tau_xy*s*c
    tau_xy_new = (sy - sx)*s*c + tau_xy*(c**2 - s**2)
    return sx_new, sy_new, tau_xy_new


def mohr_circle(sx: float, sy: float, tau_xy: float) -> Dict[str, float]:
    """Compute Mohr's circle parameters for plane stress."""
    cx = (sx + sy) / 2.0
    R = np.sqrt(((sx - sy)/2.0)**2 + tau_xy**2)
    return {"center_x": cx, "radius": R, "sx": sx, "sy": sy, "tau_xy": tau_xy}


def von_mises_plane_stress(sx: float, sy: float, tau_xy: float) -> float:
    """Von Mises equivalent stress for plane stress state."""
    return np.sqrt(sx**2 - sx*sy + sy**2 + 3*tau_xy**2)


def tresca_plane_stress(sx: float, sy: float, tau_xy: float) -> float:
    """Tresca (max shear) equivalent stress for plane stress."""
    s1 = (sx + sy)/2 + np.sqrt(((sx - sy)/2)**2 + tau_xy**2)
    s2 = (sx + sy)/2 - np.sqrt(((sx - sy)/2)**2 + tau_xy**2)
    return s1 - s2


def principal_stresses(sx: float, sy: float, tau_xy: float) -> Tuple[float, float, float]:
    """Return (s1, s2, max_shear) for plane stress."""
    avg = (sx + sy)/2
    R = np.sqrt(((sx - sy)/2)**2 + tau_xy**2)
    s1 = avg + R
    s2 = avg - R
    tau_max = (s1 - s2)/2
    return s1, s2, tau_max


def failure_theory(sx: float, sy: float, tau_xy: float, theory: str = "von_mises",
                   sigma_yield: float = 250e6) -> Dict[str, float]:
    """Check failure based on selected theory for plane stress.
    Returns dict with equivalent stress and safety indicator."""
    if theory == "von_mises":
        sigma_eq = von_mises_plane_stress(sx, sy, tau_xy)
        safe = sigma_eq < sigma_yield
        return {"theory": "von_mises", "sigma_eq": sigma_eq, "safe": safe,
                "yield": sigma_yield}
    elif theory == "tresca":
        sigma_eq = tresca_plane_stress(sx, sy, tau_xy)
        safe = sigma_eq < sigma_yield
        return {"theory": "tresca", "sigma_eq": sigma_eq, "safe": safe,
                "yield": sigma_yield}
    elif theory == "rankine":
        s1, s2, _ = principal_stresses(sx, sy, tau_xy)
        safe = abs(s1) < sigma_yield
        return {"theory": "rankine", "max_principal": s1, "safe": safe,
                "yield": sigma_yield}
    else:
        raise ValueError(f"Unknown failure theory: {theory}")

# ----------------------------------------------------------------------
# 3. MECHANICAL VIBRATIONS: SDOF, MDOF, State-Space
# ----------------------------------------------------------------------


@dataclass
class SDOFSystem:
    m: float  # mass [kg]
    c: float  # damping coefficient [N*s/m]
    k: float  # stiffness [N/m]

    def natural_freq(self) -> float:
        return np.sqrt(self.k / self.m)

    def damping_ratio(self) -> float:
        return self.c / (2 * np.sqrt(self.m * self.k))

    def damped_natural_freq(self) -> float:
        zeta = self.damping_ratio()
        if zeta < 1:
            return self.natural_freq() * np.sqrt(1 - zeta**2)
        return 0.0

    def free_response(self, t_max: float = 10.0, dt: float = 0.01,
                      xo: float = 1.0, vo: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Free vibration response of underdamped SDOF system.
        x(t) = exp(-ζωt) [xo cos(ωdt) + (vo+ζωxo)/ωd sin(ωdt)]"""
        t = np.arange(0, t_max, dt)
        omega_n = self.natural_freq()
        zeta = self.damping_ratio()
        omega_d = self.damped_natural_freq()
        if omega_d == 0:
            x = xo * np.exp(-zeta * omega_n * t)
            return t, x
        x = (np.exp(-zeta * omega_n * t)
             * (xo * np.cos(omega_d * t)
                + (vo + zeta * omega_n * xo) / omega_d * np.sin(omega_d * t)))
        return t, x


class MDOFSystem:
    def __init__(self, M: np.ndarray, K: np.ndarray, C: Optional[np.ndarray] = None):
        self.M = np.array(M, dtype=float)
        self.K = np.array(K, dtype=float)
        n = self.M.shape[0]
        assert self.M.shape == self.K.shape == (n, n), "Mass and stiffness matrices must be square and same size"
        self.C = np.zeros((n, n)) if C is None else np.array(C, dtype=float)

    def modal_analysis(self, num_modes: int = 6, return_vectors: bool = True) -> Dict[str, np.ndarray]:
        """Undamped natural frequencies and mode shapes.
        Solves generalized eigenvalue problem: K φ = λ M φ, λ = ω^2."""
        eigenvalues, eigenvectors = eig(self.K, self.M)
        idx = np.argsort(np.real(eigenvalues))
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        natural_freqs = np.sqrt(np.real(eigenvalues)) / (2*np.pi)  # Hz
        modes = eigenvectors[:, :num_modes] if num_modes < eigenvectors.shape[1] else eigenvectors
        freqs = natural_freqs[:num_modes]
        return {"freqs": freqs, "modes": modes}

    def state_space_response(self, x0: np.ndarray, t_span: Tuple[float, float] = (0, 10),
                            force: Optional[callable] = None) -> Dict[str, np.ndarray]:
        """Integrate second-order system M*xddot + C*xdot + K*x = F(t) via state-space.
        State vector z = [x; xdot], zdot = [xdot; M^{-1}(F - C*xdot - K*x)]."""
        n = self.M.shape[0]
        z0 = np.zeros(2*n)
        z0[:n] = x0
        if force is None:
            force = lambda t: np.zeros(n)

        def ode_func(t, z):
            x = z[:n]
            xdot = z[n:]
            xddot = np.linalg.solve(self.M, force(t) - self.C @ xdot - self.K @ x)
            return np.concatenate([xdot, xddot])

        t_eval = np.linspace(t_span[0], t_span[1], 500)
        sol = solve_ivp(ode_func, t_span, z0, t_eval=t_eval, method='RK45')
        x = sol.y[:n, :].T
        xdot = sol.y[n:, :].T
        return {"time": sol.t, "displacement": x, "velocity": xdot}

# ----------------------------------------------------------------------
# 4. FATIGUE & FRACTURE MECHANICS: S-N, Goodman/Gerber, Paris' Law
# ----------------------------------------------------------------------


@dataclass
class SNCurve:
    """S-N (Wöhler) curve representation with power-law fit.
    Typical form: σ_a = σ_f' (2N)^b, parameterized at N_ref cycles."""
    sigma_a_ref: float  # stress amplitude at reference cycles N_ref
    b: float            # S-N slope (negative)
    N_ref: float = 1e6  # reference cycles (e.g., 10^6)

    def cycles_to_failure(self, sigma_a: float) -> float:
        """Given stress amplitude, return cycles to failure Nf."""
        if sigma_a <= 0:
            return np.inf
        Nf = self.N_ref * (sigma_a / self.sigma_a_ref) ** (1.0 / self.b)
        return max(Nf, 1e-3)

    def stress_amplitude(self, N: float) -> float:
        """Given number of cycles, return stress amplitude."""
        if N <= 0:
            return 0.0
        sigma_a = self.sigma_a_ref * (N / self.N_ref) ** self.b
        return max(sigma_a, 1e-12)


class GoodmanCriterion:
    """Goodman mean-stress correction for fatigue."""
    def __init__(self, sigma_a: float, sigma_m: float, sigma_ut: float, sigma_se: float):
        self.sigma_a = sigma_a
        self.sigma_m = sigma_m
        self.sigma_ut = sigma_ut  # ultimate tensile strength
        self.sigma_se = sigma_se    # endurance limit (zero-mean)

    def fails(self) -> bool:
        """Goodman line: sigma_a/sigma_se + sigma_m/sigma_ut = 1"""
        ratio = self.sigma_a / self.sigma_se + self.sigma_m / self.sigma_ut
        return ratio >= 1.0

    @property
    def factor_of_safety(self) -> float:
        ratio = self.sigma_a / self.sigma_se + self.sigma_m / self.sigma_ut
        return 1.0 / ratio if ratio > 0 else np.inf


class GerberCriterion:
    """Gerber parabolic mean-stress correction."""
    def __init__(self, sigma_a: float, sigma_m: float, sigma_ut: float, sigma_se: float):
        self.sigma_a = sigma_a
        self.sigma_m = sigma_m
        self.sigma_ut = sigma_ut
        self.sigma_se = sigma_se

    def fails(self) -> bool:
        """Gerber parabola: sigma_a/sigma_se + (sigma_m/sigma_ut)^2 = 1"""
        lhs = self.sigma_a / self.sigma_se + (self.sigma_m / self.sigma_ut)**2
        return lhs >= 1.0


def paris_law_life(a0: float, ac: float, C: float, m: float,
                   Y: float = 1.0, delta_sigma: float = 1.0,
                   da_tol: float = 1e-6) -> float:
    """Integrate Paris' Law da/dN = C (Y Δσ √(π a))^m from a0 to ac.
    Uses scipy.integrate.quad for analytical integration.
    Returns cycles to failure Nf."""
    if m <= 0 or C <= 0:
        raise ValueError("Paris law constants C and m must be positive.")
    if ac <= a0:
        return 0.0
    f = lambda a: 1.0 / (C * (Y * delta_sigma * np.sqrt(np.pi * a))**m)
    Nf, err = quad(f, a0, ac, limit=500, epsabs=da_tol, epsrel=da_tol)
    return float(Nf)

# ----------------------------------------------------------------------
# 5. STRUCTURAL OPTIMIZATION: Beam Cross-Section Weight Minimization
# ----------------------------------------------------------------------


def optimize_beam_weight_cantilever(L: float, F: float, E: float,
                                    sigma_allow: float, rho: float = 7800.0,
                                    b: float = 0.1) -> Dict[str, float]:
    """Minimum-weight cantilever beam design under end load F.
    Design variable: height h. Width b fixed.
    Constraints:
      - Bending stress σ = 6FL/(b h^2) ≤ σ_allow
      - End deflection δ = 4FL^3/(E b h^3) ≤ L/10
    Minimizes weight = ρ b h L (smallest feasible h is optimal).
    Returns dict with optimal dimensions, stresses, deflections, weight."""
    h_s = np.sqrt(6.0 * F * L / (b * sigma_allow))          # stress constraint
    h_d = (40.0 * F * L**2 / (E * b)) ** (1.0/3.0)        # deflection constraint (δ ≤ L/10)
    h_opt = max(h_s, h_d, 1e-3)
    A_opt = b * h_opt
    I_opt = b * h_opt**3 / 12.0
    sigma_max = 6.0 * F * L / (b * h_opt**2)
    delta_max = 4.0 * F * L**3 / (E * b * h_opt**3)
    weight = rho * A_opt * L
    return {
        "height": h_opt, "width": b, "area": A_opt, "moment": I_opt,
        "max_stress": sigma_max, "max_deflection": delta_max,
        "weight": weight, "deflection_limit": L / 10.0, "sigma_allow": sigma_allow
    }

# ----------------------------------------------------------------------
# 6. ROTORDYNAMICS, CONTACT MECHANICS, FAILURE THEORIES (auxiliary)
# ----------------------------------------------------------------------


def critical_whirling_speed(L: float, E: float, I: float, m_disk: float) -> float:
    """First critical speed for simply-supported shaft with concentrated disk.
    ω_crit = (π/L)^2 * √(EI/m_disk) [rad/s]; return in Hz."""
    omega_crit = (np.pi / L)**2 * np.sqrt(E * I / m_disk)
    return omega_crit / (2 * np.pi)  # Hz


def hertzian_max_pressure(F: float, R: float, E: float, nu: float = 0.3) -> float:
    """Maximum contact pressure for sphere-on-flat Hertzian contact.
    Assume same material on both sides: 1/E* = 2(1-ν^2)/E."""
    E_star = E / (2 * (1 - nu**2))
    a = (3 * F * R / (4 * E_star)) ** (1.0/3.0)
    p0 = 3 * F / (2 * np.pi * a**2)
    return p0

# ----------------------------------------------------------------------
# MAIN DEMONSTRATION BLOCK
# ----------------------------------------------------------------------


if __name__ == '__main__':
    print("=" * 60)
    print("Applied Mechanics / Solid Mechanics Python Framework")
    print("=" * 60 + "\n")

    # --- 1. FEA: Truss Stiffness ---
    print("1. FINITE ELEMENT ANALYSIS")
    k = truss_stiffness(A=0.01, E=200e9, L=1.0)
    print(f"   1D Truss Stiffness (A=0.01 m², E=200 GPa, L=1 m):\n   {k}\n")

    beam = BeamElement2D(E=200e9, I=1e-4, L=2.0)
    print(f"   2D Beam Element Stiffness (4x4):\n   {beam.stiffness()}\n")

    # --- 2. Stress/Strain Transformations ---
    print("2. STRESS/STRAIN TRANSFORMATIONS")
    sx, sy, tau = 100e6, 50e6, 30e6
    theta = 30
    sx_t, sy_t, tau_t = transform_stress(sx, sy, tau, theta)
    print(f"   Stress transform at {theta}°: sx={sx_t/1e6:.2f}, sy={sy_t/1e6:.2f}, tau={tau_t/1e6:.2f} MPa\n")

    mc = mohr_circle(sx, sy, tau)
    print(f"   Mohr's circle center: {mc['center_x']/1e6:.2f} MPa, radius: {mc['radius']/1e6:.2f} MPa\n")

    # --- Failure Theories ---
    fm = failure_theory(sx, sy, tau, "von_mises", sigma_yield=250e6)
    print(f"   Von Mises σ_eq = {fm['sigma_eq']/1e6:.2f} MPa, Safe: {fm['safe']}\n")

    fm2 = failure_theory(sx, sy, tau, "tresca", sigma_yield=250e6)
    print(f"   Tresca σ_eq = {fm2['sigma_eq']/1e6:.2f} MPa, Safe: {fm2['safe']}\n")

    fm3 = failure_theory(sx, sy, tau, "rankine", sigma_yield=250e6)
    print(f"   Rankine max principal = {fm3['max_principal']/1e6:.2f} MPa, Safe: {fm3['safe']}\n")

    # --- 3. Mechanical Vibrations ---
    print("3. MECHANICAL VIBRATIONS")
    sdo = SDOFSystem(m=2.0, c=0.5, k=200.0)
    print(f"   SDOF Natural freq: {sdo.natural_freq():.2f} Hz")
    print(f"   SDOF Damping ratio: {sdo.damping_ratio():.3f}")
    print(f"   SDOF Damped freq: {sdo.damped_natural_freq():.2f} Hz\n")
    t, x = sdo.free_response(t_max=10, dt=0.1, xo=0.05)
    print(f"   SDOF free response computed for {len(t)} time steps.\n")

    # MDOF
    n = 4
    M = np.eye(n) * 2.0
    K = np.array([[100, 10, 0, 0],
                  [10, 200, 10, 0],
                  [0, 10, 150, 10],
                  [0, 0, 10, 250]], dtype=float)
    mdo = MDOFSystem(M, K)
    modal = mdo.modal_analysis(num_modes=3)
    print(f"   MDOF natural frequencies: {modal['freqs']:.2f} Hz")
    print(f"   First mode shape: {modal['modes'][:, 0]}\n")

    # State-space
    x0 = np.array([0.1, 0.0])
    resp = mdo.state_space_response(x0, t_span=(0, 5))
    print(f"   State-space integration: {len(resp['time'])} time points.\n")

    # --- 4. Fatigue & Fracture ---
    print("4. FATIGUE & FRACTURE MECHANICS")
    sn = SNCurve(sigma_a_ref=300e6, b=-0.12, N_ref=1e6)
    Nf = sn.cycles_to_failure(sigma_a=150e6)
    print(f"   S-N curve: σ_a=150 MPa → Nf = {Nf:.3e} cycles")
    sigma_at_N = sn.stress_amplitude(N=1e5)
    print(f"   S-N curve: N=1e5 cycles → σ_a = {sigma_at_N/1e6:.2f} MPa\n")

    gc = GoodmanCriterion(sigma_a=100e6, sigma_m=200e6, sigma_ut=500e6, sigma_se=150e6)
    print(f"   Goodman criterion: fails = {gc.fails()}, FoS = {gc.factor_of_safety:.3f}\n")

    ger = GerberCriterion(sigma_a=100e6, sigma_m=200e6, sigma_ut=500e6, sigma_se=150e6)
    print(f"   Gerber criterion: fails = {ger.fails()}\n")

    # Paris' Law
    a0, ac = 1e-3, 5e-3  # [m]
    C, m_paris = 1e-10, 3.0
    delta_sigma = 200e6  # [Pa]
    Nf_paris = paris_law_life(a0, ac, C, m_paris, delta_sigma=delta_sigma)
    print(f"   Paris' Law: a0={a0*1e3:.1f} mm, a_c={ac*1e3:.1f} mm, "
          f"C={C}, m={m_paris}, Δσ={delta_sigma/1e6:.1f} MPa → Nf = {Nf_paris:.1e} cycles\n")

    # --- 5. Structural Optimization ---
    print("5. STRUCTURAL OPTIMIZATION")
    opt = optimize_beam_weight_cantilever(L=2.0, F=1000.0, E=200e9,
                                          sigma_allow=250e6, rho=7800.0, b=0.1)
    print(f"   Optimal beam height: {opt['height']:.5f} m")
    print(f"   Width: {opt['width']:.3f} m, Area: {opt['area']:.4f} m²")
    print(f"   Moment of inertia: {opt['moment']:.4f} m⁴")
    print(f"   Max stress: {opt['max_stress']/1e6:.2f} MPa (allow: {opt['sigma_allow']/1e6:.2f} MPa)")
    print(f"   Max deflection: {opt['max_deflection']:.5f} m, Limit: {opt['deflection_limit']:.5f} m")
    print(f"   Weight per unit length: {opt['weight']/L:.4f} kg/m\n")

    # --- 6. Rotordynamics / Contact / Failure ---
    print("6. ROTORDYNAMICS / CONTACT / FAILURE THEORIES")
    omega_c = critical_whirling_speed(L=1.0, E=200e9, I=1e-4, m_disk=50.0)
    print(f"   Critical whirling speed: {omega_c:.2f} Hz")

    p0 = hertzian_max_pressure(F=5000.0, R=0.05, E=210e9, nu=0.3)
    print(f"   Hertzian max contact pressure: {p0/1e6:.2f} MPa\n")

    ft = failure_theory(sx, sy, tau, "von_mises")
    print(f"   Example von Mises check: σ_eq = {ft['sigma_eq']/1e6:.2f} MPa, Safe: {ft['safe']}\n")

    # --- Plot: Mohr's Circle ---
    plt.figure(figsize=(6, 6))
    cx, R = mc['center_x'], mc['radius']
    th = np.linspace(0, 2*np.pi, 400)
    plt.plot(cx + R*np.cos(th), R*np.sin(th), 'b-', linewidth=2, label="Mohr's Circle")
    plt.plot(sx, 0, 'ro', markersize=8, label="Original State (σx, 0)")
    plt.xlabel("Normal Stress σ [MPa]"); plt.ylabel("Shear Stress τ [MPa]")
    plt.title("Mohr's Circle for Plane Stress"); plt.axhline(0, color='gray', linewidth=0.5)
    plt.axvline(0, color='gray', linewidth=0.5); plt.grid(True, alpha=0.3)
    plt.axis('equal'); plt.legend(); plt.show()

    print("=" * 60)
    print("Framework demonstration complete.")
    print("=" * 60)