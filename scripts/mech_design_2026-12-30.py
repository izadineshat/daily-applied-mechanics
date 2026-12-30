import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh, solve, inv, eig
from scipy.optimize import minimize, differential_evolution
from scipy.interpolate import interp1d
from dataclasses import dataclass
from typing import Tuple, List, Optional, Callable
import warnings

# =============================================================================
# SECTION 1: CORE LINEAR ALGEBRA & MATH UTILITIES
# =============================================================================

def rotation_matrix_2d(theta: float) -> np.ndarray:
    """2D rotation matrix for angle theta (radians)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])

def rotation_matrix_3d(axis: str, angle: float) -> np.ndarray:
    """3D Rotation matrix about principal axis."""
    c, s = np.cos(angle), np.sin(angle)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == 'z':
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError("Axis must be 'x', 'y', or 'z'")

def voigt_to_tensor_3d(voigt: np.ndarray) -> np.ndarray:
    """Convert 6-component Voigt stress/strain to 3x3 tensor."""
    if voigt.shape[-1] != 6: raise ValueError("Voigt vector must have 6 components")
    s11, s22, s33, s23, s13, s12 = voigt[..., 0], voigt[..., 1], voigt[..., 2], voigt[..., 3], voigt[..., 4], voigt[..., 5]
    tensor = np.zeros(voigt.shape[:-1] + (3, 3))
    tensor[..., 0, 0] = s11; tensor[..., 1, 1] = s22; tensor[..., 2, 2] = s33
    tensor[..., 1, 2] = tensor[..., 2, 1] = s23
    tensor[..., 0, 2] = tensor[..., 2, 0] = s13
    tensor[..., 0, 1] = tensor[..., 1, 0] = s12
    return tensor

def tensor_to_voigt_3d(tensor: np.ndarray) -> np.ndarray:
    """Convert 3x3 tensor to 6-component Voigt notation (sigma_11, 22, 33, 23, 13, 12)."""
    if tensor.shape[-2:] != (3, 3): raise ValueError("Tensor must be 3x3")
    return np.array([tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2],
                     tensor[..., 1, 2], tensor[..., 0, 2], tensor[..., 0, 1]]).T

# =============================================================================
# SECTION 2: STRESS & STRAIN TRANSFORMATIONS (SOLID MECHANICS)
# =============================================================================

@dataclass
class StressState:
    """Represents a 3D stress state with transformation utilities."""
    sigma_xx: float = 0.0
    sigma_yy: float = 0.0
    sigma_zz: float = 0.0
    tau_xy: float = 0.0
    tau_yz: float = 0.0
    tau_zx: float = 0.0

    def to_tensor(self) -> np.ndarray:
        return np.array([[self.sigma_xx, self.tau_xy, self.tau_zx],
                         [self.tau_xy, self.sigma_yy, self.tau_yz],
                         [self.tau_zx, self.tau_yz, self.sigma_zz]])

    def to_voigt(self) -> np.ndarray:
        return np.array([self.sigma_xx, self.sigma_yy, self.sigma_zz, self.tau_yz, self.tau_zx, self.tau_xy])

    @classmethod
    def from_tensor(cls, tensor: np.ndarray) -> 'StressState':
        return cls(tensor[0,0], tensor[1,1], tensor[2,2], tensor[0,1], tensor[1,2], tensor[0,2])

    def principal_stresses(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (principal_values, principal_directions_matrix)."""
        vals, vecs = eigh(self.to_tensor())
        # Sort descending (sigma1 > sigma2 > sigma3)
        idx = np.argsort(vals)[::-1]
        return vals[idx], vecs[:, idx]

    def von_mises_stress(self) -> float:
        s = self.to_tensor()
        dev = s - np.trace(s)/3.0 * np.eye(3)
        return np.sqrt(1.5 * np.sum(dev * dev))

    def tresca_stress(self) -> float:
        p, _ = self.principal_stresses()
        return p[0] - p[2]  # Max shear * 2

    def hydrostatic_stress(self) -> float:
        return np.trace(self.to_tensor()) / 3.0

    def deviatoric_tensor(self) -> np.ndarray:
        s = self.to_tensor()
        return s - self.hydrostatic_stress() * np.eye(3)

    def mohr_circles_2d(self, plane: str = 'xy') -> List[Tuple[float, float]]:
        """Returns list of (center, radius) for Mohr's circles in specified plane."""
        if plane == 'xy':
            sig = np.array([[self.sigma_xx, self.tau_xy], [self.tau_xy, self.sigma_yy]])
        elif plane == 'yz':
            sig = np.array([[self.sigma_yy, self.tau_yz], [self.tau_yz, self.sigma_zz]])
        elif plane == 'zx':
            sig = np.array([[self.sigma_zz, self.tau_zx], [self.tau_zx, self.sigma_xx]])
        else: raise ValueError("Plane must be 'xy', 'yz', or 'zx'")
        
        vals, _ = eigh(sig)
        c1 = (vals[0] + vals[1]) / 2; r1 = abs(vals[0] - vals[1]) / 2
        # 3D requires 3 circles based on principal stresses
        p, _ = self.principal_stresses()
        centers = [(p[i]+p[j])/2 for i,j in [(0,1), (1,2), (0,2)]]
        radii = [abs(p[i]-p[j])/2 for i,j in [(0,1), (1,2), (0,2)]]
        return list(zip(centers, radii))

    def transform_stress(self, Q: np.ndarray) -> 'StressState':
        """Transform stress tensor by rotation matrix Q (3x3). sigma' = Q * sigma * Q^T"""
        s_prime = Q @ self.to_tensor() @ Q.T
        return StressState.from_tensor(s_prime)

# =============================================================================
# SECTION 3: FINITE ELEMENT ANALYSIS (1D/2D TRUSS & BEAM)
# =============================================================================

class FEAModel:
    """General purpose linear static FEA solver for truss/frame elements."""
    def __init__(self, ndim: int = 2):
        self.ndim = ndim
        self.nodes: List[np.ndarray] = []  # Coordinates
        self.elements: List[dict] = []     # {type, nodes, props}
        self.bcs: dict = {}                # {dof_index: value}
        self.forces: dict = {}             # {dof_index: value}
        self._dof_map = {}                 # node_idx -> global_dof_start

    def add_node(self, coords: np.ndarray) -> int:
        idx = len(self.nodes)
        self.nodes.append(np.array(coords, dtype=float))
        return idx

    def add_truss_element(self, n1: int, n2: int, E: float, A: float):
        self.elements.append({'type': 'truss', 'nodes': (n1, n2), 'E': E, 'A': A})

    def add_beam_element(self, n1: int, n2: int, E: float, I: float, A: float):
        self.elements.append({'type': 'beam', 'nodes': (n1, n2), 'E': E, 'I': I, 'A': A})

    def apply_bc(self, node: int, dof_local: int, value: float = 0.0):
        """dof_local: 0=Ux, 1=Uy, 2=Rz (2D beam)"""
        gid = node * self.ndim + dof_local
        self.bcs[gid] = value

    def apply_force(self, node: int, dof_local: int, value: float):
        gid = node * self.ndim + dof_local
        self.forces[gid] = self.forces.get(gid, 0.0) + value

    def _truss_stiffness(self, n1, n2, E, A) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1, y1 = self.nodes[n1][:2]
        x2, y2 = self.nodes[n2][:2]
        L = np.hypot(x2 - x1, y2 - y1)
        if L == 0: raise ValueError("Zero length element")
        c = (x2 - x1) / L; s = (y2 - y1) / L
        k_local = (E * A / L) * np.array([[1, -1], [-1, 1]])
        T = np.array([[c, s, 0, 0], [0, 0, c, s]])
        k_global = T.T @ k_local @ T
        dofs = np.array([n1*2, n1*2+1, n2*2, n2*2+1])
        return k_global, dofs, np.array([c, s])

    def _beam_stiffness_2d(self, n1, n2, E, I, A) -> Tuple[np.ndarray, np.ndarray]:
        """2D Euler-Bernoulli Beam (3 dof/node: Ux, Uy, Rz). Assumes ndim=3 for beam nodes."""
        x1, y1 = self.nodes[n1][:2]
        x2, y2 = self.nodes[n2][:2]
        L = np.hypot(x2 - x1, y2 - y1)
        if L == 0: raise ValueError("Zero length element")
        c = (x2 - x1) / L; s = (y2 - y1) / L
        
        # Local stiffness (6x6) - Ux, Uy, Rz at each node
        k_local = np.zeros((6, 6))
        axial = E * A / L
        bend = E * I / L**3
        k_local[0,0] = k_local[3,3] = axial
        k_local[0,3] = k_local[3,0] = -axial
        k_local[1,1] = k_local[4,4] = 12 * bend
        k_local[1,4] = k_local[4,1] = -12 * bend
        k_local[1,2] = k_local[2,1] = 6 * bend * L
        k_local[4,5] = k_local[5,4] = -6 * bend * L
        k_local[2,2] = 4 * bend * L**2
        k_local[5,5] = 4 * bend * L**2
        k_local[2,5] = k_local[5,2] = 2 * bend * L**2
        
        # Transformation Matrix (6x6)
        T = np.zeros((6, 6))
        R = np.array([[c, s], [-s, c]])
        T[0:2, 0:2] = R; T[2,2] = 1
        T[3:5, 3:5] = R; T[5,5] = 1
        
        k_global = T.T @ k_local @ T
        dofs = np.array([n1*3, n1*3+1, n1*3+2, n2*3, n2*3+1, n2*3+2])
        return k_global, dofs

    def solve(self) -> np.ndarray:
        """Assembles and solves K*u = F. Returns global displacement vector."""
        # Determine total DOFs
        max_dof = 0
        for el in self.elements:
            if el['type'] == 'truss': max_dof = max(max_dof, max(el['nodes'])*2 + 1)
            elif el['type'] == 'beam': max_dof = max(max_dof, max(el['nodes'])*3 + 2)
        ndof = max_dof + 1
        
        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)
        
        # Assemble Stiffness
        for el in self.elements:
            if el['type'] == 'truss':
                k, dofs, _ = self._truss_stiffness(el['nodes'][0], el['nodes'][1], el['E'], el['A'])
                for i, gi in enumerate(dofs):
                    for j, gj in enumerate(dofs):
                        K[gi, gj] += k[i, j]
            elif el['type'] == 'beam':
                k, dofs = self._beam_stiffness_2d(el['nodes'][0], el['nodes'][1], el['E'], el['I'], el['A'])
                for i, gi in enumerate(dofs):
                    for j, gj in enumerate(dofs):
                        if gi < ndof and gj < ndof:
                            K[gi, gj] += k[i, j]
        
        # Apply Forces
        for dof, val in self.forces.items():
            if dof < ndof: F[dof] = val
            
        # Apply Boundary Conditions (Penalty Method for simplicity/robustness)
        penalty = 1e12 * np.max(np.abs(np.diag(K)) + 1)
        for dof, val in self.bcs.items():
            if dof < ndof:
                K[dof, dof] += penalty
                F[dof] += penalty * val
        
        try:
            U = solve(K, F, assume_a='sym')
        except np.linalg.LinAlgError:
            warnings.warn("Singular matrix. Check boundary conditions.")
            U = np.linalg.lstsq(K, F, rcond=None)[0]
            
        return U

    def get_element_forces(self, U: np.ndarray) -> List[dict]:
        results = []
        for el in self.elements:
            if el['type'] == 'truss':
                k, dofs, _ = self._truss_stiffness(el['nodes'][0], el['nodes'][1], el['E'], el['A'])
                u_el = U[dofs]
                f_el = k @ u_el
                # Axial force is first component in local coords
                x1, y1 = self.nodes[el['nodes'][0]][:2]
                x2, y2 = self.nodes[el['nodes'][1]][:2]
                L = np.hypot(x2-x1, y2-y1)
                c = (x2-x1)/L; s = (y2-y1)/L
                T = np.array([[c, s, 0, 0], [0, 0, c, s]])
                f_local = T @ u_el * (el['E'] * el['A'] / L) # Actually k_local @ u_local
                # Correct local force calc
                u_local = T @ u_el
                f_local = (el['E'] * el['A'] / L) * np.array([[1, -1], [-1, 1]]) @ u_local
                results.append({'type': 'truss', 'axial_force': f_local[0], 'stress': f_local[0]/el['A']})
            elif el['type'] == 'beam':
                k, dofs = self._beam_stiffness_2d(el['nodes'][0], el['nodes'][1], el['E'], el['I'], el['A'])
                u_el = U[dofs]
                f_el = k @ u_el
                results.append({'type': 'beam', 'end_forces': f_el}) # Global forces at nodes
        return results

# =============================================================================
# SECTION 4: MECHANICAL VIBRATIONS (MODAL, SDOF, MDOF, STATE-SPACE)
# =============================================================================

class VibrationSystem:
    """MDOF Vibration Analysis: M*xdd + C*xd + K*x = F(t)"""
    def __init__(self, M: np.ndarray, K: np.ndarray, C: Optional[np.ndarray] = None):
        self.M = np.array(M, dtype=float)
        self.K = np.array(K, dtype=float)
        self.n = self.M.shape[0]
        if self.M.shape != self.K.shape: raise ValueError("M and K shape mismatch")
        if C is not None:
            self.C = np.array(C, dtype=float)
            if self.C.shape != self.M.shape: raise ValueError("C shape mismatch")
        else:
            # Rayleigh Damping default (alpha=0, beta small) or Zero
            self.C = np.zeros_like(self.M)

    def modal_analysis(self) -> Tuple[np.ndarray, np.ndarray]:
        """Solves (K - w^2 M) phi = 0. Returns (freqs_Hz, mode_shapes_cols_normalized_to_M)."""
        # Generalized eigenvalue problem
        vals, vecs = eigh(self.K, self.M)
        # Sort
        idx = np.argsort(vals)
        w_sq = vals[idx]
        phi = vecs[:, idx]
        # Mass normalize: phi^T M phi = I
        for i in range(self.n):
            norm = np.sqrt(phi[:, i].T @ self.M @ phi[:, i])
            phi[:, i] /= norm
        freqs_hz = np.sqrt(np.maximum(w_sq, 0)) / (2 * np.pi)
        return freqs_hz, phi

    def modal_damping_ratios(self, phi: np.ndarray) -> np.ndarray:
        """Calculates modal damping zeta_i = (phi_i^T C phi_i) / (2 * omega_i)"""
        freqs, _ = self.modal_analysis() # Recalculate or pass in
        w = freqs * 2 * np.pi
        zeta = np.zeros(self.n)
        for i in range(self.n):
            phi_i = phi[:, i:i+1]
            num = float(phi_i.T @ self.C @ phi_i)
            den = 2 * w[i] if w[i] > 0 else 1.0
            zeta[i] = num / den
        return zeta

    def frequency_response(self, omega: np.ndarray, dof_force: int, dof_response: int) -> np.ndarray:
        """H(omega) = X/F at specific DOFs. Invert (K - w^2 M + i w C)"""
        H = np.zeros(len(omega), dtype=complex)
        for i, w in enumerate(omega):
            Z = self.K - w**2 * self.M + 1j * w * self.C
            # Solve Z * X = F_unit
            F_vec = np.zeros(self.n); F_vec[dof_force] = 1.0
            X = solve(Z, F_vec, assume_a='sym')
            H[i] = X[dof_response]
        return H

    def state_space_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns A, B, C, D for dx/dt = A x + B u; y = C x + D u.
        State x = [q; qd]. Input u = Force. Output y = Displacement."""
        n = self.n
        Z = np.zeros((n, n))
        I = np.eye(n)
        Minv = inv(self.M)
        
        A_top = np.hstack([Z, I])
        A_bot = np.hstack([-Minv @ self.K, -Minv @ self.C])
        A = np.vstack([A_top, A_bot])
        
        B = np.vstack([Z, Minv])
        C = np.hstack([I, Z])
        D = Z
        return A, B, C, D

    def time_response_newmark(self, F_func: Callable[[float], np.ndarray], 
                              t_span: Tuple[float, float], dt: float,
                              u0: Optional[np.ndarray] = None, v0: Optional[np.ndarray] = None,
                              beta: float = 0.25, gamma: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Newmark-beta implicit integration. Returns (t, u_history, v_history)."""
        n = self.n
        t = np.arange(t_span[0], t_span[1] + dt/2, dt)
        nt = len(t)
        u_hist = np.zeros((nt, n))
        v_hist = np.zeros((nt, n))
        a_hist = np.zeros((nt, n))
        
        u_hist[0] = u0 if u0 is not None else np.zeros(n)
        v_hist[0] = v0 if v0 is not None else np.zeros(n)
        
        # Initial acceleration
        F0 = F_func(t[0])
        a_hist[0] = solve(self.M, F0 - self.C @ v_hist[0] - self.K @ u_hist[0], assume_a='sym')
        
        # Effective Stiffness
        a0 = 1/(beta*dt**2); a1 = gamma/(beta*dt); a2 = 1/(beta*dt)
        a3 = 1/(2*beta) - 1; a4 = gamma/beta - 1; a5 = dt*(gamma/(2*beta) - 1)
        
        K_hat = self.K + a0*self.M + a1*self.C
        K_hat_fact = None # Could use LU factorization here for speed
        
        for i in range(nt - 1):
            F_next = F_func(t[i+1])
            F_hat = F_next + self.M @ (a0*u_hist[i] + a2*v_hist[i] + a3*a_hist[i]) \
                          + self.C @ (a1*u_hist[i] + a4*v_hist[i] + a5*a_hist[i])
            
            u_next = solve(K_hat, F_hat, assume_a='sym')
            a_next = a0*(u_next - u_hist[i]) - a2*v_hist[i] - a3*a_hist[i]
            v_next = v_hist[i] + dt*((1-gamma)*a_hist[i] + gamma*a_next)
            
            u_hist[i+1] = u_next
            v_hist[i+1] = v_next
            a_hist[i+1] = a_next
            
        return t, u_hist, v_hist

# =============================================================================
# SECTION 5: FATIGUE & FRACTURE MECHANICS
# =============================================================================

class FatigueAnalysis:
    """Stress-life (S-N) and Strain-life (E-N) fatigue analysis."""
    def __init__(self, Sut: float, Sy: float, E: float, 
                 sn_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None, 
                 surface_finish: str = 'machined', reliability: float = 0.999):
        """
        sut: Ultimate Tensile Strength (MPa)
        sy: Yield Strength (MPa)
        E: Elastic Modulus (MPa)
        sn_curve: Optional (stress_amplitudes, cycles_to_failure) for custom S-N data.
        """
        self.Sut = Sut; self.Sy = Sy; self.E = E
        self.surface_finish = surface_finish
        self.reliability = reliability
        
        # Default S-N for Steel (approximate) if not provided: S_f' = a * N^b
        if sn_curve:
            self.S_f, self.N_f = sn_curve
            self.sn_interp = interp1d(np.log10(self.N_f), np.log10(self.S_f), 
                                      bounds_error=False, fill_value='extrapolate')
        else:
            # Typical coefficients for steel: S_f = a * N^b
            # Endurance limit Se' ~ 0.5 Sut (for Sut < 1400 MPa)
            self.S_e_prime = 0.5 * Sut if Sut < 1400 else 700
            self.b = -0.085 # Typical slope
            self.a = Sut * 0.9 # Approx intercept at N=1 (not exactly Sut)
            self.sn_interp = None

    def marin_factors(self, d: float = 10.0, temp_c: float = 20) -> dict:
        """Calculate Marin modifying factors for endurance limit.
        d: diameter (mm). temp_c: operating temp."""
        # Surface (k_a)
        if self.surface_finish == 'polished': k_a = 1.0
        elif self.surface_finish == 'machined': k_a = 4.51 * self.Sut**(-0.265)
        elif self.surface_finish == 'hot_rolled': k_a = 57.7 * self.Sut**(-0.718)
        else: k_a = 1.0
        
        # Size (k_b) - for bending/torsion
        if d <= 8: k_b = 1.0
        elif d <= 250: k_b = 1.24 * d**(-0.107)
        else: k_b = 1.51 * d**(-0.157)
        
        # Load (k_c) - assuming bending for base Se'. k_c=1 for bending, 0.85 axial, 0.59 torsion
        k_c = 1.0 
        
        # Temperature (k_d)
        if temp_c <= 450: k_d = 1 - 0.0058 * (temp_c - 20)
        else: k_d = 0.75 # Approx
        
        # Reliability (k_e)
        rel_z = {0.5: 0, 0.9: 1.288, 0.95: 1.645, 0.99: 2.326, 0.999: 3.091, 0.9999: 3.719}
        z = rel_z.get(self.reliability, 3.091)
        k_e = 1 - 0.08 * z
        
        return {'k_a': k_a, 'k_b': k_b, 'k_c': k_c, 'k_d': k_d, 'k_e': k_e}

    def corrected_endurance_limit(self, d: float = 10, temp_c: float = 20) -> float:
        """Se = ka * kb * kc * kd * ke * Se'"""
        factors = self.marin_factors(d, temp_c)
        Se = factors['k_a'] * factors['k_b'] * factors['k_c'] * factors['k_d'] * factors['k_e'] * self.S_e_prime
        return Se

    def goodman_factor(self, sigma_a: float, sigma_m: float, Se: float) -> float:
        """Goodman Line: sigma_a/Se + sigma_m/Sut = 1/n. Returns Factor of Safety n."""
        if sigma_m >= 0:
            return 1 / (sigma_a/Se + sigma_m/self.Sut) if (sigma_a/Se + sigma_m/self.Sut) > 0 else np.inf
        else:
            # Yield check for compressive mean stress
            return self.Sy / (sigma_a + abs(sigma_m)) 

    def gerber_factor(self, sigma_a: float, sigma_m: float, Se: float) -> float:
        """Gerber Parabola: n*sigma_a/Se + (n*sigma_m/Sut)^2 = 1. Solve quadratic for n."""
        if sigma_m <= 0: return self.goodman_factor(sigma_a, sigma_m, Se) # Conservative
        A = (sigma_m/self.Sut)**2
        B = sigma_a/Se
        C = -1
        disc = B**2 - 4*A*C
        if disc < 0: return 0
        n = (-B + np.sqrt(disc)) / (2*A)
        return n

    def soderberg_factor(self, sigma_a: float, sigma_m: float, Se: float) -> float:
        """Soderberg (Yield based): sigma_a/Se + sigma_m/Sy = 1/n"""
        if sigma_m >= 0:
            return 1 / (sigma_a/Se + sigma_m/self.Sy)
        else:
            return self.Sy / (sigma_a + abs(sigma_m))

    def life_from_stress_amplitude(self, sigma_a: float) -> float:
        """Estimate cycles to failure N for fully reversed stress (R=-1)."""
        if self.sn_interp:
            logN = self.sn_interp(np.log10(sigma_a))
            return 10**logN
        else:
            # Basquin: sigma_a = a * N^b -> N = (sigma_a/a)^(1/b)
            if sigma_a <= 0: return np.inf
            if sigma_a > self.a: return 1e3 # Low cycle plastic regime not modeled well here
            return (sigma_a / self.a)**(1/self.b)

    def rainflow_counting(self, stress_history: np.ndarray) -> List[Tuple[float, float, float]]:
        """Simple Rainflow Cycle Counting (ASTM E1049). Returns list of (range, mean, count)."""
        # Implementation of 4-point rainflow algorithm
        # Filter peaks/valleys
        peaks = []
        for i in range(1, len(stress_history)-1):
            if (stress_history[i] > stress_history[i-1] and stress_history[i] > stress_history[i+1]) or \
               (stress_history[i] < stress_history[i-1] and stress_history[i] < stress_history[i+1]):
                peaks.append(stress_history[i])
        if len(peaks) < 2: return []
        # Add endpoints if they are extrema
        if stress_history[0] > stress_history[1] or stress_history[0] < stress_history[1]:
            peaks.insert(0, stress_history[0])
        if stress_history[-1] > stress_history[-2] or stress_history[-1] < stress_history[-2]:
            peaks.append(stress_history[-1])
            
        cycles = []
        stack = []
        for p in peaks:
            stack.append(p)
            while len(stack) >= 3:
                X = stack[-3]; Y = stack[-2]; Z = stack[-1]
                range_Y = abs(Y - X)
                range_Z = abs(Z - Y)
                if range_Z >= range_Y:
                    mean = (X + Y) / 2
                    cycles.append((range_Y, mean, 1.0))
                    # Remove Y
                    stack.pop(-2)
                else:
                    break
        # Residual half cycles (count 0.5)
        for i in range(len(stack)-1):
            rng = abs(stack[i+1] - stack[i])
            mean = (stack[i+1] + stack[i]) / 2
            cycles.append((rng, mean, 0.5))
        return cycles

    def cumulative_damage(self, cycles: List[Tuple[float, float, float]], Se: float) -> float:
        """Miner's Rule: D = sum(n_i / N_i). Uses Goodman correction for mean stress."""
        D = 0.0
        for rng, mean, count in cycles:
            sigma_a = rng / 2
            sigma_m = mean
            # Equivalent fully reversed stress (Goodman)
            if sigma_m >= 0:
                sigma_ar = sigma_a / (1 - sigma_m/self.Sut) if sigma_m < self.Sut else np.inf
            else:
                sigma_ar = sigma_a # Conservative for compressive mean
            
            if sigma_ar <= Se:
                N_i = np.inf
            else:
                N_i = self.life_from_stress_amplitude(sigma_ar)
            
            if N_i > 0 and N_i != np.inf:
                D += count / N_i
        return D

class FractureMechanics:
    """Linear Elastic Fracture Mechanics (LEFM) utilities."""
    @staticmethod
    def stress_intensity_factor(K_type: str, sigma: float, a: float, geometry: dict) -> float:
        """K = Y * sigma * sqrt(pi * a). Returns K_I, K_II, or K_III."""
        Y = 1.0
        if K_type == 'center_crack_plate':
            W = geometry.get('width', 2*a)
            Y = np.sqrt(W / (np.pi * a) * np.tan(np.pi * a / W))
        elif K_type == 'edge_crack_plate':
            Y = 1.12 # Approx for deep edge crack
        elif K_type == 'surface_crack_plate':
            # Newman-Raju approximation (simplified)
            a_c = geometry.get('a_over_c', 1.0)
            Q = 1 + 1.464 * a_c**1.65
            Y = 1.12 / np.sqrt(Q)
        elif K_type == 'penny_crack':
            Y = 2 / np.pi
        return Y * sigma * np.sqrt(np.pi * a)

    @staticmethod
    def paris_law(da_dN: float, C: float, m: float, delta_K: float, R: float = 0, 
                  K_th: float = 0, K_c: float = np.inf, gamma: float = 0.5) -> float:
        """da/dN = C * (delta_K_eff)^m. 
        delta_K_eff = delta_K * (1-R)^gamma (Walker) or simple closure models.
        Returns da/dN."""
        if delta_K <= K_th: return 0.0
        if delta_K >= K_c: return np.inf
        # Walker equation for R-ratio effect
        delta_K_eff = delta_K * (1 - R)**gamma
        return C * delta_K_eff**m

    @staticmethod
    def cycles_to_failure(a0: float, af: float, sigma: float, C: float, m: float, 
                          geometry_func: Callable[[float], float], 
                          steps: int = 1000) -> float:
        """Numerical integration of Paris law: N = integral(da / (C * (Y*sigma*sqrt(pi*a))^m))."""
        a_vals = np.linspace(a0, af, steps)
        N = 0.0
        for i in range(steps-1):
            a_mid = (a_vals[i] + a_vals[i+1]) / 2
            da = a_vals[i+1] - a_vals[i]
            Y = geometry_func(a_mid)
            dK = Y * sigma * np.sqrt(np.pi * a_mid)
            dadN = C * dK**m
            if dadN > 0:
                N += da / dadN
        return N

# =============================================================================
# SECTION 6: STRUCTURAL OPTIMIZATION (BEAM CROSS-SECTION)
# =============================================================================

class BeamOptimization:
    """Weight minimization of beam cross-sections subject to stress/deflection constraints."""
    def __init__(self, L: float, F: float, E: float, Sy: float, rho: float, 
                 max_deflection: float, supports: str = 'cantilever'):
        """
        L: Length, F: Tip Load, E: Modulus, Sy: Yield, rho: Density
        supports: 'cantilever' or 'simply_supported'
        """
        self.L = L; self.F = F; self.E = E; self.Sy = Sy; self.rho = rho
        self.max_def = max_deflection
        self.supports = supports

    def weight(self, x: np.ndarray) -> float:
        """Objective: Weight. x depends on section type."""
        # Implemented in subclasses
        pass

    def constraints(self, x: np.ndarray) -> np.ndarray:
        """Returns array of constraint violations (<=0 is feasible)."""
        pass

    def optimize_scipy(self, x0: np.ndarray, bounds: List[Tuple], 
                       method: str = 'SLSQP') -> dict:
        cons = ({'type': 'ineq', 'fun': lambda x: -self.constraints(x)}) # -g >= 0 -> g <= 0
        res = minimize(self.weight, x0, method=method, bounds=bounds, constraints=cons)
        return {'x': res.x, 'weight': res.fun, 'success': res.success, 'message': res.message}

class RectangularBeamOpt(BeamOptimization):
    """Optimize width (b) and height (h) of rectangular beam."""
    def weight(self, x: np.ndarray) -> float:
        b, h = x[0], x[1]
        return self.rho * b * h * self.L

    def constraints(self, x: np.ndarray) -> np.ndarray:
        b, h = x[0], x[1]
        I = b * h**3 / 12
        c = h / 2
        A = b * h
        
        if self.supports == 'cantilever':
            M_max = self.F * self.L
            delta_max = self.F * self.L**3 / (3 * self.E * I)
        elif self.supports == 'simply_supported':
            M_max = self.F * self.L / 4
            delta_max = self.F * self.L**3 / (48 * self.E * I)
        else:
            raise ValueError("Unsupported support type")
            
        sigma_max = M_max * c / I
        
        g1 = sigma_max / self.Sy - 1.0        # Stress constraint <= 0
        g2 = delta_max / self.max_def - 1.0   # Deflection constraint <= 0
        g3 = 0.1 - h/b if h/b < 0.1 else 0    # Aspect ratio constraint (h >= 0.1b)
        return np.array([g1, g2, g3])

class IBeamOpt(BeamOptimization):
    """Optimize I-Beam: [h, b_f, t_f, t_w] (Height, Flange Width, Flange Thick, Web Thick)"""
    def weight(self, x: np.ndarray) -> float:
        h, bf, tf, tw = x
        A = 2*bf*tf + (h-2*tf)*tw
        return self.rho * A * self.L

    def _section_props(self, x: np.ndarray) -> Tuple[float, float]:
        h, bf, tf, tw = x
        A = 2*bf*tf + (h-2*tf)*tw
        I = (bf*h**3 - (bf-tw)*(h-2*tf)**3) / 12
        return A, I

    def constraints(self, x: np.ndarray) -> np.ndarray:
        h, bf, tf, tw = x
        A, I = self._section_props(x)
        c = h / 2
        
        if self.supports == 'cantilever':
            M_max = self.F * self.L
            delta_max = self.F * self.L**3 / (3 * self.E * I)
        else:
            M_max = self.F * self.L / 4
            delta_max = self.F * self.L**3 / (48 * self.E * I)
            
        sigma_max = M_max * c / I
        
        g1 = sigma_max / self.Sy - 1.0
        g2 = delta_max / self.max_def - 1.0
        # Manufacturing constraints
        g3 = tw - bf/2   # tw <= bf/2 (typical)
        g4 = tf - h/10   # tf <= h/10
        g5 = 0.1 - tw/bf # tw/bf >= 0.1
        return np.array([g1, g2, g3, g4, g5])

# =============================================================================
# SECTION 7: ROTORDYNAMICS (JEFFCOTT ROTOR)
# =============================================================================

class JeffcottRotor:
    """Simple Jeffcott Rotor Model: M*xdd + C*xd + K*x = M*e*w^2*sin(wt)"""
    def __init__(self, m: float, k: float, c: float, e: float):
        self.m = m; self.k = k; self.c = c; self.e = e
        self.wn = np.sqrt(k/m)
        self.zeta = c / (2*np.sqrt(k*m))

    def critical_speed(self) -> float:
        return self.wn / (2*np.pi)

    def unbalance_response(self, omega: float) -> complex:
        """Steady state complex amplitude X = (m*e*w^2) / (k - m*w^2 + i*c*w)"""
        w = omega
        num = self.m * self.e * w**2
        den = self.k - self.m * w**2 + 1j * self.c * w
        return num / den

    def amplitude_phase(self, omega: float) -> Tuple[float, float]:
        X = self.unbalance_response(omega)
        return abs(X), np.angle(X)

    def campbell_diagram(self, omega_range: np.ndarray, 
                         bearing_stiffness_func: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Plots natural frequencies vs spin speed (whirl). 
        Simple isotropic: f_n constant. 
        Anisotropic/gyroscopic requires full 4DOF model."""
        if bearing_stiffness_func:
            k_vals = np.array([bearing_stiffness_func(w) for w in omega_range])
            wn_vals = np.sqrt(k_vals / self.m) / (2*np.pi)
        else:
            wn_vals = np.full_like(omega_range, self.wn / (2*np.pi))
        return omega_range / (2*np.pi), wn_vals

# =============================================================================
# SECTION 8: CONTACT MECHANICS (HERTZIAN)
# =============================================================================

class HertzContact:
    """Hertzian Contact Mechanics for spheres, cylinders, and general ellipsoids."""
    @staticmethod
    def equivalent_properties(E1: float, nu1: float, E2: float, nu2: float) -> Tuple[float, float]:
        """Returns (E_star, nu_star) - nu_star not used directly usually."""
        E_star = 1 / ((1-nu1**2)/E1 + (1-nu2**2)/E2)
        return E_star, 0.0

    @staticmethod
    def sphere_sphere(R1: float, R2: float, F: float, E_star: float) -> dict:
        """Contact between two spheres. R>0 convex, R<0 concave (hole)."""
        R_eq = 1 / (1/R1 + 1/R2)
        a = (3 * F * R_eq / (4 * E_star))**(1/3)
        p0 = 3 * F / (2 * np.pi * a**2)
        delta = a**2 / R_eq
        return {'contact_radius': a, 'max_pressure': p0, 'approach': delta, 'pressure_dist': lambda r: p0*np.sqrt(1-(r/a)**2) if r<=a else 0}

    @staticmethod
    def cylinder_cylinder(R1: float, R2: float, F_per_len: float, E_star: float) -> dict:
        """Line contact (2D). F_per_len = Force / Length."""
        R_eq = 1 / (1/R1 + 1/R2)
        b = np.sqrt(4 * F_per_len * R_eq / (np.pi * E_star))
        p0 = 2 * F_per_len / (np.pi * b)
        return {'half_width': b, 'max_pressure': p0, 'pressure_dist': lambda x: p0*np.sqrt(1-(x/b)**2) if abs(x)<=b else 0}

    @staticmethod
    def general_ellipsoid(R1x, R1y, R2x, R2y, F, E_star) -> dict:
        """General elliptical contact. Requires solving for ellipse semi-axes a,b via elliptic integrals.
        Simplified approximation using relative radii."""
        # Relative curvature sums
        A = 0.5 * (1/R1x + 1/R1y + 1/R2x + 1/R2y)
        B = 0.5 * np.sqrt((1/R1x - 1/R1y)**2 + (1/R2x - 1/R2y)**2 + 
                          2*(1/R1x - 1/R1y)*(1/R2x - 1/R2y)) # Simplified for aligned axes
        # Actually exact solution needs elliptic integrals E(e), K(e).
        # Placeholder for full implementation.
        k = (A - B) / (A + B) if (A+B)!=0 else 0
        # Approximate a, b
        # This is a complex topic; returning placeholder structure.
        return {'note': 'Requires elliptic integral solver for full accuracy.'}

# =============================================================================
# SECTION 9: FAILURE THEORIES (YIELD CRITERIA)
# =============================================================================

class FailureTheories:
    @staticmethod
    def von_mises(stress: StressState) -> float:
        return stress.von_mises_stress()

    @staticmethod
    def tresca(stress: StressState) -> float:
        return stress.tresca_stress()

    @staticmethod
    def principal_stresses(stress: StressState) -> np.ndarray:
        return stress.principal_stresses()[0]

    @staticmethod
    def mohr_coulomb(stress: StressState, Su: float, Sc: float) -> float:
        """Mohr-Coulomb for brittle materials. 
        Su: Tensile Ultimate, Sc: Compressive Ultimate (positive)."""
        p = stress.principal_stresses()[0]
        s1, s3 = p[0], p[2] # Max, Min principal
        # Failure if s1/Su - s3/Sc >= 1 (s3 negative)
        # Factor of Safety
        if s1 >= 0 and s3 <= 0:
            return 1 / (s1/Su - s3/Sc)
        elif s1 >= 0: # Both tensile
            return Su / s1
        else: # Both compressive
            return Sc / abs(s3)

    @staticmethod
    def modified_mohr(stress: StressState, Su: float, Sc: float, St: float) -> float:
        """Modified Mohr (for cast iron etc). St: Torsional shear strength."""
        p = stress.principal_stresses()[0]
        s1, s2, s3 = p[0], p[1], p[2]
        # Simplified check logic
        fs_list = []
        if s1 > 0: fs_list.append(Su / s1)
        if s3 < 0: fs_list.append(Sc / abs(s3))
        # Shear dominated
        tau_max = (s1 - s3) / 2
        fs_list.append(St / tau_max)
        return min(fs_list)

    @staticmethod
    def factor_of_safety(stress: StressState, theory: str, Sy: float, Su: float = None, Sc: float = None) -> float:
        """Unified FoS calculator."""
        if theory == 'von_mises':
            return Sy / stress.von_mises_stress()
        elif theory == 'tresca':
            return Sy / stress.tresca_stress()
        elif theory == 'mohr_coulomb':
            if Su is None or Sc is None: raise ValueError("Su, Sc required")
            return FailureTheories.mohr_coulomb(stress, Su, Sc)
        elif theory == 'modified_mohr':
            if Su is None or Sc is None: raise ValueError("Su, Sc required")
            St = 0.5 * Su if Su else Sy * 0.577 # Approx
            return FailureTheories.modified_mohr(stress, Su, Sc, St)
        raise ValueError(f"Unknown theory: {theory}")

# =============================================================================
# SECTION 10: DEMONSTRATION & MAIN EXECUTION BLOCK
# =============================================================================

def run_demo():
    print("="*60)
    print("MECHANICAL ENGINEERING COMPUTATIONAL SUITE - DEMO")
    print("="*60)

    # --- 1. Stress Transformations ---
    print("\n[1] STRESS TRANSFORMATIONS & FAILURE THEORIES")
    s = StressState(sigma_xx=100, sigma_yy=-50, tau_xy=40, sigma_zz=20, tau_yz=10, tau_zx=5)
    p_vals, p_vecs = s.principal_stresses()
    print(f"  Stress Tensor:\n{s.to_tensor()}")
    print(f"  Principal Stresses: {p_vals}")
    print(f"  Von Mises: {s.von_mises_stress():.2f} MPa")
    print(f"  Tresca:    {s.tresca_stress():.2f} MPa")
    print(f"  Hydrostatic: {s.hydrostatic_stress():.2f} MPa")
    
    # FoS
    Sy = 250; Su = 400; Sc = 800
    for theory in ['von_mises', 'tresca', 'mohr_coulomb']:
        fos = FailureTheories.factor_of_safety(s, theory, Sy, Su, Sc)
        print(f"  FoS ({theory}): {fos:.2f}")

    # --- 2. FEA: 2D Truss ---
    print("\n[2] FINITE ELEMENT ANALYSIS (2D TRUSS)")
    fea = FEAModel(ndim=2)
    n0 = fea.add_node([0, 0]); n1 = fea.add_node([1000, 0]); n2 = fea.add_node([500, 866])
    E, A = 200e3, 100 # MPa, mm^2
    fea.add_truss_element(n0, n1, E, A)
    fea.add_truss_element(n1, n2, E, A)
    fea.add_truss_element(n2, n0, E, A)
    fea.apply_bc(n0, 0); fea.apply_bc(n0, 1); fea.apply_bc(n1, 1) # Pin at 0, Roller at 1
    fea.apply_force(n2, 1, -10000) # 10kN Down at top
    U = fea.solve()
    print(f"  Displacements (mm): Node 2 Uy = {U[n2*2+1]:.4f}")
    forces = fea.get_element_forces(U)
    for i, f in enumerate(forces):
        print(f"  Element {i} Axial Force: {f['axial_force']:.1f} N, Stress: {f['stress']:.1f} MPa")

    # --- 3. Vibrations ---
    print("\n[3] MECHANICAL VIBRATIONS (MDOF)")
    # 2-DOF System
    M = np.diag([10, 5])
    K = np.array([[3000, -1000], [-1000, 1000]])
    C = 0.02 * M + 0.0001 * K # Rayleigh
    vib = VibrationSystem(M, K, C)
    freqs, modes = vib.modal_analysis()
    print(f"  Natural Freqs (Hz): {freqs}")
    print(f"  Mode Shapes:\n{modes}")
    zeta = vib.modal_damping_ratios(modes)
    print(f"  Modal Damping Ratios: {zeta}")
    
    # FRF
    w = np.linspace(0, 50, 500)
    H = vib.frequency_response(w, 0, 1)
    # Find peak
    peak_idx = np.argmax(np.abs(H))
    print(f"  FRF Peak (approx): {w[peak_idx]:.2f} rad/s, Mag: {np.abs(H[peak_idx]):.4f}")

    # Time Integration
    def F_t(t): return np.array([1000*np.sin(20*t), 0])
    t, u_hist, _ = vib.time_response_newmark(F_t, (0, 5), 0.01)
    print(f"  Time Response (Newmark): Max disp DOF 1 = {np.max(np.abs(u_hist[:,0])):.4f} m")

    # --- 4. Fatigue ---
    print("\n[4] FATIGUE & FRACTURE MECHANICS")
    fat = FatigueAnalysis(Sut=800, Sy=600, E=200e3, surface_finish='machined', reliability=0.999)
    Se = fat.corrected_endurance_limit(d=20)
    print(f"  Corrected Endurance Limit Se: {Se:.1f} MPa")
    
    sigma_a, sigma_m = 200, 50
    n_goodman = fat.goodman_factor(sigma_a, sigma_m, Se)
    n_gerber = fat.gerber_factor(sigma_a, sigma_m, Se)
    n_soder = fat.soderberg_factor(sigma_a, sigma_m, Se)
    print(f"  FoS (Goodman): {n_goodman:.2f}, Gerber: {n_gerber:.2f}, Soderberg: {n_soder:.2f}")
    
    # Rainflow
    hist = np.array([0, 100, -50, 150, -80, 120, 0]) * 1.0
    cycles = fat.rainflow_counting(hist)
    print(f"  Rainflow Cycles (Range, Mean, Count): {cycles}")
    D = fat.cumulative_damage(cycles, Se)
    print(f"  Miner's Damage Sum D: {D:.4f}")

    # Fracture
    fm = FractureMechanics()
    K_I = fm.stress_intensity_factor('center_crack_plate', 100, 5, {'width': 50})
    print(f"  K_I (Center Crack, sigma=100, a=5mm): {K_I:.2f} MPa*sqrt(m)")
    
    # Paris Law Integration
    C, m = 1e-12, 3.0 # Typical steel (MPa, m units)
    # geometry function for center crack Y(a)
    def Y_func(a): return np.sqrt(1 / (np.pi * a) * np.tan(np.pi * a / 50)) if a < 25 else 10
    N_f = fm.cycles_to_failure(1e-3, 10e-3, 100, C, m, Y_func)
    print(f"  Cycles to grow crack 1mm -> 10mm: {N_f:.0f} cycles")

    # --- 5. Optimization ---
    print("\n[5] STRUCTURAL OPTIMIZATION (RECTANGULAR BEAM)")
    opt = RectangularBeamOpt(L=1000, F=5000, E=200e3, Sy=250, rho=7.85e-6, max_deflection=5, supports='cantilever')
    x0 = np.array([20.0, 40.0]) # b, h
    bounds = [(5, 100), (10, 200)]
    res = opt.optimize_scipy(x0, bounds)
    if res['success']:
        b_opt, h_opt = res['x']
        print(f"  Optimal: b={b_opt:.2f}mm, h={h_opt:.2f}mm, Weight={res['weight']:.2f}kg")
        g = opt.constraints(res['x'])
        print(f"  Constraints (g<=0): Stress={g[0]:.4f}, Defl={g[1]:.4f}, Aspect={g[2]:.4f}")

    # --- 6. Rotordynamics ---
    print("\n[6] ROTORDYNAMICS (JEFFCOTT ROTOR)")
    rotor = JeffcottRotor(m=10, k=1e6, c=100, e=1e-4)
    print(f"  Critical Speed: {rotor.critical_speed():.2f} Hz")
    w_op = 3000 * 2*np.pi/60 # 3000 RPM
    amp, phase = rotor.amplitude_phase(w_op)
    print(f"  @ 3000 RPM: Amplitude={amp*1e6:.2f} um, Phase={np.degrees(phase):.1f} deg")

    # --- 7. Contact ---
    print("\n[7] CONTACT MECHANICS (HERTZ)")
    E_star, _ = HertzContact.equivalent_properties(200e3, 0.3, 200e3, 0.3)
    contact = HertzContact.sphere_sphere(50, 50, 1000, E_star) # mm, N, MPa
    print(f"  Sphere-Sphere: a={contact['contact_radius']:.3f}mm, p0={contact['max_pressure']:.1f}MPa, delta={contact['approach']:.4f}mm")

    print("\n" + "="*60)
    print("DEMO COMPLETE")
    print("="*60)

if __name__ == '__main__':
    run_demo()