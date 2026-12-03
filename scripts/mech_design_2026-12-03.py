#!/usr/bin/env python3
"""
Mechanical Engineering Computational Toolkit
============================================
Production-ready computational mechanics module covering:
- Finite Element Analysis (1D/2D elements)
- Stress/Strain Transformations & Failure Criteria
- Mechanical Vibrations (SDOF/MDOF, modal analysis)
- Fatigue & Fracture Mechanics
- Structural Optimization
- Rotordynamics & Contact Mechanics

Author: Computational Mechanics Engineer
License: MIT
"""

from __future__ import annotations
import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.integrate as integrate
from dataclasses import dataclass, field
from typing import Tuple, List, Optional, Callable, Union
from abc import ABC, abstractmethod
import warnings
import matplotlib.pyplot as plt

# =============================================================================
# UTILITY FUNCTIONS & CONSTANTS
# =============================================================================

EPS = 1e-12

def validate_3x3_matrix(M: np.ndarray, name: str = "Matrix") -> None:
    """Validate 3x3 symmetric matrix."""
    if M.shape != (3, 3):
        raise ValueError(f"{name} must be 3x3, got {M.shape}")
    if not np.allclose(M, M.T, atol=1e-10):
        warnings.warn(f"{name} is not symmetric")

def validate_positive_scalar(val: float, name: str) -> None:
    """Validate positive scalar."""
    if val <= 0:
        raise ValueError(f"{name} must be positive, got {val}")

# =============================================================================
# 1. FINITE ELEMENT ANALYSIS
# =============================================================================

class FEAModel:
    """General 1D/2D linear static FEA solver."""
    
    def __init__(self, ndim: int = 2):
        self.ndim = ndim
        self.nodes = np.empty((0, ndim))
        self.elements = []
        self.materials = {}
        self.sections = {}
        self.bcs = {}  # {dof_index: value}
        self.forces = {}  # {dof_index: value}
        self._K_global = None
        self._F_global = None
        self._displacements = None
    
    def add_node(self, coords: np.ndarray) -> int:
        """Add node, return node index."""
        coords = np.asarray(coords, dtype=float)
        if coords.shape != (self.ndim,):
            raise ValueError(f"Coordinates must be length {self.ndim}")
        self.nodes = np.vstack([self.nodes, coords])
        return len(self.nodes) - 1
    
    def add_material(self, name: str, E: float, nu: float = 0.3, rho: float = 7850) -> None:
        """Add isotropic material."""
        validate_positive_scalar(E, "Young's modulus")
        if not -1 < nu < 0.5:
            raise ValueError("Poisson's ratio must be in (-1, 0.5)")
        self.materials[name] = {'E': E, 'nu': nu, 'rho': rho}
    
    def add_truss_element(self, n1: int, n2: int, material: str, section: str) -> None:
        """Add 2D truss element."""
        self.elements.append(('truss', n1, n2, material, section))
    
    def add_beam_element(self, n1: int, n2: int, material: str, section: str) -> None:
        """Add 2D Euler-Bernoulli beam element."""
        self.elements.append(('beam', n1, n2, material, section))
    
    def add_bc(self, node: int, dof: int, value: float = 0.0) -> None:
        """Apply boundary condition. dof: 0=x, 1=y, 2=rotation (beam)."""
        global_dof = node * self.ndim + dof
        if global_dof >= self.ndim * len(self.nodes):
            raise IndexError("DOF index out of range")
        self.bcs[global_dof] = value
    
    def add_force(self, node: int, dof: int, value: float) -> None:
        """Apply nodal force."""
        global_dof = node * self.ndim + dof
        self.forces[global_dof] = self.forces.get(global_dof, 0.0) + value
    
    def _truss_stiffness(self, n1: int, n2: int, E: float, A: float) -> Tuple[np.ndarray, np.ndarray]:
        """Local to global stiffness for 2D truss (4x4)."""
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]
        L = np.hypot(x2 - x1, y2 - y1)
        if L < EPS:
            raise ValueError("Zero-length element")
        c = (x2 - x1) / L
        s = (y2 - y1) / L
        k_local = (E * A / L) * np.array([
            [ 1,  0, -1,  0],
            [ 0,  0,  0,  0],
            [-1,  0,  1,  0],
            [ 0,  0,  0,  0]
        ])
        T = np.array([
            [c, s, 0, 0],
            [-s, c, 0, 0],
            [0, 0, c, s],
            [0, 0, -s, c]
        ])
        k_global = T.T @ k_local @ T
        dofs = np.array([n1*2, n1*2+1, n2*2, n2*2+1])
        return k_global, dofs
    
    def _beam_stiffness(self, n1: int, n2: int, E: float, I: float, A: float) -> Tuple[np.ndarray, np.ndarray]:
        """Local to global stiffness for 2D Euler-Bernoulli beam (6x6)."""
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]
        L = np.hypot(x2 - x1, y2 - y1)
        if L < EPS:
            raise ValueError("Zero-length element")
        c = (x2 - x1) / L
        s = (y2 - y1) / L
        
        # Local stiffness (axial + bending)
        k_local = np.zeros((6, 6))
        # Axial
        k_local[0, 0] = k_local[3, 3] = E * A / L
        k_local[0, 3] = k_local[3, 0] = -E * A / L
        # Bending
        k_local[1, 1] = 12 * E * I / L**3
        k_local[1, 2] = 6 * E * I / L**2
        k_local[1, 4] = -12 * E * I / L**3
        k_local[1, 5] = 6 * E * I / L**2
        k_local[2, 1] = 6 * E * I / L**2
        k_local[2, 2] = 4 * E * I / L
        k_local[2, 4] = -6 * E * I / L**2
        k_local[2, 5] = 2 * E * I / L
        k_local[4, 1] = -12 * E * I / L**3
        k_local[4, 2] = -6 * E * I / L**2
        k_local[4, 4] = 12 * E * I / L**3
        k_local[4, 5] = -6 * E * I / L**2
        k_local[5, 1] = 6 * E * I / L**2
        k_local[5, 2] = 2 * E * I / L
        k_local[5, 4] = -6 * E * I / L**2
        k_local[5, 5] = 4 * E * I / L
        # Symmetrize
        k_local = (k_local + k_local.T) / 2
        
        # Transformation matrix (6x6)
        T = np.zeros((6, 6))
        T[0, 0] = T[3, 3] = c
        T[0, 1] = T[3, 4] = s
        T[1, 0] = T[4, 3] = -s
        T[1, 1] = T[4, 4] = c
        T[2, 2] = T[5, 5] = 1.0
        
        k_global = T.T @ k_local @ T
        dofs = np.array([n1*3, n1*3+1, n1*3+2, n2*3, n2*3+1, n2*3+2])
        return k_global, dofs
    
    def assemble(self) -> None:
        """Assemble global stiffness matrix and force vector."""
        ndof = self.ndim * len(self.nodes)
        self._K_global = np.zeros((ndof, ndof))
        self._F_global = np.zeros(ndof)
        
        for elem in self.elements:
            etype, n1, n2, mat_name, sec_name = elem
            mat = self.materials[mat_name]
            sec = self.sections[sec_name]
            E = mat['E']
            A = sec.get('A', 1.0)
            
            if etype == 'truss':
                k_elem, dofs = self._truss_stiffness(n1, n2, E, A)
            elif etype == 'beam':
                I = sec.get('I', 1.0)
                k_elem, dofs = self._beam_stiffness(n1, n2, E, I, A)
            else:
                continue
            
            # Assemble
            for i, dof_i in enumerate(dofs):
                self._F_global[dof_i] += self.forces.get(dof_i, 0.0)
                for j, dof_j in enumerate(dofs):
                    self._K_global[dof_i, dof_j] += k_elem[i, j]
        
        # Apply boundary conditions (penalty method)
        penalty = 1e12 * np.trace(self._K_global) / max(ndof, 1)
        for dof, val in self.bcs.items():
            self._K_global[dof, dof] += penalty
            self._F_global[dof] += penalty * val
    
    def solve(self) -> np.ndarray:
        """Solve linear system K*u = F."""
        if self._K_global is None:
            self.assemble()
        self._displacements = la.solve(self._K_global, self._F_global, assume_a='sym')
        return self._displacements.copy()
    
    def get_displacement(self, node: int, dof: int) -> float:
        """Get displacement at node DOF."""
        if self._displacements is None:
            self.solve()
        return self._displacements[node * self.ndim + dof]
    
    def get_element_forces(self, elem_index: int) -> np.ndarray:
        """Compute internal forces for element."""
        if self._displacements is None:
            self.solve()
        etype, n1, n2, mat_name, sec_name = self.elements[elem_index]
        mat = self.materials[mat_name]
        sec = self.sections[sec_name]
        E = mat['E']
        A = sec.get('A', 1.0)
        
        if etype == 'truss':
            x1, y1 = self.nodes[n1]
            x2, y2 = self.nodes[n2]
            L = np.hypot(x2 - x1, y2 - y1)
            c = (x2 - x1) / L
            s = (y2 - y1) / L
            u_local = np.array([
                c, s, 0, 0,
                0, 0, c, s
            ]) @ self._displacements[[n1*2, n1*2+1, n2*2, n2*2+1]]
            strain = (u_local[2] - u_local[0]) / L
            stress = E * strain
            force = stress * A
            return np.array([force, stress, strain])
        return np.array([0.0, 0.0, 0.0])


# =============================================================================
# 2. STRESS/STRAIN TRANSFORMATIONS & FAILURE CRITERIA
# =============================================================================

@dataclass
class StressState2D:
    """2D stress state with transformation methods."""
    sigma_x: float = 0.0
    sigma_y: float = 0.0
    tau_xy: float = 0.0
    
    def to_tensor(self) -> np.ndarray:
        """Return 2x2 stress tensor."""
        return np.array([[self.sigma_x, self.tau_xy],
                         [self.tau_xy, self.sigma_y]])
    
    def principal_stresses(self) -> Tuple[float, float]:
        """Return principal stresses (sigma1 >= sigma2)."""
        tensor = self.to_tensor()
        eigvals = la.eigvalsh(tensor)
        return float(eigvals[1]), float(eigvals[0])
    
    def principal_angles(self) -> Tuple[float, float]:
        """Return principal angles in radians (theta_p1, theta_p2)."""
        if abs(self.sigma_x - self.sigma_y) < EPS and abs(self.tau_xy) < EPS:
            return 0.0, np.pi/2
        theta_p1 = 0.5 * np.arctan2(2 * self.tau_xy, self.sigma_x - self.sigma_y)
        theta_p2 = theta_p1 + np.pi/2
        return theta_p1, theta_p2
    
    def max_shear_stress(self) -> float:
        """Maximum in-plane shear stress."""
        s1, s2 = self.principal_stresses()
        return abs(s1 - s2) / 2
    
    def mohr_circle(self) -> Tuple[float, float]:
        """Return (center, radius) of Mohr's circle."""
        center = (self.sigma_x + self.sigma_y) / 2
        radius = np.sqrt(((self.sigma_x - self.sigma_y)/2)**2 + self.tau_xy**2)
        return center, radius
    
    def transform(self, theta: float) -> 'StressState2D':
        """Transform stress state by angle theta (radians, CCW)."""
        c = np.cos(theta)
        s = np.sin(theta)
        c2 = c*c
        s2 = s*s
        cs = c*s
        sigma_x_p = self.sigma_x*c2 + self.sigma_y*s2 + 2*self.tau_xy*cs
        sigma_y_p = self.sigma_x*s2 + self.sigma_y*c2 - 2*self.tau_xy*cs
        tau_xy_p = (self.sigma_y - self.sigma_x)*cs + self.tau_xy*(c2 - s2)
        return StressState2D(sigma_x_p, sigma_y_p, tau_xy_p)
    
    def von_mises(self) -> float:
        """Von Mises equivalent stress (2D plane stress)."""
        return np.sqrt(self.sigma_x**2 - self.sigma_x*self.sigma_y + self.sigma_y**2 + 3*self.tau_xy**2)
    
    def tresca(self) -> float:
        """Tresca equivalent stress (max shear * 2)."""
        s1, s2 = self.principal_stresses()
        return max(abs(s1), abs(s2), abs(s1-s2))
    
    def safety_factor(self, Sy: float, theory: str = 'von_mises') -> float:
        """Factor of safety against yielding."""
        if theory.lower() == 'von_mises':
            seq = self.von_mises()
        elif theory.lower() == 'tresca':
            seq = self.tresca()
        elif theory.lower() == 'max_principal':
            s1, _ = self.principal_stresses()
            seq = abs(s1)
        else:
            raise ValueError(f"Unknown theory: {theory}")
        return Sy / seq if seq > EPS else float('inf')


@dataclass
class StrainState2D:
    """2D strain state."""
    epsilon_x: float = 0.0
    epsilon_y: float = 0.0
    gamma_xy: float = 0.0  # Engineering shear strain
    
    def to_tensor(self) -> np.ndarray:
        return np.array([[self.epsilon_x, self.gamma_xy/2],
                         [self.gamma_xy/2, self.epsilon_y]])
    
    def principal_strains(self) -> Tuple[float, float]:
        eigvals = la.eigvalsh(self.to_tensor())
        return float(eigvals[1]), float(eigvals[0])
    
    def max_shear_strain(self) -> float:
        e1, e2 = self.principal_strains()
        return abs(e1 - e2)


def hooke_2d(stress: StressState2D, E: float, nu: float, plane_stress: bool = True) -> StrainState2D:
    """Generalized Hooke's law for 2D isotropic."""
    validate_positive_scalar(E, "E")
    if not -1 < nu < 0.5:
        raise ValueError("nu must be in (-1, 0.5)")
    if plane_stress:
        eps_x = (stress.sigma_x - nu * stress.sigma_y) / E
        eps_y = (stress.sigma_y - nu * stress.sigma_x) / E
        gam_xy = stress.tau_xy * 2 * (1 + nu) / E
    else:  # plane strain
        denom = (1 + nu) * (1 - 2*nu)
        eps_x = ((1-nu)*stress.sigma_x - nu*stress.sigma_y) / (E * denom)
        eps_y = ((1-nu)*stress.sigma_y - nu*stress.sigma_x) / (E * denom)
        gam_xy = stress.tau_xy * 2 * (1 + nu) / E
    return StrainState2D(eps_x, eps_y, gam_xy)


# =============================================================================
# 3. MECHANICAL VIBRATIONS
# =============================================================================

@dataclass
class SDOFSystem:
    """Single Degree of Freedom mass-spring-damper."""
    m: float = 1.0
    k: float = 1.0
    c: float = 0.0
    
    def __post_init__(self):
        validate_positive_scalar(self.m, "mass")
        validate_positive_scalar(self.k, "stiffness")
        if self.c < 0:
            raise ValueError("Damping must be non-negative")
    
    @property
    def wn(self) -> float:
        """Natural frequency (rad/s)."""
        return np.sqrt(self.k / self.m)
    
    @property
    def zeta(self) -> float:
        """Damping ratio."""
        return self.c / (2 * np.sqrt(self.m * self.k))
    
    @property
    def wd(self) -> float:
        """Damped natural frequency."""
        if self.zeta >= 1:
            return 0.0
        return self.wn * np.sqrt(1 - self.zeta**2)
    
    def response_free(self, x0: float, v0: float, t: np.ndarray) -> np.ndarray:
        """Free vibration response."""
        z = self.zeta
        wn = self.wn
        if z < 1:  # Underdamped
            wd = self.wd
            A = x0
            B = (v0 + z*wn*x0) / wd
            return np.exp(-z*wn*t) * (A*np.cos(wd*t) + B*np.sin(wd*t))
        elif z == 1:  # Critically damped
            return (x0 + (v0 + wn*x0)*t) * np.exp(-wn*t)
        else:  # Overdamped
            s1 = -wn*(z - np.sqrt(z**2-1))
            s2 = -wn*(z + np.sqrt(z**2-1))
            A = (v0 - s2*x0) / (s1 - s2)
            B = x0 - A
            return A*np.exp(s1*t) + B*np.exp(s2*t)
    
    def response_harmonic(self, F0: float, omega: float, t: np.ndarray, 
                          x0: float = 0.0, v0: float = 0.0) -> np.ndarray:
        """Response to harmonic force F0*cos(omega*t)."""
        wn = self.wn
        z = self.zeta
        r = omega / wn
        # Steady-state amplitude and phase
        denom = np.sqrt((1 - r**2)**2 + (2*z*r)**2)
        X = F0 / self.k / denom
        phi = np.arctan2(2*z*r, 1 - r**2)
        # Total response = transient + steady-state
        x_ss = X * np.cos(omega*t - phi)
        # Transient from initial conditions minus steady-state initial conditions
        x0_adj = x0 - x_ss[0]
        v0_adj = v0 + X*omega*np.sin(phi)
        x_tr = self.response_free(x0_adj, v0_adj, t)
        return x_tr + x_ss
    
    def frequency_response(self, omega_range: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Magnitude and phase of FRF H(omega) = X/F."""
        wn = self.wn
        z = self.zeta
        r = omega_range / wn
        denom = (1 - r**2) + 1j * 2*z*r
        H = 1 / (self.k * denom)
        return np.abs(H), np.angle(H)


class MDOFSystem:
    """Multi-DOF linear vibration system: M*x'' + C*x' + K*x = F(t)."""
    
    def __init__(self, M: np.ndarray, K: np.ndarray, C: Optional[np.ndarray] = None):
        self.M = np.asarray(M, dtype=float)
        self.K = np.asarray(K, dtype=float)
        self.n = self.M.shape[0]
        if self.M.shape != (self.n, self.n) or self.K.shape != (self.n, self.n):
            raise ValueError("M and K must be square n×n")
        if C is None:
            self.C = np.zeros((self.n, self.n))
        else:
            self.C = np.asarray(C, dtype=float)
            if self.C.shape != (self.n, self.n):
                raise ValueError("C must be n×n")
        self._modal = None
    
    def modal_analysis(self, normalize: str = 'mass') -> Tuple[np.ndarray, np.ndarray]:
        """Solve undamped eigenproblem K*phi = w^2 M*phi."""
        eigvals, eigvecs = la.eigh(self.K, self.M)
        wn = np.sqrt(np.maximum(eigvals, 0))
        phi = eigvecs
        if normalize == 'mass':
            # Mass-normalize: phi^T M phi = I
            for i in range(self.n):
                modal_mass = phi[:, i].T @ self.M @ phi[:, i]
                phi[:, i] /= np.sqrt(modal_mass)
        elif normalize == 'max':
            phi = phi / np.max(np.abs(phi), axis=0)
        self._modal = (wn, phi)
        return wn, phi
    
    def forced_response_modal(self, F: Callable[[float], np.ndarray], 
                              t: np.ndarray, x0: np.ndarray, v0: np.ndarray,
                              zeta: Optional[np.ndarray] = None) -> np.ndarray:
        """Modal superposition for forced response (proportional damping assumed)."""
        if self._modal is None:
            self.modal_analysis()
        wn, phi = self._modal
        if zeta is None:
            zeta = np.zeros(self.n)
        
        # Transform to modal coordinates
        q0 = phi.T @ self.M @ x0
        qd0 = phi.T @ self.M @ v0
        
        nsteps = len(t)
        x = np.zeros((self.n, nsteps))
        for i in range(self.n):
            wi = wn[i]
            zi = zeta[i]
            # Modal force
            Fi = phi[:, i].T @ np.array([F(tk) for tk in t])  # (nsteps,)
            # Solve SDOF for each mode
            if wi > EPS:
                sys = SDOFSystem(m=1.0, k=wi**2, c=2*zi*wi)
                qi = sys.response_free(q0[i], qd0[i], t)
                # Add forced response via convolution (Duhamel)
                for j in range(1, nsteps):
                    dt = t[j] - t[j-1]
                    # Simple trapezoidal integration for demonstration
                    qi[j] += np.trapz(Fi[:j+1] * sys.response_free(0, 1, t[:j+1]-t[j]), t[:j+1])
            else:
                qi = np.zeros_like(t)
            x += np.outer(phi[:, i], qi)
        return x
    
    def state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return state-space matrices (A, B, C, D) for dx/dt = Ax + Bu, y = Cx + Du."""
        n = self.n
        A = np.zeros((2*n, 2*n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -la.solve(self.M, self.K)
        A[n:, n:] = -la.solve(self.M, self.C)
        B = np.zeros((2*n, n))
        B[n:, :] = la.solve(self.M, np.eye(n))
        C = np.hstack([np.eye(n), np.zeros((n, n))])
        D = np.zeros((n, n))
        return A, B, C, D


# =============================================================================
# 4. FATIGUE & FRACTURE MECHANICS
# =============================================================================

@dataclass
class SNCurve:
    """Basquin S-N curve: sigma_a = sigma_f * (2N)^b."""
    sigma_f: float  # Fatigue strength coefficient (MPa)
    b: float        # Fatigue strength exponent (negative)
    Se: float       # Endurance limit (MPa), optional
    N_transition: float = 1e6  # Transition cycles
    
    def stress_amplitude(self, N: float) -> float:
        """Stress amplitude for N cycles to failure."""
        if N <= 0:
            raise ValueError("N must be positive")
        if N >= self.N_transition and self.Se > 0:
            return self.Se
        return self.sigma_f * (2*N)**self.b
    
    def cycles_to_failure(self, sigma_a: float) -> float:
        """Cycles to failure for given stress amplitude."""
        if sigma_a <= self.Se and self.Se > 0:
            return float('inf')
        return 0.5 * (sigma_a / self.sigma_f)**(1/self.b)
    
    def goodman_correction(self, sigma_a: float, sigma_m: float, Sut: float) -> float:
        """Goodman mean stress correction: sigma_ar = sigma_a / (1 - sigma_m/Sut)."""
        if sigma_m >= Sut:
            return float('inf')
        return sigma_a / (1 - sigma_m/Sut)
    
    def gerber_correction(self, sigma_a: float, sigma_m: float, Sut: float) -> float:
        """Gerber parabolic correction."""
        if sigma_m >= Sut:
            return float('inf')
        return sigma_a / (1 - (sigma_m/Sut)**2)
    
    def morrow_correction(self, sigma_a: float, sigma_m: float, sigma_f: float) -> float:
        """Morrow mean stress correction."""
        return sigma_a / (1 - sigma_m/sigma_f)


@dataclass
class CrackGrowth:
    """Paris' Law crack growth: da/dN = C*(ΔK)^m."""
    C: float    # Paris constant (MPa√m units)
    m: float    # Paris exponent
    K_th: float = 0.0  # Threshold ΔK
    K_IC: float = 100.0  # Fracture toughness
    
    def dadN(self, delta_K: float) -> float:
        """Crack growth rate per cycle."""
        if delta_K <= self.K_th:
            return 0.0
        return self.C * delta_K**self.m
    
    def delta_K(self, sigma: float, a: float, geometry: str = 'center_crack') -> float:
        """Stress intensity factor range for common geometries."""
        if geometry == 'center_crack':  # Center crack in infinite plate
            return sigma * np.sqrt(np.pi * a)
        elif geometry == 'edge_crack':  # Edge crack in semi-infinite plate
            return 1.12 * sigma * np.sqrt(np.pi * a)
        elif geometry == 'compact_tension':  # Compact tension specimen
            W = 1.0  # normalized
            alpha = a/W
            f = (2+alpha)*(0.886+4.64*alpha-13.32*alpha**2+14.72*alpha**3-5.6*alpha**4) / (1-alpha)**1.5
            return sigma * np.sqrt(np.pi * a) * f
        else:
            raise ValueError(f"Unknown geometry: {geometry}")
    
    def cycles_to_failure(self, a0: float, ac: float, sigma: float, 
                          geometry: str = 'center_crack', steps: int = 1000) -> float:
        """Integrate Paris law from a0 to ac."""
        if a0 >= ac:
            return 0.0
        a_vals = np.linspace(a0, ac, steps)
        da = a_vals[1] - a_vals[0]
        N = 0.0
        for a in a_vals[:-1]:
            dK = self.delta_K(sigma, a, geometry)
            rate = self.dadN(dK)
            if rate > 0:
                N += da / rate
        return N


# =============================================================================
# 5. STRUCTURAL OPTIMIZATION
# =============================================================================

class BeamOptimization:
    """Weight minimization of beam cross-section subject to stress/deflection constraints."""
    
    def __init__(self, L: float, P: float, E: float, Sy: float, rho: float = 7850,
                 max_deflection: Optional[float] = None):
        self.L = L
        self.P = P
        self.E = E
        self.Sy = Sy
        self.rho = rho
        self.max_deflection = max_deflection
    
    def rectangular_section(self, b: float, h: float) -> dict:
        """Properties for rectangular section."""
        A = b * h
        I = b * h**3 / 12
        c = h / 2
        return {'A': A, 'I': I, 'c': c, 'Z': I/c}
    
    def circular_section(self, d: float) -> dict:
        """Properties for solid circular section."""
        A = np.pi * d**2 / 4
        I = np.pi * d**4 / 64
        c = d / 2
        return {'A': A, 'I': I, 'c': c, 'Z': I/c}
    
    def weight(self, sec_props: dict) -> float:
        """Weight of beam."""
        return self.rho * self.L * sec_props['A'] * 9.81  # Newtons
    
    def max_stress(self, sec_props: dict) -> float:
        """Maximum bending stress for cantilever with tip load."""
        M_max = self.P * self.L
        return M_max * sec_props['c'] / sec_props['I']
    
    def tip_deflection(self, sec_props: dict) -> float:
        """Tip deflection for cantilever with tip load."""
        return self.P * self.L**3 / (3 * self.E * sec_props['I'])
    
    def objective_rect(self, x: np.ndarray) -> float:
        """Objective: weight for rectangular section [b, h]."""
        b, h = x
        if b <= 0 or h <= 0:
            return 1e12
        sec = self.rectangular_section(b, h)
        return self.weight(sec)
    
    def constraints_rect(self, x: np.ndarray) -> np.ndarray:
        """Constraints: stress <= Sy, deflection <= max_deflection."""
        b, h = x
        sec = self.rectangular_section(b, h)
        constraints = []
        # Stress constraint
        stress = self.max_stress(sec)
        constraints.append(self.Sy - stress)
        # Deflection constraint
        if self.max_deflection is not None:
            delta = self.tip_deflection(sec)
            constraints.append(self.max_deflection - delta)
        return np.array(constraints)
    
    def optimize_rectangular(self, bounds: Tuple[Tuple[float, float], Tuple[float, float]] = 
                             ((0.01, 0.5), (0.01, 0.5)),
                             method: str = 'SLSQP') -> dict:
        """Optimize rectangular cross-section."""
        cons = [{'type': 'ineq', 'fun': lambda x: c} for c in self.constraints_rect(np.array([0.1, 0.1]))]
        # Dynamic constraints
        def con_stress(x):
            sec = self.rectangular_section(x[0], x[1])
            return self.Sy - self.max_stress(sec)
        def con_deflection(x):
            if self.max_deflection is None:
                return 1.0
            sec = self.rectangular_section(x[0], x[1])
            return self.max_deflection - self.tip_deflection(sec)
        
        constraints = [{'type': 'ineq', 'fun': con_stress}]
        if self.max_deflection is not None:
            constraints.append({'type': 'ineq', 'fun': con_deflection})
        
        result = opt.minimize(self.objective_rect, x0=[0.1, 0.2], bounds=bounds,
                              constraints=constraints, method=method)
        if not result.success:
            warnings.warn(f"Optimization failed: {result.message}")
        b_opt, h_opt = result.x
        sec = self.rectangular_section(b_opt, h_opt)
        return {
            'b': b_opt, 'h': h_opt,
            'weight': self.weight(sec),
            'max_stress': self.max_stress(sec),
            'deflection': self.tip_deflection(sec),
            'success': result.success
        }


# =============================================================================
# 6. ROTORDYNAMICS & CONTACT MECHANICS
# =============================================================================

@dataclass
class JeffcottRotor:
    """Simple Jeffcott rotor model."""
    m: float       # Disk mass
    k: float       # Shaft stiffness
    c: float = 0.0 # Damping
    e: float = 0.0 # Eccentricity
    Omega: float = 0.0 # Rotational speed (rad/s)
    
    def critical_speed(self) -> float:
        """First critical speed (rad/s)."""
        return np.sqrt(self.k / self.m)
    
    def unbalance_response(self) -> Tuple[float, float]:
        """Steady-state amplitude and phase at current Omega."""
        wn = self.critical_speed()
        z = self.c / (2 * np.sqrt(self.m * self.k))
        r = self.Omega / wn
        denom = np.sqrt((1 - r**2)**2 + (2*z*r)**2)
        X = self.e * r**2 / denom
        phi = np.arctan2(2*z*r, 1 - r**2)
        return X, phi
    
    def campbell_diagram(self, Omega_range: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Whirl frequencies vs. rotational speed (simplified)."""
        # Forward and backward whirl for damped isotropic rotor
        wn = self.critical_speed()
        z = self.c / (2 * np.sqrt(self.m * self.k))
        w_fwd = np.sqrt(wn**2 + (self.Omega*z)**2) + self.Omega*z  # Approx
        w_bwd = np.sqrt(wn**2 + (self.Omega*z)**2) - self.Omega*z
        return w_fwd, w_bwd


@dataclass
class HertzContact:
    """Hertzian contact mechanics for sphere-on-plane or sphere-sphere."""
    E1: float
    nu1: float
    E2: float
    nu2: float
    R1: float  # Radius 1 (positive for convex, negative for concave)
    R2: float  # Radius 2
    
    def __post_init__(self):
        validate_positive_scalar(self.E1, "E1")
        validate_positive_scalar(self.E2, "E2")
        if not (-1 < self.nu1 < 0.5 and -1 < self.nu2 < 0.5):
            raise ValueError("Poisson's ratios must be in (-1, 0.5)")
    
    @property
    def E_star(self) -> float:
        """Effective modulus."""
        return 1 / ((1-self.nu1**2)/self.E1 + (1-self.nu2**2)/self.E2)
    
    @property
    def R_star(self) -> float:
        """Effective radius."""
        return 1 / (1/self.R1 + 1/self.R2)
    
    def contact_radius(self, F: float) -> float:
        """Contact radius for normal force F."""
        return (3 * F * self.R_star / (4 * self.E_star))**(1/3)
    
    def max_pressure(self, F: float) -> float:
        """Maximum contact pressure (Hertz pressure)."""
        a = self.contact_radius(F)
        return 3 * F / (2 * np.pi * a**2)
    
    def approach(self, F: float) -> float:
        """Normal approach (displacement) under load F."""
        a = self.contact_radius(F)
        return a**2 / self.R_star
    
    def max_shear_stress(self, F: float) -> Tuple[float, float]:
        """Max shear stress and its depth for sphere-on-plane."""
        a = self.contact_radius(F)
        p0 = self.max_pressure(F)
        # For sphere-on-plane, max shear ~0.31*p0 at z=0.48*a
        tau_max = 0.31 * p0
        depth = 0.48 * a
        return tau_max, depth


# =============================================================================
# 7. FAILURE THEORIES (3D)
# =============================================================================

def principal_stresses_3d(sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute principal stresses and directions for 3D stress tensor."""
    validate_3x3_matrix(sigma, "Stress tensor")
    eigvals, eigvecs = la.eigh(sigma)
    # Sort descending
    idx = np.argsort(eigvals)[::-1]
    return eigvals[idx], eigvecs[:, idx]


def von_mises_3d(sigma: np.ndarray) -> float:
    """Von Mises equivalent stress for 3D tensor."""
    validate_3x3_matrix(sigma)
    s = sigma - np.trace(sigma)/3 * np.eye(3)
    return np.sqrt(1.5 * np.sum(s**2))


def tresca_3d(sigma: np.ndarray) -> float:
    """Tresca equivalent stress (max shear * 2)."""
    p1, p2, p3 = principal_stresses_3d(sigma)[0]
    return max(abs(p1-p2), abs(p2-p3), abs(p3-p1))


def mohr_coulomb(sigma: np.ndarray, c: float, phi: float) -> float:
    """Mohr-Coulomb failure criterion (for soils/rock)."""
    p1, p3 = principal_stresses_3d(sigma)[0][[0, -1]]
    return p1 - p3 * np.tan(np.radians(45 + phi/2))**2 - 2*c*np.tan(np.radians(45 + phi/2))


# =============================================================================
# DEMONSTRATION & TESTING
# =============================================================================

def demo_fea():
    """Demo: 2D truss analysis."""
    print("\n=== FEA Demo: 2D Truss ===")
    model = FEAModel(ndim=2)
    model.add_material('steel', E=200e9, nu=0.3)
    model.sections['rod'] = {'A': 1e-4}
    
    # Simple 3-bar truss
    n0 = model.add_node([0, 0])
    n1 = model.add_node([1, 0])
    n2 = model.add_node([0.5, 1])
    
    model.add_truss_element(n0, n1, 'steel', 'rod')
    model.add_truss_element(n0, n2, 'steel', 'rod')
    model.add_truss_element(n1, n2, 'steel', 'rod')
    
    # BCs: pin at n0, roller at n1 (y fixed)
    model.add_bc(n0, 0, 0)
    model.add_bc(n0, 1, 0)
    model.add_bc(n1, 1, 0)
    
    # Load at n2: -10kN vertical
    model.add_force(n2, 1, -10e3)
    
    u = model.solve()
    print(f"Displacement at node 2: x={u[4]:.6f} m, y={u[5]:.6f} m")
    
    for i in range(3):
        force, stress, strain = model.get_element_forces(i)
        print(f"Element {i}: Force={force:.1f} N, Stress={stress/1e6:.2f} MPa")


def demo_stress_transform():
    """Demo: Stress transformation and failure criteria."""
    print("\n=== Stress Transformation Demo ===")
    stress = StressState2D(sigma_x=100, sigma_y=-50, tau_xy=30)  # MPa
    print(f"Original: σx={stress.sigma_x}, σy={stress.sigma_y}, τxy={stress.tau_xy} MPa")
    
    s1, s2 = stress.principal_stresses()
    print(f"Principal stresses: σ1={s1:.2f}, σ2={s2:.2f} MPa")
    print(f"Max shear: {stress.max_shear_stress():.2f} MPa")
    print(f"Von Mises: {stress.von_mises():.2f} MPa")
    print(f"Tresca: {stress.tresca():.2f} MPa")
    
    # Safety factor for steel Sy=250 MPa
    print(f"FS (Von Mises): {stress.safety_factor(250, 'von_mises'):.2f}")
    print(f"FS (Tresca): {stress.safety_factor(250, 'tresca'):.2f}")


def demo_vibrations():
    """Demo: SDOF and MDOF vibrations."""
    print("\n=== Vibrations Demo ===")
    # SDOF
    sys = SDOFSystem(m=10, k=1e5, c=50)
    print(f"SDOF: ωn={sys.wn:.2f} rad/s, ζ={sys.zeta:.3f}, ωd={sys.wd:.2f} rad/s")
    
    t = np.linspace(0, 2, 200)
    x_free = sys.response_free(x0=0.01, v0=0, t=t)
    print(f"Free response at t=2s: {x_free[-1]:.6f} m")
    
    # MDOF: 2-DOF system
    M = np.diag([2.0, 1.0])
    K = np.array([[3e5, -1e5], [-1e5, 1e5]])
    mdof = MDOFSystem(M, K)
    wn, phi = mdof.modal_analysis()
    print(f"MDOF natural frequencies: {wn} rad/s")
    print(f"Mode shapes:\n{phi}")


def demo_fatigue():
    """Demo: Fatigue analysis."""
    print("\n=== Fatigue Demo ===")
    # 4340 steel approx
    sn = SNCurve(sigma_f=1500, b=-0.09, Se=600, N_transition=1e6)  # MPa
    print(f"Stress at 1e5 cycles: {sn.stress_amplitude(1e5):.1f} MPa")
    print(f"Cycles at 800 MPa: {sn.cycles_to_failure(800):.0f}")
    
    # Mean stress correction
    sigma_a = 400
    sigma_m = 100
    Sut = 1200
    print(f"Goodman equivalent: {sn.goodman_correction(sigma_a, sigma_m, Sut):.1f} MPa")
    print(f"Gerber equivalent: {sn.gerber_correction(sigma_a, sigma_m, Sut):.1f} MPa")
    
    # Crack growth
    cg = CrackGrowth(C=3e-12, m=3.0, K_th=5, K_IC=80)  # MPa√m
    N = cg.cycles_to_failure(0.001, 0.01, 200, 'center_crack')  # a0=1mm, ac=10mm, σ=200MPa
    print(f"Cycles to grow crack 1mm→10mm at 200 MPa: {N:.0f}")


def demo_optimization():
    """Demo: Beam optimization."""
    print("\n=== Optimization Demo ===")
    opt = BeamOptimization(L=2.0, P=5000, E=200e9, Sy=250e6, max_deflection=0.01)
    result = opt.optimize_rectangular()
    print(f"Optimal rectangular: b={result['b']:.4f} m, h={result['h']:.4f} m")
    print(f"Weight: {result['weight']:.1f} N")
    print(f"Max stress: {result['max_stress']/1e6:.1f} MPa (limit {250} MPa)")
    print(f"Deflection: {result['deflection']*1000:.2f} mm (limit {10} mm)")


def demo_rotordynamics():
    """Demo: Rotordynamics."""
    print("\n=== Rotordynamics Demo ===")
    rotor = JeffcottRotor(m=10, k=1e6, c=200, e=1e-4)
    print(f"Critical speed: {rotor.critical_speed():.1f} rad/s ({rotor.critical_speed()*60/(2*np.pi):.0f} RPM)")
    
    rotor.Omega = rotor.critical_speed() * 0.8
    X, phi = rotor.unbalance_response()
    print(f"At 0.8× critical: Amplitude={X*1e6:.2f} μm, Phase={np.degrees(phi):.1f}°")


def demo_contact():
    """Demo: Hertz contact."""
    print("\n=== Contact Mechanics Demo ===")
    # Steel ball on steel plate
    contact = HertzContact(E1=200e9, nu1=0.3, E2=200e9, nu2=0.3, R1=0.01, R2=np.inf)
    F = 1000  # N
    a = contact.contact_radius(F)
    p0 = contact.max_pressure(F)
    delta = contact.approach(F)
    tau_max, depth = contact.max_shear_stress(F)
    print(f"Force: {F} N")
    print(f"Contact radius: {a*1000:.3f} mm")
    print(f"Max pressure: {p0/1e6:.1f} MPa")
    print(f"Approach: {delta*1e6:.2f} μm")
    print(f"Max shear: {tau_max/1e6:.1f} MPa at depth {depth*1000:.3f} mm")


def demo_failure_3d():
    """Demo: 3D failure criteria."""
    print("\n=== 3D Failure Criteria Demo ===")
    # Stress tensor (MPa)
    sigma = np.array([[100, 30, 0],
                      [30, -50, 20],
                      [0, 20, 20]])
    p, v = principal_stresses_3d(sigma)
    print(f"Principal stresses: {p} MPa")
    print(f"Von Mises: {von_mises_3d(sigma):.1f} MPa")
    print(f"Tresca: {tresca_3d(sigma):.1f} MPa")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    np.set_printoptions(precision=4, suppress=True)
    
    print("=" * 60)
    print("MECHANICAL ENGINEERING COMPUTATIONAL TOOLKIT")
    print("=" * 60)
    
    demo_fea()
    demo_stress_transform()
    demo_vibrations()
    demo_fatigue()
    demo_optimization()
    demo_rotordynamics()
    demo_contact()
    demo_failure_3d()
    
    print("\n" + "=" * 60)
    print("ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY")
    print("=" * 60)