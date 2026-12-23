"""
Computational Mechanics Toolkit
===============================
A production-ready Python library for Applied Mechanics, Solid Mechanics, and Mechanical Design.
Covers: FEA, Stress/Strain, Vibrations, Fatigue/Fracture, Optimization, Rotordynamics, Contact Mechanics.

Author: Computational Mechanics Division
License: MIT
Version: 2.0.0
"""

from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from scipy import linalg, optimize, sparse
from scipy.sparse.linalg import eigsh
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, List, Dict, Any
from abc import ABC, abstractmethod
import warnings
import math

# =============================================================================
# CORE MATERIAL & SECTION PROPERTIES
# =============================================================================

@dataclass(frozen=True)
class Material:
    """Linear elastic isotropic material properties."""
    name: str
    E: float          # Young's modulus [Pa]
    nu: float         # Poisson's ratio [-]
    rho: float = 7850.0    # Density [kg/m^3]
    Sy: float = 250e6      # Yield strength [Pa]
    Su: float = 400e6      # Ultimate tensile strength [Pa]
    Se: float = 200e6      # Endurance limit [Pa] (fully reversed, R=-1)
    K_IC: float = 50e6     # Fracture toughness [Pa*sqrt(m)]
    C_paris: float = 1e-12 # Paris law coefficient [m/cycle/(MPa*sqrt(m))^m]
    m_paris: float = 3.0   # Paris law exponent [-]
    alpha: float = 12e-6   # CTE [1/K]

    def __post_init__(self):
        if not (0 <= self.nu < 0.5):
            raise ValueError("Poisson's ratio must be in [0, 0.5)")
        if self.E <= 0:
            raise ValueError("Young's modulus must be positive")

    @property
    def G(self) -> float:
        """Shear modulus [Pa]."""
        return self.E / (2 * (1 + self.nu))

    @property
    def K(self) -> float:
        """Bulk modulus [Pa]."""
        return self.E / (3 * (1 - 2 * self.nu))

    @property
    def lambda_lame(self) -> float:
        """Lame's first parameter [Pa]."""
        return self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))


@dataclass(frozen=True)
class BeamSection:
    """Beam cross-section properties."""
    A: float      # Cross-sectional area [m^2]
    Iy: float     # Second moment of area about y-axis [m^4]
    Iz: float     # Second moment of area about z-axis [m^4]
    J: float      # Torsional constant [m^4]
    ry: float     # Radius of gyration about y [m]
    rz: float     # Radius of gyration about z [m]

    @classmethod
    def rectangular(cls, b: float, h: float) -> BeamSection:
        """Rectangular section: b=width (y), h=height (z)."""
        A = b * h
        Iy = b * h**3 / 12
        Iz = h * b**3 / 12
        # Approximate torsional constant for rectangle
        if h >= b:
            J = b * h**3 * (1/3 - 0.21 * b/h * (1 - b**4/(12*h**4)))
        else:
            J = h * b**3 * (1/3 - 0.21 * h/b * (1 - h**4/(12*b**4)))
        return cls(A, Iy, Iz, J, np.sqrt(Iy/A), np.sqrt(Iz/A))

    @classmethod
    def circular(cls, d: float) -> BeamSection:
        """Solid circular section."""
        A = np.pi * d**2 / 4
        I = np.pi * d**4 / 64
        J = np.pi * d**4 / 32
        r = np.sqrt(I / A)
        return cls(A, I, I, J, r, r)

    @classmethod
    def hollow_circular(cls, do: float, di: float) -> BeamSection:
        """Hollow circular section."""
        A = np.pi * (do**2 - di**2) / 4
        I = np.pi * (do**4 - di**4) / 64
        J = np.pi * (do**4 - di**4) / 32
        r = np.sqrt(I / A)
        return cls(A, I, I, J, r, r)

    @classmethod
    def i_section(cls, h: float, b: float, tf: float, tw: float) -> BeamSection:
        """I-section: h=depth, b=flange width, tf=flange thickness, tw=web thickness."""
        A = 2 * b * tf + (h - 2*tf) * tw
        Iy = (b * h**3 - (b - tw) * (h - 2*tf)**3) / 12
        Iz = 2 * (tf * b**3 / 12) + (h - 2*tf) * tw**3 / 12
        # Torsional constant approximation (thin-walled)
        J = (2 * b * tf**3 + (h - 2*tf) * tw**3) / 3
        return cls(A, Iy, Iz, J, np.sqrt(Iy/A), np.sqrt(Iz/A))


# =============================================================================
# FINITE ELEMENT ANALYSIS
# =============================================================================

class FEAModel:
    """Base class for Finite Element Models."""

    def __init__(self, ndof_per_node: int):
        self.ndof_per_node = ndof_per_node
        self.nodes: NDArray = np.empty((0, 3))        # Node coordinates
        self.elements: List[Dict] = []                # Element connectivity & properties
        self.bcs: Dict[int, float] = {}               # Boundary conditions {dof: value}
        self.forces: Dict[int, float] = {}            # Applied forces {dof: value}
        self.K_global: Optional[sparse.csr_matrix] = None
        self.F_global: Optional[NDArray] = None
        self.U_global: Optional[NDArray] = None

    def add_node(self, x: float, y: float = 0.0, z: float = 0.0) -> int:
        """Add node, return node index."""
        self.nodes = np.vstack([self.nodes, [x, y, z]])
        return len(self.nodes) - 1

    def apply_bc(self, dof: int, value: float = 0.0):
        """Apply boundary condition (essential)."""
        self.bcs[dof] = value

    def apply_force(self, dof: int, value: float):
        """Apply nodal force (natural BC)."""
        self.forces[dof] = self.forces.get(dof, 0.0) + value

    def assemble(self):
        """Assemble global stiffness matrix and force vector."""
        ndof = len(self.nodes) * self.ndof_per_node
        K = sparse.lil_matrix((ndof, ndof))
        F = np.zeros(ndof)

        for elem in self.elements:
            ke = elem['stiffness']()
            dofs = elem['dofs']
            for i, di in enumerate(dofs):
                F[di] += elem.get('force', np.zeros(len(dofs)))[i]
                for j, dj in enumerate(dofs):
                    K[di, dj] += ke[i, j]

        # Apply point forces
        for dof, val in self.forces.items():
            F[dof] += val

        self.K_global = K.tocsr()
        self.F_global = F

    def solve(self) -> NDArray:
        """Solve KU = F with boundary conditions."""
        if self.K_global is None:
            self.assemble()

        K = self.K_global.copy()
        F = self.F_global.copy()
        ndof = K.shape[0]

        # Penalty method for essential BCs
        penalty = 1e12 * np.max(np.abs(K.diagonal()))
        for dof, val in self.bcs.items():
            K[dof, dof] += penalty
            F[dof] += penalty * val

        self.U_global = sparse.linalg.spsolve(K, F)
        return self.U_global

    def get_element_results(self, elem_idx: int) -> Dict[str, NDArray]:
        """Get element internal forces/stresses."""
        raise NotImplementedError


class TrussElement:
    """2D/3D Truss element (linear elastic)."""

    def __init__(self, n1: int, n2: int, material: Material, A: float):
        self.n1 = n1
        self.n2 = n2
        self.material = material
        self.A = A

    def stiffness_matrix(self, coords: NDArray) -> Tuple[NDArray, NDArray]:
        """Return (ke, dofs) in global coordinates."""
        x1, y1, z1 = coords[self.n1]
        x2, y2, z2 = coords[self.n2]
        dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
        L = np.sqrt(dx**2 + dy**2 + dz**2)
        if L == 0:
            raise ValueError("Zero-length element")

        # Direction cosines
        cx, cy, cz = dx/L, dy/L, dz/L
        c = np.array([cx, cy, cz, -cx, -cy, -cz])

        # Local stiffness
        ke_local = self.material.E * self.A / L * np.array([[1, -1], [-1, 1]])

        # Transformation to global (6x6)
        T = np.outer(c, c)
        ke_global = T * ke_local[0,0]  # Since ke_local is rank-1 scaled

        dofs = np.array([
            self.n1*3, self.n1*3+1, self.n1*3+2,
            self.n2*3, self.n2*3+1, self.n2*3+2
        ])
        return ke_global, dofs

    def axial_force(self, coords: NDArray, U: NDArray) -> float:
        """Compute axial force in element."""
        ke, dofs = self.stiffness_matrix(coords)
        u_elem = U[dofs]
        f_local = self.material.E * self.A / self._length(coords) * (u_elem[3] - u_elem[0])
        return f_local

    def _length(self, coords: NDArray) -> float:
        p1, p2 = coords[self.n1], coords[self.n2]
        return np.linalg.norm(p2 - p1)


class BeamElement:
    """2D Euler-Bernoulli Beam Element (3 DOF/node: ux, uy, theta_z)."""

    def __init__(self, n1: int, n2: int, material: Material, section: BeamSection):
        self.n1 = n1
        self.n2 = n2
        self.material = material
        self.section = section

    def stiffness_matrix(self, coords: NDArray) -> Tuple[NDArray, NDArray]:
        """Return (ke_6x6, dofs) in global coordinates."""
        x1, y1 = coords[self.n1, 0], coords[self.n1, 1]
        x2, y2 = coords[self.n2, 0], coords[self.n2, 1]
        dx, dy = x2 - x1, y2 - y1
        L = np.sqrt(dx**2 + dy**2)
        if L == 0:
            raise ValueError("Zero-length element")

        cx, cy = dx/L, dy/L

        # Local stiffness matrix (6x6) for Euler-Bernoulli beam
        E, I, A = self.material.E, self.section.Iz, self.section.A
        ke_local = np.zeros((6, 6))

        # Axial
        ke_local[0, 0] = ke_local[3, 3] = E * A / L
        ke_local[0, 3] = ke_local[3, 0] = -E * A / L

        # Bending
        k_bend = E * I / L**3
        ke_local[1, 1] = ke_local[4, 4] = 12 * k_bend
        ke_local[1, 4] = ke_local[4, 1] = -12 * k_bend
        ke_local[1, 2] = ke_local[2, 1] = 6 * k_bend * L
        ke_local[1, 5] = ke_local[5, 1] = -6 * k_bend * L
        ke_local[4, 2] = ke_local[2, 4] = -6 * k_bend * L
        ke_local[4, 5] = ke_local[5, 4] = 6 * k_bend * L
        ke_local[2, 2] = 4 * E * I / L
        ke_local[5, 5] = 4 * E * I / L
        ke_local[2, 5] = ke_local[5, 2] = 2 * E * I / L

        # Transformation matrix (local -> global)
        T = np.zeros((6, 6))
        R = np.array([[cx, cy, 0], [-cy, cx, 0], [0, 0, 1]])
        T[0:3, 0:3] = R
        T[3:6, 3:6] = R

        ke_global = T.T @ ke_local @ T

        dofs = np.array([
            self.n1*3, self.n1*3+1, self.n1*3+2,
            self.n2*3, self.n2*3+1, self.n2*3+2
        ])
        return ke_global, dofs

    def internal_forces(self, coords: NDArray, U: NDArray) -> Dict[str, float]:
        """Return {N, V, M1, M2} in local coordinates."""
        ke, dofs = self.stiffness_matrix(coords)
        u_elem = U[dofs]
        f_local = ke @ u_elem  # This is in global, need to transform to local
        # Simplified: extract from local stiffness * local displacements
        x1, y1 = coords[self.n1, 0], coords[self.n1, 1]
        x2, y2 = coords[self.n2, 0], coords[self.n2, 1]
        dx, dy = x2 - x1, y2 - y1
        L = np.sqrt(dx**2 + dy**2)
        cx, cy = dx/L, dy/L
        R = np.array([[cx, cy, 0], [-cy, cx, 0], [0, 0, 1]])
        T = np.block([[R, np.zeros((3,3))], [np.zeros((3,3)), R]])
        u_local = T @ u_elem
        f_local = np.array([
            self.material.E * self.section.A / L * (u_local[3] - u_local[0]),
            12 * self.material.E * self.section.Iz / L**3 * (u_local[4] - u_local[1])
            + 6 * self.material.E * self.section.Iz / L**2 * (u_local[2] + u_local[5]),
            6 * self.material.E * self.section.Iz / L**2 * (u_local[4] - u_local[1])
            + 4 * self.material.E * self.section.Iz / L * u_local[2]
            + 2 * self.material.E * self.section.Iz / L * u_local[5],
        ])
        return {'N': f_local[0], 'V': f_local[1], 'M1': f_local[2], 'M2': -f_local[2]}


class FEATruss(FEAModel):
    """2D/3D Truss FEA Model."""

    def __init__(self):
        super().__init__(ndof_per_node=3)
        self.truss_elements: List[TrussElement] = []

    def add_element(self, n1: int, n2: int, material: Material, A: float):
        elem = TrussElement(n1, n2, material, A)
        self.truss_elements.append(elem)
        self.elements.append({'elem': elem, 'type': 'truss'})

    def assemble(self):
        ndof = len(self.nodes) * 3
        K = sparse.lil_matrix((ndof, ndof))
        F = np.zeros(ndof)

        for te in self.truss_elements:
            ke, dofs = te.stiffness_matrix(self.nodes)
            for i, di in enumerate(dofs):
                for j, dj in enumerate(dofs):
                    K[di, dj] += ke[i, j]

        for dof, val in self.forces.items():
            F[dof] += val

        self.K_global = K.tocsr()
        self.F_global = F

    def get_element_results(self, elem_idx: int) -> Dict[str, float]:
        te = self.truss_elements[elem_idx]
        F_axial = te.axial_force(self.nodes, self.U_global)
        sigma = F_axial / te.A
        return {'axial_force': F_axial, 'stress': sigma, 'strain': sigma / te.material.E}


class FEABeam2D(FEAModel):
    """2D Beam FEA Model (Euler-Bernoulli)."""

    def __init__(self):
        super().__init__(ndof_per_node=3)
        self.beam_elements: List[BeamElement] = []

    def add_element(self, n1: int, n2: int, material: Material, section: BeamSection):
        elem = BeamElement(n1, n2, material, section)
        self.beam_elements.append(elem)
        self.elements.append({'elem': elem, 'type': 'beam'})

    def assemble(self):
        ndof = len(self.nodes) * 3
        K = sparse.lil_matrix((ndof, ndof))
        F = np.zeros(ndof)

        for be in self.beam_elements:
            ke, dofs = be.stiffness_matrix(self.nodes)
            for i, di in enumerate(dofs):
                for j, dj in enumerate(dofs):
                    K[di, dj] += ke[i, j]

        for dof, val in self.forces.items():
            F[dof] += val

        self.K_global = K.tocsr()
        self.F_global = F

    def get_element_results(self, elem_idx: int) -> Dict[str, float]:
        be = self.beam_elements[elem_idx]
        return be.internal_forces(self.nodes, self.U_global)


# =============================================================================
# STRESS & STRAIN TRANSFORMATIONS
# =============================================================================

class StressState:
    """3D Stress state with transformation and failure criteria."""

    def __init__(self, sigma_x: float, sigma_y: float, sigma_z: float,
                 tau_xy: float = 0, tau_yz: float = 0, tau_zx: float = 0):
        self.tensor = np.array([
            [sigma_x, tau_xy, tau_zx],
            [tau_xy, sigma_y, tau_yz],
            [tau_zx, tau_yz, sigma_z]
        ], dtype=float)

    @classmethod
    def from_voigt(cls, voigt: NDArray) -> StressState:
        """Create from Voigt notation [sx, sy, sz, txy, tyz, tzx]."""
        return cls(voigt[0], voigt[1], voigt[2], voigt[3], voigt[4], voigt[5])

    def to_voigt(self) -> NDArray:
        return np.array([self.tensor[0,0], self.tensor[1,1], self.tensor[2,2],
                         self.tensor[0,1], self.tensor[1,2], self.tensor[0,2]])

    @property
    def principal_stresses(self) -> NDArray:
        """Principal stresses (sigma_1 >= sigma_2 >= sigma_3)."""
        eigvals = linalg.eigvalsh(self.tensor)
        return np.sort(eigvals)[::-1]

    @property
    def principal_directions(self) -> NDArray:
        """Principal directions (columns are eigenvectors)."""
        eigvals, eigvecs = linalg.eigh(self.tensor)
        idx = np.argsort(eigvals)[::-1]
        return eigvecs[:, idx]

    @property
    def von_mises(self) -> float:
        """Von Mises equivalent stress."""
        s = self.tensor
        return np.sqrt(0.5 * (
            (s[0,0]-s[1,1])**2 + (s[1,1]-s[2,2])**2 + (s[2,2]-s[0,0])**2
            + 6*(s[0,1]**2 + s[1,2]**2 + s[2,0]**2)
        ))

    @property
    def tresca(self) -> float:
        """Tresca equivalent stress (max shear stress * 2)."""
        p = self.principal_stresses
        return p[0] - p[2]

    @property
    def hydrostatic(self) -> float:
        """Hydrostatic stress."""
        return np.trace(self.tensor) / 3

    @property
    def deviatoric(self) -> StressState:
        """Deviatoric stress tensor."""
        p = self.hydrostatic
        dev_tensor = self.tensor - p * np.eye(3)
        return StressState(dev_tensor[0,0], dev_tensor[1,1], dev_tensor[2,2],
                           dev_tensor[0,1], dev_tensor[1,2], dev_tensor[2,0])

    def mohr_circles(self) -> List[Tuple[float, float]]:
        """Return list of (center, radius) for three Mohr's circles."""
        p = self.principal_stresses
        circles = [
            ((p[0]+p[1])/2, abs(p[0]-p[1])/2),
            ((p[1]+p[2])/2, abs(p[1]-p[2])/2),
            ((p[0]+p[2])/2, abs(p[0]-p[2])/2),
        ]
        return circles

    def transform(self, Q: NDArray) -> StressState:
        """Transform stress tensor by rotation matrix Q (3x3)."""
        sigma_prime = Q @ self.tensor @ Q.T
        return StressState(sigma_prime[0,0], sigma_prime[1,1], sigma_prime[2,2],
                           sigma_prime[0,1], sigma_prime[1,2], sigma_prime[2,0])

    def rotate_about_axis(self, axis: str, angle: float) -> StressState:
        """Rotate stress state about global axis by angle (rad)."""
        c, s = np.cos(angle), np.sin(angle)
        if axis == 'x':
            Q = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        elif axis == 'y':
            Q = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        elif axis == 'z':
            Q = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        else:
            raise ValueError("Axis must be 'x', 'y', or 'z'")
        return self.transform(Q)

    def check_yield(self, material: Material, theory: str = 'von_mises') -> Tuple[bool, float]:
        """Check yielding, return (yielded, factor_of_safety)."""
        if theory == 'von_mises':
            sigma_eq = self.von_mises
            Sy = material.Sy
        elif theory == 'tresca':
            sigma_eq = self.tresca
            Sy = material.Sy
        elif theory == 'rankine':
            sigma_eq = self.principal_stresses[0]
            Sy = material.Su
        else:
            raise ValueError("Theory: 'von_mises', 'tresca', 'rankine'")
        fos = Sy / sigma_eq if sigma_eq > 0 else np.inf
        return sigma_eq >= Sy, fos


class StrainState:
    """3D Strain state with transformation."""

    def __init__(self, eps_x: float, eps_y: float, eps_z: float,
                 gamma_xy: float = 0, gamma_yz: float = 0, gamma_zx: float = 0):
        # Tensor shear strains = engineering shear / 2
        self.tensor = np.array([
            [eps_x, gamma_xy/2, gamma_zx/2],
            [gamma_xy/2, eps_y, gamma_yz/2],
            [gamma_zx/2, gamma_yz/2, eps_z]
        ], dtype=float)

    @property
    def principal_strains(self) -> NDArray:
        eigvals = linalg.eigvalsh(self.tensor)
        return np.sort(eigvals)[::-1]

    def to_voigt(self) -> NDArray:
        t = self.tensor
        return np.array([t[0,0], t[1,1], t[2,2], 2*t[0,1], 2*t[1,2], 2*t[2,0]])

    @classmethod
    def from_stress(cls, stress: StressState, material: Material) -> StrainState:
        """Hooke's law for isotropic linear elasticity."""
        E, nu = material.E, material.nu
        s = stress.tensor
        eps_tensor = (1+nu)/E * s - nu/E * np.trace(s) * np.eye(3)
        return cls(eps_tensor[0,0], eps_tensor[1,1], eps_tensor[2,2],
                   2*eps_tensor[0,1], 2*eps_tensor[1,2], 2*eps_tensor[2,0])


# =============================================================================
# MECHANICAL VIBRATIONS
# =============================================================================

@dataclass
class ModalResults:
    """Results from modal analysis."""
    frequencies: NDArray        # Natural frequencies [Hz]
    omegas: NDArray             # Natural frequencies [rad/s]
    modes: NDArray              # Mode shapes (columns)
    modal_mass: NDArray         # Generalized modal mass
    modal_stiffness: NDArray    # Generalized modal stiffness


class VibrationSystem:
    """Multi-DOF vibration system: M*x'' + C*x' + K*x = F(t)."""

    def __init__(self, M: NDArray, K: NDArray, C: Optional[NDArray] = None):
        """
        Initialize vibration system.
        M, K: (n,n) mass and stiffness matrices
        C: (n,n) damping matrix (optional, defaults to Rayleigh)
        """
        self.M = np.asarray(M, dtype=float)
        self.K = np.asarray(K, dtype=float)
        self.n = self.M.shape[0]
        if self.M.shape != (self.n, self.n) or self.K.shape != (self.n, self.n):
            raise ValueError("M and K must be square matrices of same size")
        if C is not None:
            self.C = np.asarray(C, dtype=float)
        else:
            self.C = np.zeros((self.n, self.n))
        self._modal: Optional[ModalResults] = None

    def modal_analysis(self, num_modes: Optional[int] = None) -> ModalResults:
        """Solve generalized eigenvalue problem K*phi = omega^2*M*phi."""
        if num_modes is None or num_modes >= self.n:
            # Full solution
            omegas2, phi = linalg.eigh(self.K, self.M)
            omegas = np.sqrt(np.maximum(omegas2, 0))
        else:
            # Sparse solution for largest eigenvalues (smallest frequencies)
            # shift-invert for smallest eigenvalues
            omegas2, phi = eigsh(self.K, k=num_modes, M=self.M, sigma=0, which='LM')
            omegas = np.sqrt(np.maximum(omegas2, 0))
            # Sort ascending
            idx = np.argsort(omegas)
            omegas = omegas[idx]
            phi = phi[:, idx]

        # Normalize modes w.r.t. mass matrix (modal mass = 1)
        modal_mass = np.diag(phi.T @ self.M @ phi)
        phi_norm = phi / np.sqrt(modal_mass)
        modal_mass = np.ones_like(modal_mass)
        modal_stiffness = np.diag(phi_norm.T @ self.K @ phi_norm)

        self._modal = ModalResults(
            frequencies=omegas / (2*np.pi),
            omegas=omegas,
            modes=phi_norm,
            modal_mass=modal_mass,
            modal_stiffness=modal_stiffness
        )
        return self._modal

    def frequency_response(self, omega: NDArray, F: NDArray,
                           damping_ratio: float = 0.01) -> NDArray:
        """Steady-state frequency response X(omega) = H(omega)*F."""
        # Assume proportional damping if not provided
        if np.allclose(self.C, 0) and self._modal is not None:
            self._build_rayleigh_damping(damping_ratio)

        H = np.zeros((self.n, len(omega)), dtype=complex)
        for i, w in enumerate(omega):
            Z = -w**2 * self.M + 1j*w * self.C + self.K
            H[:, i] = linalg.solve(Z, F, assume_a='sym')
        return H

    def _build_rayleigh_damping(self, zeta: float, omega1_idx: int = 0, omega2_idx: int = -1):
        """Build Rayleigh damping C = alpha*M + beta*K."""
        if self._modal is None:
            self.modal_analysis()
        w1 = self._modal.omegas[omega1_idx]
        w2 = self._modal.omegas[omega2_idx]
        alpha = 2 * zeta * w1 * w2 / (w1 + w2)
        beta = 2 * zeta / (w1 + w2)
        self.C = alpha * self.M + beta * self.K

    def time_response(self, t_span: Tuple[float, float], F_func: Callable[[float], NDArray],
                      x0: Optional[NDArray] = None, v0: Optional[NDArray] = None,
                      method: str = 'RK45', max_step: float = 0.01) -> solve_ivp:
        """Transient response via state-space integration."""
        if x0 is None:
            x0 = np.zeros(self.n)
        if v0 is None:
            v0 = np.zeros(self.n)

        def state_ode(t, y):
            x = y[:self.n]
            v = y[self.n:]
            a = linalg.solve(self.M, F_func(t) - self.C @ v - self.K @ x, assume_a='sym')
            return np.concatenate([v, a])

        y0 = np.concatenate([x0, v0])
        return solve_ivp(state_ode, t_span, y0, method=method, max_step=max_step,
                         dense_output=True, rtol=1e-8, atol=1e-10)

    def SDOF_response(self, m: float, k: float, c: float,
                      F0: float, omega: float, t: NDArray) -> NDArray:
        """Analytical SDOF steady-state response to F0*sin(omega*t)."""
        wn = np.sqrt(k/m)
        zeta = c / (2*np.sqrt(k*m))
        r = omega / wn
        mag = 1 / np.sqrt((1-r**2)**2 + (2*zeta*r)**2)
        phase = np.arctan2(2*zeta*r, 1-r**2)
        return F0/k * mag * np.sin(omega*t - phase)


# =============================================================================
# FATIGUE & FRACTURE MECHANICS
# =============================================================================

class FatigueAnalysis:
    """Fatigue life prediction using S-N curves and cumulative damage."""

    def __init__(self, material: Material):
        self.mat = material

    def SN_curve_stress_life(self, N: NDArray) -> NDArray:
        """Basquin's equation: sigma_a = sigma_f' * (2N)^b"""
        # Approximate from Se and Su
        sigma_f_prime = self.mat.Su * 1.5  # Typical approximation
        b = -0.085  # Typical for steels
        return sigma_f_prime * (2*N)**b

    def goodman_factor(self, sigma_a: float, sigma_m: float) -> float:
        """Goodman mean stress correction: sigma_ar = sigma_a / (1 - sigma_m/Su)"""
        if sigma_m >= self.mat.Su:
            return np.inf
        return sigma_a / (1 - sigma_m / self.mat.Su)

    def gerber_factor(self, sigma_a: float, sigma_m: float) -> float:
        """Gerber parabolic correction."""
        if sigma_m >= self.mat.Su:
            return np.inf
        return sigma_a / (1 - (sigma_m / self.mat.Su)**2)

    def soderberg_factor(self, sigma_a: float, sigma_m: float) -> float:
        """Soderberg (yield-based) correction."""
        if sigma_m >= self.mat.Sy:
            return np.inf
        return sigma_a / (1 - sigma_m / self.mat.Sy)

    def morrow_factor(self, sigma_a: float, sigma_m: float, sigma_f_prime: float = None) -> float:
        """Morrow mean stress correction."""
        if sigma_f_prime is None:
            sigma_f_prime = self.mat.Su * 1.5
        if sigma_m >= sigma_f_prime:
            return np.inf
        return sigma_a / (1 - sigma_m / sigma_f_prime)

    def equivalent_amplitude(self, sigma_a: float, sigma_m: float,
                             theory: str = 'goodman') -> float:
        """Return equivalent fully-reversed stress amplitude."""
        theories = {
            'goodman': self.goodman_factor,
            'gerber': self.gerber_factor,
            'soderberg': self.soderberg_factor,
            'morrow': self.morrow_factor,
        }
        if theory not in theories:
            raise ValueError(f"Theory must be one of {list(theories.keys())}")
        return theories[theory](sigma_a, sigma_m)

    def rainflow_counting(self, stress_history: NDArray) -> List[Tuple[float, float]]:
        """Simplified rainflow cycle counting (returns list of (sigma_a, sigma_m))."""
        # Turning points
        peaks = []
        for i in range(1, len(stress_history)-1):
            if (stress_history[i] > stress_history[i-1] and stress_history[i] > stress_history[i+1]) or \
               (stress_history[i] < stress_history[i-1] and stress_history[i] < stress_history[i+1]):
                peaks.append(stress_history[i])
        if len(peaks) < 2:
            return []

        # Simple range-pair counting (not full ASTM E1049)
        cycles = []
        for i in range(len(peaks)-1):
            s_max = max(peaks[i], peaks[i+1])
            s_min = min(peaks[i], peaks[i+1])
            sigma_a = (s_max - s_min) / 2
            sigma_m = (s_max + s_min) / 2
            if sigma_a > 0:
                cycles.append((sigma_a, sigma_m))
        return cycles

    def miner_damage(self, cycles: List[Tuple[float, float]], theory: str = 'goodman') -> float:
        """Miner's rule cumulative damage."""
        D = 0.0
        for sigma_a, sigma_m in cycles:
            sigma_ar = self.equivalent_amplitude(sigma_a, sigma_m, theory)
            # Basquin inverse: N = 0.5 * (sigma_ar / sigma_f')^(1/b)
            sigma_f_prime = self.mat.Su * 1.5
            b = -0.085
            if sigma_ar <= 0:
                continue
            N = 0.5 * (sigma_ar / sigma_f_prime)**(1/b)
            if N > 1e6:  # Endurance limit
                continue
            D += 1 / N
        return D

    def life_cycles(self, sigma_a: float, sigma_m: float = 0, theory: str = 'goodman') -> float:
        """Predict cycles to failure for constant amplitude."""
        sigma_ar = self.equivalent_amplitude(sigma_a, sigma_m, theory)
        if sigma_ar <= self.mat.Se:
            return np.inf
        sigma_f_prime = self.mat.Su * 1.5
        b = -0.085
        return 0.5 * (sigma_ar / sigma_f_prime)**(1/b)


class FractureMechanics:
    """Linear Elastic Fracture Mechanics (LEFM)."""

    def __init__(self, material: Material):
        self.mat = material

    def K_I(self, sigma: float, a: float, geometry: str = 'center_crack', **kwargs) -> float:
        """Mode I Stress Intensity Factor."""
        if geometry == 'center_crack':
            # Infinite plate with center crack length 2a
            return sigma * np.sqrt(np.pi * a)
        elif geometry == 'edge_crack':
            # Semi-infinite plate with edge crack length a
            return 1.12 * sigma * np.sqrt(np.pi * a)
        elif geometry == 'compact_tension':
            # Compact tension specimen
            W = kwargs.get('W', 1.0)
            alpha = a / W
            f = (2 + alpha) / (1 - alpha)**1.5 * (0.886 + 4.64*alpha - 13.32*alpha**2 +
                                                    14.72*alpha**3 - 5.6*alpha**4)
            return sigma * np.sqrt(np.pi * a) * f
        elif geometry == 'surface_crack':
            # Semi-elliptical surface crack (Newman-Raju approx at deepest point)
            c = kwargs.get('c', a)  # half-length
            aspect = a / c
            phi = 0  # deepest point
            M = 1.12 - 0.23*aspect + 10.6*aspect**2 - 21.7*aspect**3 + 30.4*aspect**4
            return M * sigma * np.sqrt(np.pi * a / self._E(aspect))
        else:
            raise ValueError("Geometry: 'center_crack', 'edge_crack', 'compact_tension', 'surface_crack'")

    def _E(self, aspect: float) -> float:
        """Complete elliptic integral of 2nd kind approx."""
        return 1 + 1.464*(aspect**1.65)

    def critical_crack_size(self, sigma: float, geometry: str = 'center_crack', **kwargs) -> float:
        """Critical crack size for fracture."""
        K_IC = self.mat.K_IC
        if geometry == 'center_crack':
            return (K_IC / (sigma * np.sqrt(np.pi)))**2
        elif geometry == 'edge_crack':
            return (K_IC / (1.12 * sigma * np.sqrt(np.pi)))**2
        else:
            # Numerical solution
            def f(a): return self.K_I(sigma, a, geometry, **kwargs) - K_IC
            return optimize.brentq(f, 1e-6, 1.0)

    def paris_law_growth(self, delta_K: float, R: float = 0) -> float:
        """Paris law da/dN = C * (delta_K)^m."""
        if delta_K <= 0:
            return 0.0
        # Walker modification for R-ratio effect
        gamma = 0.5  # typical for steels
        delta_K_eff = delta_K * (1 - R)**gamma
        return self.mat.C_paris * delta_K_eff**self.mat.m_paris

    def cycles_to_failure(self, a0: float, sigma: float, geometry: str = 'center_crack',
                          **kwargs) -> float:
        """Integrate Paris law to get cycles to critical crack size."""
        a_crit = self.critical_crack_size(sigma, geometry, **kwargs)
        if a0 >= a_crit:
            return 0.0

        def integrand(a):
            dK = self.K_I(sigma, a, geometry, **kwargs)  # Assume R=0 for simplicity
            return 1 / self.paris_law_growth(dK)

        # Numerical integration
        a_vals = np.linspace(a0, a_crit, 1000)
        da_dN = np.array([self.paris_law_growth(self.K_I(sigma, a, geometry, **kwargs)) for a in a_vals])
        # Avoid division by zero
        da_dN[da_dN == 0] = np.inf
        N = np.trapz(1/da_dN, a_vals)
        return N


# =============================================================================
# STRUCTURAL OPTIMIZATION
# =============================================================================

class BeamOptimization:
    """Weight minimization of beam cross-sections subject to constraints."""

    def __init__(self, material: Material, length: float, loads: Dict[str, float],
                 constraints: Dict[str, float]):
        """
        loads: {'F': transverse force, 'M': moment, 'P': axial, 'T': torque}
        constraints: {'sigma_max': allowable stress, 'delta_max': max deflection,
                      'buckling': True/False, 'frequency_min': min natural freq}
        """
        self.mat = material
        self.L = length
        self.loads = loads
        self.cons = constraints

    def rectangular_weight(self, b: float, h: float) -> float:
        """Weight of rectangular beam."""
        sec = BeamSection.rectangular(b, h)
        return self.mat.rho * sec.A * self.L * 9.81  # [N]

    def circular_weight(self, d: float) -> float:
        sec = BeamSection.circular(d)
        return self.mat.rho * sec.A * self.L * 9.81

    def hollow_circular_weight(self, do: float, di: float) -> float:
        sec = BeamSection.hollow_circular(do, di)
        return self.mat.rho * sec.A * self.L * 9.81

    def rectangular_constraints(self, b: float, h: float) -> Dict[str, float]:
        """Check constraints for rectangular section."""
        sec = BeamSection.rectangular(b, h)
        F = self.loads.get('F', 0)
        M = self.loads.get('M', 0)
        P = self.loads.get('P', 0)
        T = self.loads.get('T', 0)

        # Bending stress
        sigma_b = M * (h/2) / sec.Iy if M != 0 else 0
        # Axial stress
        sigma_a = P / sec.A if P != 0 else 0
        # Shear stress (torsion)
        tau_t = T * (h/2) / sec.J if T != 0 else 0
        # Transverse shear (max)
        tau_v = 1.5 * F / sec.A if F != 0 else 0

        sigma_max = sigma_a + sigma_b
        tau_max = np.sqrt(tau_t**2 + tau_v**2)
        von_mises = np.sqrt(sigma_max**2 + 3*tau_max**2)

        # Deflection (cantilever with tip load)
        delta = F * self.L**3 / (3 * self.mat.E * sec.Iy) if F != 0 else 0

        # Buckling (Euler, pinned-pinned)
        P_cr = np.pi**2 * self.mat.E * sec.Iy / self.L**2 if self.cons.get('buckling', False) else np.inf

        # Natural frequency (cantilever, first mode)
        freq = 1.875**2 / (2*np.pi) * np.sqrt(self.mat.E * sec.Iy / (self.mat.rho * sec.A * self.L**4))

        return {
            'von_mises': von_mises,
            'delta': delta,
            'P_cr': P_cr,
            'freq': freq,
            'weight': self.rectangular_weight(b, h)
        }

    def optimize_rectangular(self, bounds: Tuple[Tuple[float, float], Tuple[float, float]],
                             method: str = 'SLSQP') -> optimize.OptimizeResult:
        """Minimize weight subject to constraints."""
        cons = []

        def objective(x):
            b, h = x
            return self.rectangular_weight(b, h)

        def stress_con(x):
            b, h = x
            c = self.rectangular_constraints(b, h)
            return self.cons['sigma_max'] - c['von_mises']

        def delta_con(x):
            b, h = x
            c = self.rectangular_constraints(b, h)
            return self.cons.get('delta_max', np.inf) - c['delta']

        def buckling_con(x):
            b, h = x
            c = self.rectangular_constraints(b, h)
            P = self.loads.get('P', 0)
            return c['P_cr'] - P * 1.5  # Safety factor 1.5

        def freq_con(x):
            b, h = x
            c = self.rectangular_constraints(b, h)
            return c['freq'] - self.cons.get('frequency_min', 0)

        cons.append({'type': 'ineq', 'fun': stress_con})
        if 'delta_max' in self.cons:
            cons.append({'type': 'ineq', 'fun': delta_con})
        if self.cons.get('buckling', False):
            cons.append({'type': 'ineq', 'fun': buckling_con})
        if 'frequency_min' in self.cons:
            cons.append({'type': 'ineq', 'fun': freq_con})

        # Initial guess
        x0 = [(bounds[0][0]+bounds[0][1])/2, (bounds[1][0]+bounds[1][1])/2]

        return optimize.minimize(objective, x0, bounds=bounds, constraints=cons,
                                 method=method, options={'maxiter': 500, 'ftol': 1e-8})


class GeneticOptimizer:
    """Simple Genetic Algorithm for structural optimization."""

    def __init__(self, objective: Callable[[NDArray], float],
                 bounds: List[Tuple[float, float]],
                 constraints: Optional[List[Callable[[NDArray], float]]] = None,
                 pop_size: int = 50, mutation_rate: float = 0.1,
                 crossover_rate: float = 0.8, elitism: int = 2):
        self.objective = objective
        self.bounds = np.array(bounds)
        self.constraints = constraints or []
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.n_vars = len(bounds)
        self.population = self._init_population()
        self.best_history = []

    def _init_population(self) -> NDArray:
        return np.random.uniform(self.bounds[:, 0], self.bounds[:, 1],
                                 (self.pop_size, self.n_vars))

    def _fitness(self, x: NDArray) -> float:
        """Penalty method for constraints."""
        penalty = 0.0
        for con in self.constraints:
            violation = -con(x)
            if violation > 0:
                penalty += 1e6 * violation**2
        return self.objective(x) + penalty

    def _selection(self, fitness: NDArray) -> NDArray:
        """Tournament selection."""
        idx = np.random.choice(self.pop_size, size=3, replace=False)
        return self.population[idx[np.argmin(fitness[idx])]]

    def _crossover(self, p1: NDArray, p2: NDArray) -> Tuple[NDArray, NDArray]:
        if np.random.rand() > self.crossover_rate:
            return p1.copy(), p2.copy()
        alpha = np.random.rand()
        c1 = alpha * p1 + (1 - alpha) * p2
        c2 = alpha * p2 + (1 - alpha) * p1
        return np.clip(c1, self.bounds[:, 0], self.bounds[:, 1]), \
               np.clip(c2, self.bounds[:, 0], self.bounds[:, 1])

    def _mutate(self, x: NDArray) -> NDArray:
        for i in range(self.n_vars):
            if np.random.rand() < self.mutation_rate:
                delta = np.random.normal(0, 0.1 * (self.bounds[i,1] - self.bounds[i,0]))
                x[i] = np.clip(x[i] + delta, self.bounds[i,0], self.bounds[i,1])
        return x

    def evolve(self, generations: int = 100) -> Tuple[NDArray, float]:
        for gen in range(generations):
            fitness = np.array([self._fitness(ind) for ind in self.population])
            elite_idx = np.argsort(fitness)[:self.elitism]
            new_pop = self.population[elite_idx].copy()

            while len(new_pop) < self.pop_size:
                p1 = self._selection(fitness)
                p2 = self._selection(fitness)
                c1, c2 = self._crossover(p1, p2)
                new_pop = np.vstack([new_pop, self._mutate(c1)])
                if len(new_pop) < self.pop_size:
                    new_pop = np.vstack([new_pop, self._mutate(c2)])

            self.population = new_pop[:self.pop_size]
            best_idx = np.argmin(fitness)
            self.best_history.append((self.population[best_idx].copy(), fitness[best_idx]))

        best_idx = np.argmin([self._fitness(ind) for ind in self.population])
        return self.population[best_idx], self._fitness(self.population[best_idx])


# =============================================================================
# ROTORDYNAMICS
# =============================================================================

@dataclass
class RotorResults:
    """Results from rotordynamic analysis."""
    critical_speeds: NDArray      # [rad/s]
    modes: NDArray                # Mode shapes
    unbalance_response: NDArray   # Complex amplitude vs speed
    stability: bool               # True if stable


class JeffcottRotor:
    """Jeffcott rotor model with anisotropic bearings."""

    def __init__(self, m: float, kx: float, ky: float,
                 cx: float = 0, cy: float = 0,
                 e: float = 0, phi: float = 0):
        """
        m: disc mass [kg]
        kx, ky: bearing stiffness in x,y [N/m]
        cx, cy: bearing damping in x,y [N*s/m]
        e: eccentricity [m]
        phi: phase angle [rad]
        """
        self.m = m
        self.kx = kx
        self.ky = ky
        self.cx = cx
        self.cy = cy
        self.e = e
        self.phi = phi

    def critical_speeds(self) -> NDArray:
        """Undamped critical speeds [rad/s]."""
        return np.array([np.sqrt(self.kx/self.m), np.sqrt(self.ky/self.m)])

    def frequency_response(self, omega: NDArray) -> NDArray:
        """Complex displacement response to unbalance."""
        X = np.zeros(len(omega), dtype=complex)
        Y = np.zeros(len(omega), dtype=complex)
        for i, w in enumerate(omega):
            Zx = -w**2 * self.m + 1j*w * self.cx + self.kx
            Zy = -w**2 * self.m + 1j*w * self.cy + self.ky
            F0 = self.m * self.e * w**2
            X[i] = F0 * np.exp(1j*self.phi) / Zx
            Y[i] = F0 * np.exp(1j*self.phi) / Zy
        return X, Y

    def stability_threshold(self) -> float:
        """Cross-coupled stiffness threshold for instability (simple model)."""
        # For isotropic bearings: k_cross > c*omega for instability
        # This is a placeholder for more complex models
        return min(self.cx, self.cy) * np.sqrt(self.kx/self.m)


class MultiRotorModel:
    """Multi-disk, multi-bearing rotor model using FEA."""

    def __init__(self, n_nodes: int):
        self.n_nodes = n_nodes
        self.n_dof = n_nodes * 4  # x, y, theta_x, theta_y per node
        self.M = np.zeros((self.n_dof, self.n_dof))
        self.K = np.zeros((self.n_dof, self.n_dof))
        self.C = np.zeros((self.n_dof, self.n_dof))
        self.G = np.zeros((self.n_dof, self.n_dof))  # Gyroscopic matrix
        self.disks: List[Dict] = []
        self.bearings: List[Dict] = []

    def add_shaft_element(self, n1: int, n2: int, length: float,
                          material: Material, section: BeamSection):
        """Add Timoshenko beam shaft element."""
        # Simplified: only translational DOFs for now
        E, G, rho = material.E, material.G, material.rho
        A, Iy, Iz, J = section.A, section.Iy, section.Iz, section.J

        # Consistent mass matrix (translational only, 4x4 per element)
        m_elem = rho * A * length / 420 * np.array([
            [156, 0, 54, 0],
            [0, 156, 0, -54],
            [54, 0, 156, 0],
            [0, -54, 0, 156]
        ])
        # Stiffness matrix (Euler-Bernoulli, 4x4)
        k_bend = E * Iy / length**3  # assume Iy=Iz for simplicity
        k_elem = np.array([
            [12*k_bend, 0, 6*k_bend*length, 0],
            [0, 12*k_bend, 0, -6*k_bend*length],
            [6*k_bend*length, 0, 4*E*Iy/length, 0],
            [0, -6*k_bend*length, 0, 4*E*Iy/length]
        ])

        dofs = self._get_dofs(n1, n2)
        for i, di in enumerate(dofs):
            for j, dj in enumerate(dofs):
                self.M[di, dj] += m_elem[i, j]
                self.K[di, dj] += k_elem[i, j]

    def _get_dofs(self, n1: int, n2: int) -> NDArray:
        return np.array([
            n1*4, n1*4+1, n1*4+2, n1*4+3,
            n2*4, n2*4+1, n2*4+2, n2*4+3
        ])

    def add_disk(self, node: int, mass: float, Ip: float, Id: float):
        """Add rigid disk at node."""
        dofs = np.array([node*4, node*4+1, node*4+2, node*4+3])
        self.M[dofs[0], dofs[0]] += mass
        self.M[dofs[1], dofs[1]] += mass
        self.M[dofs[2], dofs[2]] += Id
        self.M[dofs[3], dofs[3]] += Id
        # Gyroscopic matrix (speed-dependent)
        self.disks.append({'node': node, 'Ip': Ip, 'Id': Id})

    def add_bearing(self, node: int, kx: float, ky: float,
                    cx: float = 0, cy: float = 0, kxy: float = 0):
        """Add bearing support."""
        dofs = np.array([node*4, node*4+1])
        self.K[dofs[0], dofs[0]] += kx
        self.K[dofs[1], dofs[1]] += ky
        self.K[dofs[0], dofs[1]] += kxy
        self.K[dofs[1], dofs[0]] += kxy
        if cx > 0 or cy > 0:
            self.C[dofs[0], dofs[0]] += cx
            self.C[dofs[1], dofs[1]] += cy
        self.bearings.append({'node': node, 'kx': kx, 'ky': ky, 'cx': cx, 'cy': cy, 'kxy': kxy})

    def update_gyroscopic(self, omega: float):
        """Update gyroscopic matrix for given spin speed."""
        self.G = np.zeros_like(self.G)
        for disk in self.disks:
            node = disk['node']
            Ip = disk['Ip']
            dofs = np.array([node*4+2, node*4+3])  # theta_x, theta_y
            self.G[dofs[0], dofs[1]] = Ip * omega
            self.G[dofs[1], dofs[0]] = -Ip * omega

    def complex_eigenvalue_analysis(self, omega: float) -> Tuple[NDArray, NDArray]:
        """Solve (lambda^2*M + lambda*(C+G) + K) * v = 0."""
        self.update_gyroscopic(omega)
        n = self.n_dof
        A = np.block([
            [np.zeros((n,n)), np.eye(n)],
            [-self.K, -(self.C + self.G)]
        ])
        eigvals, eigvecs = linalg.eig(A)
        # Sort by frequency
        idx = np.argsort(np.abs(eigvals))
        return eigvals[idx], eigvecs[:, idx]

    def unbalance_response(self, omega_range: NDArray, unbalance: Dict[int, Tuple[float, float]]) -> NDArray:
        """Steady-state synchronous response to unbalance."""
        response = np.zeros((self.n_dof, len(omega_range)), dtype=complex)
        for i, w in enumerate(omega_range):
            self.update_gyroscopic(w)
            Z = -w**2 * self.M + 1j*w * (self.C + self.G) + self.K
            F = np.zeros(self.n_dof, dtype=complex)
            for node, (m_e, phi) in unbalance.items():
                dof_x, dof_y = node*4, node*4+1
                F[dof_x] = m_e * w**2 * np.exp(1j*phi)
                F[dof_y] = m_e * w**2 * np.exp(1j*phi) * 1j  # 90 deg phase
            response[:, i] = linalg.solve(Z, F, assume_a='sym')
        return response


# =============================================================================
# CONTACT MECHANICS
# =============================================================================

class HertzContact:
    """Hertzian contact mechanics for elastic bodies."""

    @staticmethod
    def sphere_sphere(R1: float, R2: float, E1: float, nu1: float,
                      E2: float, nu2: float, F: float) -> Dict[str, float]:
        """Contact between two spheres."""
        # Equivalent radius and modulus
        R_eq = (1/R1 + 1/R2)**-1
        E_eq = ((1-nu1**2)/E1 + (1-nu2**2)/E2)**-1

        # Contact radius
        a = (3 * F * R_eq / (4 * E_eq))**(1/3)
        # Max pressure
        p0 = 3 * F / (2 * np.pi * a**2)
        # Approach
        delta = a**2 / R_eq
        # Max shear stress (at z=0.48a for nu=0.3)
        tau_max = 0.31 * p0

        return {
            'contact_radius': a,
            'max_pressure': p0,
            'approach': delta,
            'max_shear': tau_max,
            'pressure_dist': lambda r: p0 * np.sqrt(1 - (r/a)**2) if r <= a else 0
        }

    @staticmethod
    def cylinder_cylinder(R1: float, R2: float, E1: float, nu1: float,
                          E2: float, nu2: float, L: float, F: float) -> Dict[str, float]:
        """Contact between two cylinders (line contact)."""
        R_eq = (1/R1 + 1/R2)**-1
        E_eq = ((1-nu1**2)/E1 + (1-nu2**2)/E2)**-1

        # Half-width
        b = np.sqrt(4 * F * R_eq / (np.pi * L * E_eq))
        # Max pressure
        p0 = 2 * F / (np.pi * L * b)
        # Approach
        delta = (2 * F / (np.pi * L * E_eq)) * (np.log(4 * R_eq / b) - 0.5)

        return {
            'half_width': b,
            'max_pressure': p0,
            'approach': delta,
            'max_shear': 0.3 * p0,
            'pressure_dist': lambda x: p0 * np.sqrt(1 - (x/b)**2) if abs(x) <= b else 0
        }

    @staticmethod
    def sphere_flat(R: float, E: float, nu: float, F: float) -> Dict[str, float]:
        """Sphere on flat (rigid flat)."""
        return HertzContact.sphere_sphere(R, np.inf, E, nu, np.inf, 0, F)

    @staticmethod
    def cylinder_flat(R: float, E: float, nu: float, L: float, F: float) -> Dict[str, float]:
        """Cylinder on flat."""
        return HertzContact.cylinder_cylinder(R, np.inf, E, nu, np.inf, 0, L, F)


class ContactFEA:
    """Simple 1D contact FEA using penalty method."""

    def __init__(self, nodes: NDArray, elements: List[Tuple[int, int, float, float]],
                 contact_node: int, gap: float = 0, penalty: float = 1e9):
        """
        nodes: x-coordinates
        elements: (n1, n2, EA, rho) - EA is axial stiffness
        contact_node: node that can contact rigid wall at x=gap
        """
        self.nodes = np.array(nodes, dtype=float)
        self.elements = elements
        self.contact_node = contact_node
        self.gap = gap
        self.penalty = penalty
        self.n_dof = len(nodes)
        self.K = np.zeros((self.n_dof, self.n_dof))
        self.F = np.zeros(self.n_dof)
        self._assemble_structure()

    def _assemble_structure(self):
        for n1, n2, EA, _ in self.elements:
            L = abs(self.nodes[n2] - self.nodes[n1])
            k = EA / L * np.array([[1, -1], [-1, 1]])
            self.K[n1, n1] += k[0,0]
            self.K[n1, n2] += k[0,1]
            self.K[n2, n1] += k[1,0]
            self.K[n2, n2] += k[1,1]

    def apply_force(self, node: int, force: float):
        self.F[node] += force

    def apply_disp(self, node: int, disp: float):
        # Penalty method
        self.K[node, node] += self.penalty
        self.F[node] += self.penalty * disp

    def solve(self) -> NDArray:
        # Iterative contact resolution
        U = np.zeros(self.n_dof)
        for _ in range(50):
            K_aug = self.K.copy()
            F_aug = self.F.copy()
            # Contact condition
            if U[self.contact_node] > self.gap:
                penetration = U[self.contact_node] - self.gap
                K_aug[self.contact_node, self.contact_node] += self.penalty
                F_aug[self.contact_node] -= self.penalty * penetration
            U_new = linalg.solve(K_aug, F_aug, assume_a='sym')
            if np.linalg.norm(U_new - U) < 1e-10:
                break
            U = U_new
        return U


# =============================================================================
# MAIN DEMONSTRATION
# =============================================================================

def main():
    """Comprehensive demonstration of the toolkit."""
    print("=" * 70)
    print("COMPUTATIONAL MECHANICS TOOLKIT - DEMONSTRATION")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Material Definition
    # -------------------------------------------------------------------------
    steel = Material(
        name="AISI 4140",
        E=205e9,
        nu=0.29,
        rho=7850,
        Sy=655e6,
        Su=965e6,
        Se=480e6,
        K_IC=55e6,
        C_paris=2.5e-12,
        m_paris=3.2
    )
    aluminum = Material(
        name="Al 6061-T6",
        E=68.9e9,
        nu=0.33,
        rho=2700,
        Sy=276e6,
        Su=310e6,
        Se=96e6,
        K_IC=26e6
    )

    print(f"\nMaterials: {steel.name}, {aluminum.name}")

    # -------------------------------------------------------------------------
    # 1. FEA: 2D Truss Analysis
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("1. TRUSS FEA - Simple 3-bar truss")
    print("-" * 70)

    truss = FEATruss()
    n0 = truss.add_node(0, 0)
    n1 = truss.add_node(1, 0)
    n2 = truss.add_node(0.5, np.sqrt(3)/2)

    A = 1e-4  # 1 cm^2
    truss.add_element(n0, n2, steel, A)
    truss.add_element(n1, n2, steel, A)
    truss.add_element(n0, n1, steel, A)

    # BCs: pin at n0, roller at n1
    truss.apply_bc(n0*3, 0); truss.apply_bc(n0*3+1, 0)
    truss.apply_bc(n1*3+1, 0)
    # Load at apex
    truss.apply_force(n2*3+1, -10000)  # 10 kN down

    U = truss.solve()
    print(f"Displacement at apex: uy = {U[n2*3+1]*1000:.3f} mm")
    for i in range(3):
        res = truss.get_element_results(i)
        print(f"  Element {i}: F = {res['axial_force']:.1f} N, sigma = {res['stress']/1e6:.1f} MPa")

    # -------------------------------------------------------------------------
    # 2. FEA: 2D Beam Analysis
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("2. BEAM FEA - Cantilever with tip load")
    print("-" * 70)

    beam_model = FEABeam2D()
    L_beam = 2.0
    n_nodes = 11
    for i in range(n_nodes):
        beam_model.add_node(i * L_beam / (n_nodes-1), 0)

    sec = BeamSection.rectangular(0.1, 0.2)  # 100x200 mm
    for i in range(n_nodes-1):
        beam_model.add_element(i, i+1, steel, sec)

    # Fixed at left
    beam_model.apply_bc(0, 0); beam_model.apply_bc(1, 0); beam_model.apply_bc(2, 0)
    # Tip load
    beam_model.apply_force((n_nodes-1)*3+1, -5000)  # 5 kN down

    U_beam = beam_model.solve()
    print(f"Tip displacement: {U_beam[-2]*1000:.3f} mm")
    print(f"Tip rotation: {U_beam[-1]*1000:.3f} mrad")
    # Analytical: PL^3/(3EI) = 5000*8/(3*205e9*0.1*0.2^3/12) = 6.5 mm
    analytic = 5000 * L_beam**3 / (3 * steel.E * sec.Iz)
    print(f"Analytical: {analytic*1000:.3f} mm")

    # -------------------------------------------------------------------------
    # 3. Stress/Strain Transformations & Failure
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("3. STRESS ANALYSIS - Combined loading")
    print("-" * 70)

    # Stress state: sigma_x=100, sigma_y=-50, tau_xy=30 MPa
    stress = StressState(100e6, -50e6, 0, 30e6, 0, 0)
    print(f"Stress tensor:\n{stress.tensor/1e6}")
    print(f"Principal stresses: {stress.principal_stresses/1e6} MPa")
    print(f"Von Mises: {stress.von_mises/1e6:.1f} MPa")
    print(f"Tresca: {stress.tresca/1e6:.1f} MPa")
    print(f"Mohr's circles: {[(c/1e6, r/1e6) for c,r in stress.mohr_circles()]}")

    yielded, fos = stress.check_yield(steel, 'von_mises')
    print(f"Yielded (Von Mises): {yielded}, FoS: {fos:.2f}")

    # Strain from stress
    strain = StrainState.from_stress(stress, steel)
    print(f"Principal strains: {strain.principal_strains*1e6:.2f} microstrain")

    # -------------------------------------------------------------------------
    # 4. Vibrations: MDOF System
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("4. VIBRATIONS - 3-DOF Shear Building")
    print("-" * 70)

    # 3-story shear building
    m = 10000  # kg per floor
    k = 2e7    # N/m per story
    M = np.diag([m, m, m])
    K = np.array([[2*k, -k, 0], [-k, 2*k, -k], [0, -k, k]])

    vib = VibrationSystem(M, K)
    modal = vib.modal_analysis()
    print(f"Natural frequencies: {modal.frequencies} Hz")
    print(f"Mode shapes:\n{modal.modes}")

    # Frequency response
    omega = np.linspace(0, 50, 500)
    F = np.array([0, 0, 1000])  # Force on top floor
    H = vib.frequency_response(omega, F, damping_ratio=0.02)
    print(f"Top floor FRF peak: {np.max(np.abs(H[2])):.4f} m/N")

    # -------------------------------------------------------------------------
    # 5. Fatigue & Fracture
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("5. FATIGUE & FRACTURE MECHANICS")
    print("-" * 70)

    fatigue = FatigueAnalysis(steel)
    # Constant amplitude
    Nf = fatigue.life_cycles(300e6, 50e6, 'goodman')
    print(f"Life at sigma_a=300 MPa, sigma_m=50 MPa: {Nf:.0f} cycles")

    # Variable amplitude with rainflow
    t = np.linspace(0, 10, 1000)
    stress_hist = 200e6 * np.sin(2*np.pi*t) + 50e6 * np.sin(4*np.pi*t) + 100e6
    cycles = fatigue.rainflow_counting(stress_hist)
    D = fatigue.miner_damage(cycles, 'goodman')
    print(f"Miner's damage for variable load: {D:.4f}")

    # Fracture
    fracture = FractureMechanics(steel)
    a0 = 2e-3  # 2 mm initial crack
    sigma = 300e6
    K_I = fracture.K_I(sigma, a0, 'edge_crack')
    print(f"K_I for edge crack a={a0*1000:.1f}mm: {K_I/1e6:.1f} MPa*sqrt(m)")
    a_crit = fracture.critical_crack_size(sigma, 'edge_crack')
    print(f"Critical crack size: {a_crit*1000:.2f} mm")
    N_fracture = fracture.cycles_to_failure(a0, sigma, 'edge_crack')
    print(f"Cycles to fracture: {N_fracture:.0f}")

    # -------------------------------------------------------------------------
    # 6. Structural Optimization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("6. STRUCTURAL OPTIMIZATION - Beam Weight Minimization")
    print("-" * 70)

    opt = BeamOptimization(
        material=steel,
        length=3.0,
        loads={'F': 20000, 'M': 0, 'P': 0, 'T': 0},
        constraints={'sigma_max': steel.Sy/1.5, 'delta_max': 0.01, 'frequency_min': 10}
    )

    bounds = [(0.05, 0.3), (0.05, 0.5)]  # b in [50,300]mm, h in [50,500]mm
    result = opt.optimize_rectangular(bounds)
    if result.success:
        b_opt, h_opt = result.x
        c = opt.rectangular_constraints(b_opt, h_opt)
        print(f"Optimal: b={b_opt*1000:.1f}mm, h={h_opt*1000:.1f}mm")
        print(f"Weight: {c['weight']:.1f} N")
        print(f"Stress: {c['von_mises']/1e6:.1f} MPa (allow {opt.cons['sigma_max']/1e6:.1f})")
        print(f"Deflection: {c['delta']*1000:.2f} mm (allow {opt.cons['delta_max']*1000:.1f})")
        print(f"Frequency: {c['freq']:.1f} Hz (min {opt.cons['frequency_min']:.1f})")
    else:
        print(f"Optimization failed: {result.message}")

    # Genetic Algorithm demo
    print("\n  Genetic Algorithm comparison:")
    def ga_obj(x): return opt.rectangular_weight(x[0], x[1])
    def ga_con1(x): c = opt.rectangular_constraints(x[0], x[1]); return opt.cons['sigma_max'] - c['von_mises']
    def ga_con2(x): c = opt.rectangular_constraints(x[0], x[1]); return opt.cons['delta_max'] - c['delta']

    ga = GeneticOptimizer(ga_obj, bounds, [ga_con1, ga_con2], pop_size=30)
    x_ga, f_ga = ga.evolve(50)
    print(f"  GA Result: b={x_ga[0]*1000:.1f}mm, h={x_ga[1]*1000:.1f}mm, Weight={f_ga:.1f}N")

    # -------------------------------------------------------------------------
    # 7. Rotordynamics
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("7. ROTORDYNAMICS - Jeffcott Rotor")
    print("-" * 70)

    rotor = JeffcottRotor(m=10, kx=1e6, ky=0.8e6, cx=50, cy=40, e=1e-4)
    crit = rotor.critical_speeds()
    print(f"Critical speeds: {crit} rad/s = {crit/(2*np.pi)} Hz")

    omega_range = np.linspace(0, 200, 400)
    X, Y = rotor.frequency_response(omega_range)
    peak_idx = np.argmax(np.abs(X))
    print(f"Peak response at {omega_range[peak_idx]:.1f} rad/s, Amp={np.abs(X[peak_idx])*1e6:.2f} micron")

    # -------------------------------------------------------------------------
    # 8. Contact Mechanics
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("8. CONTACT MECHANICS - Hertzian Contact")
    print("-" * 70)

    # Steel ball on steel flat
    contact = HertzContact.sphere_flat(R=0.01, E=steel.E, nu=steel.nu, F=1000)
    print(f"Sphere (R=10mm) on flat, F=1000N:")
    print(f"  Contact radius: {contact['contact_radius']*1000:.3f} mm")
    print(f"  Max pressure: {contact['max_pressure']/1e6:.1f} MPa")
    print(f"  Approach: {contact['approach']*1e6:.2f} micron")
    print(f"  Max shear: {contact['max_shear']/1e6:.1f} MPa")

    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("DEMONSTRATION COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()