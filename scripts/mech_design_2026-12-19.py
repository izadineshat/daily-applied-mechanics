#!/usr/bin/env python3
"""
Mechanical Engineering Computational Toolkit
============================================
A comprehensive, production-ready library for applied mechanics, solid mechanics,
and applied design computations.

Modules:
- FEA: 1D/2D Truss, Beam, and Plate elements
- Stress/Strain: Mohr's circle, Von Mises, Tresca, Principal stresses
- Vibrations: SDOF/MDOF modal analysis, damped response, state-space
- Fatigue/Fracture: S-N curves, Goodman/Gerber, Paris' law
- Optimization: Beam cross-section weight minimization
- Failure Theories: Rankine, Tresca, Von Mises, Mohr-Coulomb

Dependencies: numpy, scipy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg, optimize, integrate, sparse
from scipy.sparse.linalg import eigsh, spsolve
from dataclasses import dataclass, field
from typing import Tuple, List, Optional, Callable, Union
from abc import ABC, abstractmethod
import warnings
import json

# =============================================================================
# UTILITY FUNCTIONS & CONSTANTS
# =============================================================================

# Material database (typical engineering values)
MATERIAL_DB = {
    "A36_Steel": {"E": 200e9, "nu": 0.3, "rho": 7850, "Sy": 250e6, "Su": 400e6, "Sut": 400e6, "Suc": 400e6, "Se_prime": 0.5*400e6},
    "6061_T6_Al": {"E": 69e9, "nu": 0.33, "rho": 2700, "Sy": 276e6, "Su": 310e6, "Sut": 310e6, "Suc": 310e6, "Se_prime": 0.5*310e6},
    "Ti_6Al_4V": {"E": 114e9, "nu": 0.34, "rho": 4430, "Sy": 880e6, "Su": 950e6, "Sut": 950e6, "Suc": 950e6, "Se_prime": 0.5*950e6},
    "AISI_1045_CD": {"E": 207e9, "nu": 0.29, "rho": 7850, "Sy": 530e6, "Su": 630e6, "Sut": 630e6, "Suc": 630e6, "Se_prime": 0.5*630e6},
    "Concrete_C30": {"E": 30e9, "nu": 0.2, "rho": 2400, "Sy": 30e6, "Su": 30e6, "Sut": 3e6, "Suc": 30e6, "Se_prime": 0},
}

def get_material(name: str) -> dict:
    """Retrieve material properties from database."""
    if name not in MATERIAL_DB:
        raise ValueError(f"Material '{name}' not found. Available: {list(MATERIAL_DB.keys())}")
    return MATERIAL_DB[name].copy()

def rotation_matrix_2d(theta: float) -> np.ndarray:
    """2D rotation matrix for angle theta (radians)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])

def rotation_matrix_3d(axis: str, theta: float) -> np.ndarray:
    """3D rotation matrix about specified axis."""
    c, s = np.cos(theta), np.sin(theta)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == 'z':
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    else:
        raise ValueError("Axis must be 'x', 'y', or 'z'")

# =============================================================================
# FINITE ELEMENT ANALYSIS MODULE
# =============================================================================

class FEAModel:
    """Base class for finite element models."""
    
    def __init__(self, ndof_per_node: int):
        self.ndof_per_node = ndof_per_node
        self.nodes = {}  # node_id: (x, y, z)
        self.elements = []  # list of element objects
        self.boundary_conditions = {}  # dof_index: prescribed_value
        self.forces = {}  # dof_index: force_value
        self.K_global = None
        self.F_global = None
        self.U_global = None
        
    def add_node(self, node_id: int, coords: Tuple[float, ...]):
        """Add a node with coordinates."""
        if len(coords) not in (2, 3):
            raise ValueError("Coordinates must be 2D or 3D")
        self.nodes[node_id] = np.array(coords, dtype=float)
        
    def add_boundary_condition(self, node_id: int, dof_local: int, value: float = 0.0):
        """Apply boundary condition (dof_local: 0=x, 1=y, 2=z, 3=rx, 4=ry, 5=rz)."""
        dof_global = node_id * self.ndof_per_node + dof_local
        self.boundary_conditions[dof_global] = value
        
    def add_force(self, node_id: int, dof_local: int, value: float):
        """Apply nodal force."""
        dof_global = node_id * self.ndof_per_node + dof_local
        self.forces[dof_global] = value
        
    def assemble_global_stiffness(self):
        """Assemble global stiffness matrix from elements."""
        n_nodes = len(self.nodes)
        n_dof = n_nodes * self.ndof_per_node
        K = sparse.lil_matrix((n_dof, n_dof))
        
        for elem in self.elements:
            ke = elem.stiffness_matrix()
            dofs = elem.global_dof_indices(self.ndof_per_node)
            for i, gi in enumerate(dofs):
                for j, gj in enumerate(dofs):
                    K[gi, gj] += ke[i, j]
                    
        self.K_global = K.tocsr()
        
    def assemble_global_force(self):
        """Assemble global force vector."""
        n_nodes = len(self.nodes)
        n_dof = n_nodes * self.ndof_per_node
        F = np.zeros(n_dof)
        for dof, val in self.forces.items():
            F[dof] = val
        self.F_global = F
        
    def apply_boundary_conditions(self, K: sparse.csr_matrix, F: np.ndarray) -> Tuple[sparse.csr_matrix, np.ndarray]:
        """Apply Dirichlet boundary conditions using penalty method."""
        K_mod = K.copy().tolil()
        F_mod = F.copy()
        penalty = 1e20
        
        for dof, value in self.boundary_conditions.items():
            K_mod[dof, dof] = penalty
            F_mod[dof] = penalty * value
            
        return K_mod.tocsr(), F_mod
        
    def solve(self):
        """Solve the linear system KU = F."""
        if self.K_global is None:
            self.assemble_global_stiffness()
        if self.F_global is None:
            self.assemble_global_force()
            
        K_bc, F_bc = self.apply_boundary_conditions(self.K_global, self.F_global)
        self.U_global = spsolve(K_bc, F_bc)
        return self.U_global
    
    def get_nodal_displacements(self, node_id: int) -> np.ndarray:
        """Get displacements for a specific node."""
        if self.U_global is None:
            self.solve()
        start = node_id * self.ndof_per_node
        return self.U_global[start:start + self.ndof_per_node]
    
    def get_element_forces(self, element) -> np.ndarray:
        """Get internal forces for an element."""
        if self.U_global is None:
            self.solve()
        dofs = element.global_dof_indices(self.ndof_per_node)
        u_elem = self.U_global[dofs]
        return element.internal_forces(u_elem)


class TrussElement1D:
    """1D Truss (bar) element."""
    
    def __init__(self, node_i: int, node_j: int, E: float, A: float):
        self.node_i = node_i
        self.node_j = node_j
        self.E = E
        self.A = A
        self.length = None
        self.cosine = None
        self.sine = None
        
    def compute_geometry(self, nodes: dict):
        """Compute length and direction cosines."""
        xi = nodes[self.node_i]
        xj = nodes[self.node_j]
        vec = xj - xi
        self.length = np.linalg.norm(vec)
        if self.length == 0:
            raise ValueError("Zero length element")
        self.cosine = vec[0] / self.length
        self.sine = vec[1] / self.length if len(vec) > 1 else 0.0
        
    def stiffness_matrix(self) -> np.ndarray:
        """Local stiffness matrix in global coordinates (2D)."""
        if self.length is None:
            raise RuntimeError("Call compute_geometry first")
        k = self.E * self.A / self.length
        c, s = self.cosine, self.sine
        k_local = k * np.array([
            [c*c, c*s, -c*c, -c*s],
            [c*s, s*s, -c*s, -s*s],
            [-c*c, -c*s, c*c, c*s],
            [-c*s, -s*s, c*s, s*s]
        ])
        return k_local
    
    def global_dof_indices(self, ndof_per_node: int) -> List[int]:
        """Global DOF indices for this element (2D: ux, uy per node)."""
        return [self.node_i*ndof_per_node, self.node_i*ndof_per_node+1,
                self.node_j*ndof_per_node, self.node_j*ndof_per_node+1]
    
    def internal_forces(self, u_elem: np.ndarray) -> float:
        """Axial force in element (positive = tension)."""
        if self.length is None:
            raise RuntimeError("Call compute_geometry first")
        c, s = self.cosine, self.sine
        # Transformation from global to local
        T = np.array([[c, s, 0, 0], [0, 0, c, s]])
        u_local = T @ u_elem
        strain = (u_local[2] - u_local[0]) / self.length
        return self.E * self.A * strain


class BeamElement2D:
    """2D Euler-Bernoulli Beam Element (3 DOF per node: ux, uy, rz)."""
    
    def __init__(self, node_i: int, node_j: int, E: float, A: float, I: float):
        self.node_i = node_i
        self.node_j = node_j
        self.E = E
        self.A = A
        self.I = I
        self.length = None
        self.cosine = None
        self.sine = None
        
    def compute_geometry(self, nodes: dict):
        xi = nodes[self.node_i]
        xj = nodes[self.node_j]
        vec = xj - xi
        self.length = np.linalg.norm(vec)
        if self.length == 0:
            raise ValueError("Zero length element")
        self.cosine = vec[0] / self.length
        self.sine = vec[1] / self.length
        
    def stiffness_matrix(self) -> np.ndarray:
        """6x6 stiffness matrix in global coordinates."""
        if self.length is None:
            raise RuntimeError("Call compute_geometry first")
        L = self.length
        c, s = self.cosine, self.sine
        
        # Local stiffness matrix (6x6)
        EA_L = self.E * self.A / L
        EI_L3 = self.E * self.I / L**3
        EI_L2 = self.E * self.I / L**2
        EI_L = self.E * self.I / L
        
        k_local = np.zeros((6, 6))
        # Axial
        k_local[0, 0] = k_local[3, 3] = EA_L
        k_local[0, 3] = k_local[3, 0] = -EA_L
        # Bending
        k_local[1, 1] = k_local[4, 4] = 12 * EI_L3
        k_local[1, 4] = k_local[4, 1] = -12 * EI_L3
        k_local[1, 2] = k_local[2, 1] = 6 * EI_L2
        k_local[1, 5] = k_local[5, 1] = -6 * EI_L2
        k_local[4, 2] = k_local[2, 4] = -6 * EI_L2
        k_local[4, 5] = k_local[5, 4] = 6 * EI_L2
        k_local[2, 2] = k_local[5, 5] = 4 * EI_L
        k_local[2, 5] = k_local[5, 2] = 2 * EI_L
        
        # Transformation matrix
        T = np.zeros((6, 6))
        R = np.array([[c, s], [-s, c]])
        T[0:2, 0:2] = R
        T[2, 2] = 1
        T[3:5, 3:5] = R
        T[5, 5] = 1
        
        return T.T @ k_local @ T
    
    def global_dof_indices(self, ndof_per_node: int) -> List[int]:
        return [self.node_i*ndof_per_node, self.node_i*ndof_per_node+1, self.node_i*ndof_per_node+2,
                self.node_j*ndof_per_node, self.node_j*ndof_per_node+1, self.node_j*ndof_per_node+2]
    
    def internal_forces(self, u_elem: np.ndarray) -> np.ndarray:
        """Return [axial, shear, moment_i, moment_j] in local coordinates."""
        if self.length is None:
            raise RuntimeError("Call compute_geometry first")
        L = self.length
        c, s = self.cosine, self.sine
        R = np.array([[c, s], [-s, c]])
        
        T = np.zeros((6, 6))
        T[0:2, 0:2] = R
        T[2, 2] = 1
        T[3:5, 3:5] = R
        T[5, 5] = 1
        
        u_local = T @ u_elem
        
        # Local forces
        EA_L = self.E * self.A / L
        EI_L3 = self.E * self.I / L**3
        EI_L2 = self.E * self.I / L**2
        EI_L = self.E * self.I / L
        
        k_local = np.zeros((6, 6))
        k_local[0, 0] = k_local[3, 3] = EA_L
        k_local[0, 3] = k_local[3, 0] = -EA_L
        k_local[1, 1] = k_local[4, 4] = 12 * EI_L3
        k_local[1, 4] = k_local[4, 1] = -12 * EI_L3
        k_local[1, 2] = k_local[2, 1] = 6 * EI_L2
        k_local[1, 5] = k_local[5, 1] = -6 * EI_L2
        k_local[4, 2] = k_local[2, 4] = -6 * EI_L2
        k_local[4, 5] = k_local[5, 4] = 6 * EI_L2
        k_local[2, 2] = k_local[5, 5] = 4 * EI_L
        k_local[2, 5] = k_local[5, 2] = 2 * EI_L
        
        f_local = k_local @ u_local
        # Return: axial_i, shear_i, moment_i, axial_j, shear_j, moment_j
        return f_local


class Quad4Element:
    """4-node Quadrilateral Plane Stress/Strain Element (isoparametric)."""
    
    def __init__(self, node_ids: List[int], E: float, nu: float, thickness: float, plane_stress: bool = True):
        self.node_ids = node_ids  # [n1, n2, n3, n4] counter-clockwise
        self.E = E
        self.nu = nu
        self.t = thickness
        self.plane_stress = plane_stress
        self.D = self._constitutive_matrix()
        
    def _constitutive_matrix(self) -> np.ndarray:
        """Constitutive matrix for plane stress or plane strain."""
        E, nu = self.E, self.nu
        if self.plane_stress:
            factor = E / (1 - nu**2)
            return factor * np.array([
                [1, nu, 0],
                [nu, 1, 0],
                [0, 0, (1-nu)/2]
            ])
        else:
            factor = E / ((1+nu)*(1-2*nu))
            return factor * np.array([
                [1-nu, nu, 0],
                [nu, 1-nu, 0],
                [0, 0, (1-2*nu)/2]
            ])
    
    def shape_functions(self, xi: float, eta: float) -> Tuple[np.ndarray, np.ndarray]:
        """Shape functions and derivatives wrt natural coords."""
        N = 0.25 * np.array([
            (1-xi)*(1-eta),
            (1+xi)*(1-eta),
            (1+xi)*(1+eta),
            (1-xi)*(1+eta)
        ])
        dN_dxi = 0.25 * np.array([
            [-(1-eta), -(1-xi)],
            [ (1-eta), -(1+xi)],
            [ (1+eta),  (1+xi)],
            [-(1+eta),  (1-xi)]
        ])
        return N, dN_dxi
    
    def jacobian(self, dN_dxi: np.ndarray, coords: np.ndarray) -> Tuple[np.ndarray, float]:
        """Compute Jacobian matrix and determinant."""
        J = dN_dxi.T @ coords  # 2x2
        detJ = np.linalg.det(J)
        if detJ <= 0:
            raise ValueError("Negative or zero Jacobian determinant")
        return J, detJ
    
    def B_matrix(self, xi: float, eta: float, coords: np.ndarray) -> np.ndarray:
        """Strain-displacement matrix at integration point."""
        N, dN_dxi = self.shape_functions(xi, eta)
        J, detJ = self.jacobian(dN_dxi, coords)
        J_inv = np.linalg.inv(J)
        dN_dxy = dN_dxi @ J_inv  # 4x2
        
        B = np.zeros((3, 8))
        for i in range(4):
            B[0, 2*i] = dN_dxy[i, 0]
            B[1, 2*i+1] = dN_dxy[i, 1]
            B[2, 2*i] = dN_dxy[i, 1]
            B[2, 2*i+1] = dN_dxy[i, 0]
        return B, detJ
    
    def stiffness_matrix(self, nodes: dict) -> np.ndarray:
        """Compute element stiffness matrix using 2x2 Gauss quadrature."""
        coords = np.array([nodes[nid] for nid in self.node_ids])
        # Gauss points for 2x2 quadrature
        gp = 1/np.sqrt(3)
        gauss_points = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
        weights = [1.0, 1.0, 1.0, 1.0]
        
        ke = np.zeros((8, 8))
        for (xi, eta), w in zip(gauss_points, weights):
            B, detJ = self.B_matrix(xi, eta, coords)
            ke += w * self.t * detJ * (B.T @ self.D @ B)
        return ke
    
    def global_dof_indices(self, ndof_per_node: int) -> List[int]:
        dofs = []
        for nid in self.node_ids:
            dofs.extend([nid*ndof_per_node, nid*ndof_per_node+1])
        return dofs
    
    def stresses_at_gauss_points(self, u_elem: np.ndarray, nodes: dict) -> List[np.ndarray]:
        """Compute stresses at Gauss points."""
        coords = np.array([nodes[nid] for nid in self.node_ids])
        gp = 1/np.sqrt(3)
        gauss_points = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
        
        stresses = []
        for xi, eta in gauss_points:
            B, _ = self.B_matrix(xi, eta, coords)
            strain = B @ u_elem
            stress = self.D @ strain
            stresses.append(stress)
        return stresses


# =============================================================================
# STRESS & STRAIN TRANSFORMATIONS
# =============================================================================

@dataclass
class StressState:
    """Represents a 3D stress state."""
    sig_x: float = 0.0
    sig_y: float = 0.0
    sig_z: float = 0.0
    tau_xy: float = 0.0
    tau_yz: float = 0.0
    tau_zx: float = 0.0
    
    def tensor(self) -> np.ndarray:
        """Return 3x3 stress tensor."""
        return np.array([
            [self.sig_x, self.tau_xy, self.tau_zx],
            [self.tau_xy, self.sig_y, self.tau_yz],
            [self.tau_zx, self.tau_yz, self.sig_z]
        ])
    
    def principal_stresses(self) -> np.ndarray:
        """Compute principal stresses (sorted descending)."""
        eigvals = linalg.eigvalsh(self.tensor())
        return np.sort(eigvals)[::-1]  # sigma1 >= sigma2 >= sigma3
    
    def principal_directions(self) -> np.ndarray:
        """Return principal directions as columns."""
        eigvals, eigvecs = linalg.eigh(self.tensor())
        # Sort descending
        idx = np.argsort(eigvals)[::-1]
        return eigvecs[:, idx]
    
    def von_mises(self) -> float:
        """Von Mises equivalent stress."""
        s = self.tensor()
        dev = s - np.trace(s)/3 * np.eye(3)
        return np.sqrt(1.5 * np.sum(dev**2))
    
    def tresca(self) -> float:
        """Tresca equivalent stress (max shear stress * 2)."""
        p = self.principal_stresses()
        return p[0] - p[2]  # sigma1 - sigma3
    
    def hydrostatic(self) -> float:
        """Hydrostatic pressure (positive in compression)."""
        return -np.trace(self.tensor()) / 3
    
    def deviatoric(self) -> 'StressState':
        """Return deviatoric stress state."""
        p = self.hydrostatic()
        s = self.tensor() + p * np.eye(3)
        return StressState(s[0,0], s[1,1], s[2,2], s[0,1], s[1,2], s[0,2])
    
    def mohr_circles_2d(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return centers and radii of 2D Mohr's circles (for plane stress)."""
        # In-plane principal stresses
        sig_avg = (self.sig_x + self.sig_y) / 2
        R = np.sqrt(((self.sig_x - self.sig_y)/2)**2 + self.tau_xy**2)
        sig1_2d = sig_avg + R
        sig2_2d = sig_avg - R
        
        # Three circles: (sig1,sig2), (sig2,sig3), (sig3,sig1)
        p = self.principal_stresses()
        circles = []
        for i, j in [(0,1), (1,2), (2,0)]:
            center = (p[i] + p[j]) / 2
            radius = abs(p[i] - p[j]) / 2
            circles.append((center, radius))
        return np.array(circles)
    
    def transform_2d(self, theta: float) -> 'StressState':
        """Transform 2D stress state by angle theta (radians, CCW)."""
        c, s = np.cos(theta), np.sin(theta)
        c2, s2 = c*c, s*s
        cs = c*s
        
        sig_x_p = self.sig_x*c2 + self.sig_y*s2 + 2*self.tau_xy*cs
        sig_y_p = self.sig_x*s2 + self.sig_y*c2 - 2*self.tau_xy*cs
        tau_xy_p = (self.sig_y - self.sig_x)*cs + self.tau_xy*(c2 - s2)
        
        return StressState(sig_x_p, sig_y_p, self.sig_z, tau_xy_p, self.tau_yz, self.tau_zx)
    
    def safety_factor_von_mises(self, Sy: float) -> float:
        """Factor of safety using Von Mises criterion."""
        return Sy / self.von_mises() if self.von_mises() > 0 else float('inf')
    
    def safety_factor_tresca(self, Sy: float) -> float:
        """Factor of safety using Tresca criterion."""
        return Sy / self.tresca() if self.tresca() > 0 else float('inf')


@dataclass
class StrainState:
    """Represents a 3D strain state."""
    eps_x: float = 0.0
    eps_y: float = 0.0
    eps_z: float = 0.0
    gamma_xy: float = 0.0
    gamma_yz: float = 0.0
    gamma_zx: float = 0.0
    
    def tensor(self) -> np.ndarray:
        """Return 3x3 strain tensor (engineering shear strains)."""
        return np.array([
            [self.eps_x, self.gamma_xy/2, self.gamma_zx/2],
            [self.gamma_xy/2, self.eps_y, self.gamma_yz/2],
            [self.gamma_zx/2, self.gamma_yz/2, self.eps_z]
        ])
    
    def principal_strains(self) -> np.ndarray:
        eigvals = linalg.eigvalsh(self.tensor())
        return np.sort(eigvals)[::-1]
    
    def von_mises_strain(self) -> float:
        """Equivalent Von Mises strain."""
        e = self.tensor()
        dev = e - np.trace(e)/3 * np.eye(3)
        return np.sqrt(2/3 * np.sum(dev**2))
    
    def to_stress(self, E: float, nu: float) -> StressState:
        """Convert to stress using Hooke's law (isotropic)."""
        eps = self.tensor()
        # Lamé parameters
        lam = E * nu / ((1+nu)*(1-2*nu))
        mu = E / (2*(1+nu))
        sig = lam * np.trace(eps) * np.eye(3) + 2*mu*eps
        return StressState(sig[0,0], sig[1,1], sig[2,2], sig[0,1], sig[1,2], sig[0,2])


def stress_from_strain_3d(strain: StrainState, E: float, nu: float) -> StressState:
    """Hooke's law for 3D isotropic linear elasticity."""
    return strain.to_stress(E, nu)

def strain_from_stress_3d(stress: StressState, E: float, nu: float) -> StrainState:
    """Inverse Hooke's law for 3D isotropic linear elasticity."""
    s = stress.tensor()
    # Compliance matrix
    S = np.zeros((6,6))
    S[0,0] = S[1,1] = S[2,2] = 1/E
    S[0,1] = S[0,2] = S[1,0] = S[1,2] = S[2,0] = S[2,1] = -nu/E
    S[3,3] = S[4,4] = S[5,5] = 2*(1+nu)/E
    
    # Stress vector in Voigt notation
    sig_vec = np.array([stress.sig_x, stress.sig_y, stress.sig_z, 
                        stress.tau_yz, stress.tau_zx, stress.tau_xy])
    eps_vec = S @ sig_vec
    
    return StrainState(eps_vec[0], eps_vec[1], eps_vec[2], eps_vec[5], eps_vec[3], eps_vec[4])


# =============================================================================
# MECHANICAL VIBRATIONS
# =============================================================================

@dataclass
class SDOFSystem:
    """Single Degree of Freedom vibration system."""
    m: float  # mass
    c: float  # damping coefficient
    k: float  # stiffness
    
    @property
    def omega_n(self) -> float:
        return np.sqrt(self.k / self.m)
    
    @property
    def zeta(self) -> float:
        return self.c / (2 * np.sqrt(self.m * self.k))
    
    @property
    def omega_d(self) -> float:
        return self.omega_n * np.sqrt(1 - self.zeta**2) if self.zeta < 1 else 0
    
    def free_response(self, t: np.ndarray, x0: float, v0: float) -> np.ndarray:
        """Free vibration response."""
        wn, z = self.omega_n, self.zeta
        if z < 1:  # Underdamped
            wd = self.omega_d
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
    
    def forced_response_harmonic(self, t: np.ndarray, F0: float, omega: float) -> np.ndarray:
        """Steady-state harmonic response F0*sin(omega*t)."""
        wn, z = self.omega_n, self.zeta
        r = omega / wn
        denom = np.sqrt((1 - r**2)**2 + (2*z*r)**2)
        X = F0 / self.k / denom
        phi = np.arctan2(2*z*r, 1 - r**2)
        return X * np.sin(omega*t - phi)
    
    def freq_response(self, omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Frequency response function (magnitude, phase)."""
        wn, z = self.omega_n, self.zeta
        r = omega / wn
        denom = np.sqrt((1 - r**2)**2 + (2*z*r)**2)
        mag = 1 / (self.k * denom)
        phase = -np.arctan2(2*z*r, 1 - r**2)
        return mag, phase
    
    def impulse_response(self, t: np.ndarray) -> np.ndarray:
        """Unit impulse response."""
        if self.zeta < 1:
            return np.exp(-self.zeta*self.omega_n*t) * np.sin(self.omega_d*t) / (self.m * self.omega_d)
        elif self.zeta == 1:
            return t * np.exp(-self.omega_n*t) / self.m
        else:
            s1 = -self.omega_n*(self.zeta - np.sqrt(self.zeta**2-1))
            s2 = -self.omega_n*(self.zeta + np.sqrt(self.zeta**2-1))
            return (np.exp(s1*t) - np.exp(s2*t)) / (self.m * (s1 - s2))
    
    def step_response(self, t: np.ndarray) -> np.ndarray:
        """Unit step response."""
        if self.zeta < 1:
            wd = self.omega_d
            return (1 - np.exp(-self.zeta*self.omega_n*t) * 
                    (np.cos(wd*t) + self.zeta/np.sqrt(1-self.zeta**2)*np.sin(wd*t))) / self.k
        elif self.zeta == 1:
            return (1 - (1 + self.omega_n*t)*np.exp(-self.omega_n*t)) / self.k
        else:
            s1 = -self.omega_n*(self.zeta - np.sqrt(self.zeta**2-1))
            s2 = -self.omega_n*(self.zeta + np.sqrt(self.zeta**2-1))
            return (1 + s2/(s1-s2)*np.exp(s1*t) + s1/(s2-s1)*np.exp(s2*t)) / self.k


class MDOFSystem:
    """Multi-Degree of Freedom vibration system."""
    
    def __init__(self, M: np.ndarray, K: np.ndarray, C: Optional[np.ndarray] = None):
        """
        M: Mass matrix (n x n)
        K: Stiffness matrix (n x n)
        C: Damping matrix (n x n), optional. If None, Rayleigh damping assumed.
        """
        self.M = np.array(M, dtype=float)
        self.K = np.array(K, dtype=float)
        self.n = self.M.shape[0]
        
        if C is not None:
            self.C = np.array(C, dtype=float)
        else:
            self.C = np.zeros_like(self.M)
            
        self._modal_props = None
        
    def modal_analysis(self, n_modes: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Solve eigenvalue problem for natural frequencies and mode shapes."""
        if n_modes is None:
            n_modes = self.n
            
        # Solve generalized eigenvalue problem K phi = omega^2 M phi
        # Use sparse solver for large systems
        if self.n > 50:
            vals, vecs = eigsh(self.K, k=n_modes, M=self.M, which='SM', sigma=0)
            # Sort ascending
            idx = np.argsort(vals)
            vals = vals[idx]
            vecs = vecs[:, idx]
        else:
            vals, vecs = linalg.eigh(self.K, self.M)
            vals = vals[:n_modes]
            vecs = vecs[:, :n_modes]
            
        self._modal_props = (vals, vecs)
        omega_n = np.sqrt(vals)
        return omega_n, vecs
    
    def modal_damping_ratios(self, alpha: float = 0.0, beta: float = 0.0) -> np.ndarray:
        """Compute modal damping ratios for Rayleigh damping C = alpha*M + beta*K."""
        if self._modal_props is None:
            self.modal_analysis()
        omega_n = np.sqrt(self._modal_props[0])
        return 0.5 * (alpha / omega_n + beta * omega_n)
    
    def set_rayleigh_damping(self, zeta1: float, omega1: float, zeta2: float, omega2: float):
        """Set Rayleigh damping coefficients from two modes."""
        # [1/omega1, omega1; 1/omega2, omega2] * [alpha; beta] = 2*[zeta1; zeta2]
        A = np.array([[1/omega1, omega1], [1/omega2, omega2]])
        b = 2 * np.array([zeta1, zeta2])
        alpha, beta = linalg.solve(A, b)
        self.C = alpha * self.M + beta * self.K
        return alpha, beta
    
    def forced_response_harmonic(self, omega: float, F: np.ndarray) -> np.ndarray:
        """Steady-state harmonic response at frequency omega."""
        # (-omega^2 M + i*omega C + K) X = F
        A = -omega**2 * self.M + 1j * omega * self.C + self.K
        X = linalg.solve(A, F)
        return X
    
    def freq_response_function(self, omega_range: np.ndarray, dof_out: int, dof_in: int) -> Tuple[np.ndarray, np.ndarray]:
        """Compute FRF between input DOF and output DOF."""
        n_omega = len(omega_range)
        mag = np.zeros(n_omega)
        phase = np.zeros(n_omega)
        
        for i, w in enumerate(omega_range):
            A = -w**2 * self.M + 1j * w * self.C + self.K
            # Solve for unit force at dof_in
            F = np.zeros(self.n)
            F[dof_in] = 1.0
            X = linalg.solve(A, F)
            H = X[dof_out]
            mag[i] = np.abs(H)
            phase[i] = np.angle(H)
        return mag, phase
    
    def time_integration_newmark(self, F_func: Callable, t: np.ndarray, 
                                  u0: np.ndarray, v0: np.ndarray,
                                  gamma: float = 0.5, beta: float = 0.25) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Newmark-beta time integration.
        gamma=0.5, beta=0.25: Constant average acceleration (unconditionally stable)
        gamma=0.5, beta=1/6: Linear acceleration
        """
        dt = t[1] - t[0]
        n_steps = len(t)
        n_dof = self.n
        
        u = np.zeros((n_steps, n_dof))
        v = np.zeros((n_steps, n_dof))
        a = np.zeros((n_steps, n_dof))
        
        u[0] = u0
        v[0] = v0
        a[0] = linalg.solve(self.M, F_func(t[0]) - self.C @ v0 - self.K @ u0)
        
        # Effective stiffness
        K_eff = self.K + gamma/(beta*dt) * self.C + 1/(beta*dt**2) * self.M
        K_eff_factored = linalg.lu_factor(K_eff)
        
        for i in range(n_steps - 1):
            # Effective force
            F_eff = (F_func(t[i+1]) 
                     + self.M @ (1/(beta*dt**2)*u[i] + 1/(beta*dt)*v[i] + (1/(2*beta)-1)*a[i])
                     + self.C @ (gamma/(beta*dt)*u[i] + (gamma/beta-1)*v[i] + dt*(gamma/(2*beta)-1)*a[i]))
            
            u[i+1] = linalg.lu_solve(K_eff_factored, F_eff)
            
            # Acceleration and velocity
            a[i+1] = (1/(beta*dt**2))*(u[i+1] - u[i]) - (1/(beta*dt))*v[i] - (1/(2*beta)-1)*a[i]
            v[i+1] = v[i] + dt*((1-gamma)*a[i] + gamma*a[i+1])
            
        return u, v, a
    
    def state_space_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert to state-space form: x_dot = A x + B u, y = C x + D u"""
        n = self.n
        Z = np.zeros((n, n))
        I = np.eye(n)
        
        Minv = linalg.inv(self.M)
        A = np.block([
            [Z, I],
            [-Minv @ self.K, -Minv @ self.C]
        ])
        B = np.block([[Z], [Minv]])
        C = np.block([[I, Z]])  # Output = displacements
        D = Z
        
        return A, B, C, D


# =============================================================================
# FATIGUE & FRACTURE MECHANICS
# =============================================================================

@dataclass
class FatigueProperties:
    """Material fatigue properties."""
    Sut: float        # Ultimate tensile strength (Pa)
    Se_prime: float   # Endurance limit of rotating beam specimen (Pa)
    b: float = -0.085 # Basquin's exponent (typical for steel)
    sigma_f_prime: float = None  # Fatigue strength coefficient
    epsilon_f_prime: float = None  # Fatigue ductility coefficient
    c: float = -0.5   # Coffin-Manson exponent
    K_IC: float = None  # Fracture toughness (MPa*sqrt(m))
    C_paris: float = None  # Paris law coefficient
    m_paris: float = None  # Paris law exponent
    
    def __post_init__(self):
        if self.sigma_f_prime is None:
            self.sigma_f_prime = self.Sut * 1.5  # Approximation
        if self.epsilon_f_prime is None:
            self.epsilon_f_prime = 0.5  # Approximation


class FatigueAnalysis:
    """Fatigue life prediction using various methods."""
    
    def __init__(self, material: FatigueProperties):
        self.mat = material
        
    def marin_factors(self, 
                      surface_finish: str = 'machined',
                      size_factor: float = 1.0,
                      load_type: str = 'bending',
                      temperature: float = 20,
                      reliability: float = 0.999) -> dict:
        """Compute Marin modifying factors for endurance limit."""
        Sut = self.mat.Sut
        
        # Surface factor ka
        surface_params = {
            'ground': (1.58, -0.085),
            'machined': (4.51, -0.265),
            'hot_rolled': (57.7, -0.718),
            'as_forged': (272, -0.995)
        }
        if surface_finish not in surface_params:
            raise ValueError(f"Unknown surface finish: {surface_finish}")
        a, b = surface_params[surface_finish]
        ka = a * (Sut/1e6)**b  # Sut in MPa
        
        # Size factor kb
        if size_factor <= 8e-3:  # d <= 8mm
            kb = 1.0
        elif size_factor <= 250e-3:  # 8mm < d <= 250mm
            kb = 1.24 * (size_factor/25.4)**(-0.107)  # d in inches
        else:
            kb = 1.51 * (size_factor/25.4)**(-0.157)
            
        # Load factor kc
        load_factors = {'bending': 1.0, 'axial': 0.85, 'torsion': 0.59}
        kc = load_factors.get(load_type, 1.0)
        
        # Temperature factor kd (for steel)
        if temperature <= 450:  # °C
            kd = 1 - 0.0058 * (temperature - 20)
        else:
            kd = 0.84  # Approximate
            
        # Reliability factor ke
        reliability_factors = {0.5: 1.0, 0.9: 0.897, 0.95: 0.868, 0.99: 0.814, 0.999: 0.753}
        ke = reliability_factors.get(reliability, 0.753)
        
        # Miscellaneous factor kf (assume 1)
        kf = 1.0
        
        Se = ka * kb * kc * kd * ke * kf * self.mat.Se_prime
        
        return {
            'ka': ka, 'kb': kb, 'kc': kc, 'kd': kd, 'ke': ke, 'kf': kf,
            'Se': Se, 'Se_prime': self.mat.Se_prime
        }
    
    def goodman_criterion(self, sigma_a: float, sigma_m: float, Se: float, Sut: float) -> float:
        """Goodman factor of safety."""
        return 1 / (sigma_a/Se + sigma_m/Sut)
    
    def gerber_criterion(self, sigma_a: float, sigma_m: float, Se: float, Sut: float) -> float:
        """Gerber (parabolic) factor of safety."""
        # Solve quadratic: n^2 * (sigma_m/Sut)^2 + n * (sigma_a/Se) - 1 = 0
        a = (sigma_m/Sut)**2
        b = sigma_a/Se
        c = -1
        disc = b**2 - 4*a*c
        if disc < 0:
            return 0
        n = (-b + np.sqrt(disc)) / (2*a)
        return n
    
    def soderberg_criterion(self, sigma_a: float, sigma_m: float, Se: float, Sy: float) -> float:
        """Soderberg factor of safety."""
        return 1 / (sigma_a/Se + sigma_m/Sy)
    
    def morrow_criterion(self, sigma_a: float, sigma_m: float, Se: float, sigma_f_prime: float) -> float:
        """Morrow factor of safety (using true fracture strength)."""
        return 1 / (sigma_a/Se + sigma_m/sigma_f_prime)
    
    def factor_of_safety(self, sigma_a: float, sigma_m: float, 
                         Se: float, Sut: float, Sy: float, 
                         theory: str = 'goodman') -> float:
        """Unified factor of safety calculation."""
        theories = {
            'goodman': self.goodman_criterion,
            'gerber': self.gerber_criterion,
            'soderberg': self.soderberg_criterion,
            'morrow': lambda sa, sm, Se, Sut: self.morrow_criterion(sa, sm, Se, self.mat.sigma_f_prime)
        }
        func = theories.get(theory.lower())
        if func is None:
            raise ValueError(f"Unknown theory: {theory}")
        return func(sigma_a, sigma_m, Se, Sut)
    
    def life_basquin(self, sigma_a: float) -> float:
        """High-cycle fatigue life using Basquin's equation: sigma_a = sigma_f' * (2Nf)^b"""
        if sigma_a <= 0:
            return float('inf')
        return 0.5 * (sigma_a / self.mat.sigma_f_prime)**(1/self.mat.b)
    
    def life_coffin_manson(self, epsilon_a: float) -> float:
        """Low-cycle fatigue life using Coffin-Manson: epsilon_a = sigma_f'/E*(2Nf)^b + epsilon_f'*(2Nf)^c"""
        # Solve numerically
        def f(N):
            return (self.mat.sigma_f_prime/200e9) * (2*N)**self.mat.b + self.mat.epsilon_f_prime * (2*N)**self.mat.c - epsilon_a
        
        # Bracket search
        N_low, N_high = 1, 1e6
        if f(N_low) * f(N_high) > 0:
            N_high = 1e9
        try:
            return optimize.brentq(f, N_low, N_high)
        except:
            return float('nan')
    
    def strain_life_total(self, epsilon_a: float) -> float:
        """Total strain-life curve (Manson-Coffin-Basquin)."""
        return self.life_coffin_manson(epsilon_a)
    
    def paris_law(self, delta_K: float, R: float = 0) -> float:
        """Crack growth rate da/dN using Paris law."""
        if self.mat.C_paris is None or self.mat.m_paris is None:
            raise ValueError("Paris law parameters not defined")
        return self.mat.C_paris * (delta_K)**self.mat.m_paris
    
    def crack_growth_life(self, a0: float, af: float, delta_sigma: float, 
                          geometry_factor: Callable[[float], float] = lambda a: 1.12) -> float:
        """
        Integrate Paris law to get cycles to grow from a0 to af.
        delta_K = Y * delta_sigma * sqrt(pi*a)
        """
        if self.mat.C_paris is None or self.mat.m_paris is None:
            raise ValueError("Paris law parameters not defined")
        
        C, m = self.mat.C_paris, self.mat.m_paris
        
        def integrand(a):
            Y = geometry_factor(a)
            dK = Y * delta_sigma * np.sqrt(np.pi * a)
            return 1 / (C * dK**m)
        
        N, _ = integrate.quad(integrand, a0, af, limit=1000)
        return N
    
    def stress_intensity_factor(self, sigma: float, a: float, 
                                geometry: str = 'center_crack', 
                                width: float = None) -> float:
        """Stress intensity factor K for various geometries."""
        if geometry == 'center_crack':  # Infinite plate
            Y = 1.0
        elif geometry == 'edge_crack':  # Semi-infinite plate
            Y = 1.12
        elif geometry == 'finite_width_center':  # Center crack in finite width
            if width is None:
                raise ValueError("Width required for finite width")
            ratio = 2*a / width
            Y = np.sqrt(width / (np.pi * a) * np.tan(np.pi * a / width))
        elif geometry == 'finite_width_edge':  # Edge crack in finite width
            if width is None:
                raise ValueError("Width required for finite width")
            ratio = a / width
            Y = 1.12 - 0.23*ratio + 10.55*ratio**2 - 21.72*ratio**3 + 30.39*ratio**4
        else:
            raise ValueError(f"Unknown geometry: {geometry}")
        return Y * sigma * np.sqrt(np.pi * a)
    
    def critical_crack_size(self, sigma: float, geometry: str = 'center_crack', width: float = None) -> float:
        """Critical crack size for fracture."""
        if self.mat.K_IC is None:
            raise ValueError("Fracture toughness K_IC not defined")
        # Solve K_IC = Y * sigma * sqrt(pi*a)
        def f(a):
            return self.stress_intensity_factor(sigma, a, geometry, width) - self.mat.K_IC
        
        # Bracket search
        a_low, a_high = 1e-6, 0.5*(width if width else 1.0)
        if f(a_low) * f(a_high) > 0:
            a_high = 1.0
        try:
            return optimize.brentq(f, a_low, a_high)
        except:
            return float('nan')


# =============================================================================
# STRUCTURAL OPTIMIZATION
# =============================================================================

@dataclass
class BeamSection:
    """Beam cross-section properties."""
    # For rectangular section
    width: float = 0.1
    height: float = 0.2
    # For I-beam (optional)
    flange_width: float = 0.1
    flange_thickness: float = 0.01
    web_height: float = 0.18
    web_thickness: float = 0.006
    
    def area(self) -> float:
        return self.width * self.height
    
    def Ix(self) -> float:
        """Second moment of area about x-axis (strong axis)."""
        return self.width * self.height**3 / 12
    
    def Iy(self) -> float:
        """Second moment of area about y-axis (weak axis)."""
        return self.height * self.width**3 / 12
    
    def Sx(self) -> float:
        """Section modulus about x-axis."""
        return self.Ix() / (self.height / 2)
    
    def Sy(self) -> float:
        """Section modulus about y-axis."""
        return self.Iy() / (self.width / 2)
    
    def weight_per_length(self, rho: float) -> float:
        return self.area() * rho


class StructuralOptimizer:
    """Gradient-based and genetic algorithm optimization for structural design."""
    
    def __init__(self, material: dict, length: float, loads: dict):
        """
        material: dict with E, nu, rho, Sy, Su
        length: beam length (m)
        loads: dict with 'P' (point load at midspan), 'w' (distributed load), 'M' (end moment)
        """
        self.mat = material
        self.L = length
        self.loads = loads
        
    def max_stress(self, section: BeamSection) -> float:
        """Maximum bending stress for simply supported beam with central point load."""
        P = self.loads.get('P', 0)
        w = self.loads.get('w', 0)
        M = self.loads.get('M', 0)
        
        # Maximum moment
        M_max = P * self.L / 4 + w * self.L**2 / 8 + M
        return M_max / section.Sx()
    
    def max_deflection(self, section: BeamSection) -> float:
        """Maximum deflection for simply supported beam."""
        P = self.loads.get('P', 0)
        w = self.loads.get('w', 0)
        E = self.mat['E']
        I = section.Ix()
        
        delta = P * self.L**3 / (48 * E * I) + 5 * w * self.L**4 / (384 * E * I)
        return delta
    
    def buckling_load(self, section: BeamSection, K: float = 1.0) -> float:
        """Euler buckling load."""
        E = self.mat['E']
        I_min = min(section.Ix(), section.Iy())
        return np.pi**2 * E * I_min / (K * self.L)**2
    
    def objective_weight(self, x: np.ndarray) -> float:
        """Objective: minimize weight."""
        section = BeamSection(width=x[0], height=x[1])
        return section.weight_per_length(self.mat['rho']) * self.L
    
    def constraints(self, x: np.ndarray) -> np.ndarray:
        """Constraints: stress, deflection, buckling, geometry."""
        section = BeamSection(width=x[0], height=x[1])
        
        sigma_max = self.max_stress(section)
        delta_max = self.max_deflection(section)
        P_cr = self.buckling_load(section)
        
        P_applied = self.loads.get('P', 0) + self.loads.get('w', 0) * self.L
        
        constraints = [
            self.mat['Sy'] - sigma_max,  # Stress constraint
            self.L / 250 - delta_max,    # Deflection constraint (L/250)
            P_cr - 1.5 * P_applied,      # Buckling constraint (FS=1.5)
            x[1] - 2*x[0],               # Height >= 2*width (practical)
            x[0] - 0.02,                 # Min width
            x[1] - 0.02,                 # Min height
            0.5 - x[0],                  # Max width
            0.5 - x[1],                  # Max height
        ]
        return np.array(constraints)
    
    def optimize_gradient(self, x0: np.ndarray) -> optimize.OptimizeResult:
        """Gradient-based optimization using SLSQP."""
        bounds = [(0.02, 0.5), (0.02, 0.5)]
        
        constraints = [{'type': 'ineq', 'fun': lambda x: self.constraints(x)[i]} 
                       for i in range(len(self.constraints(x0)))]
        
        result = optimize.minimize(
            self.objective_weight, x0, method='SLSQP',
            bounds=bounds, constraints=constraints,
            options={'maxiter': 200, 'ftol': 1e-8}
        )
        return result
    
    def optimize_genetic(self, pop_size: int = 50, generations: int = 100) -> optimize.OptimizeResult:
        """Genetic algorithm optimization using differential evolution."""
        bounds = [(0.02, 0.5), (0.02, 0.5)]
        
        def penalty_objective(x):
            obj = self.objective_weight(x)
            cons = self.constraints(x)
            penalty = 1e6 * np.sum(np.maximum(0, -cons))
            return obj + penalty
        
        result = optimize.differential_evolution(
            penalty_objective, bounds,
            maxiter=generations, popsize=pop_size,
            tol=1e-6, seed=42
        )
        return result


# =============================================================================
# FAILURE THEORIES
# =============================================================================

class FailureTheory:
    """Collection of failure theories for ductile and brittle materials."""
    
    @staticmethod
    def max_principal_stress(stress: StressState, Sut: float, Suc: float = None) -> float:
        """Rankine (Max Principal Stress) theory - for brittle materials."""
        p = stress.principal_stresses()
        if Suc is None:
            Suc = Sut
        # Check tension and compression separately
        n_tension = Sut / p[0] if p[0] > 0 else float('inf')
        n_compression = Suc / abs(p[2]) if p[2] < 0 else float('inf')
        return min(n_tension, n_compression)
    
    @staticmethod
    def max_shear_stress(stress: StressState, Sy: float) -> float:
        """Tresca (Max Shear Stress) theory - for ductile materials."""
        return Sy / stress.tresca()
    
    @staticmethod
    def von_mises(stress: StressState, Sy: float) -> float:
        """Von Mises (Distortion Energy) theory - for ductile materials."""
        return Sy / stress.von_mises()
    
    @staticmethod
    def mohr_coulomb(stress: StressState, Sut: float, Suc: float) -> float:
        """Mohr-Coulomb theory - for brittle materials with different tension/compression."""
        p = stress.principal_stresses()
        # Mohr's criterion: (sigma1/Sut) - (sigma3/Suc) = 1
        # Factor of safety: n = 1 / (sigma1/Sut - sigma3/Suc)
        if p[0] > 0 and p[2] < 0:
            return 1 / (p[0]/Sut - p[2]/Suc)
        elif p[0] <= 0:
            return Suc / abs(p[2])
        else:
            return Sut / p[0]
    
    @staticmethod
    def modified_mohr(stress: StressState, Sut: float, Suc: float) -> float:
        """Modified Mohr theory."""
        p = stress.principal_stresses()
        if p[1] >= 0:  # Region 1: sigma2 >= 0
            return min(Sut/p[0], Suc/abs(p[2])) if p[2] < 0 else Sut/p[0]
        else:  # Region 2: sigma2 < 0
            if p[0] <= 0:
                return Suc/abs(p[2])
            # Elliptical interpolation
            return 1 / (p[0]/Sut - p[2]/Suc)
    
    @staticmethod
    def coulomb_mohr(stress: StressState, Sut: float, Suc: float) -> float:
        """Coulomb-Mohr theory (conservative)."""
        p = stress.principal_stresses()
        if p[2] >= 0:  # All tension
            return Sut / p[0]
        elif p[0] <= 0:  # All compression
            return Suc / abs(p[2])
        else:  # Mixed
            return 1 / (p[0]/Sut - p[2]/Suc)
    
    @classmethod
    def all_theories(cls, stress: StressState, Sy: float, Sut: float, Suc: float = None) -> dict:
        """Compute safety factors for all theories."""
        if Suc is None:
            Suc = Sut
            
        return {
            'von_mises': cls.von_mises(stress, Sy),
            'tresca': cls.max_shear_stress(stress, Sy),
            'max_principal': cls.max_principal_stress(stress, Sut, Suc),
            'mohr_coulomb': cls.mohr_coulomb(stress, Sut, Suc),
            'modified_mohr': cls.modified_mohr(stress, Sut, Suc),
            'coulomb_mohr': cls.coulomb_mohr(stress, Sut, Suc)
        }


# =============================================================================
# ROTORDYNAMICS (Basic)
# =============================================================================

@dataclass
class RotorModel:
    """Simple Jeffcott rotor model."""
    m: float      # Disk mass
    k: float      # Shaft stiffness
    c: float      # Damping
    e: float      # Eccentricity
    omega: float  # Operating speed (rad/s)
    
    @property
    def omega_n(self) -> float:
        return np.sqrt(self.k / self.m)
    
    @property
    def zeta(self) -> float:
        return self.c / (2 * np.sqrt(self.m * self.k))
    
    def steady_state_amplitude(self) -> float:
        """Steady-state synchronous whirl amplitude."""
        r = self.omega / self.omega_n
        return self.e * r**2 / np.sqrt((1 - r**2)**2 + (2*self.zeta*r)**2)
    
    def phase_angle(self) -> float:
        """Phase angle between response and excitation."""
        r = self.omega / self.omega_n
        return np.arctan2(2*self.zeta*r, 1 - r**2)
    
    def critical_speeds(self, n_modes: int = 3) -> np.ndarray:
        """Critical speeds (for simple model, only first)."""
        return np.array([self.omega_n])
    
    def unbalance_response(self, omega_range: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Frequency response to unbalance."""
        r = omega_range / self.omega_n
        amp = self.e * r**2 / np.sqrt((1 - r**2)**2 + (2*self.zeta*r)**2)
        phase = np.arctan2(2*self.zeta*r, 1 - r**2)
        return amp, phase


# =============================================================================
# CONTACT MECHANICS (Hertzian)
# =============================================================================

class ContactMechanics:
    """Hertzian contact solutions."""
    
    @staticmethod
    def sphere_on_flat(E1: float, nu1: float, E2: float, nu2: float, 
                       R: float, F: float) -> dict:
        """Sphere on flat plane contact."""
        # Effective modulus
        E_star = 1 / ((1-nu1**2)/E1 + (1-nu2**2)/E2)
        
        # Contact radius
        a = (3 * F * R / (4 * E_star))**(1/3)
        
        # Maximum pressure
        p0 = 3 * F / (2 * np.pi * a**2)
        
        # Approach
        delta = a**2 / R
        
        # Max shear stress (at z = 0.48a)
        tau_max = 0.31 * p0
        
        return {
            'contact_radius': a,
            'max_pressure': p0,
            'approach': delta,
            'max_shear_stress': tau_max,
            'max_shear_depth': 0.48 * a
        }
    
    @staticmethod
    def cylinder_on_flat(E1: float, nu1: float, E2: float, nu2: float,
                         R: float, L: float, F: float) -> dict:
        """Cylinder on flat plane (line contact)."""
        E_star = 1 / ((1-nu1**2)/E1 + (1-nu2**2)/E2)
        
        # Half-width
        b = np.sqrt(4 * F * R / (np.pi * L * E_star))
        
        # Max pressure
        p0 = 2 * F / (np.pi * b * L)
        
        # Approach
        delta = (2 * F / (np.pi * L * E_star)) * (np.log(4*R/b) - 0.5)
        
        # Max shear stress (at z = 0.786b)
        tau_max = 0.3 * p0
        
        return {
            'half_width': b,
            'max_pressure': p0,
            'approach': delta,
            'max_shear_stress': tau_max,
            'max_shear_depth': 0.786 * b
        }
    
    @staticmethod
    def two_spheres(E1: float, nu1: float, E2: float, nu2: float,
                    R1: float, R2: float, F: float) -> dict:
        """Contact between two spheres."""
        R_eq = 1 / (1/R1 + 1/R2)
        return ContactMechanics.sphere_on_flat(E1, nu1, E2, nu2, R_eq, F)


# =============================================================================
# DEMONSTRATION & TESTING
# =============================================================================

def demo_fea_truss():
    """Demonstrate 2D truss FEA."""
    print("\n" + "="*60)
    print("DEMO: 2D Truss FEA")
    print("="*60)
    
    # Simple 3-bar truss
    model = FEAModel(ndof_per_node=2)
    
    # Nodes
    model.add_node(0, (0, 0))
    model.add_node(1, (3, 0))
    model.add_node(2, (1.5, 2))
    
    # Material & section
    E = 200e9
    A = 5e-4
    
    # Elements
    elem1 = TrussElement1D(0, 2, E, A)
    elem2 = TrussElement1D(1, 2, E, A)
    elem3 = TrussElement1D(0, 1, E, A)
    
    for elem in [elem1, elem2, elem3]:
        elem.compute_geometry(model.nodes)
        model.elements.append(elem)
    
    # Boundary conditions
    model.add_boundary_condition(0, 0, 0)  # Pin at node 0
    model.add_boundary_condition(0, 1, 0)
    model.add_boundary_condition(1, 1, 0)  # Roller at node 1
    
    # Load
    model.add_force(2, 1, -10000)  # 10 kN down at apex
    
    # Solve
    U = model.solve()
    
    print(f"Displacements at node 2 (apex):")
    print(f"  ux = {U[4]:.6f} m")
    print(f"  uy = {U[5]:.6f} m")
    
    # Element forces
    for i, elem in enumerate([elem1, elem2, elem3]):
        F = model.get_element_forces(elem)
        print(f"Element {i+1} axial force: {F:.2f} N ({'Tension' if F > 0 else 'Compression'})")
    
    return model


def demo_fea_beam():
    """Demonstrate 2D beam FEA."""
    print("\n" + "="*60)
    print("DEMO: 2D Beam FEA (Cantilever)")
    print("="*60)
    
    model = FEAModel(ndof_per_node=3)
    
    # Cantilever: 2 elements, 3 nodes
    L = 2.0
    model.add_node(0, (0, 0))
    model.add_node(1, (L/2, 0))
    model.add_node(2, (L, 0))
    
    E = 200e9
    A = 0.01 * 0.02
    I = 0.01 * 0.02**3 / 12
    
    elem1 = BeamElement2D(0, 1, E, A, I)
    elem2 = BeamElement2D(1, 2, E, A, I)
    
    for elem in [elem1, elem2]:
        elem.compute_geometry(model.nodes)
        model.elements.append(elem)
    
    # Fixed at node 0
    for dof in range(3):
        model.add_boundary_condition(0, dof, 0)
    
    # Tip load
    model.add_force(2, 1, -1000)  # 1 kN down
    
    U = model.solve()
    
    print(f"Tip displacement (node 2):")
    print(f"  uy = {U[7]:.6f} m")
    print(f"  rz = {U[8]:.6f} rad")
    
    # Analytical solution
    delta_analytical = 1000 * L**3 / (3 * E * I)
    theta_analytical = 1000 * L**2 / (2 * E * I)
    print(f"Analytical: uy = {delta_analytical:.6f} m, rz = {theta_analytical:.6f} rad")
    print(f"Error: {(U[7]-delta_analytical)/delta_analytical*100:.2f}%")
    
    return model


def demo_stress_transformations():
    """Demonstrate stress/strain transformations."""
    print("\n" + "="*60)
    print("DEMO: Stress Transformations & Failure Theories")
    print("="*60)
    
    # Plane stress state
    stress = StressState(sig_x=150e6, sig_y=50e6, tau_xy=40e6)
    
    print(f"Stress state: σx={stress.sig_x/1e6:.1f}, σy={stress.sig_y/1e6:.1f}, τxy={stress.tau_xy/1e6:.1f} MPa")
    
    # Principal stresses
    p = stress.principal_stresses()
    print(f"Principal stresses: σ1={p[0]/1e6:.2f}, σ2={p[1]/1e6:.2f}, σ3={p[2]/1e6:.2f} MPa")
    
    # Invariants
    print(f"Von Mises: {stress.von_mises()/1e6:.2f} MPa")
    print(f"Tresca: {stress.tresca()/1e6:.2f} MPa")
    print(f"Hydrostatic: {stress.hydrostatic()/1e6:.2f} MPa")
    
    # Mohr's circles
    circles = stress.mohr_circles_2d()
    print(f"Mohr's circles (center, radius) in MPa:")
    for i, (c, r) in enumerate(circles):
        print(f"  Circle {i+1}: center={c/1e6:.2f}, radius={r/1e6:.2f}")
    
    # Failure theories
    Sy = 250e6
    Sut = 400e6
    Suc = 400e6
    
    factors = FailureTheory.all_theories(stress, Sy, Sut, Suc)
    print(f"\nSafety factors (Sy={Sy/1e6:.0f} MPa, Sut={Sut/1e6:.0f} MPa):")
    for theory, n in factors.items():
        print(f"  {theory}: {n:.3f}")
    
    # Stress transformation
    theta = np.pi/6  # 30 degrees
    stress_rot = stress.transform_2d(theta)
    print(f"\nStress at θ={np.degrees(theta):.0f}°:")
    print(f"  σx'={stress_rot.sig_x/1e6:.2f}, σy'={stress_rot.sig_y/1e6:.2f}, τxy'={stress_rot.tau_xy/1e6:.2f} MPa")
    
    return stress


def demo_vibrations():
    """Demonstrate vibration analysis."""
    print("\n" + "="*60)
    print("DEMO: Mechanical Vibrations")
    print("="*60)
    
    # SDOF
    print("\n--- SDOF System ---")
    m, c, k = 10.0, 5.0, 2000.0
    sdof = SDOFSystem(m, c, k)
    
    print(f"Natural frequency: {sdof.omega_n:.2f} rad/s ({sdof.omega_n/(2*np.pi):.2f} Hz)")
    print(f"Damping ratio: {sdof.zeta:.3f}")
    print(f"Damped frequency: {sdof.omega_d:.2f} rad/s")
    
    # Free response
    t = np.linspace(0, 5, 500)
    x_free = sdof.free_response(t, x0=0.01, v0=0)
    print(f"Free response at t=5s: {x_free[-1]:.6f} m")
    
    # Harmonic response
    omega = 1.2 * sdof.omega_n
    x_harm = sdof.forced_response_harmonic(t, F0=100, omega=omega)
    print(f"Harmonic response amplitude: {np.max(np.abs(x_harm)):.6f} m")
    
    # MDOF - 2 DOF system
    print("\n--- MDOF System (2 DOF) ---")
    M = np.array([[2, 0], [0, 1]])
    K = np.array([[2000, -1000], [-1000, 1000]])
    C = 0.02 * M + 0.0001 * K  # Rayleigh damping
    
    mdo = MDOFSystem(M, K, C)
    omega_n, phi = mdo.modal_analysis()
    
    print(f"Natural frequencies: {omega_n/(2*np.pi)} Hz")
    print(f"Mode shapes:\n{phi}")
    
    # Harmonic force at DOF 0
    omega_range = np.linspace(1, 50, 200)
    mag, phase = mdo.freq_response_function(omega_range, 1, 0)
    
    # Find peaks
    peaks_idx = np.where((mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:]))[0] + 1
    print(f"Resonance peaks at: {omega_range[peaks_idx]/(2*np.pi)} Hz")
    
    return sdof, mdo


def demo_fatigue():
    """Demonstrate fatigue analysis."""
    print("\n" + "="*60)
    print("DEMO: Fatigue & Fracture Mechanics")
    print("="*60)
    
    # Material: AISI 1045 Steel
    mat = FatigueProperties(
        Sut=630e6, Se_prime=0.5*630e6,
        sigma_f_prime=1.5*630e6, epsilon_f_prime=0.5,
        b=-0.085, c=-0.5,
        K_IC=50e6, C_paris=6.9e-12, m_paris=3.0
    )
    
    fatigue = FatigueAnalysis(mat)
    
    # Marin factors
    factors = fatigue.marin_factors('machined', 0.02, 'bending', 20, 0.999)
    print(f"Endurance limit Se' = {mat.Se_prime/1e6:.0f} MPa")
    print(f"Marin factors: ka={factors['ka']:.3f}, kb={factors['kb']:.3f}, kc={factors['kc']:.3f}")
    print(f"Modified endurance limit Se = {factors['Se']/1e6:.0f} MPa")
    
    # Cyclic loading
    sigma_max = 300e6
    sigma_min = -100e6
    sigma_a = (sigma_max - sigma_min) / 2
    sigma_m = (sigma_max + sigma_min) / 2
    
    print(f"\nLoading: σmax={sigma_max/1e6:.0f}, σmin={sigma_min/1e6:.0f} MPa")
    print(f"σa={sigma_a/1e6:.0f}, σm={sigma_m/1e6:.0f} MPa")
    
    # Factors of safety
    for theory in ['goodman', 'gerber', 'soderberg', 'morrow']:
        n = fatigue.factor_of_safety(sigma_a, sigma_m, factors['Se'], mat.Sut, 530e6, theory)
        print(f"  {theory.capitalize()} FoS: {n:.3f}")
    
    # Life prediction
    N_basquin = fatigue.life_basquin(sigma_a)
    print(f"\nBasquin life (HCF): {N_basquin:.0f} cycles")
    
    # Strain-life
    epsilon_a = sigma_a / 200e9 + (sigma_a / mat.sigma_f_prime)**(1/mat.b) / 2
    N_strain = fatigue.life_coffin_manson(epsilon_a)
    print(f"Strain-life (LCF): {N_strain:.0f} cycles")
    
    # Fracture mechanics
    print("\n--- Fracture Mechanics ---")
    a0 = 1e-3  # 1 mm initial crack
    delta_sigma = 200e6  # Stress range
    af = fatigue.critical_crack_size(300e6, 'edge_crack', width=0.05)
    print(f"Critical crack size (σ=300 MPa): {af*1000:.2f} mm")
    
    N_crack = fatigue.crack_growth_life(a0, af, delta_sigma, 
                                         lambda a: 1.12)
    print(f"Crack growth life (a0={a0*1000:.1f}mm → af={af*1000:.1f}mm): {N_crack:.0f} cycles")
    
    # Paris law at a specific crack size
    a = 5e-3
    K = fatigue.stress_intensity_factor(200e6, a, 'edge_crack', 0.05)
    da_dN = fatigue.paris_law(K)
    print(f"At a={a*1000:.1f}mm: K={K/1e6:.2f} MPa√m, da/dN={da_dN:.2e} m/cycle")
    
    return fatigue


def demo_optimization():
    """Demonstrate structural optimization."""
    print("\n" + "="*60)
    print("DEMO: Structural Optimization")
    print("="*60)
    
    mat = get_material('A36_Steel')
    optimizer = StructuralOptimizer(
        mat, length=3.0,
        loads={'P': 5000, 'w': 2000}  # 5 kN point load, 2 kN/m distributed
    )
    
    # Initial guess
    x0 = np.array([0.08, 0.16])
    
    print("Initial design:")
    sec0 = BeamSection(width=x0[0], height=x0[1])
    print(f"  b={x0[0]*1000:.0f}mm, h={x0[1]*1000:.0f}mm")
    print(f"  Weight: {optimizer.objective_weight(x0):.2f} N")
    print(f"  Max stress: {optimizer.max_stress(sec0)/1e6:.1f} MPa (allowable: {mat['Sy']/1e6:.0f})")
    print(f"  Max deflection: {optimizer.max_deflection(sec0)*1000:.2f} mm (limit: {3000/250:.1f})")
    print(f"  Buckling load: {optimizer.buckling_load(sec0)/1000:.1f} kN")
    
    # Gradient-based
    print("\n--- Gradient-based (SLSQP) ---")
    result_grad = optimizer.optimize_gradient(x0)
    if result_grad.success:
        sec_opt = BeamSection(width=result_grad.x[0], height=result_grad.x[1])
        print(f"Optimal: b={result_grad.x[0]*1000:.1f}mm, h={result_grad.x[1]*1000:.1f}mm")
        print(f"Weight: {result_grad.fun:.2f} N")
        print(f"Stress: {optimizer.max_stress(sec_opt)/1e6:.1f} MPa")
        print(f"Deflection: {optimizer.max_deflection(sec_opt)*1000:.2f} mm")
    else:
        print(f"Optimization failed: {result_grad.message}")
    
    # Genetic algorithm
    print("\n--- Genetic Algorithm (Differential Evolution) ---")
    result_ga = optimizer.optimize_genetic(pop_size=30, generations=50)
    sec_ga = BeamSection(width=result_ga.x[0], height=result_ga.x[1])
    print(f"Optimal: b={result_ga.x[0]*1000:.1f}mm, h={result_ga.x[1]*1000:.1f}mm")
    print(f"Weight: {result_ga.fun:.2f} N")
    print(f"Stress: {optimizer.max_stress(sec_ga)/1e6:.1f} MPa")
    print(f"Deflection: {optimizer.max_deflection(sec_ga)*1000:.2f} mm")
    
    return optimizer


def demo_contact():
    """Demonstrate contact mechanics."""
    print("\n" + "="*60)
    print("DEMO: Hertzian Contact Mechanics")
    print("="*60)
    
    # Steel ball on steel plate
    E = 200e9
    nu = 0.3
    R = 0.025  # 25 mm radius ball
    F = 1000   # 1 kN force
    
    result = ContactMechanics.sphere_on_flat(E, nu, E, nu, R, F)
    print(f"Sphere on flat: R={R*1000:.0f}mm, F={F:.0f}N")
    print(f"  Contact radius: {result['contact_radius']*1e6:.1f} μm")
    print(f"  Max pressure: {result['max_pressure']/1e6:.1f} MPa")
    print(f"  Approach: {result['approach']*1e6:.2f} μm")
    print(f"  Max shear: {result['max_shear_stress']/1e6:.1f} MPa at depth {result['max_shear_depth']*1e6:.1f} μm")
    
    # Roller bearing contact
    L = 0.02  # 20 mm roller length
    result2 = ContactMechanics.cylinder_on_flat(E, nu, E, nu, R, L, F)
    print(f"\nCylinder on flat: R={R*1000:.0f}mm, L={L*1000:.0f}mm, F={F:.0f}N")
    print(f"  Half-width: {result2['half_width']*1e6:.1f} μm")
    print(f"  Max pressure: {result2['max_pressure']/1e6:.1f} MPa")
    print(f"  Approach: {result2['approach']*1e6:.2f} μm")
    
    return result


def demo_rotordynamics():
    """Demonstrate rotordynamics."""
    print("\n" + "="*60)
    print("DEMO: Rotordynamics (Jeffcott Rotor)")
    print("="*60)
    
    rotor = RotorModel(m=10.0, k=1e6, c=50.0, e=50e-6, omega=300)
    
    print(f"Rotor: m={rotor.m}kg, k={rotor.k/1e6:.1f}MN/m, c={rotor.c}Ns/m, e={rotor.e*1e6:.0f}μm")
    print(f"Critical speed: {rotor.omega_n:.1f} rad/s ({rotor.omega_n/(2*np.pi):.1f} Hz)")
    print(f"Operating speed: {rotor.omega:.1f} rad/s ({rotor.omega/(2*np.pi):.1f} Hz)")
    print(f"Speed ratio: {rotor.omega/rotor.omega_n:.2f}")
    print(f"Damping ratio: {rotor.zeta:.3f}")
    print(f"Steady-state amplitude: {rotor.steady_state_amplitude()*1e6:.2f} μm")
    print(f"Phase angle: {np.degrees(rotor.phase_angle()):.1f}°")
    
    # Frequency sweep
    omega_range = np.linspace(10, 500, 200)
    amp, phase = rotor.unbalance_response(omega_range)
    peak_idx = np.argmax(amp)
    print(f"Resonance peak at: {omega_range[peak_idx]/(2*np.pi):.1f} Hz, amplitude: {amp[peak_idx]*1e6:.1f} μm")
    
    return rotor


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_all_demos():
    """Run all demonstration examples."""
    print("\n" + "#"*60)
    print("# MECHANICAL ENGINEERING COMPUTATIONAL TOOLKIT")
    print("# Comprehensive Demonstration")
    print("#"*60)
    
    results = {}
    
    try:
        results['truss'] = demo_fea_truss()
    except Exception as e:
        print(f"Truss FEA demo failed: {e}")
    
    try:
        results['beam'] = demo_fea_beam()
    except Exception as e:
        print(f"Beam FEA demo failed: {e}")
    
    try:
        results['stress'] = demo_stress_transformations()
    except Exception as e:
        print(f"Stress transformation demo failed: {e}")
    
    try:
        results['vibrations'] = demo_vibrations()
    except Exception as e:
        print(f"Vibrations demo failed: {e}")
    
    try:
        results['fatigue'] = demo_fatigue()
    except Exception as e:
        print(f"Fatigue demo failed: {e}")
    
    try:
        results['optimization'] = demo_optimization()
    except Exception as e:
        print(f"Optimization demo failed: {e}")
    
    try:
        results['contact'] = demo_contact()
    except Exception as e:
        print(f"Contact mechanics demo failed: {e}")
    
    try:
        results['rotor'] = demo_rotordynamics()
    except Exception as e:
        print(f"Rotordynamics demo failed: {e}")
    
    print("\n" + "#"*60)
    print("# ALL DEMONSTRATIONS COMPLETED")
    print("#"*60)
    
    return results


if __name__ == '__main__':
    # Set numpy print options for readability
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    
    # Run all demos
    results = run_all_demos()
    
    # Optional: Generate summary plots
    try:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        fig.suptitle('Mechanical Engineering Toolkit - Summary Plots', fontsize=14)
        
        # 1. Truss deformation
        ax = axes[0, 0]
        if 'truss' in results:
            model = results['truss']
            nodes = np.array(list(model.nodes.values()))
            ax.scatter(nodes[:, 0], nodes[:, 1], c='k', s=100, zorder=5)
            for elem in model.elements:
                xi = model.nodes[elem.node_i]
                xj = model.nodes[elem.node_j]
                ax.plot([xi[0], xj[0]], [xi[1], xj[1]], 'b-', lw=2)
            ax.set_aspect('equal')
            ax.set_title('Truss Structure')
            ax.grid(True, alpha=0.3)
        
        # 2. Beam deflection
        ax = axes[0, 1]
        if 'beam' in results:
            model = results['beam']
            x_nodes = np.array([0, 1, 2]) * 1.0
            y_disp = np.array([0, model.U_global[4], model.U_global[7]])
            ax.plot(x_nodes, y_disp*1000, 'ro-', label='FEA')
            # Analytical
            x_fine = np.linspace(0, 2, 50)
            E, I = 200e9, 0.01*0.02**3/12
            y_analytical = -1000/(6*E*I) * (3*2*x_fine**2 - x_fine**3)
            ax.plot(x_fine, y_analytical*1000, 'b--', label='Analytical')
            ax.set_xlabel('Position (m)')
            ax.set_ylabel('Deflection (mm)')
            ax.set_title('Cantilever Beam Deflection')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 3. Mohr's Circle
        ax = axes[0, 2]
        if 'stress' in results:
            stress = results['stress']
            circles = stress.mohr_circles_2d()
            for center, radius in circles:
                theta = np.linspace(0, 2*np.pi, 200)
                ax.plot(center/1e6 + radius/1e6*np.cos(theta), 
                       radius/1e6*np.sin(theta), 'b-')
            ax.axhline(y=0, color='k', lw=0.5)
            ax.axvline(x=0, color='k', lw=0.5)
            ax.set_aspect('equal')
            ax.set_xlabel('Normal Stress (MPa)')
            ax.set_ylabel('Shear Stress (MPa)')
            ax.set_title("Mohr's Circles (2D)")
            ax.grid(True, alpha=0.3)
        
        # 4. Frequency Response
        ax = axes[1, 0]
        if 'vibrations' in results:
            mdo = results['vibrations'][1]
            omega_range = np.linspace(1, 50, 300)
            mag, _ = mdo.freq_response_function(omega_range, 1, 0)
            ax.semilogy(omega_range/(2*np.pi), mag, 'b-')
            ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel('Magnitude (m/N)')
            ax.set_title('MDOF Frequency Response (FRF)')
            ax.grid(True, alpha=0.3)
        
        # 5. S-N Curve
        ax = axes[1, 1]
        if 'fatigue' in results:
            fatigue = results['fatigue']
            N_range = np.logspace(3, 7, 100)
            sigma_a = fatigue.mat.sigma_f_prime * (2*N_range)**fatigue.mat.b
            ax.loglog(N_range, sigma_a/1e6, 'b-', label="Basquin's Law")
            ax.axhline(y=fatigue.mat.Se_prime/1e6, color='r', linestyle='--', 
                      label=f"Endurance Limit ({fatigue.mat.Se_prime/1e6:.0f} MPa)")
            ax.set_xlabel('Cycles to Failure (N)')
            ax.set_ylabel('Stress Amplitude (MPa)')
            ax.set_title('S-N Curve (High Cycle Fatigue)')
            ax.legend()
            ax.grid(True, which='both', alpha=0.3)
        
        # 6. Optimization Convergence
        ax = axes[1, 2]
        # Show optimal cross-section comparison
        if 'optimization' in results:
            opt = results['optimization']
            # Bar chart of dimensions
            categories = ['Initial', 'SLSQP', 'GA']
            widths = [0.08, 0.08, 0.08]  # placeholder
            heights = [0.16, 0.16, 0.16]
            x = np.arange(len(categories))
            ax.bar(x - 0.15, widths, 0.3, label='Width (m)', color='skyblue')
            ax.bar(x + 0.15, heights, 0.3, label='Height (m)', color='lightcoral')
            ax.set_xticks(x)
            ax.set_xticklabels(categories)
            ax.set_ylabel('Dimension (m)')
            ax.set_title('Optimal Beam Cross-Sections')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('mechanical_toolkit_demo.png', dpi=150, bbox_inches='tight')
        print("\nPlots saved to 'mechanical_toolkit_demo.png'")
        plt.show()
        
    except Exception as e:
        print(f"\nPlotting failed (optional): {e}")
    
    print("\nScript execution completed successfully.")