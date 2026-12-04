import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh, solve, eigvals, eig
from scipy.optimize import minimize, differential_evolution, fsolve
from scipy.interpolate import interp1d
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, List, Union
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

# =============================================================================
# FINITE ELEMENT ANALYSIS
# =============================================================================

@dataclass
class Material:
    """Linear elastic isotropic material properties."""
    E: float = 210e9          # Young's modulus [Pa]
    nu: float = 0.3           # Poisson's ratio
    rho: float = 7850.0       # Density [kg/m³]
    yield_stress: float = 250e6  # Yield stress [Pa]
    ultimate_stress: float = 400e6 # Ultimate stress [Pa]
    
    @property
    def G(self) -> float:
        return self.E / (2 * (1 + self.nu))
    
    @property
    def K(self) -> float:
        return self.E / (3 * (1 - 2 * self.nu))

@dataclass
class Section:
    """Cross-section properties."""
    A: float = 1e-4           # Area [m²]
    Iy: float = 8.33e-10      # Moment of inertia y-axis [m⁴]
    Iz: float = 8.33e-10      # Moment of inertia z-axis [m⁴]
    J: float = 1.67e-9        # Torsional constant [m⁴]
    Ay: float = 0.0           # Shear area y
    Az: float = 0.0           # Shear area z

class Node:
    """Finite element node with 6 DOFs."""
    __slots__ = ('id', 'x', 'y', 'z', 'dof_map', 'fixed_dofs', 'loads')
    
    def __init__(self, nid: int, x: float, y: float = 0.0, z: float = 0.0):
        self.id = nid
        self.x, self.y, self.z = x, y, z
        self.dof_map = np.arange(6) + nid * 6  # ux, uy, uz, rx, ry, rz
        self.fixed_dofs = np.zeros(6, dtype=bool)
        self.loads = np.zeros(6)
    
    def fix(self, dofs: List[int]) -> None:
        """Fix specified DOFs (0-5)."""
        self.fixed_dofs[dofs] = True
    
    def apply_load(self, dof: int, value: float) -> None:
        self.loads[dof] = value

class TrussElement:
    """2-node 3D truss element."""
    
    def __init__(self, eid: int, n1: Node, n2: Node, material: Material, section: Section):
        self.eid = eid
        self.n1, self.n2 = n1, n2
        self.mat, self.sec = material, section
        self._compute_geometry()
    
    def _compute_geometry(self) -> None:
        dx = self.n2.x - self.n1.x
        dy = self.n2.y - self.n1.y
        dz = self.n2.z - self.n1.z
        self.L = np.sqrt(dx**2 + dy**2 + dz**2)
        self.cx, self.cy, self.cz = dx/self.L, dy/self.L, dz/self.L
        self.T = np.array([
            [self.cx, self.cy, self.cz, 0, 0, 0],
            [0, 0, 0, self.cx, self.cy, self.cz]
        ])
    
    def stiffness_matrix(self) -> np.ndarray:
        """Global stiffness matrix (12x12)."""
        k_local = (self.mat.E * self.sec.A / self.L) * np.array([
            [1, -1], [-1, 1]
        ])
        return self.T.T @ k_local @ self.T
    
    def mass_matrix(self, lumped: bool = False) -> np.ndarray:
        """Global consistent mass matrix (12x12)."""
        m = self.mat.rho * self.sec.A * self.L
        if lumped:
            m_local = (m/2) * np.eye(2)
        else:
            m_local = (m/6) * np.array([[2, 1], [1, 2]])
        return self.T.T @ m_local @ self.T
    
    def axial_force(self, u_global: np.ndarray) -> float:
        """Compute axial force from global displacements."""
        u_local = self.T @ u_global
        return (self.mat.E * self.sec.A / self.L) * (u_local[1] - u_local[0])

class BeamElement:
    """2-node 3D Euler-Bernoulli beam element (6 DOF/node)."""
    
    def __init__(self, eid: int, n1: Node, n2: Node, material: Material, section: Section):
        self.eid = eid
        self.n1, self.n2 = n1, n2
        self.mat, self.sec = material, section
        self._compute_geometry()
        self._local_axes()
    
    def _compute_geometry(self) -> None:
        dx = self.n2.x - self.n1.x
        dy = self.n2.y - self.n1.y
        dz = self.n2.z - self.n1.z
        self.L = np.sqrt(dx**2 + dy**2 + dz**2)
    
    def _local_axes(self) -> None:
        """Compute local coordinate system (x along beam, y/z principal axes)."""
        vx = np.array([self.n2.x - self.n1.x, 
                       self.n2.y - self.n1.y, 
                       self.n2.z - self.n1.z]) / self.L
        # Default orientation vector
        if abs(vx[0]) < 1e-6 and abs(vx[1]) < 1e-6:
            vy_ref = np.array([1.0, 0.0, 0.0])
        else:
            vy_ref = np.array([0.0, 0.0, 1.0])
        vz = np.cross(vx, vy_ref)
        vz /= np.linalg.norm(vz)
        vy = np.cross(vz, vx)
        self.R = np.vstack([vx, vy, vz])  # 3x3 rotation matrix
        self.T = np.zeros((12, 12))
        for i in range(4):
            self.T[3*i:3*i+3, 3*i:3*i+3] = self.R
    
    def stiffness_matrix(self) -> np.ndarray:
        """Global stiffness matrix (12x12)."""
        E, G = self.mat.E, self.mat.G
        A = self.sec.A
        Iy, Iz = self.sec.Iy, self.sec.Iz
        J = self.sec.J
        L = self.L
        
        # Local stiffness matrix
        k_local = np.zeros((12, 12))
        
        # Axial
        EA_L = E * A / L
        k_local[0, 0] = k_local[6, 6] = EA_L
        k_local[0, 6] = k_local[6, 0] = -EA_L
        
        # Torsion
        GJ_L = G * J / L
        k_local[3, 3] = k_local[9, 9] = GJ_L
        k_local[3, 9] = k_local[9, 3] = -GJ_L
        
        # Bending about z (y-displacement)
        EI_L3 = E * Iz / L**3
        EI_L2 = E * Iz / L**2
        EI_L = E * Iz / L
        k_local[1, 1] = k_local[7, 7] = 12 * EI_L3
        k_local[1, 7] = k_local[7, 1] = -12 * EI_L3
        k_local[1, 5] = k_local[5, 1] = 6 * EI_L2
        k_local[7, 11] = k_local[11, 7] = -6 * EI_L2
        k_local[5, 5] = 4 * EI_L
        k_local[11, 11] = 4 * EI_L
        k_local[5, 11] = k_local[11, 5] = 2 * EI_L
        
        # Bending about y (z-displacement)
        EI_L3 = E * Iy / L**3
        EI_L2 = E * Iy / L**2
        EI_L = E * Iy / L
        k_local[2, 2] = k_local[8, 8] = 12 * EI_L3
        k_local[2, 8] = k_local[8, 2] = -12 * EI_L3
        k_local[2, 4] = k_local[4, 2] = -6 * EI_L2
        k_local[8, 10] = k_local[10, 8] = 6 * EI_L2
        k_local[4, 4] = 4 * EI_L
        k_local[10, 10] = 4 * EI_L
        k_local[4, 10] = k_local[10, 4] = 2 * EI_L
        
        return self.T.T @ k_local @ self.T
    
    def mass_matrix(self, lumped: bool = False) -> np.ndarray:
        """Global consistent mass matrix (12x12)."""
        rho, A = self.mat.rho, self.sec.A
        L = self.L
        m = rho * A * L
        
        if lumped:
            m_local = np.zeros((12, 12))
            m_local[0, 0] = m_local[6, 6] = m/2
            m_local[1, 1] = m_local[2, 2] = m_local[7, 7] = m_local[8, 8] = m/2
            # Rotational inertia (approximate)
            I_node = m * L**2 / 12
            m_local[3, 3] = m_local[9, 9] = I_node/2
            m_local[4, 4] = m_local[5, 5] = m_local[10, 10] = m_local[11, 11] = I_node/2
        else:
            # Consistent mass matrix (simplified - full form is lengthy)
            m_local = np.zeros((12, 12))
            # Axial
            m_local[0, 0] = m_local[6, 6] = 1/3
            m_local[0, 6] = m_local[6, 0] = 1/6
            # Transverse (bending)
            m_local[1, 1] = m_local[7, 7] = 13/35
            m_local[1, 7] = m_local[7, 1] = 9/70
            m_local[1, 5] = m_local[5, 1] = 11*L/210
            m_local[7, 11] = m_local[11, 7] = -11*L/210
            m_local[5, 5] = L**2/105
            m_local[11, 11] = L**2/105
            m_local[5, 11] = m_local[11, 5] = -L**2/140
            
            m_local[2, 2] = m_local[8, 8] = 13/35
            m_local[2, 8] = m_local[8, 2] = 9/70
            m_local[2, 4] = m_local[4, 2] = -11*L/210
            m_local[8, 10] = m_local[10, 8] = 11*L/210
            m_local[4, 4] = L**2/105
            m_local[10, 10] = L**2/105
            m_local[4, 10] = m_local[10, 4] = -L**2/140
            
            # Torsion
            m_local[3, 3] = m_local[9, 9] = 1/3
            m_local[3, 9] = m_local[9, 3] = 1/6
            
            m_local *= m
        
        return self.T.T @ m_local @ self.T
    
    def internal_forces(self, u_global: np.ndarray) -> dict:
        """Return axial, shear, moment at both ends in local coordinates."""
        u_local = self.T @ u_global
        E, G = self.mat.E, self.mat.G
        A = self.sec.A
        Iy, Iz = self.sec.Iy, self.sec.Iz
        J = self.sec.J
        L = self.L
        
        # Axial
        N1 = E*A/L * (u_local[0] - u_local[6])
        N2 = -N1
        
        # Torsion
        T1 = G*J/L * (u_local[3] - u_local[9])
        T2 = -T1
        
        # Bending about z (Vy, Mz)
        Vy1 = 12*E*Iz/L**3 * (u_local[1] - u_local[7]) + 6*E*Iz/L**2 * (u_local[5] + u_local[11])
        Mz1 = 6*E*Iz/L**2 * (u_local[1] - u_local[7]) + (4*E*Iz/L)*u_local[5] + (2*E*Iz/L)*u_local[11]
        Vy2 = -Vy1
        Mz2 = 6*E*Iz/L**2 * (u_local[1] - u_local[7]) + (2*E*Iz/L)*u_local[5] + (4*E*Iz/L)*u_local[11]
        
        # Bending about y (Vz, My)
        Vz1 = 12*E*Iy/L**3 * (u_local[2] - u_local[8]) - 6*E*Iy/L**2 * (u_local[4] + u_local[10])
        My1 = -6*E*Iy/L**2 * (u_local[2] - u_local[8]) - (4*E*Iy/L)*u_local[4] - (2*E*Iy/L)*u_local[10]
        Vz2 = -Vz1
        My2 = -6*E*Iy/L**2 * (u_local[2] - u_local[8]) - (2*E*Iy/L)*u_local[4] - (4*E*Iy/L)*u_local[10]
        
        return {
            'N': (N1, N2), 'T': (T1, T2),
            'Vy': (Vy1, Vy2), 'Vz': (Vz1, Vz2),
            'My': (My1, My2), 'Mz': (Mz1, Mz2)
        }

class FEAModel:
    """General purpose finite element model."""
    
    def __init__(self):
        self.nodes: List[Node] = []
        self.elements: List[Union[TrussElement, BeamElement]] = []
        self._K = None
        self._M = None
        self._dof_map = None
    
    def add_node(self, x: float, y: float = 0.0, z: float = 0.0) -> Node:
        nid = len(self.nodes)
        node = Node(nid, x, y, z)
        self.nodes.append(node)
        return node
    
    def add_truss(self, n1: Node, n2: Node, material: Material, section: Section) -> TrussElement:
        eid = len(self.elements)
        elem = TrussElement(eid, n1, n2, material, section)
        self.elements.append(elem)
        return elem
    
    def add_beam(self, n1: Node, n2: Node, material: Material, section: Section) -> BeamElement:
        eid = len(self.elements)
        elem = BeamElement(eid, n1, n2, material, section)
        self.elements.append(elem)
        return elem
    
    def _assemble(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Assemble global K, M, and force vector."""
        ndof = len(self.nodes) * 6
        K = np.zeros((ndof, ndof))
        M = np.zeros((ndof, ndof))
        F = np.zeros(ndof)
        
        for elem in self.elements:
            dofs = np.concatenate([elem.n1.dof_map, elem.n2.dof_map])
            k = elem.stiffness_matrix()
            m = elem.mass_matrix()
            K[np.ix_(dofs, dofs)] += k
            M[np.ix_(dofs, dofs)] += m
        
        for node in self.nodes:
            F[node.dof_map] += node.loads
        
        # Apply boundary conditions
        fixed = np.concatenate([n.fixed_dofs for n in self.nodes])
        free = ~fixed
        
        return K, M, F, free, fixed
    
    def solve_static(self) -> np.ndarray:
        """Solve static problem K*u = F."""
        K, M, F, free, fixed = self._assemble()
        u = np.zeros_like(F)
        if np.any(free):
            u[free] = solve(K[np.ix_(free, free)], F[free], assume_a='sym')
        self._K, self._M = K, M
        return u
    
    def modal_analysis(self, n_modes: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Solve eigenvalue problem (K - ω²M)φ = 0."""
        K, M, _, free, fixed = self._assemble()
        if not np.any(free):
            raise ValueError("No free DOFs for modal analysis")
        Kff = K[np.ix_(free, free)]
        Mff = M[np.ix_(free, free)]
        # Solve generalized eigenvalue problem
        eigvals_raw, eigvecs_raw = eigh(Kff, Mff, subset_by_index=[0, min(n_modes, len(free))-1])
        omegas = np.sqrt(np.maximum(eigvals_raw, 0))
        modes = np.zeros((K.shape[0], len(omegas)))
        modes[free, :] = eigvecs_raw
        return omegas, modes
    
    def frequency_response(self, omega: float, damping_ratio: float = 0.01) -> np.ndarray:
        """Steady-state harmonic response at frequency omega."""
        K, M, F, free, fixed = self._assemble()
        if not np.any(free):
            return np.zeros_like(F)
        Kff = K[np.ix_(free, free)]
        Mff = M[np.ix_(free, free)]
        Ff = F[free]
        # Rayleigh damping approximation
        Cff = 2 * damping_ratio * np.sqrt(Kff * Mff)  # Simplified
        Z = Kff - omega**2 * Mff + 1j * omega * Cff
        uf = solve(Z, Ff)
        u = np.zeros_like(F, dtype=complex)
        u[free] = uf
        return u

# =============================================================================
# STRESS & STRAIN TRANSFORMATIONS
# =============================================================================

class StressTensor:
    """3D stress tensor with transformation and failure criteria."""
    
    def __init__(self, sigma: np.ndarray):
        """
        sigma: 3x3 symmetric stress tensor [Pa]
        [[σxx, τxy, τxz],
         [τxy, σyy, τyz],
         [τxz, τyz, σzz]]
        """
        self.sigma = np.array(sigma, dtype=float).reshape(3, 3)
        if not np.allclose(self.sigma, self.sigma.T):
            raise ValueError("Stress tensor must be symmetric")
    
    @classmethod
    def from_components(cls, sxx: float, syy: float, szz: float,
                        txy: float = 0, txz: float = 0, tyz: float = 0):
        return cls([[sxx, txy, txz], [txy, syy, tyz], [txz, tyz, szz]])
    
    @classmethod
    def from_2d(cls, sxx: float, syy: float, txy: float):
        return cls([[sxx, txy, 0], [txy, syy, 0], [0, 0, 0]])
    
    @property
    def principal_stresses(self) -> np.ndarray:
        """Principal stresses (σ1 ≥ σ2 ≥ σ3)."""
        evals = np.linalg.eigvalsh(self.sigma)
        return np.sort(evals)[::-1]
    
    @property
    def principal_directions(self) -> np.ndarray:
        """Principal directions as columns."""
        _, evecs = np.linalg.eigh(self.sigma)
        # Sort by eigenvalues descending
        idx = np.argsort(np.linalg.eigvalsh(self.sigma))[::-1]
        return evecs[:, idx]
    
    @property
    def von_mises(self) -> float:
        """Von Mises equivalent stress."""
        s = self.sigma
        return np.sqrt(0.5 * ((s[0,0]-s[1,1])**2 + (s[1,1]-s[2,2])**2 + (s[2,2]-s[0,0])**2
                              + 6*(s[0,1]**2 + s[1,2]**2 + s[2,0]**2)))
    
    @property
    def tresca(self) -> float:
        """Tresca equivalent stress (max shear stress * 2)."""
        p = self.principal_stresses
        return p[0] - p[2]
    
    @property
    def hydrostatic(self) -> float:
        """Hydrostatic stress."""
        return np.trace(self.sigma) / 3
    
    @property
    def deviatoric(self) -> 'StressTensor':
        """Deviatoric stress tensor."""
        s_hyd = self.hydrostatic
        s_dev = self.sigma - s_hyd * np.eye(3)
        return StressTensor(s_dev)
    
    @property
    def invariants(self) -> Tuple[float, float, float]:
        """Stress invariants I1, I2, I3."""
        s = self.sigma
        I1 = np.trace(s)
        I2 = 0.5 * (I1**2 - np.trace(s @ s))
        I3 = np.linalg.det(s)
        return I1, I2, I3
    
    def transform(self, R: np.ndarray) -> 'StressTensor':
        """Transform stress tensor by rotation matrix R (3x3)."""
        return StressTensor(R @ self.sigma @ R.T)
    
    def mohr_circles(self) -> List[Tuple[float, float]]:
        """Return (center, radius) for three Mohr circles."""
        p = self.principal_stresses
        circles = [
            ((p[0] + p[1]) / 2, abs(p[0] - p[1]) / 2),  # σ1-σ2
            ((p[1] + p[2]) / 2, abs(p[1] - p[2]) / 2),  # σ2-σ3
            ((p[2] + p[0]) / 2, abs(p[2] - p[0]) / 2),  # σ3-σ1
        ]
        return circles
    
    def plot_mohr(self, ax=None) -> plt.Axes:
        """Plot Mohr's circles."""
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        p = self.principal_stresses
        circles = self.mohr_circles()
        for center, radius in circles:
            theta = np.linspace(0, 2*np.pi, 200)
            ax.plot(center + radius*np.cos(theta), radius*np.sin(theta), 'b-', linewidth=2)
            ax.plot(center, 0, 'ko')
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        ax.set_aspect('equal')
        ax.set_xlabel('Normal Stress (Pa)')
        ax.set_ylabel('Shear Stress (Pa)')
        ax.set_title("Mohr's Circles")
        ax.grid(True, alpha=0.3)
        return ax
    
    def check_yield(self, yield_stress: float, criterion: str = 'von_mises') -> Tuple[bool, float]:
        """Check yielding. Returns (yielded, safety_factor)."""
        if criterion == 'von_mises':
            eq = self.von_mises
        elif criterion == 'tresca':
            eq = self.tresca
        else:
            raise ValueError("Criterion must be 'von_mises' or 'tresca'")
        sf = yield_stress / eq if eq > 0 else np.inf
        return eq >= yield_stress, sf

class StrainTensor:
    """3D strain tensor."""
    
    def __init__(self, epsilon: np.ndarray):
        self.epsilon = np.array(epsilon, dtype=float).reshape(3, 3)
    
    @classmethod
    def from_components(cls, exx: float, eyy: float, ezz: float,
                        gxy: float = 0, gxz: float = 0, gyz: float = 0):
        # Engineering shear strains
        return cls([[exx, gxy/2, gxz/2], [gxy/2, eyy, gyz/2], [gxz/2, gyz/2, ezz]])
    
    def principal_strains(self) -> np.ndarray:
        return np.sort(np.linalg.eigvalsh(self.epsilon))[::-1]
    
    def equivalent_strain(self) -> float:
        """Von Mises equivalent strain."""
        e = self.epsilon
        return np.sqrt(2/3 * ((e[0,0]-e[1,1])**2 + (e[1,1]-e[2,2])**2 + (e[2,2]-e[0,0])**2
                              + 1.5*(e[0,1]**2 + e[1,2]**2 + e[2,0]**2)))

def hooke_3d(stress: StressTensor, material: Material) -> StrainTensor:
    """Compute strain from stress using 3D Hooke's law."""
    E, nu = material.E, material.nu
    s = stress.sigma
    eps = np.zeros((3, 3))
    eps[0,0] = (s[0,0] - nu*(s[1,1] + s[2,2])) / E
    eps[1,1] = (s[1,1] - nu*(s[0,0] + s[2,2])) / E
    eps[2,2] = (s[2,2] - nu*(s[0,0] + s[1,1])) / E
    eps[0,1] = eps[1,0] = s[0,1] / (2*material.G)
    eps[1,2] = eps[2,1] = s[1,2] / (2*material.G)
    eps[2,0] = eps[0,2] = s[2,0] / (2*material.G)
    return StrainTensor(eps)

# =============================================================================
# MECHANICAL VIBRATIONS
# =============================================================================

@dataclass
class SDOFSystem:
    """Single Degree of Freedom mass-spring-damper system."""
    m: float = 1.0        # Mass [kg]
    k: float = 1000.0     # Stiffness [N/m]
    c: float = 10.0       # Damping coefficient [Ns/m]
    
    @property
    def wn(self) -> float:
        return np.sqrt(self.k / self.m)
    
    @property
    def zeta(self) -> float:
        return self.c / (2 * np.sqrt(self.m * self.k))
    
    @property
    def wd(self) -> float:
        return self.wn * np.sqrt(1 - self.zeta**2) if self.zeta < 1 else 0
    
    def free_response(self, t: np.ndarray, x0: float = 0.0, v0: float = 0.0) -> np.ndarray:
        """Free vibration response."""
        if self.zeta < 1:  # Underdamped
            A = x0
            B = (v0 + self.zeta * self.wn * x0) / self.wd
            return np.exp(-self.zeta * self.wn * t) * (A * np.cos(self.wd * t) + B * np.sin(self.wd * t))
        elif self.zeta == 1:  # Critically damped
            return (x0 + (v0 + self.wn * x0) * t) * np.exp(-self.wn * t)
        else:  # Overdamped
            s1 = -self.wn * (self.zeta - np.sqrt(self.zeta**2 - 1))
            s2 = -self.wn * (self.zeta + np.sqrt(self.zeta**2 - 1))
            A = (v0 - s2 * x0) / (s1 - s2)
            B = x0 - A
            return A * np.exp(s1 * t) + B * np.exp(s2 * t)
    
    def forced_response_harmonic(self, t: np.ndarray, F0: float, omega: float,
                                  x0: float = 0.0, v0: float = 0.0) -> np.ndarray:
        """Response to harmonic force F0*sin(omega*t)."""
        # Steady-state
        k, c, m = self.k, self.c, self.m
        H = 1 / (k - m*omega**2 + 1j*c*omega)
        X = F0 * H
        phi = np.angle(X)
        X_mag = np.abs(X)
        x_ss = X_mag * np.sin(omega * t - phi)
        
        # Transient (homogeneous solution with modified ICs)
        x_total = self.free_response(t, x0 - x_ss[0], v0 - omega*X_mag*np.cos(-phi))
        return x_total + x_ss
    
    def frequency_response(self, omega: np.ndarray) -> np.ndarray:
        """Complex frequency response function H(ω)."""
        return 1 / (self.k - self.m * omega**2 + 1j * self.c * omega)
    
    def state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return A, B, C, D matrices for state-space representation."""
        A = np.array([[0, 1], [-self.k/self.m, -self.c/self.m]])
        B = np.array([[0], [1/self.m]])
        C = np.array([[1, 0]])
        D = np.array([[0]])
        return A, B, C, D

class MDOFSystem:
    """Multi-DOF system from assembled matrices."""
    
    def __init__(self, M: np.ndarray, K: np.ndarray, C: Optional[np.ndarray] = None):
        self.M = M
        self.K = K
        self.n = M.shape[0]
        if C is None:
            # Rayleigh damping (1% first mode, 5% 10th mode estimate)
            w1 = np.sqrt(np.min(eigvals(K, M)))
            w10 = np.sqrt(np.max(eigvals(K, M)))
            zeta1, zeta10 = 0.01, 0.05
            alpha = 2 * zeta1 * zeta10 * (w1*w10) / (zeta1*w10 + zeta10*w1) * (w10 - w1)
            beta = 2 * (zeta10*w10 - zeta1*w1) / (w10**2 - w1**2)
            self.C = alpha * M + beta * K
        else:
            self.C = C
    
    def modal_analysis(self, n_modes: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Solve (K - ω²M)φ = 0."""
        if n_modes is None:
            n_modes = self.n
        eigvals_raw, eigvecs = eigh(self.K, self.M, subset_by_index=[0, n_modes-1])
        omegas = np.sqrt(np.maximum(eigvals_raw, 0))
        # Mass-normalize
        for i in range(len(omegas)):
            phi = eigvecs[:, i]
            phi = phi / np.sqrt(phi @ self.M @ phi)
            eigvecs[:, i] = phi
        return omegas, eigvecs
    
    def modal_damping(self, omegas: np.ndarray, zeta: Union[float, np.ndarray]) -> np.ndarray:
        """Compute modal damping matrix."""
        if np.isscalar(zeta):
            zeta = np.full_like(omegas, zeta)
        return 2 * np.diag(zeta * omegas)
    
    def time_integration(self, t: np.ndarray, F: Callable[[float], np.ndarray],
                         x0: np.ndarray = None, v0: np.ndarray = None,
                         method: str = 'newmark', beta: float = 0.25, gamma: float = 0.5) -> np.ndarray:
        """
        Newmark-beta time integration.
        method: 'newmark' (average acceleration for beta=0.25, gamma=0.5)
        """
        if x0 is None: x0 = np.zeros(self.n)
        if v0 is None: v0 = np.zeros(self.n)
        dt = t[1] - t[0]
        nt = len(t)
        x = np.zeros((nt, self.n))
        v = np.zeros((nt, self.n))
        a = np.zeros((nt, self.n))
        x[0], v[0] = x0, v0
        a[0] = solve(self.M, F(0) - self.C @ v0 - self.K @ x0)
        
        # Effective stiffness
        K_eff = self.K + gamma/(beta*dt) * self.C + 1/(beta*dt**2) * self.M
        
        for i in range(nt-1):
            F_eff = F(t[i+1]) + self.M @ (1/(beta*dt**2)*x[i] + 1/(beta*dt)*v[i] + (1/(2*beta)-1)*a[i]) \
                          + self.C @ (gamma/(beta*dt)*x[i] + (gamma/beta-1)*v[i] + dt*(gamma/(2*beta)-1)*a[i])
            x[i+1] = solve(K_eff, F_eff)
            a[i+1] = 1/(beta*dt**2)*(x[i+1] - x[i]) - 1/(beta*dt)*v[i] - (1/(2*beta)-1)*a[i]
            v[i+1] = v[i] + dt*((1-gamma)*a[i] + gamma*a[i+1])
        
        return x, v, a
    
    def frequency_response(self, omega: np.ndarray, force_dof: int = 0,
                           response_dof: int = 0) -> np.ndarray:
        """FRF H(ω) = (K - ω²M + iωC)⁻¹."""
        n_omega = len(omega)
        H = np.zeros(n_omega, dtype=complex)
        for i, w in enumerate(omega):
            Z = self.K - w**2 * self.M + 1j * w * self.C
            H[i] = solve(Z, np.eye(self.n))[response_dof, force_dof]
        return H
    
    def state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """State-space form for 2n states [x; v]."""
        n = self.n
        Minv = np.linalg.inv(self.M)
        A = np.block([[np.zeros((n,n)), np.eye(n)],
                      [-Minv @ self.K, -Minv @ self.C]])
        B = np.block([[np.zeros((n,n))], [Minv]])
        C = np.block([[np.eye(n), np.zeros((n,n))]])
        D = np.zeros((n, n))
        return A, B, C, D

# =============================================================================
# FATIGUE & FRACTURE MECHANICS
# =============================================================================

@dataclass
class SNCurve:
    """S-N curve for fatigue life prediction (Basquin equation)."""
    sigma_f_prime: float = 1000e6  # Fatigue strength coefficient [Pa]
    b: float = -0.09               # Fatigue strength exponent
    E: float = 210e9               # Young's modulus [Pa]
    epsilon_f_prime: float = 0.5   # Fatigue ductility coefficient
    c: float = -0.5                # Fatigue ductility exponent
    Su: float = 400e6              # Ultimate tensile strength [Pa]
    Se: float = 200e6              # Endurance limit [Pa] (for steel)
    
    def stress_life(self, sigma_a: float, mean_stress: float = 0, 
                    correction: str = 'goodman') -> float:
        """Cycles to failure for stress amplitude sigma_a with mean stress correction."""
        if correction == 'goodman':
            sigma_ar = sigma_a / (1 - mean_stress/self.Su) if mean_stress < self.Su else np.inf
        elif correction == 'gerber':
            sigma_ar = sigma_a / (1 - (mean_stress/self.Su)**2) if mean_stress < self.Su else np.inf
        elif correction == 'soderberg':
            sigma_ar = sigma_a / (1 - mean_stress/self.Se) if mean_stress < self.Se else np.inf
        elif correction == 'morow':
            sigma_ar = sigma_a / (1 - mean_stress/self.sigma_f_prime) if mean_stress < self.sigma_f_prime else np.inf
        else:
            sigma_ar = sigma_a
        
        if sigma_ar <= self.Se:
            return np.inf
        return 0.5 * (sigma_ar / self.sigma_f_prime)**(1/self.b)
    
    def strain_life(self, epsilon_a: float, mean_stress: float = 0) -> float:
        """Cycles to failure for strain amplitude (Manson-Coffin)."""
        # Total strain amplitude = elastic + plastic
        # ε_a = σ_f'/E * (2N)^b + ε_f' * (2N)^c
        # Solve for N numerically
        def residual(N):
            return self.sigma_f_prime/self.E * (2*N)**self.b + self.epsilon_f_prime * (2*N)**self.c - epsilon_a
        
        # Initial guess from elastic part
        N_guess = 0.5 * (epsilon_a * self.E / self.sigma_f_prime)**(1/self.b)
        try:
            N = fsolve(residual, max(N_guess, 1))[0]
            return max(N, 0.5)
        except:
            return np.inf
    
    def plot_sn(self, ax=None, N_range=(1, 1e7), mean_stresses=[0]):
        """Plot S-N curve."""
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 6))
        N = np.logspace(np.log10(N_range[0]), np.log10(N_range[1]), 200)
        for sigma_m in mean_stresses:
            sigma_a = np.zeros_like(N)
            for i, n in enumerate(N):
                if n < 1e3:  # Low cycle - use strain life approx
                    sigma_a[i] = self.sigma_f_prime * (2*n)**self.b
                else:
                    if sigma_m == 0:
                        sigma_a[i] = self.sigma_f_prime * (2*n)**self.b
                    else:
                        # Goodman correction inverse
                        sigma_a[i] = self.sigma_f_prime * (2*n)**self.b * (1 - sigma_m/self.Su)
            ax.loglog(sigma_a/1e6, N, label=f'σm={sigma_m/1e6:.0f} MPa')
        ax.axhline(y=1e6, color='k', linestyle=':', alpha=0.5)
        ax.axvline(x=self.Se/1e6, color='r', linestyle='--', label='Endurance limit')
        ax.set_xlabel('Stress Amplitude (MPa)')
        ax.set_ylabel('Cycles to Failure')
        ax.set_title('S-N Curve')
        ax.legend()
        ax.grid(True, which='both', alpha=0.3)
        return ax

class ParisLaw:
    """Fatigue crack growth using Paris' law: da/dN = C * (ΔK)^m."""
    
    def __init__(self, C: float = 1e-12, m: float = 3.0,
                 K_IC: float = 50e6, K_th: float = 5e6):
        """
        C: Paris coefficient [m/cycle/(MPa√m)^m]
        m: Paris exponent
        K_IC: Fracture toughness [MPa√m]
        K_th: Threshold stress intensity [MPa√m]
        """
        self.C = C
        self.m = m
        self.K_IC = K_IC
        self.K_th = K_th
    
    def da_dN(self, dK: float) -> float:
        """Crack growth rate per cycle."""
        if dK < self.K_th:
            return 0.0
        if dK >= self.K_IC:
            return np.inf
        return self.C * dK**self.m
    
    def cycles_to_failure(self, a0: float, af: float, 
                          delta_sigma: float, geometry_factor: Callable[[float], float] = lambda a: 1.12) -> float:
        """Integrate Paris law from a0 to af."""
        def integrand(a):
            K = delta_sigma * np.sqrt(np.pi * a) * geometry_factor(a)
            return 1 / self.da_dN(K)
        
        from scipy.integrate import quad
        N, _ = quad(integrand, a0, af, limit=1000)
        return N
    
    def crack_growth_history(self, a0: float, delta_sigma: float, 
                             N_total: int, geometry_factor: Callable[[float], float] = lambda a: 1.12,
                             steps: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Return crack size vs cycles."""
        a_vals = [a0]
        N_vals = [0]
        a = a0
        for i in range(steps):
            K = delta_sigma * np.sqrt(np.pi * a) * geometry_factor(a)
            dadN = self.da_dN(K)
            if dadN <= 0 or dadN == np.inf:
                break
            dN = N_total / steps
            a += dadN * dN
            a_vals.append(a)
            N_vals.append(N_vals[-1] + dN)
            if K >= self.K_IC:
                break
        return np.array(N_vals), np.array(a_vals)

# =============================================================================
# STRUCTURAL OPTIMIZATION
# =============================================================================

@dataclass
class BeamDesign:
    """Beam cross-section design variables."""
    h: float = 0.1      # Height [m]
    b: float = 0.05     # Width [m]
    t_w: float = 0.005  # Web thickness [m]
    t_f: float = 0.008  # Flange thickness [m]
    
    @property
    def A(self) -> float:
        return 2*self.b*self.t_f + (self.h - 2*self.t_f)*self.t_w
    
    @property
    def I(self) -> float:
        I_web = self.t_w * (self.h - 2*self.t_f)**3 / 12
        I_flange = 2 * (self.b * self.t_f**3 / 12 + self.b * self.t_f * (self.h/2 - self.t_f/2)**2)
        return I_web + I_flange
    
    @property
    def weight_per_length(self, rho: float = 7850) -> float:
        return self.A * rho
    
    @property
    def section_modulus(self) -> float:
        return self.I / (self.h/2)
    
    def stress(self, M: float) -> float:
        return M / self.section_modulus
    
    def deflection(self, M: float, L: float, E: float) -> float:
        # Max deflection for simply supported beam with central moment
        return M * L**2 / (8 * E * self.I)

class BeamOptimizer:
    """Optimize I-beam cross-section for minimum weight."""
    
    def __init__(self, L: float = 2.0, M_max: float = 5000, 
                 sigma_allow: float = 250e6, delta_allow: float = 0.01,
                 material: Material = None):
        self.L = L
        self.M_max = M_max
        self.sigma_allow = sigma_allow
        self.delta_allow = delta_allow
        self.mat = material or Material()
    
    def objective(self, x: np.ndarray) -> float:
        """Weight per unit length."""
        h, b, tw, tf = x
        design = BeamDesign(h, b, tw, tf)
        return design.weight_per_length(self.mat.rho)
    
    def constraints(self, x: np.ndarray) -> np.ndarray:
        """Inequality constraints (<= 0)."""
        h, b, tw, tf = x
        design = BeamDesign(h, b, tw, tf)
        
        sigma = design.stress(self.M_max)
        delta = design.deflection(self.M_max, self.L, self.mat.E)
        
        return np.array([
            sigma - self.sigma_allow,      # Stress constraint
            delta - self.delta_allow,      # Deflection constraint
            tf - h/2,                      # tf <= h/2
            tw - b,                        # tw <= b
            0.001 - tw,                    # tw >= 1mm
            0.001 - tf,                    # tf >= 1mm
        ])
    
    def bounds(self) -> List[Tuple[float, float]]:
        return [(0.05, 0.5), (0.03, 0.3), (0.001, 0.05), (0.001, 0.05)]
    
    def optimize_gradient(self, x0: np.ndarray = None) -> dict:
        """Gradient-based optimization using SLSQP."""
        if x0 is None:
            x0 = np.array([0.2, 0.1, 0.01, 0.015])
        
        cons = [{'type': 'ineq', 'fun': lambda x: -self.constraints(x)[i]} 
                for i in range(len(self.constraints(x0)))]
        
        res = minimize(self.objective, x0, method='SLSQP',
                       bounds=self.bounds(), constraints=cons,
                       options={'maxiter': 500, 'ftol': 1e-8})
        return {'x': res.x, 'success': res.success, 'message': res.message,
                'weight': res.fun, 'design': BeamDesign(*res.x)}
    
    def optimize_genetic(self, popsize: int = 30, maxiter: int = 100) -> dict:
        """Genetic algorithm optimization."""
        bounds = self.bounds()
        
        def constrained_obj(x):
            penalty = 1e6 * np.sum(np.maximum(self.constraints(x), 0)**2)
            return self.objective(x) + penalty
        
        res = differential_evolution(constrained_obj, bounds, 
                                     maxiter=maxiter, popsize=popsize,
                                     seed=42, atol=1e-8)
        return {'x': res.x, 'success': res.success, 'message': res.message,
                'weight': self.objective(res.x), 'design': BeamDesign(*res.x)}

# =============================================================================
# ROTORDYNAMICS
# =============================================================================

@dataclass
class RotorModel:
    """Simple Jeffcott rotor model."""
    m: float = 10.0        # Disc mass [kg]
    k: float = 1e6         # Shaft stiffness [N/m]
    c: float = 100.0       # Damping [Ns/m]
    e: float = 1e-4        # Eccentricity [m]
    
    @property
    def wn(self) -> float:
        return np.sqrt(self.k / self.m)
    
    @property
    def zeta(self) -> float:
        return self.c / (2 * np.sqrt(self.m * self.k))
    
    def unbalance_response(self, omega: float) -> complex:
        """Steady-state response to unbalance at speed omega."""
        # m*x'' + c*x' + k*x = m*e*omega^2*sin(omega*t)
        # Complex amplitude X = (m*e*omega^2) / (k - m*omega^2 + i*c*omega)
        num = self.m * self.e * omega**2
        den = self.k - self.m * omega**2 + 1j * self.c * omega
        return num / den
    
    def campbell_diagram(self, omega_range: np.ndarray, 
                         n_modes: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """Compute whirl frequencies vs spin speed (simplified)."""
        # For Jeffcott rotor: forward/backward whirl = wn ± Omega/2 (approx)
        # Real model needs gyroscopic matrix
        wn = self.wn
        fw = np.zeros((len(omega_range), n_modes))
        bw = np.zeros((len(omega_range), n_modes))
        for i, Omega in enumerate(omega_range):
            fw[i, 0] = wn + Omega/2  # Forward whirl
            bw[i, 0] = wn - Omega/2  # Backward whirl
        return fw, bw
    
    def critical_speeds(self) -> np.ndarray:
        """Critical speeds (resonance)."""
        return np.array([self.wn])

# =============================================================================
# CONTACT MECHANICS
# =============================================================================

class HertzContact:
    """Hertzian contact mechanics for sphere-on-flat and cylinder-on-flat."""
    
    @staticmethod
    def sphere_flat(R: float, E1: float, nu1: float, E2: float, nu2: float,
                    F: float) -> dict:
        """Sphere on flat contact."""
        E_star = 1 / ((1-nu1**2)/E1 + (1-nu2**2)/E2)
        a = (3 * F * R / (4 * E_star))**(1/3)
        p0 = 3 * F / (2 * np.pi * a**2)
        delta = a**2 / R
        return {'contact_radius': a, 'max_pressure': p0, 'approach': delta,
                'pressure_dist': lambda r: p0 * np.sqrt(1 - (r/a)**2) if r <= a else 0}
    
    @staticmethod
    def cylinder_flat(R: float, L: float, E1: float, nu1: float, 
                      E2: float, nu2: float, F: float) -> dict:
        """Cylinder on flat contact (line contact)."""
        E_star = 1 / ((1-nu1**2)/E1 + (1-nu2**2)/E2)
        b = np.sqrt(4 * F * R / (np.pi * L * E_star))
        p0 = 2 * F / (np.pi * b * L)
        delta = (b**2 / (2*R)) * (1 - 2*nu1**2) * E1/E_star  # Approx
        return {'half_width': b, 'max_pressure': p0, 'approach': delta,
                'pressure_dist': lambda x: p0 * np.sqrt(1 - (x/b)**2) if abs(x) <= b else 0}
    
    @staticmethod
    def two_spheres(R1: float, R2: float, E1: float, nu1: float,
                    E2: float, nu2: float, F: float) -> dict:
        """Two spheres in contact."""
        R_eq = 1 / (1/R1 + 1/R2)
        return HertzContact.sphere_flat(R_eq, E1, nu1, E2, nu2, F)

# =============================================================================
# FAILURE THEORIES
# =============================================================================

class FailureCriteria:
    """Collection of failure theories for ductile and brittle materials."""
    
    @staticmethod
    def von_mises(stress: StressTensor) -> float:
        return stress.von_mises
    
    @staticmethod
    def tresca(stress: StressTensor) -> float:
        return stress.tresca
    
    @staticmethod
    def mohr_coulomb(stress: StressTensor, Su: float, Sut: float) -> float:
        """Mohr-Coulomb for brittle materials."""
        p = stress.principal_stresses
        sigma1, sigma3 = p[0], p[2]
        # Failure envelope: (σ1/Su) - (σ3/Sut) = 1
        return sigma1/Su - sigma3/Sut
    
    @staticmethod
    def modified_mohr(stress: StressTensor, Su: float, Sut: float, Suc: float) -> float:
        """Modified Mohr criterion."""
        p = stress.principal_stresses
        sigma1, sigma2, sigma3 = p[0], p[1], p[2]
        
        if sigma2 >= 0:
            return sigma1/Su - sigma3/Sut
        elif sigma1 <= 0:
            return sigma3/Suc - sigma1/Su
        else:
            # Mixed tension-compression
            return sigma1/Su + sigma3*(1/Suc - 1/Su)
    
    @staticmethod
    def coulomb_mohr(stress: StressTensor, Su: float, Sut: float) -> float:
        """Coulomb-Mohr (simplified)."""
        p = stress.principal_stresses
        return max(p[0]/Su, -p[2]/Sut)
    
    @staticmethod
    def max_principal_stress(stress: StressTensor) -> float:
        return stress.principal_stresses[0]
    
    @staticmethod
    def max_shear_stress(stress: StressTensor) -> float:
        return stress.tresca / 2
    
    @staticmethod
    def factor_of_safety(stress: StressTensor, criterion: str, 
                         Su: float, Sut: float = None, Suc: float = None) -> float:
        """Compute factor of safety."""
        if criterion == 'von_mises':
            eq = FailureCriteria.von_mises(stress)
            return Su / eq if eq > 0 else np.inf
        elif criterion == 'tresca':
            eq = FailureCriteria.tresca(stress)
            return Su / eq if eq > 0 else np.inf
        elif criterion == 'mohr_coulomb':
            if Sut is None: Sut = Su
            idx = FailureCriteria.mohr_coulomb(stress, Su, Sut)
            return 1 / idx if idx > 0 else np.inf
        elif criterion == 'modified_mohr':
            if Sut is None: Sut = Su
            if Suc is None: Suc = Su
            idx = FailureCriteria.modified_mohr(stress, Su, Sut, Suc)
            return 1 / idx if idx > 0 else np.inf
        elif criterion == 'max_principal':
            eq = FailureCriteria.max_principal_stress(stress)
            return Su / eq if eq > 0 else np.inf
        else:
            raise ValueError(f"Unknown criterion: {criterion}")

# =============================================================================
# MAIN DEMONSTRATION
# =============================================================================

def demo_fea():
    """Demonstrate FEA capabilities."""
    print("=" * 60)
    print("FINITE ELEMENT ANALYSIS DEMO")
    print("=" * 60)
    
    # Create model: cantilever beam with tip load
    model = FEAModel()
    mat = Material(E=210e9, nu=0.3, rho=7850)
    sec = Section(A=1e-4, Iy=8.33e-10, Iz=8.33e-10, J=1.67e-9)
    
    # Nodes
    n1 = model.add_node(0, 0, 0)
    n2 = model.add_node(1, 0, 0)
    n3 = model.add_node(2, 0, 0)
    
    # Fix base
    n1.fix([0, 1, 2, 3, 4, 5])
    
    # Add beam elements
    model.add_beam(n1, n2, mat, sec)
    model.add_beam(n2, n3, mat, sec)
    
    # Tip load
    n3.apply_load(1, -1000)  # -1000 N in y
    
    # Static solve
    u = model.solve_static()
    print(f"Tip displacement: {u[n3.dof_map[1]]:.6f} m")
    print(f"Tip rotation: {u[n3.dof_map[5]]:.6f} rad")
    
    # Modal analysis
    omegas, modes = model.modal_analysis(n_modes=3)
    print(f"Natural frequencies: {omegas/(2*np.pi):.2f} Hz")
    
    # Internal forces
    for elem in model.elements:
        forces = elem.internal_forces(u[np.concatenate([elem.n1.dof_map, elem.n2.dof_map])])
        print(f"Element {elem.eid}: Mz = {forces['Mz'][0]:.1f} Nm, Vy = {forces['Vy'][0]:.1f} N")

def demo_stress():
    """Demonstrate stress analysis."""
    print("\n" + "=" * 60)
    print("STRESS & STRAIN TRANSFORMATION DEMO")
    print("=" * 60)
    
    # Plane stress state
    stress = StressTensor.from_2d(100e6, 50e6, 30e6)
    print(f"Stress tensor:\n{stress.sigma/1e6:.1f} MPa")
    print(f"Principal stresses: {stress.principal_stresses/1e6:.1f} MPa")
    print(f"Von Mises stress: {stress.von_mises/1e6:.1f} MPa")
    print(f"Tresca stress: {stress.tresca/1e6:.1f} MPa")
    print(f"Hydrostatic stress: {stress.hydrostatic/1e6:.1f} MPa")
    
    # Mohr's circle
    circles = stress.mohr_circles()
    for i, (c, r) in enumerate(circles):
        print(f"Mohr circle {i+1}: center={c/1e6:.1f} MPa, radius={r/1e6:.1f} MPa")
    
    # Yield check
    yielded, sf = stress.check_yield(250e6, 'von_mises')
    print(f"Yielded (von Mises): {yielded}, Safety factor: {sf:.2f}")
    
    # Strain from stress
    strain = hooke_3d(stress, Material())
    print(f"Principal strains: {strain.principal_strains():.6f}")
    print(f"Equivalent strain: {strain.equivalent_strain():.6f}")

def demo_vibrations():
    """Demonstrate vibration analysis."""
    print("\n" + "=" * 60)
    print("MECHANICAL VIBRATIONS DEMO")
    print("=" * 60)
    
    # SDOF
    sdo = SDOFSystem(m=10, k=1e5, c=50)
    print(f"SDOF: ωn={sdo.wn:.1f} rad/s, ζ={sdo.zeta:.3f}, ωd={sdo.wd:.1f} rad/s")
    
    t = np.linspace(0, 5, 500)
    x_free = sdo.free_response(t, x0=0.01)
    print(f"Free response max: {np.max(np.abs(x_free)):.4f} m")
    
    # Harmonic response
    omega = 0.9 * sdo.wn
    x_forced = sdo.forced_response_harmonic(t, F0=100, omega=omega)
    print(f"Forced response at 0.9ωn: max={np.max(np.abs(x_forced)):.4f} m")
    
    # FRF
    w = np.linspace(0.1, 2*sdo.wn, 200)
    H = sdo.frequency_response(w)
    print(f"Resonance peak: {np.max(np.abs(H)):.2f} m/N")
    
    # MDOF from FEA
    model = FEAModel()
    mat = Material()
    sec = Section(A=1e-4, Iy=8.33e-10, Iz=8.33e-10, J=1.67e-9)
    for i in range(5):
        model.add_node(i, 0, 0)
    model.nodes[0].fix([0,1,2,3,4,5])
    for i in range(4):
        model.add_beam(model.nodes[i], model.nodes[i+1], mat, sec)
    
    K, M, _, free, _ = model._assemble()
    mdo = MDOFSystem(M[np.ix_(free, free)], K[np.ix_(free, free)])
    omegas, modes = mdo.modal_analysis(3)
    print(f"MDOF natural frequencies: {omegas/(2*np.pi):.2f} Hz")

def demo_fatigue():
    """Demonstrate fatigue analysis."""
    print("\n" + "=" * 60)
    print("FATIGUE & FRACTURE MECHANICS DEMO")
    print("=" * 60)
    
    sn = SNCurve(sigma_f_prime=1200e6, b=-0.09, Su=600e6, Se=300e6)
    
    # Stress-life
    N = sn.stress_life(200e6, mean_stress=50e6, correction='goodman')
    print(f"Cycles to failure (σa=200 MPa, σm=50 MPa, Goodman): {N:.0f}")
    
    N_gerber = sn.stress_life(200e6, mean_stress=50e6, correction='gerber')
    print(f"Cycles to failure (Gerber): {N_gerber:.0f}")
    
    # Strain-life
    N_strain = sn.strain_life(0.005)
    print(f"Cycles to failure (εa=0.5%): {N_strain:.0f}")
    
    # Paris law
    paris = ParisLaw(C=1e-12, m=3.0, K_IC=50e6, K_th=5e6)
    a0, af = 0.001, 0.01  # 1mm to 10mm
    N_crack = paris.cycles_to_failure(a0, af, 200e6)
    print(f"Cycles for crack growth 1mm→10mm at Δσ=200 MPa: {N_crack:.0f}")
    
    da_dN = paris.da_dN(20e6)
    print(f"da/dN at ΔK=20 MPa√m: {da_dN*1e6:.4f} mm/cycle")

def demo_optimization():
    """Demonstrate structural optimization."""
    print("\n" + "=" * 60)
    print("STRUCTURAL OPTIMIZATION DEMO")
    print("=" * 60)
    
    opt = BeamOptimizer(L=3.0, M_max=10000, sigma_allow=200e6, delta_allow=0.015)
    
    # Gradient-based
    res_grad = opt.optimize_gradient()
    print(f"Gradient-based: success={res_grad['success']}")
    print(f"  h={res_grad['design'].h:.3f}m, b={res_grad['design'].b:.3f}m, "
          f"tw={res_grad['design'].t_w:.4f}m, tf={res_grad['design'].t_f:.4f}m")
    print(f"  Weight: {res_grad['weight']:.2f} kg/m")
    print(f"  Stress: {res_grad['design'].stress(10000)/1e6:.1f} MPa")
    print(f"  Deflection: {res_grad['design'].deflection(10000, 3.0, 210e9)*1000:.2f} mm")
    
    # Genetic algorithm
    res_ga = opt.optimize_genetic(popsize=20, maxiter=50)
    print(f"\nGenetic algorithm: success={res_ga['success']}")
    print(f"  h={res_ga['design'].h:.3f}m, b={res_ga['design'].b:.3f}m, "
          f"tw={res_ga['design'].t_w:.4f}m, tf={res_ga['design'].t_f:.4f}m")
    print(f"  Weight: {res_ga['weight']:.2f} kg/m")

def demo_rotordynamics():
    """Demonstrate rotordynamics."""
    print("\n" + "=" * 60)
    print("ROTORDYNAMICS DEMO")
    print("=" * 60)
    
    rotor = RotorModel(m=50, k=2e6, c=500, e=5e-5)
    print(f"Jeffcott rotor: ωn={rotor.wn:.1f} rad/s ({rotor.wn/(2*np.pi):.1f} Hz)")
    print(f"Critical speed: {rotor.critical_speeds()[0]/(2*np.pi):.1f} Hz")
    
    # Unbalance response
    Omega = np.linspace(0, 2*rotor.wn, 100)
    response = np.array([rotor.unbalance_response(w) for w in Omega])
    amp = np.abs(response)
    peak_idx = np.argmax(amp)
    print(f"Peak response at {Omega[peak_idx]/(2*np.pi):.1f} Hz, amplitude={amp[peak_idx]*1000:.2f} mm")
    
    # Campbell diagram
    fw, bw = rotor.campbell_diagram(Omega)
    print(f"Forward whirl at Ω=ωn: {fw[50,0]/(2*np.pi):.1f} Hz")
    print(f"Backward whirl at Ω=ωn: {bw[50,0]/(2*np.pi):.1f} Hz")

def demo_contact():
    """Demonstrate contact mechanics."""
    print("\n" + "=" * 60)
    print("CONTACT MECHANICS DEMO")
    print("=" * 60)
    
    # Steel ball on steel plate
    R = 0.01  # 10mm radius
    F = 1000  # 1000 N
    E, nu = 210e9, 0.3
    
    contact = HertzContact.sphere_flat(R, E, nu, E, nu, F)
    print(f"Sphere-flat: a={contact['contact_radius']*1000:.3f} mm, "
          f"p0={contact['max_pressure']/1e6:.1f} MPa, δ={contact['approach']*1e6:.2f} μm")
    
    # Cylinder on flat
    R_cyl = 0.02
    L = 0.05
    contact_cyl = HertzContact.cylinder_flat(R_cyl, L, E, nu, E, nu, F)
    print(f"Cylinder-flat: b={contact_cyl['half_width']*1000:.3f} mm, "
          f"p0={contact_cyl['max_pressure']/1e6:.1f} MPa")

def demo_failure():
    """Demonstrate failure theories."""
    print("\n" + "=" * 60)
    print("FAILURE THEORIES DEMO")
    print("=" * 60)
    
    # Combined tension-torsion stress state
    stress = StressTensor.from_components(200e6, 50e6, 0, txy=100e6)
    Su, Sut, Suc = 400e6, 400e6, 600e6
    
    fs_vm = FailureCriteria.factor_of_safety(stress, 'von_mises', Su)
    fs_tresca = FailureCriteria.factor_of_safety(stress, 'tresca', Su)
    fs_mohr = FailureCriteria.factor_of_safety(stress, 'mohr_coulomb', Su, Sut)
    fs_mm = FailureCriteria.factor_of_safety(stress, 'modified_mohr', Su, Sut, Suc)
    fs_mp = FailureCriteria.factor_of_safety(stress, 'max_principal', Su)
    
    print(f"Stress state: σx=200, σy=50, τxy=100 MPa")
    print(f"Von Mises FS: {fs_vm:.2f}")
    print(f"Tresca FS: {fs_tresca:.2f}")
    print(f"Mohr-Coulomb FS: {fs_mohr:.2f}")
    print(f"Modified Mohr FS: {fs_mm:.2f}")
    print(f"Max Principal FS: {fs_mp:.2f}")

def create_plots():
    """Create summary plots."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. S-N Curve
    sn = SNCurve()
    sn.plot_sn(axes[0,0], mean_stresses=[0, 100e6, 200e6])
    
    # 2. FRF of SDOF
    sdo = SDOFSystem(m=10, k=1e5, c=50)
    w = np.linspace(0.1, 2*sdo.wn, 200)
    H = sdo.frequency_response(w)
    axes[0,1].plot(w/(2*np.pi), 20*np.log10(np.abs(H)))
    axes[0,1].set_xlabel('Frequency (Hz)')
    axes[0,1].set_ylabel('Magnitude (dB)')
    axes[0,1].set_title('SDOF Frequency Response')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Mohr's Circle
    stress = StressTensor.from_2d(150e6, 50e6, 80e6)
    stress.plot_mohr(axes[0,2])
    
    # 4. Crack growth
    paris = ParisLaw(C=1e-12, m=3.0)
    N_vals, a_vals = paris.crack_growth_history(0.001, 200e6, 1e6)
    axes[1,0].plot(N_vals, a_vals*1000)
    axes[1,0].set_xlabel('Cycles')
    axes[1,0].set_ylabel('Crack length (mm)')
    axes[1,0].set_title('Paris Law Crack Growth')
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. Beam optimization convergence
    opt = BeamOptimizer(L=2.0, M_max=5000)
    # Simple parameter sweep
    h_vals = np.linspace(0.1, 0.3, 20)
    weights = []
    for h in h_vals:
        d = BeamDesign(h, 0.1, 0.01, 0.01)
        if d.stress(5000) < 250e6:
            weights.append(d.weight_per_length())
        else:
            weights.append(np.nan)
    axes[1,1].plot(h_vals, weights, 'o-')
    axes[1,1].set_xlabel('Height (m)')
    axes[1,1].set_ylabel('Weight (kg/m)')
    axes[1,1].set_title('Beam Weight vs Height')
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. Rotor unbalance response
    rotor = RotorModel()
    Omega = np.linspace(0, 2*rotor.wn, 200)
    resp = np.abs([rotor.unbalance_response(w) for w in Omega])
    axes[1,2].plot(Omega/(2*np.pi), resp*1000)
    axes[1,2].axvline(rotor.wn/(2*np.pi), color='r', linestyle='--', label='Critical')
    axes[1,2].set_xlabel('Spin speed (Hz)')
    axes[1,2].set_ylabel('Amplitude (mm)')
    axes[1,2].set_title('Rotor Unbalance Response')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

if __name__ == '__main__':
    print("MECHANICAL ENGINEERING COMPUTATIONAL TOOLKIT")
    print("=" * 60)
    
    # Run all demos
    demo_fea()
    demo_stress()
    demo_vibrations()
    demo_fatigue()
    demo_optimization()
    demo_rotordynamics()
    demo_contact()
    demo_failure()
    
    # Create plots
    try:
        fig = create_plots()
        plt.show()
    except Exception as e:
        print(f"\nPlotting skipped: {e}")
    
    print("\n" + "=" * 60)
    print("ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY")
    print("=" * 60)