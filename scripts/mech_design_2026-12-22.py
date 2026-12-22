import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh, solve, inv, eig
from scipy.optimize import minimize, differential_evolution
from scipy.interpolate import interp1d
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Callable, Dict, Any
import warnings

# =============================================================================
# SECTION 1: CORE UTILITIES & MATERIAL PROPERTIES
# =============================================================================

@dataclass
class Material:
    """Linear elastic isotropic material properties."""
    name: str
    E: float          # Young's Modulus (Pa)
    nu: float         # Poisson's Ratio
    rho: float        # Density (kg/m^3)
    Sy: float         # Yield Strength (Pa)
    Su: float         # Ultimate Tensile Strength (Pa)
    Se: Optional[float] = None  # Endurance Limit (Pa), corrected
    k_f: float = 1.0  # Fatigue stress concentration factor

    def __post_init__(self):
        self.G = self.E / (2 * (1 + self.nu))  # Shear Modulus
        self.K = self.E / (3 * (1 - 2 * self.nu)) # Bulk Modulus
        if self.Se is None:
            # Estimate endurance limit for steel (typical approximation)
            self.Se = 0.5 * self.Su if self.Su < 1400e6 else 700e6

# Common Engineering Materials Database
MATERIALS = {
    "AISI_1045_CD": Material("AISI 1045 Cold Drawn", 207e9, 0.29, 7850, 450e6, 630e6),
    "AISI_4140_QT": Material("AISI 4140 Quenched&Tempered", 205e9, 0.29, 7850, 950e6, 1040e6),
    "AL_6061_T6": Material("Aluminum 6061-T6", 68.9e9, 0.33, 2700, 276e6, 310e6, Se=96.5e6),
    "TI_6AL_4V": Material("Titanium Ti-6Al-4V", 113.8e9, 0.34, 4430, 880e6, 950e6),
    "STRUCTURAL_STEEL": Material("Structural Steel (A36)", 200e9, 0.3, 7850, 250e6, 400e6),
}

# =============================================================================
# SECTION 2: STRESS & STRAIN TRANSFORMATIONS (SOLID MECHANICS)
# =============================================================================

class StressState:
    """3D Stress Tensor operations: Principal stresses, Invariants, Von Mises, Tresca, Mohr's Circle."""
    def __init__(self, sigma_xx: float, sigma_yy: float, sigma_zz: float,
                 tau_xy: float = 0.0, tau_yz: float = 0.0, tau_zx: float = 0.0):
        self.tensor = np.array([
            [sigma_xx, tau_xy,   tau_zx],
            [tau_xy,   sigma_yy, tau_yz],
            [tau_zx,   tau_yz,   sigma_zz]
        ], dtype=float)

    @classmethod
    def from_voigt(cls, voigt: np.ndarray): # [sx, sy, sz, txy, tyz, tzx]
        return cls(voigt[0], voigt[1], voigt[2], voigt[3], voigt[4], voigt[5])

    def to_voigt(self) -> np.ndarray:
        t = self.tensor
        return np.array([t[0,0], t[1,1], t[2,2], t[0,1], t[1,2], t[2,0]])

    def principal_stresses(self) -> np.ndarray:
        """Returns sorted principal stresses (sigma1 >= sigma2 >= sigma3)."""
        vals = eigh(self.tensor, eigvals_only=True)
        return np.sort(vals)[::-1]

    def principal_directions(self) -> np.ndarray:
        """Returns eigenvectors (columns) corresponding to sorted principal stresses."""
        vals, vecs = eigh(self.tensor)
        idx = np.argsort(vals)[::-1]
        return vecs[:, idx]

    def invariants(self) -> Tuple[float, float, float]:
        """I1, I2, I3 stress invariants."""
        s = self.tensor
        I1 = np.trace(s)
        I2 = 0.5 * (I1**2 - np.trace(s @ s))
        I3 = np.linalg.det(s)
        return I1, I2, I3

    def deviatoric_tensor(self) -> np.ndarray:
        I1, _, _ = self.invariants()
        return self.tensor - (I1/3) * np.eye(3)

    def von_mises_stress(self) -> float:
        s_dev = self.deviatoric_tensor()
        J2 = 0.5 * np.trace(s_dev @ s_dev)
        return np.sqrt(3 * J2)

    def tresca_stress(self) -> float:
        p = self.principal_stresses()
        return p[0] - p[2] # Max shear stress * 2

    def mohr_circles(self) -> List[Tuple[float, float]]:
        """Returns list of (center, radius) for 3 Mohr's circles."""
        p = self.principal_stresses()
        circles = [
            ((p[0] + p[1]) / 2, abs(p[0] - p[1]) / 2),
            ((p[1] + p[2]) / 2, abs(p[1] - p[2]) / 2),
            ((p[2] + p[0]) / 2, abs(p[2] - p[0]) / 2),
        ]
        return circles

    def safety_factor_static(self, material: Material, theory: str = "von_mises") -> float:
        """Static Factor of Safety."""
        if theory.lower() == "von_mises":
            sigma_eq = self.von_mises_stress()
        elif theory.lower() == "tresca":
            sigma_eq = self.tresca_stress()
        elif theory.lower() == "max_principal":
            sigma_eq = self.principal_stresses()[0]
        else:
            raise ValueError("Theory must be 'von_mises', 'tresca', or 'max_principal'")
        
        if sigma_eq <= 0: return np.inf
        return material.Sy / sigma_eq

    def transform_2d(self, theta: float) -> 'StressState':
        """Transform plane stress state (z=0) by angle theta (rad) about z-axis."""
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        sigma_prime = R @ self.tensor @ R.T
        return StressState(sigma_prime[0,0], sigma_prime[1,1], sigma_prime[2,2],
                           sigma_prime[0,1], sigma_prime[1,2], sigma_prime[2,0])

# =============================================================================
# SECTION 3: FINITE ELEMENT ANALYSIS (1D/2D TRUSS & BEAM)
# =============================================================================

@dataclass
class Node:
    x: float
    y: float
    z: float = 0.0
    id: int = -1
    # DOFs: 0=UX, 1=UY, 2=UZ, 3=RX, 4=RY, 5=RZ
    restraints: List[bool] = field(default_factory=lambda: [False]*6)
    forces: np.ndarray = field(default_factory=lambda: np.zeros(6))

@dataclass
class Section:
    """Cross-sectional properties."""
    A: float   # Area
    Iy: float  # Moment of inertia about local y
    Iz: float  # Moment of inertia about local z
    J: float   # Torsional constant
    Ay: float  # Shear area y
    Az: float  # Shear area z

class Element:
    """Base class for structural elements."""
    def __init__(self, id: int, nodes: List[Node], material: Material, section: Section):
        self.id = id
        self.nodes = nodes
        self.mat = material
        self.sec = section
        self.L = self._calc_length()
        self.T = self._calc_transformation_matrix() # 12x12 or 6x6

    def _calc_length(self) -> float:
        n1, n2 = self.nodes[0], self.nodes[1]
        return np.sqrt((n2.x-n1.x)**2 + (n2.y-n1.y)**2 + (n2.z-n1.z)**2)

    def _calc_transformation_matrix(self) -> np.ndarray:
        # Standard 3D frame transformation (local x along element)
        n1, n2 = self.nodes[0], self.nodes[1]
        v = np.array([n2.x-n1.x, n2.y-n1.y, n2.z-n1.z])
        L = self.L
        if L == 0: raise ValueError("Zero length element")
        cx, cy, cz = v / L
        
        # Rotation matrix for 3D vector (3x3)
        # Need a reference vector for local y/z axes. Default: global Z or Y.
        if abs(cz) < 0.9:
            ref = np.array([0., 0., 1.])
        else:
            ref = np.array([0., 1., 0.])
        
        local_x = v / L
        local_z = np.cross(local_x, ref)
        local_z /= np.linalg.norm(local_z)
        local_y = np.cross(local_z, local_x)
        
        R = np.vstack([local_x, local_y, local_z]) # 3x3 rows are local axes in global coords
        
        # Expand to 12x12 (2 nodes * 6 DOF)
        T = np.zeros((12, 12))
        for i in range(4): # 4 blocks of 3x3
            T[3*i:3*i+3, 3*i:3*i+3] = R
        return T

    def local_stiffness(self) -> np.ndarray:
        raise NotImplementedError

    def global_stiffness(self) -> np.ndarray:
        k_local = self.local_stiffness()
        return self.T.T @ k_local @ self.T

    def local_mass(self, lumped: bool = False) -> np.ndarray:
        raise NotImplementedError

    def global_mass(self, lumped: bool = False) -> np.ndarray:
        m_local = self.local_mass(lumped)
        return self.T.T @ m_local @ self.T

class TrussElement(Element):
    """2-Node 3D Truss (Axial only). 6 DOF per node, but only axial stiffness."""
    def local_stiffness(self) -> np.ndarray:
        k = np.zeros((12, 12))
        EA_L = self.mat.E * self.sec.A / self.L
        # Only UX (local 0 and 6) coupled
        k[0, 0] = k[6, 6] = EA_L
        k[0, 6] = k[6, 0] = -EA_L
        return k

    def local_mass(self, lumped: bool = True) -> np.ndarray:
        m = np.zeros((12, 12))
        mass = self.mat.rho * self.sec.A * self.L
        if lumped:
            m[0,0] = m[6,6] = mass / 2
        else:
            # Consistent mass matrix (axial only)
            m[0,0] = m[6,6] = mass / 3
            m[0,6] = m[6,0] = mass / 6
        return m

class Beam3DElement(Element):
    """2-Node 3D Euler-Bernoulli Beam (6 DOF/node). Includes torsion, bending y/z, axial."""
    def local_stiffness(self) -> np.ndarray:
        E, G = self.mat.E, self.mat.G
        A, Iy, Iz, J = self.sec.A, self.sec.Iy, self.sec.Iz, self.sec.J
        L = self.L
        
        k = np.zeros((12, 12))
        # Axial
        EA_L = E * A / L
        k[0,0] = k[6,6] = EA_L
        k[0,6] = k[6,0] = -EA_L
        
        # Torsion
        GJ_L = G * J / L
        k[3,3] = k[9,9] = GJ_L
        k[3,9] = k[9,3] = -GJ_L
        
        # Bending about Z (local y displacement v, rotation rz) -> DOFs 1,5 / 7,11
        # Standard Euler-Bernoulli
        EI_L = E * Iz
        k[1,1] = k[7,7] = 12 * EI_L / L**3
        k[1,7] = k[7,1] = -12 * EI_L / L**3
        k[1,5] = k[5,1] = 6 * EI_L / L**2
        k[1,11] = k[11,1] = 6 * EI_L / L**2
        k[7,5] = k[5,7] = -6 * EI_L / L**2
        k[7,11] = k[11,7] = -6 * EI_L / L**2
        k[5,5] = 4 * EI_L / L
        k[11,11] = 4 * EI_L / L
        k[5,11] = k[11,5] = 2 * EI_L / L
        
        # Bending about Y (local z displacement w, rotation ry) -> DOFs 2,4 / 8,10
        EI_Ly = E * Iy
        k[2,2] = k[8,8] = 12 * EI_Ly / L**3
        k[2,8] = k[8,2] = -12 * EI_Ly / L**3
        k[2,4] = k[4,2] = -6 * EI_Ly / L**2 # Sign convention check: right hand rule
        k[2,10] = k[10,2] = -6 * EI_Ly / L**2
        k[8,4] = k[4,8] = 6 * EI_Ly / L**2
        k[8,10] = k[10,8] = 6 * EI_Ly / L**2
        k[4,4] = 4 * EI_Ly / L
        k[10,10] = 4 * EI_Ly / L
        k[4,10] = k[10,4] = 2 * EI_Ly / L
        
        return k

    def local_mass(self, lumped: bool = False) -> np.ndarray:
        # Consistent mass matrix for 3D Beam (simplified: uncoupled axial/torsion/bending)
        rho, A, L = self.mat.rho, self.sec.A, self.L
        m = np.zeros((12, 12))
        m_total = rho * A * L
        
        if lumped:
            m[0,0] = m[6,6] = m_total / 2
            m[3,3] = m[9,9] = (rho * self.sec.J * L) / 2 # Rotational inertia approx
            # Bending lumped (translational only at nodes)
            m[1,1] = m[7,7] = m[2,2] = m[8,8] = m_total / 2
            return m

        # Consistent Mass (Axial)
        m_ax = m_total / 6 * np.array([[2, 1], [1, 2]])
        m[0,0], m[0,6], m[6,0], m[6,6] = m_ax.flatten()
        
        # Consistent Mass (Torsion)
        J_rho = self.mat.rho * self.sec.J * L / 6
        m_tor = J_rho * np.array([[2, 1], [1, 2]])
        m[3,3], m[3,9], m[9,3], m[9,9] = m_tor.flatten()

        # Consistent Mass (Bending Z - DOFs 1,5,7,11) - Standard 4x4 beam mass
        # [156, 22L, 54, -13L; ...] * rho*A*L/420
        c = rho * A * L / 420
        m_bz = c * np.array([
            [156,  22*L,  54, -13*L],
            [22*L, 4*L**2, 13*L, -3*L**2],
            [54,   13*L,  156, -22*L],
            [-13*L, -3*L**2, -22*L, 4*L**2]
        ])
        idx_z = [1, 5, 7, 11]
        for i, r in enumerate(idx_z):
            for j, c_idx in enumerate(idx_z):
                m[r, c_idx] = m_bz[i, j]

        # Consistent Mass (Bending Y - DOFs 2,4,8,10)
        m_by = m_bz.copy() # Same coefficients
        idx_y = [2, 4, 8, 10]
        for i, r in enumerate(idx_y):
            for j, c_idx in enumerate(idx_y):
                m[r, c_idx] = m_by[i, j]
                
        return m

class FEModel:
    """Finite Element Model Assembler and Solver."""
    def __init__(self):
        self.nodes: List[Node] = []
        self.elements: List[Element] = []
        self.dof_map: Dict[int, List[int]] = {} # node_id -> global dof indices
        self.ndof_total = 0

    def add_node(self, x, y, z=0.0, restraints=None) -> Node:
        node = Node(x, y, z, id=len(self.nodes), restraints=restraints or [False]*6)
        self.nodes.append(node)
        return node

    def add_element(self, elem: Element):
        self.elements.append(elem)

    def _setup_dofs(self):
        """Assign global DOF indices. Restrained DOFs get -1."""
        count = 0
        for node in self.nodes:
            indices = []
            for i, fixed in enumerate(node.restraints):
                if fixed:
                    indices.append(-1)
                else:
                    indices.append(count)
                    count += 1
            self.dof_map[node.id] = indices
        self.ndof_total = count

    def assemble_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        self._setup_dofs()
        K = np.zeros((self.ndof_total, self.ndof_total))
        M = np.zeros((self.ndof_total, self.ndof_total))
        F = np.zeros(self.ndof_total)

        for elem in self.elements:
            k_glob = elem.global_stiffness()
            m_glob = elem.global_mass(lumped=False)
            
            # Map local 12 DOFs to global
            dof_indices = []
            for node in elem.nodes:
                dof_indices.extend(self.dof_map[node.id])
            
            # Assemble Force Vector
            for i, node in enumerate(elem.nodes):
                f_local = node.forces
                # Transform forces to global? Forces are usually defined in global coords in this simple setup.
                # Assuming node.forces are global.
                for j in range(6):
                    gid = dof_indices[i*6 + j]
                    if gid != -1:
                        F[gid] += f_local[j]

            # Assemble Stiffness/Mass
            for i_local, i_glob in enumerate(dof_indices):
                if i_glob == -1: continue
                for j_local, j_glob in enumerate(dof_indices):
                    if j_glob == -1: continue
                    K[i_glob, j_glob] += k_glob[i_local, j_local]
                    M[i_glob, j_glob] += m_glob[i_local, j_local]
        return K, M, F

    def solve_static(self) -> np.ndarray:
        K, _, F = self.assemble_matrices()
        if np.linalg.matrix_rank(K) < K.shape[0]:
            warnings.warn("Stiffness matrix singular. Check restraints.")
        U = solve(K, F, assume_a='sym')
        return U

    def solve_modal(self, n_modes: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        K, M, _ = self.assemble_matrices()
        # Solve Generalized Eigenvalue Problem K phi = lambda M phi
        # scipy.linalg.eigh expects symmetric positive definite M.
        # Filter rigid body modes (zero eigenvalues) if any.
        vals, vecs = eigh(K, M, subset_by_index=[0, min(n_modes, K.shape[0]-1)])
        freqs_hz = np.sqrt(np.maximum(vals, 0)) / (2 * np.pi)
        return freqs_hz, vecs

    def get_displacements(self, U: np.ndarray, node: Node) -> np.ndarray:
        disp = np.zeros(6)
        for i in range(6):
            gid = self.dof_map[node.id][i]
            if gid != -1:
                disp[i] = U[gid]
        return disp

# =============================================================================
# SECTION 4: MECHANICAL VIBRATIONS
# =============================================================================

class SDOFSystem:
    """Single Degree of Freedom: m*u'' + c*u' + k*u = F(t)"""
    def __init__(self, m: float, k: float, c: float = 0.0):
        self.m, self.k, self.c = m, k, c
        self.wn = np.sqrt(k/m) if m > 0 else 0
        self.zeta = c / (2 * np.sqrt(k*m)) if m > 0 and k > 0 else 0
        self.wd = self.wn * np.sqrt(1 - self.zeta**2) if self.zeta < 1 else 0

    def frequency_response(self, omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Complex frequency response H(omega) = 1 / (k - m*w^2 + i*c*w)"""
        denom = self.k - self.m * omega**2 + 1j * self.c * omega
        H = 1 / denom
        return np.abs(H), np.angle(H)

    def response_harmonic(self, F0: float, omega: float, t: np.ndarray) -> np.ndarray:
        """Steady state response to F0*sin(omega*t)"""
        H_mag, H_phase = self.frequency_response(np.array([omega]))
        return F0 * H_mag[0] * np.sin(omega * t + H_phase[0])

    def response_initial_cond(self, u0: float, v0: float, t: np.ndarray) -> np.ndarray:
        """Free vibration response."""
        if self.zeta >= 1: # Overdamped/Critical
            s1 = -self.zeta*self.wn + self.wn*np.sqrt(self.zeta**2-1)
            s2 = -self.zeta*self.wn - self.wn*np.sqrt(self.zeta**2-1)
            A = (v0 - s2*u0) / (s1 - s2)
            B = u0 - A
            return A*np.exp(s1*t) + B*np.exp(s2*t)
        else: # Underdamped
            A = u0
            B = (v0 + self.zeta*self.wn*u0) / self.wd
            return np.exp(-self.zeta*self.wn*t) * (A*np.cos(self.wd*t) + B*np.sin(self.wd*t))

    def state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns A, B, C, D for state space x' = Ax + Bu, y = Cx + Du. State x = [u, v]."""
        A = np.array([[0, 1], [-self.k/self.m, -self.c/self.m]])
        B = np.array([[0], [1/self.m]])
        C = np.eye(2)
        D = np.zeros((2,1))
        return A, B, C, D

class MDOFSystem:
    """Multi-DOF System from assembled Matrices."""
    def __init__(self, M: np.ndarray, K: np.ndarray, C: Optional[np.ndarray] = None):
        self.M, self.K = M, K
        self.C = C if C is not None else np.zeros_like(M)
        self.ndof = M.shape[0]
        self._modal_props = None

    def modal_analysis(self, n_modes: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns freqs(Hz), modes(mass normalized), damping_ratios."""
        if n_modes is None: n_modes = self.ndof
        vals, vecs = eigh(self.K, self.M, subset_by_index=[0, n_modes-1])
        freqs = np.sqrt(np.maximum(vals, 0)) / (2*np.pi)
        
        # Mass Normalize
        for i in range(vecs.shape[1]):
            phi = vecs[:, i]
            mass_norm = phi.T @ self.M @ phi
            if mass_norm > 0:
                vecs[:, i] = phi / np.sqrt(mass_norm)
        
        # Rayleigh Damping or Modal Damping estimation
        zeta = np.zeros(n_modes)
        if np.any(self.C != 0):
            for i in range(n_modes):
                phi = vecs[:, i]
                zeta[i] = (phi.T @ self.C @ phi) / (2 * freqs[i] * 2*np.pi) # 2*zeta*omega = phi^T C phi / phi^T M phi
        
        self._modal_props = (freqs, vecs, zeta)
        return freqs, vecs, zeta

    def harmonic_response(self, F_vec: np.ndarray, omega: float, modal_damping: Optional[np.ndarray]=None) -> np.ndarray:
        """Steady state response using modal superposition."""
        if self._modal_props is None:
            self.modal_analysis()
        freqs, phi, zeta = self._modal_props
        w = 2*np.pi*omega
        
        if modal_damping is not None:
            zeta = modal_damping
            
        U = np.zeros(self.ndof, dtype=complex)
        for i in range(len(freqs)):
            wi = 2*np.pi*freqs[i]
            phii = phi[:, i]
            # Modal force
            Fi = phii.T @ F_vec
            # Modal response
            denom = wi**2 - w**2 + 2j*zeta[i]*wi*w
            qi = Fi / denom
            U += qi * phii
        return U

    def transient_newmark(self, F_func: Callable[[float], np.ndarray], 
                          dt: float, t_end: float, 
                          u0: np.ndarray, v0: np.ndarray,
                          beta: float = 0.25, gamma: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Newmark-beta implicit integration. Returns t, u_hist, v_hist."""
        n_steps = int(t_end / dt) + 1
        t = np.linspace(0, t_end, n_steps)
        u_hist = np.zeros((n_steps, self.ndof))
        v_hist = np.zeros((n_steps, self.ndof))
        a_hist = np.zeros((n_steps, self.ndof))
        
        u_hist[0] = u0
        v_hist[0] = v0
        a_hist[0] = solve(self.M, F_func(0) - self.C @ v0 - self.K @ u0)
        
        # Effective Stiffness
        a0 = 1/(beta*dt**2)
        a1 = gamma/(beta*dt)
        a2 = 1/(beta*dt)
        a3 = 1/(2*beta) - 1
        a4 = gamma/beta - 1
        a5 = dt*(gamma/(2*beta) - 1)
        
        K_eff = self.K + a0*self.M + a1*self.C
        K_eff_inv = inv(K_eff) # Factorize once for linear systems
        
        for i in range(1, n_steps):
            F_t = F_func(t[i])
            F_eff = F_t + self.M @ (a0*u_hist[i-1] + a2*v_hist[i-1] + a3*a_hist[i-1]) \
                          + self.C @ (a1*u_hist[i-1] + a4*v_hist[i-1] + a5*a_hist[i-1])
            
            u_hist[i] = K_eff_inv @ F_eff
            a_hist[i] = a0*(u_hist[i] - u_hist[i-1]) - a2*v_hist[i-1] - a3*a_hist[i-1]
            v_hist[i] = v_hist[i-1] + dt*((1-gamma)*a_hist[i-1] + gamma*a_hist[i])
            
        return t, u_hist, v_hist

# =============================================================================
# SECTION 5: FATIGUE & FRACTURE MECHANICS
# =============================================================================

class SNCurve:
    """Stress-Life (S-N) Curve representation. Log-Log linear (Basquin)."""
    def __init__(self, sigma_f_prime: float, b: float, N_transition: float = 1e6):
        """
        sigma_f_prime: Fatigue strength coefficient (intercept at 1 reversal / 0.5 cycle)
        b: Fatigue strength exponent (Basquin slope)
        N_transition: Cycle count where endurance limit kicks in (runout)
        """
        self.sigma_f_prime = sigma_f_prime
        self.b = b
        self.N_transition = N_transition
        # Endurance limit Se = sigma_f' * (2N)^b
        self.Se = sigma_f_prime * (2 * N_transition)**b

    def stress_at_cycles(self, N: float) -> float:
        """Stress amplitude for N cycles to failure (fully reversed)."""
        if N >= self.N_transition:
            return self.Se
        return self.sigma_f_prime * (2*N)**self.b

    def cycles_at_stress(self, sigma_a: float) -> float:
        """Cycles to failure for stress amplitude sigma_a."""
        if sigma_a <= self.Se:
            return np.inf
        return 0.5 * (sigma_a / self.sigma_f_prime)**(1/self.b)

    def damage_fraction(self, sigma_a: float, n_cycles: float) -> float:
        """Miner's rule damage fraction for n_cycles at sigma_a."""
        Nf = self.cycles_at_stress(sigma_a)
        if Nf == np.inf: return 0.0
        return n_cycles / Nf

class MeanStressCorrection:
    @staticmethod
    def goodman(sigma_a: float, sigma_m: float, Su: float, Se: float) -> float:
        """Equivalent fully reversed stress (sigma_ar) using Goodman."""
        if sigma_m >= Su: return np.inf # Yield/Ultimate failure
        return sigma_a / (1 - sigma_m / Su)

    @staticmethod
    def gerber(sigma_a: float, sigma_m: float, Su: float, Se: float) -> float:
        """Gerber Parabolic."""
        if sigma_m >= Su: return np.inf
        return sigma_a / (1 - (sigma_m / Su)**2)

    @staticmethod
    soderberg(sigma_a: float, sigma_m: float, Sy: float, Se: float) -> float:
        """Soderberg (Yield based)."""
        if sigma_m >= Sy: return np.inf
        return sigma_a / (1 - sigma_m / Sy)

    @staticmethod
    def morrow(sigma_a: float, sigma_m: float, sigma_f_prime: float, b: float) -> float:
        """Morrow (True fracture strength)."""
        return sigma_a / (1 - sigma_m / sigma_f_prime)

class FractureMechanics:
    """Linear Elastic Fracture Mechanics (LEFM) utilities."""
    @staticmethod
    def paris_law(da_dN: float, C: float, m: float, delta_K: float) -> float:
        """da/dN = C * (delta_K)^m. Returns da/dN."""
        return C * delta_K**m

    @staticmethod
    def delta_K_stress_range(delta_sigma: float, a: float, geometry_factor: float = 1.12) -> float:
        """Delta K for edge crack in plate (Y=1.12) or center crack (Y=1.0)."""
        return geometry_factor * delta_sigma * np.sqrt(np.pi * a)

    @staticmethod
    def life_paris_integration(a_init: float, a_final: float, delta_sigma: float, 
                               C: float, m: float, Y: float = 1.12) -> float:
        """Cycles to grow crack from a_init to a_final under constant delta_sigma."""
        if m == 2:
            return (2 / (C * (Y * delta_sigma * np.sqrt(np.pi))**2)) * np.log(a_final / a_init)
        else:
            const = C * (Y * delta_sigma * np.sqrt(np.pi))**m
            exp = 1 - m/2
            return (a_final**exp - a_init**exp) / (const * exp)

    @staticmethod
    def critical_crack_length(K_IC: float, sigma_max: float, Y: float = 1.12) -> float:
        """Critical crack length for fracture at sigma_max."""
        return (K_IC / (Y * sigma_max))**2 / np.pi

# =============================================================================
# SECTION 6: STRUCTURAL OPTIMIZATION
# =============================================================================

class BeamOptimizationProblem:
    """Weight minimization of a cantilever beam with stress/deflection constraints."""
    def __init__(self, L: float, F_tip: float, material: Material,
                 bounds: Dict[str, Tuple[float, float]] = None):
        self.L = L
        self.F = F_tip
        self.mat = material
        # Design variables: [h, b] for rectangular section (height, width)
        self.bounds = bounds or {'h': (0.01, 0.5), 'b': (0.01, 0.5)}
        
    def section_props(self, h: float, b: float) -> Section:
        A = h * b
        Iy = b * h**3 / 12 # Bending in vertical plane (strong axis)
        Iz = h * b**3 / 12
        J = (1/3) * h * b**3 * (1 - 0.63*b/h) if h > b else (1/3) * b * h**3 * (1 - 0.63*h/b) # Approx torsion
        return Section(A, Iy, Iz, J, A, A) # Shear areas approx A

    def weight(self, h: float, b: float) -> float:
        sec = self.section_props(h, b)
        return self.mat.rho * sec.A * self.L * 9.81 # Weight in Newtons

    def max_stress(self, h: float, b: float) -> float:
        sec = self.section_props(h, b)
        M_max = self.F * self.L
        # Bending stress sigma = M*c/I, c = h/2
        sigma = M_max * (h/2) / sec.Iy
        return sigma

    def tip_deflection(self, h: float, b: float) -> float:
        sec = self.section_props(h, b)
        # delta = F*L^3 / (3*E*I)
        return self.F * self.L**3 / (3 * self.mat.E * sec.Iy)

    def objective(self, x: np.ndarray) -> float:
        h, b = x[0], x[1]
        return self.weight(h, b)

    def constraints(self, x: np.ndarray) -> np.ndarray:
        h, b = x[0], x[1]
        sigma = self.max_stress(h, b)
        delta = self.tip_deflection(h, b)
        # Constraints: g(x) <= 0
        g1 = sigma / self.mat.Sy - 1.0 # Stress constraint (FoS >= 1)
        g2 = delta / (self.L / 200) - 1.0 # Deflection constraint (L/200)
        return np.array([g1, g2])

    def solve_gradient(self, x0: np.ndarray = None) -> Dict:
        if x0 is None:
            x0 = np.array([(b[0]+b[1])/2 for b in self.bounds.values()])
        
        cons = [{'type': 'ineq', 'fun': lambda x: -self.constraints(x)[i]} for i in range(2)]
        bnds = [self.bounds['h'], self.bounds['b']]
        
        res = minimize(self.objective, x0, method='SLSQP', bounds=bnds, constraints=cons,
                       options={'disp': True, 'maxiter': 100})
        return {'x': res.x, 'fun': res.fun, 'success': res.success, 'message': res.message}

    def solve_ga(self) -> Dict:
        bnds = [self.bounds['h'], self.bounds['b']]
        
        def penalty_obj(x):
            obj = self.objective(x)
            g = self.constraints(x)
            penalty = 1e6 * np.sum(np.maximum(g, 0)**2)
            return obj + penalty
        
        res = differential_evolution(penalty_obj, bnds, maxiter=200, popsize=15, disp=True, seed=42)
        return {'x': res.x, 'fun': res.fun, 'success': res.success, 'message': res.message}

# =============================================================================
# SECTION 7: ROTORDYNAMICS & CONTACT MECHANICS
# =============================================================================

class JeffcottRotor:
    """Simple Jeffcott Rotor: Disk on massless shaft with bearings."""
    def __init__(self, m_disk: float, k_shaft: float, c_bearing: float, e: float = 0.0):
        """
        m_disk: Disk mass (kg)
        k_shaft: Shaft lateral stiffness (N/m) - symmetric
        c_bearing: Damping coefficient (Ns/m)
        e: Eccentricity (m)
        """
        self.m = m_disk
        self.k = k_shaft
        self.c = c_bearing
        self.e = e
        self.wn = np.sqrt(k_shaft / m_disk)
        self.zeta = c_bearing / (2 * np.sqrt(k_shaft * m_disk))

    def critical_speed(self) -> float:
        return self.wn / (2 * np.pi) # Hz

    def unbalance_response(self, omega: float) -> complex:
        """Complex displacement amplitude X/Y for rotation speed omega (rad/s)."""
        # Equation: m*x'' + c*x' + k*x = m*e*omega^2 * sin(omega*t)
        # Steady state amplitude: X = (m*e*omega^2) / (k - m*omega^2 + i*c*omega)
        F0 = self.m * self.e * omega**2
        denom = self.k - self.m * omega**2 + 1j * self.c * omega
        return F0 / denom

    def campbell_diagram(self, omega_range: np.ndarray, n_modes: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Returns whirl frequencies (synchronous) vs spin speed."""
        # For isotropic Jeffcott, forward/backward whirl split only with gyroscopics (not modeled here).
        # Simple synchronous whirl = spin speed.
        # Natural frequency lines:
        wn_line = np.full_like(omega_range, self.wn)
        return omega_range, wn_line

class HertzContact:
    """Hertzian Contact Mechanics for Sphere-on-Flat or Cylinder-on-Flat."""
    @staticmethod
    def sphere_flat(F: float, R: float, E1: float, nu1: float, E2: float, nu2: float) -> Dict:
        """Returns contact radius a, max pressure p0, approach delta."""
        E_star = 1 / ((1-nu1**2)/E1 + (1-nu2**2)/E2)
        a = (3 * F * R / (4 * E_star))**(1/3)
        p0 = 3 * F / (2 * np.pi * a**2)
        delta = a**2 / R
        return {'a': a, 'p0': p0, 'delta': delta, 'E_star': E_star}

    @staticmethod
    def cylinder_flat(F_per_len: float, R: float, E1: float, nu1: float, E2: float, nu2: float) -> Dict:
        """Line contact. Returns half-width b, max pressure p0, approach delta."""
        E_star = 1 / ((1-nu1**2)/E1 + (1-nu2**2)/E2)
        b = np.sqrt(4 * F_per_len * R / (np.pi * E_star))
        p0 = 2 * F_per_len / (np.pi * b)
        delta = (2 * F_per_len / (np.pi * E_star)) * (np.log(4*R/b) - 0.5) # Approx
        return {'b': b, 'p0': p0, 'delta': delta, 'E_star': E_star}

    @staticmethod
    def max_shear_stress_depth(p0: float, a: float, contact_type: str = 'sphere') -> Tuple[float, float]:
        """Returns (tau_max, depth_z) below surface."""
        if contact_type == 'sphere':
            # tau_max ≈ 0.31 p0 at z ≈ 0.48 a
            return 0.31 * p0, 0.48 * a
        elif contact_type == 'cylinder':
            # tau_max ≈ 0.30 p0 at z ≈ 0.78 b
            return 0.30 * p0, 0.78 * a # a is half-width b here
        return 0, 0

# =============================================================================
# SECTION 8: FAILURE THEORIES (COMPOSITE / YIELD)
# =============================================================================

class FailureTheories:
    @staticmethod
    def von_mises(sigma: StressState) -> float:
        return sigma.von_mises_stress()

    @staticmethod
    def tresca(sigma: StressState) -> float:
        return sigma.tresca_stress()

    @staticmethod
    def mohr_coulomb(sigma: StressState, Su: float, Sc: float) -> float:
        """Mohr-Coulomb for brittle materials (different Tensile/Compressive strength)."""
        p = sigma.principal_stresses()
        s1, s3 = p[0], p[2]
        # Failure if s1/Su - s3/Sc >= 1 (s3 negative for compression)
        # Factor of Safety
        if s1 <= 0 and s3 <= 0: # Pure compression
            return Sc / abs(s3)
        if s1 >= 0 and s3 >= 0: # Pure tension
            return Su / s1
        # Mixed
        return 1 / (s1/Su - s3/Sc)

    @staticmethod
    def modified_mohr(sigma: StressState, Su: float, Sc: float, Ss: float) -> float:
        """Modified Mohr (includes shear strength)."""
        p = sigma.principal_stresses()
        s1, s2, s3 = p[0], p[1], p[2]
        # Check various failure envelopes
        fos = []
        # Tension cutoff
        if s1 > 0: fos.append(Su / s1)
        # Compression
        if s3 < 0: fos.append(Sc / abs(s3))
        # Shear dominated (Mohr circles)
        # Circle 1-3
        c13 = (s1 - s3)/2
        r13 = (s1 - s3)/2
        if r13 > 0: fos.append(Ss / r13)
        # Circle 1-2
        r12 = (s1 - s2)/2
        if r12 > 0: fos.append(Ss / r12)
        # Circle 2-3
        r23 = (s2 - s3)/2
        if r23 > 0: fos.append(Ss / r23)
        return min(fos) if fos else np.inf

    @staticmethod
    def tsai_wu(sigma: StressState, Xt: float, Xc: float, Yt: float, Yc: float, S: float) -> float:
        """Tsai-Wu for Orthotropic Composites (Plane Stress). 
        sigma tensor must be in material coordinates (1,2,6)."""
        s = sigma.to_voigt()[:3] # s1, s2, t12
        s1, s2, t12 = s[0], s[1], s[2]
        
        F1 = 1/Xt - 1/Xc
        F2 = 1/Yt - 1/Yc
        F11 = 1/(Xt*Xc)
        F22 = 1/(Yt*Yc)
        F66 = 1/(S**2)
        F12 = -0.5 * np.sqrt(F11 * F22) # Typical approximation
        
        # Failure Index FI = F_i s_i + F_ij s_i s_j
        FI = (F1*s1 + F2*s2 +
              F11*s1**2 + F22*s2**2 + F66*t12**2 +
              2*F12*s1*s2)
        
        if FI <= 0: return np.inf
        # Factor of Safety lambda: FI(lambda*s) = 1
        # Quadratic in lambda: A*l^2 + B*l - 1 = 0
        A = F11*s1**2 + F22*s2**2 + F66*t12**2 + 2*F12*s1*s2
        B = F1*s1 + F2*s2
        disc = B**2 + 4*A
        if disc < 0: return np.inf
        return (-B + np.sqrt(disc)) / (2*A)

# =============================================================================
# SECTION 9: DEMONSTRATION & VALIDATION (MAIN BLOCK)
# =============================================================================

def run_demo():
    print("="*70)
    print("MECHANICAL ENGINEERING TOOLKIT - DEMONSTRATION")
    print("="*70)

    # ---------------------------------------------------------
    # 1. STRESS TRANSFORMATIONS & FAILURE
    # ---------------------------------------------------------
    print("\n[1] STRESS STATE ANALYSIS")
    mat_steel = MATERIALS["STRUCTURAL_STEEL"]
    # Plane stress: sigma_x=100, sigma_y=50, tau_xy=30 MPa
    stress = StressState(100e6, 50e6, 0, 30e6, 0, 0)
    p = stress.principal_stresses()
    print(f"  Principal Stresses: {p/1e6:.2f} MPa")
    print(f"  Von Mises: {stress.von_mises_stress()/1e6:.2f} MPa")
    print(f"  Tresca: {stress.tresca_stress()/1e6:.2f} MPa")
    print(f"  FoS (Von Mises): {stress.safety_factor_static(mat_steel):.2f}")
    print(f"  FoS (Tresca): {stress.safety_factor_static(mat_steel, 'tresca'):.2f}")
    
    # Mohr's Circles
    circles = stress.mohr_circles()
    print(f"  Mohr Circles (Center, Radius) MPa: ")
    for i, (c, r) in enumerate(circles):
        print(f"    Circle {i+1}: Center={c/1e6:.2f}, Radius={r/1e6:.2f}")

    # ---------------------------------------------------------
    # 2. FEA: CANTILEVER BEAM (STATIC & MODAL)
    # ---------------------------------------------------------
    print("\n[2] FINITE ELEMENT ANALYSIS - CANTILEVER BEAM")
    model = FEModel()
    L_beam = 2.0
    n_elems = 10
    # Nodes
    nodes = [model.add_node(i*L_beam/n_elems, 0, 0) for i in range(n_elems+1)]
    # Fix root
    nodes[0].restraints = [True]*6
    # Tip Load
    nodes[-1].forces[1] = -1000.0 # -1000 N in Y

    # Section: Rectangular 50mm x 100mm (h=0.1, b=0.05) -> Iy = b*h^3/12
    h, b = 0.1, 0.05
    A = h*b
    Iy = b*h**3/12
    Iz = h*b**3/12
    J = (1/3)*b*h**3*(1-0.63*b/h) # Approx
    sec = Section(A, Iy, Iz, J, A, A)
    
    for i in range(n_elems):
        model.add_element(Beam3DElement(i, [nodes[i], nodes[i+1]], mat_steel, sec))

    U = model.solve_static()
    tip_disp = model.get_displacements(U, nodes[-1])
    print(f"  Tip Displacement (Y): {tip_disp[1]*1000:.3f} mm")
    # Analytical: FL^3/3EI
    delta_analytical = 1000 * L_beam**3 / (3 * mat_steel.E * Iy)
    print(f"  Analytical Tip Disp: {delta_analytical*1000:.3f} mm")
    print(f"  Error: {abs(tip_disp[1]-delta_analytical)/delta_analytical*100:.2f}%")

    # Modal
    freqs, modes = model.solve_modal(n_modes=3)
    print(f"  Natural Frequencies: {freqs:.2f} Hz")
    
    # ---------------------------------------------------------
    # 3. VIBRATIONS: SDOF & MDOF
    # ---------------------------------------------------------
    print("\n[3] VIBRATION ANALYSIS")
    # SDOF
    sdof = SDOFSystem(m=10.0, k=1e5, c=50.0)
    print(f"  SDOF: fn={sdof.wn/(2*np.pi):.2f} Hz, zeta={sdof.zeta:.3f}")
    t = np.linspace(0, 2, 200)
    u_free = sdof.response_initial_cond(0.01, 0, t)
    print(f"  Free vib max amp: {np.max(np.abs(u_free))*1000:.2f} mm")

    # MDOF from FEA Model
    K, M, _ = model.assemble_matrices()
    mdof = MDOFSystem(M, K)
    # Add proportional damping (Rayleigh) 2% first two modes
    w1, w2 = 2*np.pi*freqs[0], 2*np.pi*freqs[1]
    zeta_target = 0.02
    alpha = 2*zeta_target*w1*w2/(w1+w2)
    beta = 2*zeta_target/(w1+w2)
    C_rayleigh = alpha*M + beta*K
    mdof_damped = MDOFSystem(M, K, C_rayleigh)
    freqs_d, _, zeta_d = mdof_damped.modal_analysis(3)
    print(f"  MDOF Damped Freqs: {freqs_d:.2f} Hz, Zetas: {zeta_d:.4f}")

    # Harmonic Response at resonance
    F_vec = np.zeros(mdof.ndof)
    tip_dof_idx = model.dof_map[nodes[-1].id][1] # Y direction
    if tip_dof_idx != -1: F_vec[tip_dof_idx] = 100.0
    U_harm = mdof_damped.harmonic_response(F_vec, freqs_d[0])
    print(f"  Harmonic Resp at 1st mode (tip Y): {np.abs(U_harm[tip_dof_idx])*1000:.3f} mm")

    # ---------------------------------------------------------
    # 4. FATIGUE & FRACTURE
    # ---------------------------------------------------------
    print("\n[4] FATIGUE & FRACTURE MECHANICS")
    # S-N Curve for Steel (Basquin approx)
    # sigma_a = sigma_f' (2N)^b. Typical: sigma_f' = 1.5*Su, b = -0.09
    sn = SNCurve(sigma_f_prime=1.5*mat_steel.Su, b=-0.09)
    sigma_a = 200e6
    Nf = sn.cycles_at_stress(sigma_a)
    print(f"  S-N: Sigma_a={sigma_a/1e6:.0f} MPa -> Nf={Nf:.2e} cycles")
    print(f"  Endurance Limit Se: {sn.Se/1e6:.0f} MPa")

    # Mean Stress Correction
    sigma_m = 50e6
    sigma_ar_goodman = MeanStressCorrection.goodman(sigma_a, sigma_m, mat_steel.Su, mat_steel.Se)
    print(f"  Goodman Equivalent Sigma_ar: {sigma_ar_goodman/1e6:.1f} MPa")

    # Fracture Mechanics
    K_IC = 50e6 * np.sqrt(np.pi) # Approx 50 MPa*sqrt(m)
    a0 = 0.001 # 1mm
    a_crit = FractureMechanics.critical_crack_length(K_IC, 300e6)
    print(f"  Critical crack length at 300 MPa: {a_crit*1000:.2f} mm")
    # Paris Law Integration
    C_paris = 1e-12 # m/cycle / (MPa*sqrt(m))^m  -> Need unit consistency!
    # C in SI: m/cycle / (Pa*sqrt(m))^m
    # Typical C = 1e-12 for m=3 in MPa*sqrt(m) units.
    # Convert: 1 MPa = 1e6 Pa. (1e6)^3 = 1e18. C_SI = 1e-12 / 1e18 = 1e-30.
    C_SI = 1e-30
    m_paris = 3.0
    delta_sigma = 100e6
    N_grow = FractureMechanics.life_paris_integration(a0, a_crit, delta_sigma, C_SI, m_paris)
    print(f"  Cycles to grow 1mm -> critical: {N_grow:.2e} cycles")

    # ---------------------------------------------------------
    # 5. OPTIMIZATION
    # ---------------------------------------------------------
    print("\n[5] STRUCTURAL OPTIMIZATION - CANTILEVER BEAM")
    opt_prob = BeamOptimizationProblem(L=1.0, F_tip=5000, material=mat_steel,
                                       bounds={'h': (0.02, 0.2), 'b': (0.02, 0.2)})
    # Gradient
    res_grad = opt_prob.solve_gradient(np.array([0.1, 0.05]))
    print(f"  Gradient Opt: h={res_grad['x'][0]*1000:.1f}mm, b={res_grad['x'][1]*1000:.1f}mm, W={res_grad['fun']:.1f}N")
    print(f"  Constraints (Stress, Disp): {opt_prob.constraints(res_grad['x'])}")
    
    # GA (Commented out for speed in demo, but code is there)
    # res_ga = opt_prob.solve_ga()
    # print(f"  GA Opt: h={res_ga['x'][0]*1000:.1f}mm, b={res_ga['x'][1]*1000:.1f}mm, W={res_ga['fun']:.1f}N")

    # ---------------------------------------------------------
    # 6. ROTORDYNAMICS & CONTACT
    # ---------------------------------------------------------
    print("\n[6] ROTORDYNAMICS & CONTACT")
    rotor = JeffcottRotor(m_disk=50, k_shaft=1e6, c_bearing=200, e=1e-4)
    print(f"  Critical Speed: {rotor.critical_speed():.2f} Hz ({rotor.critical_speed()*60:.1f} RPM)")
    omega_op = 1.5 * rotor.wn # Operating above critical
    X = rotor.unbalance_response(omega_op)
    print(f"  Unbalance Response @ 1.5x Crit: {np.abs(X)*1e6:.2f} um, Phase: {np.angle(X)*180/np.pi:.1f} deg")

    # Hertz Contact
    contact = HertzContact.sphere_flat(F=10000, R=0.05, E1=200e9, nu1=0.3, E2=200e9, nu2=0.3)
    print(f"  Sphere-Flat Contact: a={contact['a']*1000:.3f}mm, p0={contact['p0']/1e6:.1f}MPa")
    tau_max, z_tau = HertzContact.max_shear_stress_depth(contact['p0'], contact['a'], 'sphere')
    print(f"  Max Shear Stress: {tau_max/1e6:.1f}MPa at depth {z_tau*1000:.3f}mm")

    # ---------------------------------------------------------
    # 7. FAILURE THEORIES (COMPOSITE)
    # ---------------------------------------------------------
    print("\n[7] COMPOSITE FAILURE (TSAI-WU)")
    # Carbon/Epoxy typical strengths (MPa)
    Xt, Xc = 1500e6, 1200e6
    Yt, Yc = 50e6, 200e6
    S = 80e6
    # Stress state in material coords: s1=500, s2=-50, t12=40 MPa
    comp_stress = StressState(500e6, -50e6, 0, 40e6, 0, 0)
    fos_tw = FailureTheories.tsai_wu(comp_stress, Xt, Xc, Yt, Yc, S)
    print(f"  Tsai-Wu FoS: {fos_tw:.2f}")

    print("\n" + "="*70)
    print("DEMONSTRATION COMPLETE")
    print("="*70)

if __name__ == '__main__':
    run_demo()