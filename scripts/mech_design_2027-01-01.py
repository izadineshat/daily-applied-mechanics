import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigh, expm, solve
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize, differential_evolution, NonlinearConstraint

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# 1. FINITE ELEMENT ANALYSIS (truss / beam / frame / plate)
# =============================================================================

def truss_element_stiffness(x1, y1, x2, y2, E, A):
    """Local->global 4x4 stiffness of a 2D truss bar element."""
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    if L < 1e-12:
        raise ValueError("Degenerate truss element")
    c, s = dx / L, dy / L
    k = E * A / L * np.array([
        [c*c, c*s, -c*c, -c*s],
        [c*s, s*s, -c*s, -s*s],
        [-c*c, -c*s, c*c, c*s],
        [-c*s, -s*s, c*s, s*s]])
    return k


class Truss2D:
    """2D truss: nodes=[(x,y)...], elements=[(i,j,E,A)...]."""

    def __init__(self, nodes, elements, density=None):
        self.nodes = np.asarray(nodes, float)
        self.elements = elements
        self.density = density
        self.n = len(nodes)
        self.K = np.zeros((2 * self.n, 2 * self.n))
        for (i, j, E, A) in elements:
            x1, y1 = self.nodes[i]
            x2, y2 = self.nodes[j]
            ke = truss_element_stiffness(x1, y1, x2, y2, E, A)
            dof = [2*i, 2*i+1, 2*j, 2*j+1]
            idx = np.ix_(dof, dof)
            self.K[idx] += ke

    def solve(self, fixed_dofs, loads):
        """fixed_dofs: list of global dof indices; loads: dict dof->force."""
        f = np.zeros(2 * self.n)
        for d, val in loads.items():
            f[d] += val
        free = np.setdiff1d(np.arange(2 * self.n), fixed_dofs)
        u = np.zeros(2 * self.n)
        u[free] = np.linalg.solve(self.K[np.ix_(free, free)], f[free])
        R = self.K @ u - f
        return u, R[fixed_dofs]


def beam_local_stiffness(L, E, I, A):
    """Euler-Bernoulli frame element local 6x6 [u1,v1,t1,u2,v2,t2]."""
    k_axial = E * A / L
    k_b = E * I
    return np.array([
        [k_axial, 0, 0, -k_axial, 0, 0],
        [0, 12*k_b/L**3, 6*k_b/L**2, 0, -12*k_b/L**3, 6*k_b/L**2],
        [0, 6*k_b/L**2, 4*k_b/L, 0, -6*k_b/L**2, 2*k_b/L],
        [-k_axial, 0, 0, k_axial, 0, 0],
        [0, -12*k_b/L**3, -6*k_b/L**2, 0, 12*k_b/L**3, -6*k_b/L**2],
        [0, 6*k_b/L**2, 2*k_b/L, 0, -6*k_b/L**2, 4*k_b/L]])


def frame_transform(theta):
    c, s = np.cos(theta), np.sin(theta)
    T = np.zeros((6, 6))
    T[0, 0] = c; T[0, 1] = s
    T[1, 0] = -s; T[1, 1] = c
    T[2, 2] = 1.0
    T[3, 3] = c; T[3, 4] = s
    T[4, 3] = -s; T[4, 4] = c
    T[5, 5] = 1.0
    return T


class Frame2D:
    """2D frame with nodes and elements (i, j, E, A, I)."""

    def __init__(self, nodes, elements):
        self.nodes = np.asarray(nodes, float)
        self.elements = elements
        self.n = len(nodes)
        self.K = np.zeros((3 * self.n, 3 * self.n))
        for (i, j, E, A, I) in elements:
            x1, y1 = self.nodes[i]
            x2, y2 = self.nodes[j]
            L = np.hypot(x2 - x1, y2 - y1)
            th = np.arctan2(y2 - y1, x2 - x1)
            kl = beam_local_stiffness(L, E, I, A)
            T = frame_transform(th)
            kg = T.T @ kl @ T
            dof = [3*i, 3*i+1, 3*i+2, 3*j, 3*j+1, 3*j+2]
            idx = np.ix_(dof, dof)
            self.K[idx] += kg

    def solve(self, fixed_dofs, loads):
        f = np.zeros(3 * self.n)
        for d, val in loads.items():
            f[d] += val
        free = np.setdiff1d(np.arange(3 * self.n), fixed_dofs)
        u = np.zeros(3 * self.n)
        u[free] = np.linalg.solve(self.K[np.ix_(free, free)], f[free])
        R = self.K @ u - f
        return u, R[fixed_dofs]


class MindlinPlate:
    """4-node bilinear Reissner-Mindlin plate (selectively reduced shear)."""

    def __init__(self, Lx, Ly, nx, ny, t, E, nu, rho=0.0):
        self.Lx, self.Ly, self.nx, self.ny = Lx, Ly, nx, ny
        self.t, self.E, self.nu = t, E, nu
        self.rho = rho
        self.nnod = (nx + 1) * (ny + 1)
        self.ndof = 3 * self.nnod
        self.K = np.zeros((self.ndof, self.ndof))
        self.M = np.zeros((self.ndof, self.ndof)) if rho > 0 else None
        self.f = np.zeros(self.ndof)
        dx, dy = Lx / nx, Ly / ny
        D0 = E * t**3 / (12 * (1 - nu**2))
        Db = D0 * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        G = E / (2 * (1 + nu))
        Ds = (5.0 / 6.0) * G * t * np.eye(2)
        gpts = np.array([-1.0 / np.sqrt(3), 1.0 / np.sqrt(3)])
        for ey in range(ny):
            for ex in range(nx):
                x0, y0 = ex * dx, ey * dy
                ke = np.zeros((12, 12))
                me = np.zeros((12, 12)) if rho > 0 else None
                fe = np.zeros(12)
                for xi in gpts:
                    for eta in gpts:
                        N, dNxi, dNeta = _bilinear(xi, eta)
                        dNx = (2.0 / dx) * dNxi
                        dNy = (2.0 / dy) * dNeta
                        detJ = (dx / 2) * (dy / 2)
                        Bb = np.zeros((3, 12))
                        Bs = np.zeros((2, 12))
                        for a in range(4):
                            base = 3 * a
                            Bb[0, base + 1] += dNx[a]
                            Bb[1, base + 2] += dNy[a]
                            Bb[2, base + 1] += dNy[a]
                            Bb[2, base + 2] += dNx[a]
                            Bs[0, base + 0] += dNx[a]
                            Bs[0, base + 1] -= N[a]
                            Bs[1, base + 0] += dNy[a]
                            Bs[1, base + 2] -= N[a]
                        ke += detJ * (Bb.T @ Db @ Bb + Bs.T @ Ds @ Bs)
                        if me is not None:
                            me += detJ * rho * t * np.outer(np.repeat(N, 3), np.repeat(N, 3))
                # reduced 1-point shear correction (additive split handled above is full);
                # rebuild shear with single point at centre
                ke = np.zeros((12, 12))
                for xi in gpts:
                    for eta in gpts:
                        N, dNxi, dNeta = _bilinear(xi, eta)
                        dNx = (2.0 / dx) * dNxi
                        dNy = (2.0 / dy) * dNeta
                        detJ = (dx / 2) * (dy / 2)
                        Bb = np.zeros((3, 12))
                        for a in range(4):
                            base = 3 * a
                            Bb[0, base + 1] += dNx[a]
                            Bb[1, base + 2] += dNy[a]
                            Bb[2, base + 1] += dNy[a]
                            Bb[2, base + 2] += dNx[a]
                        ke += detJ * (Bb.T @ Db @ Bb)
                N0, dNxi0, dNeta0 = _bilinear(0.0, 0.0)
                dNx0 = (2.0 / dx) * dNxi0
                dNy0 = (2.0 / dy) * dNeta0
                detJ0 = (dx / 2) * (dy / 2)
                Bs = np.zeros((2, 12))
                for a in range(4):
                    base = 3 * a
                    Bs[0, base + 0] += dNx0[a]
                    Bs[0, base + 1] -= N0[a]
                    Bs[1, base + 0] += dNy0[a]
                    Bs[1, base + 2] -= N0[a]
                ke += 4.0 * detJ0 * (Bs.T @ Ds @ Bs)
                fe += np.zeros(12)
                nodes = [ey * (nx + 1) + ex, ey * (nx + 1) + ex + 1,
                         (ey + 1) * (nx + 1) + ex + 1, (ey + 1) * (nx + 1) + ex]
                dof = []
                for nd in nodes:
                    dof += [3 * nd, 3 * nd + 1, 3 * nd + 2]
                idx = np.ix_(dof, dof)
                self.K[idx] += ke
                if me is not None:
                    self.M[np.ix_(dof, dof)] += me

    def add_uniform_pressure(self, q):
        """Consistent nodal forces on w-dofs for uniform pressure q."""
        dx = self.Lx / self.nx
        dy = self.Ly / self.ny
        Ael = dx * dy
        for ey in range(self.ny):
            for ex in range(self.nx):
                nodes = [ey * (self.nx + 1) + ex, ey * (self.nx + 1) + ex + 1,
                         (ey + 1) * (self.nx + 1) + ex + 1, (ey + 1) * (self.nx + 1) + ex]
                for nd in nodes:
                    self.f[3 * nd] += q * Ael / 4.0

    def solve_static(self, bc):
        """bc: callable(node_index)->list of fixed local dofs (0 w,1 bx,2 by)."""
        fixed = []
        for nd in range(self.nnod):
            for d in bc(nd):
                fixed.append(3 * nd + d)
        fixed = np.array(sorted(set(fixed)), int)
        free = np.setdiff1d(np.arange(self.ndof), fixed)
        u = np.zeros(self.ndof)
        u[free] = np.linalg.solve(self.K[np.ix_(free, free)], self.f[free])
        R = self.K @ u - self.f
        return u, R[fixed]

    def modal(self, bc, nmodes=4):
        fixed = []
        for nd in range(self.nnod):
            for d in bc(nd):
                fixed.append(3 * nd + d)
        fixed = np.array(sorted(set(fixed)), int)
        free = np.setdiff1d(np.arange(self.ndof), fixed)
        Kff = self.K[np.ix_(free, free)]
        Mff = self.M[np.ix_(free, free)]
        w2, phi = eigh(Kff, Mff)
        return np.sqrt(np.clip(w2[:nmodes], 0, None)) / (2 * np.pi), phi[:, :nmodes]


def _bilinear(xi, eta):
    N = np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                  (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]) / 4.0
    dNxi = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4.0
    dNeta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4.0
    return N, dNxi, dNeta