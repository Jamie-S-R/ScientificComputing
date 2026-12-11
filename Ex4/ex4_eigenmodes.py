"""Implementation question 4: asymptotic convergence of SSOR explained by eigenmodes.

Reuses the results of Ex3 and Ex4/ex4.py (run Ex3/ex3.py and Ex4/ex4.py first)

On top of that it computes rho(B_SSOR) = 1 - lambda_min(M_SSOR^{-1} A^h) independently
from the smallest eigenvalue of A^h v = lambda M_SSOR v, and compares the shape of the
final error with the corresponding (slowest) eigenmode.

"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve, eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "Ex1"))
sys.path.insert(0, os.path.join(HERE, "..", "Ex3"))
from ex1 import assemble  
from ex3 import ssor  

plt.style.use(os.path.join(HERE, "..", "latex.mplstyle"))  # Computer Modern fonts

EX3_CSV = os.path.join(HERE, "..", "Ex3", "ex3_results.csv")
EX4_CSV = os.path.join(HERE, "ex4_results.csv")
OMEGA = 1.5
N_MODE = 32                  # grid used to visualise error and slowest eigenmode


def m_ssor(A, omega=OMEGA):
    """Sparse M_SSOR = 1/(omega(2-omega)) (D - omega E) D^{-1} (D - omega F)."""
    d = A.diagonal()
    L = sp.diags(d) + omega * sp.tril(A, k=-1)
    return ((L @ sp.diags(1.0 / d) @ L.T) / (omega * (2.0 - omega))).tocsc()


def slowest_mode(A, omega=OMEGA):
    """Smallest eigenpair of A v = lambda M v, i.e. of M^{-1} A.
    The eigenvector is the eigenvector of B_SSOR with eigenvalue 1 - lambda = rho."""
    lam, v = eigsh(A.tocsc(), k=1, M=m_ssor(A, omega), sigma=0.0, which="LM") #k=1 (only one eigenpair); sigma=0 + which="LM" (shift-invert) -> the eigenvalue closest to 0, i.e. lambda_min
    return lam[0], v[:, 0]


def main():
    hist_all = np.genfromtxt(EX3_CSV, delimiter=",", names=True)   # residual histories of all grids (from Ex3)
    fac = np.genfromtxt(EX4_CSV, delimiter=",", names=True)        # last five reduction factors per grid (from ex4.py)
    rows = []
    for rec in fac:                                                # one grid (one row of the CSV) at a time
        N = int(rec["N"])
        K = int(hist_all[hist_all["N"] == N]["k"].max())           # iterations to converge = last k stored for this N
        rho = rec["rho_last"]                                      # rho estimated by the ratio in the last iteration
        A, f, _ = assemble(N)
        lam_min, v = slowest_mode(A)                               # lambda_min(M^{-1} A) and its eigenvector (slowest mode)
        rows.append(dict(N=N, h=1.0 / N, K=K, rho=rho, rho_eig=1 - lam_min))  # rho_eig = 1 - lambda_min
        if N == N_MODE:                                            # only on one grid (N = 32): data for the 3D figure
            u_h = spsolve(A.tocsc(), f)                            # exact discrete solution (direct solver)
            u, _ = ssor(A, f, np.zeros_like(f), OMEGA, maxit=60000)   # SSOR solution after K iterations (Ex3 routine)
            e = (u_h - u).reshape(N + 1, N + 1)                    # final error e^K, reshaped to the (N+1)x(N+1) grid
            mode = v.reshape(N + 1, N + 1)                         # slowest eigenmode on the same grid

    # ---------- Table: N, K and rho from the eigenvalues ----------
    print(f"{'N':>5} {'K':>7} {'1-lambda_min':>14}")
    for r in rows:
        print(f"{r['N']:>5} {r['K']:>7} {r['rho_eig']:>14.6f}")

    # ---------- Figure 1: 1 - rho versus h (measured vs. eigenvalues) ----------
    h = np.array([r["h"] for r in rows])
    one_m_rho = np.array([1 - r["rho"] for r in rows])            # from the residual ratios
    one_m_eig = np.array([1 - r["rho_eig"] for r in rows])        # = lambda_min, from the eigenvalues
    plot_rho(h, one_m_rho, one_m_eig)

    # ---------- Figure 2: final error versus slowest eigenmode ----------
    plot_modes_3d(e, mode)
    


# AI help to make it pretty
def plot_rho(h, one_m_rho, one_m_eig, fname="ssor_rho.pdf"):
    """1 - rho versus h on log-log axes, measured and from the eigenvalues."""
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    ax.loglog(h, one_m_rho, "o", ms=8, color="#f2b701", mec="#8c6a00", mew=0.8,
              label=r"measured $1-\rho$")
    ax.loglog(h, one_m_eig, "+", color="tab:red", ms=12, mew=2,
              label=r"$\lambda_{\min}(\mathbf{M}^{-1}\mathbf{A}^h)$")
    ax.loglog(h, one_m_rho[-1] * (h / h[-1]) ** 2, "k--", lw=1, label=r"$\mathcal{O}(h^2)$")
    ax.set_xticks(h, [rf"$2^{{-{int(np.log2(1 / x))}}}$" for x in h])
    ax.xaxis.set_minor_locator(plt.NullLocator())   # keep only the powers of 2 on x
    ax.grid(True, which="major", alpha=0.5)
    ax.grid(True, which="minor", axis="y", alpha=0.2)   # log decades visible on y
    ax.tick_params(labelsize=14)
    ax.set_xlabel(r"$h$", fontsize=16)
    ax.set_ylabel(r"$1-\rho$", rotation=0, ha="right", va="center", fontsize=16)
    ax.legend(fontsize=12)
    out = os.path.join(HERE, fname)
    fig.savefig(out)
    plt.close(fig)

# AI generated to do the visual with the values obtained
def plot_modes_3d(e, mode, fname="ssor_modes.pdf"):
    """Single 3D plot: slowest eigenmode as a shaded surface and the normalised
    final error as a red wireframe on top of it (both scaled to max = 1)."""
    e = e / e[np.unravel_index(np.abs(e).argmax(), e.shape)]
    mode = mode / mode[np.unravel_index(np.abs(mode).argmax(), mode.shape)]
    n1 = e.shape[0]
    x = np.linspace(0.0, 1.0, n1)
    X, Y = np.meshgrid(x, x)

    elev, azim, zaspect = 32, -60, 0.35
    fig = plt.figure(figsize=(3.4, 2.5))
    ax = fig.add_axes([0, -0.1, 1, 1.12], projection="3d", computed_zorder=False)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)

    # Grey unit square (the domain) and the eigenmode surface
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], 0, color="0.55", lw=0.8, zorder=1)
    from matplotlib.colors import LightSource
    rgb = LightSource(azdeg=225, altdeg=40).shade(mode, cmap=plt.cm.Blues, vmin=-2.0,
                                                   vmax=3.5, blend_mode="soft")
    ax.plot_surface(X, Y, mode, facecolors=rgb, linewidth=0, antialiased=False,
                    shade=False, rasterized=True, zorder=2)

    # Error mesh with hidden-line removal: a point is drawn only if the ray from it
    # towards the viewer does not pass below the surface (matplotlib does not do
    # this itself, so lines behind the hump would otherwise show through).
    from scipy.interpolate import RegularGridInterpolator
    F = RegularGridInterpolator((x, x), mode.T, bounds_error=False, fill_value=None)
    Fe = RegularGridInterpolator((x, x), e.T)
    a, b = np.radians(azim), np.radians(elev)
    view = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b) / zaspect])
    t = np.linspace(1e-3, 2.0, 400)[:, None]

    def visible(px, py, pz):
        ray = np.array([px, py, pz]) + t * view            # points towards the viewer
        inside = (ray[:, 0] >= 0) & (ray[:, 0] <= 1) & (ray[:, 1] >= 0) & (ray[:, 1] <= 1)
        if not inside.any():
            return True
        return not np.any(ray[inside, 2] < F(ray[inside, :2]) - 2e-3)

    s_fine = np.linspace(0.0, 1.0, 120)
    for c in np.linspace(0.0, 1.0, 9):                     # 9 lines in each direction
        for xs, ys in ((s_fine, np.full_like(s_fine, c)), (np.full_like(s_fine, c), s_fine)):
            zs = Fe(np.column_stack([xs, ys])) + 3e-3       # tiny lift above the surface
            mask = np.array([visible(px, py, pz) for px, py, pz in zip(xs, ys, zs)])
            ax.plot(xs, ys, np.where(mask, zs, np.nan), color="#b2182b", lw=1.0, zorder=3)

    # Legend with proxy artists (3D surfaces have no legend handle)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=plt.cm.Blues(0.4), label="slowest eigenmode"),
                        Line2D([], [], color="#b2182b", lw=1.2, label=r"error $\mathbf{e}^K$")],
               loc="upper left", ncol=1, fontsize=14, handlelength=1.2,
               bbox_to_anchor=(0.0, 1.0))
    ax.text(0.5, -0.22, 0, r"$x$", ha="center", va="center", fontsize=20)
    ax.text(1.22, 0.5, 0, r"$y$", ha="center", va="center", fontsize=20)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, zaspect), zoom=1.0)

    out = os.path.join(HERE, fname)
    fig.savefig(out, bbox_inches=fig.bbox_inches, dpi=300)  # keep the manual crop
    plt.close(fig)

if __name__ == "__main__":
    main()
