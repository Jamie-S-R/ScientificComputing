"""Pen-and-paper Q1: minimalist 3D plots on (0,1)^2 of
  - the exact solution u_ex = sin(xy), with its boundary trace b in red,
  - the source term f = (x^2 + y^2) sin(xy).

Usage:  python Q1_Pen_and_paper_plot/plot_exact_solution.py
        ->  Q1_Pen_and_paper_plot/exact_solution.pdf, Q1_Pen_and_paper_plot/source_term.pdf
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(FIG_DIR, "..", "Ex1"))
from ex1 import u_exact, f_source, b_boundary  # noqa: E402

plt.style.use(os.path.join(FIG_DIR, "..", "latex.mplstyle"))  # Computer Modern fonts


def surface_plot(func, zlabel, zmax, fname, cmap=plt.cm.Blues, boundary=None):
    """Shaded surface of func over the grey unit square, minimal axes.
    If boundary is given, its trace on the four edges is drawn in red."""
    x = np.linspace(0.0, 1.0, 81)
    X, Y = np.meshgrid(x, x)
    Z = func(X, Y)

    fig = plt.figure(figsize=(2.8, 2.25))
    ax = fig.add_axes([0, -0.05, 1, 1.2], projection="3d")  # crop empty margins
    ax.set_axis_off()  # draw our own minimal axes below
    ax.view_init(elev=28, azim=-60)

    # Grey unit square at height 0 (the domain Omega)
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    ax.plot_surface(np.array([[0, 1], [0, 1]]), np.array([[0, 0], [1, 1]]), np.zeros((2, 2)),
                    color="0.9", shade=False, zorder=0)
    ax.plot(sq[:, 0], sq[:, 1], 0, color="0.55", lw=0.8)

    # Single-hue surface with soft shading (rasterized: no seams in the PDF)
    ls = LightSource(azdeg=225, altdeg=35)
    rgb = ls.shade(Z / zmax, cmap=cmap, vmin=-0.8, vmax=1.4, vert_exag=3, blend_mode="soft")
    ax.plot_surface(X, Y, Z, facecolors=rgb, shade=False, linewidth=0,
                    antialiased=False, rcount=80, ccount=80, rasterized=True)

    # Boundary trace: walk the four edges of the square
    if boundary is not None:
        t = np.linspace(0.0, 1.0, 101)
        one, zero = np.ones_like(t), np.zeros_like(t)
        bx = np.concatenate([t, one, t[::-1], zero])
        by = np.concatenate([zero, t, one, t[::-1]])
        ax.plot(bx, by, boundary(bx, by), color="tab:red", lw=1.8, zorder=10)
        # label above the back edge y = 1, where the background is white
        ax.text(0.5, 1.0, boundary(0.5, 1.0) + 0.12, r"$b$", color="tab:red",
                ha="center", va="bottom", zorder=11)

    # Vertical axis at the corner (x, y) = (1, 1)
    ax.plot([1, 1], [1, 1], [0, zmax], color="k", lw=0.8)
    ax.text(1, 1, 1.08 * zmax, zlabel, ha="center", va="bottom")

    # Labels and end values, without tick marks
    ax.text(0.5, -0.18, 0, r"$x$", ha="center", va="center")
    ax.text(1.18, 0.5, 0, r"$y$", ha="center", va="center")
    ax.text(-0.06, -0.06, 0, "0", ha="right", va="top", fontsize=10)
    ax.text(1.0, -0.08, 0, "1", ha="center", va="top", fontsize=10)
    ax.text(1.08, 1.0, 0, "1", ha="left", va="center", fontsize=10)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, zmax)
    ax.set_box_aspect((1, 1, 0.8), zoom=0.85)

    out = os.path.join(FIG_DIR, fname)
    fig.savefig(out, bbox_inches=fig.bbox_inches, dpi=300)  # keep the manual crop
    plt.close(fig)
    print(f"Figure saved to {os.path.normpath(out)}")


def main():
    surface_plot(u_exact, r"$u_{\mathrm{ex}}$", 1.0, "exact_solution.pdf", boundary=b_boundary)
    surface_plot(f_source, r"$f$", 1.8, "source_term.pdf", cmap=plt.cm.Greens)


if __name__ == "__main__":
    main()
