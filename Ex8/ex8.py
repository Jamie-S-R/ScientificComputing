# Effect of subdomains and overlap

"""
Task:
Choose one sufficiently fine mesh and keep it fixed while varying p.
Use divisors of N for p so that the nonoverlapping strips align with the grid.
For each p, vary the number of overlapping grid layers ℓ.
Include at least ℓ = 0, 1, 2, 4 whenever meaningful for the chosen decomposition.

For every experiment, report p, ℓ, δ = ℓh, the number of PCG iterations needed to satisfy (3),
and the setup time and total PCG time to convergence (excluding setup).
Include construction and factorization of the local problems in the setup time.

Discuss the following questions:
(a) How does increasing the overlap affect the number of iterations?
(b) How does increasing p affect convergence for fixed h and fixed overlap?
(c) How does the increased cost of the local problems compete with the improved convergence from larger overlap?
(d) Compare CG, SSOR-preconditioned CG, and additive Schwarz-preconditioned CG for one fixed problem size.
"""


"""
General setup:
fixed fine mesh N = 512 (h = 2^-9, n = 513^2 = 263169), same exact solution sin(xy) as before
p in {2, 4, 8, 16, 32}: all divisors of N -> strips align with the grid (p = 1 is just a direct solve)
ell in {0, 1, 2, 4, 8}: m = N/p >= 16 columns per strip, so ell <= m/2 everywhere
    -> overlap never reaches past the neighbouring strip, every combination is meaningful

timing: time.perf_counter for every method (same routine as in Ex. 5, 6)
    setup time = index sets + A_i + splu factorizations (measured inside AdditiveSchwarz, Ex. 7)
    PCG time   = only the iterations until (3) holds, setup excluded
    every time = minimum over REPS runs -> less noise from the OS / other processes

Run (from the project root): python3 Ex8/ex8.py              (N = 512, ~10 min)
                             python3 Ex8/ex8.py --N 256      (quick check, ~1 min)
Needs: numpy, scipy, matplotlib; Ex1/ex1.py (assembly), Ex7/ex7.py (AS + PCG), latex.mplstyle in the project root
Output (in Ex8/): ex8_table.csv, ex8_table.tex, ex8_overlap.pdf, ex8d_comparison.csv, ex8d_comparison.pdf
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")                                           # no window, only save files -> runs without interactive input
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]                      # project root (folder that contains Ex1, ..., Ex8)
sys.path += [str(ROOT / "Ex1"), str(ROOT / "Ex7")]              # make ex1.py and ex7.py importable (every exercise has its own folder)
from ex1 import assemble
from ex7 import AdditiveSchwarz, pcg

STYLE = ROOT / "latex.mplstyle"                                 # same plot style as the other exercises
if STYLE.exists():
    plt.style.use(str(STYLE))

P_LIST = [2, 4, 8, 16, 32]
ELL_LIST = [0, 1, 2, 4, 8]
OMEGA = 1.5                                                     # SSOR relaxation parameter, same as in Ex. 3-6
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]# fixed order: series k always gets COLORS[k]
MARKERS = ["o", "s", "^", "D", "v", "P"]                        # second encoding next to colour (b/w print)


# SSOR preconditioner (for (d))

def ssor_preconditioner(A, omega):
    """
    same SSOR preconditioner as in Ex. 6, needed here for the comparison in (d)
    (if ex6.py already has one, import that instead so the numbers match the Ex. 6 tables)

    A = D - E - F  ->  M_SSOR = 1/(omega(2-omega)) (D - omega E) D^-1 (D - omega F)
    apply z = M_SSOR^-1 r:
        1. forward solve   (D - omega E) y = r
        2. scale           y <- D y
        3. backward solve  (D - omega F) z = y
        4. scale           z <- omega(2-omega) z
    """
    d = A.diagonal()                                            # diagonal entries of D
    D = sp.diags(d, format="csr")
    L = (D + omega * sp.tril(A, -1)).tocsr()                    # -E = strictly lower part of A -> D - omega E = D + omega*tril(A, -1)
    U = (D + omega * sp.triu(A, 1)).tocsr()                     # -F = strictly upper part of A -> D - omega F = D + omega*triu(A, 1)
    c = omega * (2 - omega)

    def apply(r):
        y = spla.spsolve_triangular(L, r, lower=True)           # forward sweep
        return c * spla.spsolve_triangular(U, d * y, lower=False)# backward sweep + scaling

    return apply


# helpers

def best_of(fn, reps):
    """
    runs fn reps times, returns (minimum wall time, result of the last run)
    -> minimum because noise only ever makes a run slower, never faster
    """
    best, out = np.inf, None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def run_as(A, f, N, p, ell, reps):
    """
    one AS-PCG experiment: setup (timed inside the class) and PCG (timed here), both best of reps
    """
    t_setup = np.inf
    for _ in range(reps):
        AS = AdditiveSchwarz(A, N, p, ell)                      # setup phase: index sets, A_i, splu
        t_setup = min(t_setup, AS.setup_time)
    t_pcg, (u, it, hist) = best_of(lambda: pcg(A, f, AS.apply), reps)# only the iterations, setup objects reused
    return dict(p=p, ell=ell, delta=ell / N, H=1 / p, n_loc=max(AS.local_sizes),
                it=it, t_setup=t_setup, t_pcg=t_pcg, t_total=t_setup + t_pcg,
                t_per_it=t_pcg / it, hist=hist)


# 8: sweep over p and ell

def sweep(A, f, N, reps):
    rows = []
    for p in P_LIST:
        m = N // p                                              # columns owned per strip
        for ell in ELL_LIST:
            if ell > m:                                         # overlap would reach past the neighbouring strip -> skip, not meaningful
                continue
            r = run_as(A, f, N, p, ell, reps)
            rows.append(r)
            print(f"  p = {p:>2}, ell = {ell}, delta = {r['delta']:.5f}: {r['it']:>4} it, "
                  f"setup {r['t_setup']:.3f} s, PCG {r['t_pcg']:.3f} s, local size {r['n_loc']}")
    return rows


def save_table(rows, N):
    """
    csv with all numbers + LaTeX table for the report (one block per p)
    """
    with open("ex8_table.csv", "w") as fh:
        fh.write("N,p,ell,delta,max_local_size,iterations,setup_s,pcg_s,total_s,pcg_per_it_ms\n")
        for r in rows:
            fh.write(f"{N},{r['p']},{r['ell']},{r['delta']:.6f},{r['n_loc']},{r['it']},"
                     f"{r['t_setup']:.4f},{r['t_pcg']:.4f},{r['t_total']:.4f},{1e3 * r['t_per_it']:.3f}\n")

    lines = [r"\begin{tabular}{rrrrrrr}", r"\hline",
             r"$p$ & $\ell$ & $\delta=\ell h$ & local size & it. & setup [s] & PCG [s] \\", r"\hline"]
    for i, r in enumerate(rows):
        if i > 0 and r["p"] != rows[i - 1]["p"]:                # horizontal line between the p blocks
            lines.append(r"\hline")
        lines.append(f"{r['p']} & {r['ell']} & {r['delta']:.5f} & {r['n_loc']} & {r['it']} & "
                     f"{r['t_setup']:.3f} & {r['t_pcg']:.3f} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    with open("ex8_table.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")


def plot_sweep(rows, N):
    """
    2x2 figure:
        top left:     iterations vs ell, one line per p      -> (a)
        top right:    iterations vs p, one line per ell      -> (b)
        bottom left:  setup time vs ell, one line per p       -> (c) cost side
        bottom right: PCG time vs ell, one line per p         -> (c) convergence side
    """
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    for k, p in enumerate(P_LIST):
        sel = [r for r in rows if r["p"] == p]
        ells = [r["ell"] for r in sel]
        style = dict(color=COLORS[k], marker=MARKERS[k], lw=2, ms=6, label=rf"$p = {p}$")
        ax[0, 0].plot(ells, [r["it"] for r in sel], **style)
        ax[1, 0].plot(ells, [r["t_setup"] for r in sel], **style)
        ax[1, 1].plot(ells, [r["t_pcg"] for r in sel], **style)
    for k, ell in enumerate(ELL_LIST):
        sel = [r for r in rows if r["ell"] == ell]
        ax[0, 1].plot([r["p"] for r in sel], [r["it"] for r in sel], color=COLORS[k], marker=MARKERS[k],
                      lw=2, ms=6, label=rf"$\ell = {ell}$")

    ax[0, 0].set(xlabel=r"overlap $\ell$ ($\delta = \ell h$)", ylabel="PCG iterations", title="(a) iterations vs overlap")
    ax[0, 1].set(xlabel=r"number of subdomains $p$", ylabel="PCG iterations", title=r"(b) iterations vs $p$",
                 xscale="log", yscale="log")
    ax[0, 1].minorticks_off()                                   # log axes: only clean major ticks, no 3x10^0 clutter
    ax[0, 1].set_xticks(P_LIST, [str(p) for p in P_LIST])
    its = [r["it"] for r in rows]
    yt = [t for t in [10, 20, 50, 100, 200, 500, 1000] if min(its) / 2 <= t <= 2 * max(its)]
    ax[0, 1].set_yticks(yt, [str(t) for t in yt])
    ax[1, 0].set(xlabel=r"overlap $\ell$ ($\delta = \ell h$)", ylabel="setup time [s]", title="(c) setup time")
    ax[1, 1].set(xlabel=r"overlap $\ell$ ($\delta = \ell h$)", ylabel="PCG time [s]", title="(c) PCG time (setup excluded)")
    for a in ax.flat:
        if a is not ax[0, 1]:
            a.set_xticks(ELL_LIST)
        a.grid(True, color="0.9", lw=0.8)                       # light grid, data stays in front
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    fig.suptitle(rf"Additive Schwarz PCG, $N = {N}$ ($h = 1/{N}$, $n = {(N + 1) ** 2}$)")
    fig.tight_layout()
    fig.savefig("ex8_overlap.pdf")                              # pdf like the plots in Ex6
    plt.close(fig)


# 8(d): CG vs SSOR-PCG vs AS-PCG on the same mesh

def compare(A, f, N, rows, reps):
    """
    general idea: same system, same stopping test (3), same timer, only the preconditioner changes
    AS configurations: the fastest one from the sweep (setup + PCG) and p = 8, ell = 4 as a middle case
    setup = preconditioner construction (SSOR: L, U, D; AS: index sets, A_i, splu), CG has none
    """
    res = []

    t, (u, it, hist) = best_of(lambda: pcg(A, f), reps)         # plain CG, M = None
    res.append(dict(name="CG", label="CG", it=it, t_setup=0.0, t_pcg=t, hist=hist))

    t_setup, M = best_of(lambda: ssor_preconditioner(A, OMEGA), reps)# SSOR setup: build L, U, D once
    t, (u, it, hist) = best_of(lambda: pcg(A, f, M), reps)
    res.append(dict(name=f"SSOR-PCG (omega = {OMEGA})", label=rf"SSOR-PCG ($\omega = {OMEGA}$)",
                    it=it, t_setup=t_setup, t_pcg=t, hist=hist))

    best = min(rows, key=lambda r: r["t_total"])                # fastest AS configuration of the sweep
    cases = [(best["p"], best["ell"])]
    if (8, 4) != cases[0] and N // 8 >= 4:
        cases.append((8, 4))
    for p, ell in cases:
        r = run_as(A, f, N, p, ell, reps)
        res.append(dict(name=f"AS-PCG (p = {p}, ell = {ell})", label=rf"AS-PCG ($p = {p}$, $\ell = {ell}$)",
                        it=r["it"], t_setup=r["t_setup"], t_pcg=r["t_pcg"], hist=r["hist"]))

    with open("ex8d_comparison.csv", "w") as fh:
        fh.write("N,method,iterations,setup_s,pcg_s,total_s,pcg_per_it_ms\n")
        for r in res:
            fh.write(f"{N},{r['name']},{r['it']},{r['t_setup']:.4f},{r['t_pcg']:.4f},"
                     f"{r['t_setup'] + r['t_pcg']:.4f},{1e3 * r['t_pcg'] / r['it']:.3f}\n")

    print(f"\n(d) N = {N}, n = {(N + 1) ** 2}")
    print(f"  {'method':<28} {'it':>5} {'setup [s]':>10} {'PCG [s]':>9} {'per it [ms]':>12}")
    for r in res:
        print(f"  {r['name']:<28} {r['it']:>5} {r['t_setup']:>10.3f} {r['t_pcg']:>9.3f} "
              f"{1e3 * r['t_pcg'] / r['it']:>12.3f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, r in enumerate(res):
        ax.semilogy(r["hist"], color=COLORS[k], lw=2, label=f"{r['label']}: {r['it']} it")# relative residual (3) vs k
    ax.axhline(1e-10, color="0.5", lw=1, ls="--")               # tolerance of (3)
    ax.set(xlabel=r"iteration $k$", ylabel=r"$\|r^k\|_2 / \|f^h\|_2$",
           title=rf"(d) convergence on $N = {N}$ ($n = {(N + 1) ** 2}$)")
    ax.grid(True, color="0.9", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("ex8d_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=512)               # fine mesh, must be divisible by every p in P_LIST
    ap.add_argument("--reps", type=int, default=3)              # timing repetitions
    args = ap.parse_args()
    N = args.N
    os.chdir(Path(__file__).resolve().parent)                   # outputs land in Ex8/, like the pdfs in Ex6/
    if any(N % p for p in P_LIST):
        raise ValueError(f"N = {N} must be divisible by all p in {P_LIST}")

    A, f, _ = assemble(N)                                       # assembly once, not part of any timing
    print(f"Ex. 8: N = {N}, h = 1/{N}, n = {A.shape[0]}, timing: time.perf_counter, best of {args.reps}")
    rows = sweep(A, f, N, args.reps)
    save_table(rows, N)
    plot_sweep(rows, N)
    compare(A, f, N, rows, args.reps)
