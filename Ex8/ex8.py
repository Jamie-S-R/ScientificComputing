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
p in {2, 4, 8, 16, 32}: each p divides N -> strips align with the grid (p = 1 would just be a direct solve)
ell in {0, 1, 2, 4, 8}: m = N/p >= 16 columns per strip, so ell <= m/2 everywhere
    -> overlap never reaches past the neighbouring strip, every combination is meaningful

timing: time.perf_counter for every method (same routine as in Ex. 3, 6 and 7; Ex. 5 reuses the Ex. 3 times)
    setup time = index sets + A_i + splu factorizations (measured inside AdditiveSchwarz, Ex. 7)
    PCG time   = only the iterations until (3) holds, setup excluded
    every time = minimum over --reps runs (default 3) -> less noise from the OS / other processes

Run (from the project root): python3 Ex8/ex8.py              (N = 512, ~10 min)
                             python3 Ex8/ex8.py --N 256      (quick check, ~1 min)
Needs: numpy, scipy, matplotlib; Ex1/ex1.py (assembly), Ex6/ex6.py (SSOR preconditioner), Ex7/ex7.py (AS + PCG), latex.mplstyle in the project root
Output (in Ex8/): ex8_table.csv, ex8_table.tex, ex8d_comparison.csv, ex8d_histories.npz,
        as_iterations_overlap.pdf, as_iterations_p.pdf, as_total_time.pdf, as_convergence.pdf (report figures)
Redraw only the figures from the saved table (about 15 s): python3 Ex8/ex8.py --plots-only
"""

import argparse
import csv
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
sys.path += [str(ROOT / "Ex1"), str(ROOT / "Ex6"), str(ROOT / "Ex7")]  # make ex1.py, ex6.py and ex7.py importable (every exercise has its own folder)
from ex1 import assemble
from ex6 import ssor_preconditioner                            # same SSOR preconditioner code as in Ex. 6 (SuperLU triangular solves), so SSOR-PCG here is exactly the method of Ex. 6
from ex7 import AdditiveSchwarz, pcg

STYLE = ROOT / "latex.mplstyle"                                 # same plot style as the other exercises
if STYLE.exists():
    plt.style.use(str(STYLE))

P_LIST = [2, 4, 8, 16, 32]
ELL_LIST = [0, 1, 2, 4, 8]
OMEGA = 1.5                                                     # SSOR relaxation parameter, same as in Ex. 3-6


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
    three single plots in the style of Ex. 6 (latex.mplstyle, default colours, 4.0 x 2.6 in, no titles):
        as_iterations_overlap.pdf   iterations vs ell, one line per p             -> (a)
        as_iterations_p.pdf         iterations vs p (log-log), one line per ell     -> (b), with O(sqrt p) reference
        as_total_time.pdf           setup + PCG time vs ell, one line per p         -> (c)
    """
    marks = ["o-", "s-", "^-", "D-", "v-"]                      # second encoding next to colour (b/w print)

    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for k, p in enumerate(P_LIST):
        sel = [r for r in rows if r["p"] == p]
        ax.plot([r["ell"] for r in sel], [r["it"] for r in sel], marks[k], ms=4, label=rf"$p={p}$")
    ax.set_xticks(ELL_LIST)
    ax.set_xlabel(r"overlap $\ell$")
    ax.set_ylabel(r"$K$", rotation=0, ha="right", va="center")
    ax.legend(fontsize=10)
    fig.savefig("as_iterations_overlap.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    ps = np.array(P_LIST, dtype=float)
    for k, ell in enumerate(ELL_LIST):
        sel = [r for r in rows if r["ell"] == ell]
        ax.loglog([r["p"] for r in sel], [r["it"] for r in sel], marks[k], ms=4, label=rf"$\ell={ell}$")
    K_ref = [r["it"] for r in rows if r["ell"] == ELL_LIST[-1] and r["p"] == P_LIST[-1]][0]
    ax.loglog(ps, K_ref * np.sqrt(ps / ps[-1]), "k--", lw=1, label=r"$\mathcal{O}(\sqrt{p})$")
    ax.set_xticks(P_LIST, [str(p) for p in P_LIST])
    yt = [20, 50, 100, 200, 500]
    ax.set_yticks(yt, [str(t) for t in yt])
    ax.minorticks_off()
    ax.set_xlabel(r"number of subdomains $p$")
    ax.set_ylabel(r"$K$", rotation=0, ha="right", va="center")
    ax.set_ylim(20, 600)                                        # room for the legend above the lines
    ax.legend(fontsize=10, ncol=2, loc="upper left", columnspacing=1.0, handlelength=1.6)
    fig.savefig("as_iterations_p.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for k, p in enumerate(P_LIST):
        sel = [r for r in rows if r["p"] == p]
        ax.plot([r["ell"] for r in sel], [r["t_setup"] + r["t_pcg"] for r in sel], marks[k], ms=4, label=rf"$p={p}$")
    ax.set_xticks(ELL_LIST)
    ax.set_xlabel(r"overlap $\ell$")
    ax.set_ylabel("time [s]")
    ax.legend(fontsize=10)
    fig.savefig("as_total_time.pdf")
    plt.close(fig)


def load_table():
    """
    reads ex8_table.csv back (for --plots-only: redraw the figures without redoing the 10 min sweep)
    """
    rows = []
    with open("ex8_table.csv") as fh:
        next(fh)
        for line in fh:
            _, p, ell, delta, n_loc, it, ts, tp, tt, _ = line.strip().split(",")
            rows.append(dict(p=int(p), ell=int(ell), delta=float(delta), n_loc=int(n_loc), it=int(it),
                             t_setup=float(ts), t_pcg=float(tp), t_total=float(tt)))
    return rows


def plot_convergence(res, N):
    """
    (d) relative residual (3) vs k for all methods, same style as cg_convergence.pdf in Ex. 6
    4.0 x 2.6 in like the other Ex. 8 panels, so it fits next to the comparison table in the report
    legend: AS-PCG (p, ell), the iteration counts are in the table
    """
    k_max = max(len(r["hist"]) - 1 for r in res)
    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for r in res:
        (line,) = ax.semilogy(r["hist"], label=r["label"])
        ax.plot(len(r["hist"]) - 1, r["hist"][-1], "o", color=line.get_color())  # converged iterate
    ax.axhline(1e-10, color="k", ls=":", lw=1)                  # tolerance of (3)
    ax.set_xlim(-0.02 * k_max, 1.02 * k_max)
    ax.set_ylim(1e-10 / 5, 2.0)
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"$\dfrac{\|\mathbf{r}^k\|_2}{\|\mathbf{f}^h\|_2}$", rotation=0, ha="right", va="center")
    ax.legend(fontsize=10, loc="lower left", bbox_to_anchor=(0.2, 0.07))  # empty region below the CG curve, above the tolerance line
    fig.savefig("as_convergence.pdf")
    plt.close(fig)


# 8(d): CG vs SSOR-PCG vs AS-PCG on the same mesh

def compare(A, f, N, rows, reps):
    """
    general idea: same system, same stopping test (3), same timer, only the preconditioner changes
    AS configurations: the fastest one from the sweep (setup + PCG) and p = 8, ell = 4 as a middle case
    setup = preconditioner construction (SSOR: L = D - omega E and its SuperLU object, the backward sweep reuses L^T;
    AS: index sets, A_i, splu), CG has none
    """
    res = []

    t, (u, it, hist) = best_of(lambda: pcg(A, f), reps)         # plain CG, M = None
    res.append(dict(name="CG", label="CG", it=it, t_setup=0.0, t_pcg=t, hist=hist))

    t_setup, M = best_of(lambda: ssor_preconditioner(A, OMEGA), reps)# SSOR setup: L = D - omega E and its SuperLU object, built once
    t, (u, it, hist) = best_of(lambda: pcg(A, f, M), reps)
    res.append(dict(name=f"SSOR-PCG (omega = {OMEGA})", label="SSOR-PCG",
                    it=it, t_setup=t_setup, t_pcg=t, hist=hist))

    best = min(rows, key=lambda r: r["t_total"])                # fastest AS configuration of the sweep
    cases = [(best["p"], best["ell"])]
    if (8, 4) != cases[0] and N // 8 >= 4:
        cases.append((8, 4))
    for p, ell in cases:
        r = run_as(A, f, N, p, ell, reps)
        res.append(dict(name=f"AS-PCG (p = {p}, ell = {ell})", label=rf"AS-PCG $({p},{ell})$",
                        it=r["it"], t_setup=r["t_setup"], t_pcg=r["t_pcg"], hist=r["hist"]))

    with open("ex8d_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)                                      # csv module, not plain writes: the AS names contain a comma ("p = 4, ell = 8")
        w.writerow(["N", "method", "iterations", "setup_s", "pcg_s", "total_s", "pcg_per_it_ms"])
        for r in res:                                           #   and get quoted, otherwise those rows would have one column too many
            w.writerow([N, r["name"], r["it"], f"{r['t_setup']:.4f}", f"{r['t_pcg']:.4f}",
                        f"{r['t_setup'] + r['t_pcg']:.4f}", f"{1e3 * r['t_pcg'] / r['it']:.3f}"])

    print(f"\n(d) N = {N}, n = {(N + 1) ** 2}")
    print(f"  {'method':<28} {'it':>5} {'setup [s]':>10} {'PCG [s]':>9} {'per it [ms]':>12}")
    for r in res:
        print(f"  {r['name']:<28} {r['it']:>5} {r['t_setup']:>10.3f} {r['t_pcg']:>9.3f} "
              f"{1e3 * r['t_pcg'] / r['it']:>12.3f}")

    np.savez("ex8d_histories.npz", **{r["name"]: r["hist"] for r in res})  # residual histories, for --plots-only
    plot_convergence(res, N)


def histories_for_plot(A, f, N, rows):
    """
    residual histories for the (d) plot without timing (iterations are deterministic, reps = 1)
    uses ex8d_histories.npz if a full run saved it, otherwise recomputes the four runs once
    """
    best = min(rows, key=lambda r: r["t_total"])
    cases = [(best["p"], best["ell"])] + ([(8, 4)] if (best["p"], best["ell"]) != (8, 4) else [])
    specs = [("CG", "CG", None), (f"SSOR-PCG (omega = {OMEGA})", "SSOR-PCG", "ssor")]
    specs += [(f"AS-PCG (p = {p}, ell = {ell})", rf"AS-PCG $({p},{ell})$", (p, ell)) for p, ell in cases]
    saved = dict(np.load("ex8d_histories.npz")) if os.path.exists("ex8d_histories.npz") else {}
    res = []
    for name, label, kind in specs:
        if name in saved:
            hist = saved[name]
        elif kind is None:
            hist = pcg(A, f)[2]
        elif kind == "ssor":
            hist = pcg(A, f, ssor_preconditioner(A, OMEGA))[2]
        else:
            hist = pcg(A, f, AdditiveSchwarz(A, N, *kind).apply)[2]
        res.append(dict(name=name, label=label, it=len(hist) - 1, hist=np.asarray(hist)))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=512)               # fine mesh, must be divisible by every p in P_LIST
    ap.add_argument("--reps", type=int, default=3)              # timing repetitions
    ap.add_argument("--plots-only", action="store_true")       # redraw the figures from ex8_table.csv (no timing sweep)
    args = ap.parse_args()
    N = args.N
    os.chdir(Path(__file__).resolve().parent)                   # outputs land in Ex8/, like the pdfs in Ex6/
    if any(N % p for p in P_LIST):
        raise ValueError(f"N = {N} must be divisible by all p in {P_LIST}")

    A, f, _ = assemble(N)                                       # assembly once, not part of any timing
    if args.plots_only:
        rows = load_table()
        plot_sweep(rows, N)
        plot_convergence(histories_for_plot(A, f, N, rows), N)
        raise SystemExit
    print(f"Ex. 8: N = {N}, h = 1/{N}, n = {A.shape[0]}, timing: time.perf_counter, best of {args.reps}")
    rows = sweep(A, f, N, args.reps)
    save_table(rows, N)
    plot_sweep(rows, N)
    compare(A, f, N, rows, args.reps)
