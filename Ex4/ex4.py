import csv
import os
import numpy as np
import matplotlib.pyplot as plt

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(FIG_DIR, "..", "latex.mplstyle"))

if __name__ == "__main__":
    ex3_csv = os.path.join(FIG_DIR, "..", "Ex3", "ex3_results.csv")
    csv_path = os.path.join(FIG_DIR, "ex4_results.csv")

    # ---------- compute from Ex3's residual history and save ----------
    hist = np.genfromtxt(ex3_csv, delimiter=",", names=True)
    rows = []
    for N in np.unique(hist["N"]):
        d = hist[hist["N"] == N]
        res = d["rel_residual"]
        ratios = res[-5:] / res[-6:-1]  # ||r_k|| / ||r_{k-1}|| of the last five iterations
        rows.append([int(N), int(d["n"][0]), *ratios, ratios.mean(), ratios[-1]])

    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "n", "ratio_Km4", "ratio_Km3", "ratio_Km2", "ratio_Km1", "ratio_K",
                    "rho_mean", "rho_last"])
        w.writerows(rows)

    # ---------- read and plot ----------
    data = np.genfromtxt(csv_path, delimiter=",", names=True)

    plt.figure()
    plt.loglog(data["n"], data["rho_mean"], "o-")
    plt.xlabel("n")
    plt.ylabel(r"$\rho$")
    plt.title(r"Asymptotic convergence factor: $\rho$ vs $n$")
    plt.grid(True, which="both", alpha=0.4)
    plt.savefig(os.path.join(FIG_DIR, "q4_asymptotic_factor.pdf"), bbox_inches="tight")
    plt.close()