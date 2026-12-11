import csv
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script: the CSV is saved here

if __name__ == "__main__":
    ex3_csv = os.path.join(HERE, "..", "Ex3", "ex3_results.csv")
    csv_path = os.path.join(HERE, "ex4_results.csv")

    # residual reduction factors of the last five iterations, from Ex3's residual histories
    hist = np.genfromtxt(ex3_csv, delimiter=",", names=True)
    rows = []
    for N in np.unique(hist["N"]):
        d = hist[hist["N"] == N]
        res = d["rel_residual"]
        ratios = res[-5:] / res[-6:-1]  # ||r^k|| / ||r^{k-1}|| for k = K-4, ..., K
        rows.append([int(N), int(d["n"][0]), *ratios, ratios[-1]])  # rho = ratio in the last iteration

    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "n", "ratio_Km4", "ratio_Km3", "ratio_Km2", "ratio_Km1", "ratio_K", "rho_last"])
        w.writerows(rows)