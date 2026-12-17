# Probe the W3_R2 state: per-particle U, |u|^2 (whitened distance from reference), duplicates, and which coordinates separate the stuck cluster.
import json, numpy as np, sys
F = "/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/final/"
r = sys.argv[1] if len(sys.argv) > 1 else "W3_R2"
z = np.load(F + f"SMC_{r}/smc_state.npz")
u, U, x = z["u"], z["U"], z["x"]
print("state b", float(z["b"]), "stage", int(z["stage"]), "N", u.shape[0], "n", u.shape[1], "h", float(z["h"]))
r2 = (u ** 2).sum(1)
key = np.round(U, 6)
vals, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
order = np.argsort(-cnt)
print("largest U groups (U, count, mean |u|^2):", [(float(vals[k]), int(cnt[k]), round(float(r2[inv == k].mean()), 1)) for k in order[:5]])
print("U quantiles", np.percentile(U, [5, 25, 50, 75, 95]).round(2), "|u|^2 quantiles", np.percentile(r2, [5, 50, 95]).round(1))
big = order[0]; S = inv == big; O = ~S
print("stuck cluster size", int(S.sum()), "identical x rows:", int(np.unique(np.round(x[S], 10), axis=0).shape[0]))
if O.sum() > 3:
    mu, sd = x[O].mean(0), x[O].std(0) + 1e-12
    zsc = (x[S][0] - mu) / sd
    top = np.argsort(-np.abs(zsc))[:15]
    print("coords where the stuck point is most extreme vs the other particles (index, x_stuck, mean_other, sd_other, z):")
    for j in top:
        print(" ", int(j), round(float(x[S][0][j]), 4), round(float(mu[j]), 4), round(float(sd[j]), 4), round(float(zsc[j]), 1))
    uz = u[S][0]; print("stuck |u|^2", round(float((uz ** 2).sum()), 1), "max |u_j|", round(float(np.abs(uz).max()), 2), "at", int(np.abs(uz).argmax()))
rows = [json.loads(l) for l in open(F + f"SMC_{r}/smc_trace.jsonl") if '"smc_stage"' in l]
for d in rows[-6:]:
    print("stage", d["n_stage"], "wall_nonfinite", d.get("wall_nonfinite"), "wall_bigdH", d.get("wall_bigdH"), "extra_sweeps", d.get("extra_sweeps"), "sweeps", d.get("sweeps"), "rewhiten", str(d.get("rewhiten"))[:160])
