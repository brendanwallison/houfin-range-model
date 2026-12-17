# Track when the stuck point (U = 325.05 in W3_R2's stage-27 state) first appears in the per-stage snapshots, how many copies, and the
# path of its ancestor line; also report each stage's max |u|^2 and the U of the farthest particle.
import numpy as np, glob, os
F = "/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/final/SMC_W3_R2/states/"
z27 = np.load(F + "stage_27.npz"); x27 = z27["x"]; U27 = z27["U"]
k = np.argmax(np.isclose(U27, 325.049958, atol=1e-4)); xs = x27[k]
for f in sorted(glob.glob(F + "stage_*.npz")):
    z = np.load(f); x, U, u = z["x"], z["U"], z["u"]
    d = np.abs(x - xs[None]).max(1); same = d < 1e-9
    r2 = (u ** 2).sum(1); i = int(np.argmax(r2))
    near = int(np.argmin(d))
    print(os.path.basename(f), "b %.4f" % float(z["b"]), "copies", int(same.sum()), "nearest dmax %.3g U %.2f |u|2 %.1f" % (d[near], U[near], r2[near]),
          "| max |u|2 %.1f (U %.2f)" % (r2[i], U[i]), "median |u|2 %.1f" % np.median(r2), "U med %.2f" % np.median(U))
