"""vi_compare.py (12-03): score VI approximations against the W3_R1 SMC particles (pre-registration: SANDBOX_INVASION_SHAPE_2026-11.md
'VI (pre-registered 2026-12-03 ...)'). Local CPU; pure numpy.

python vi_compare.py --root /mnt/e/Datasets/houfin/grid54/sandbox/VI [--tags laplace_s1,mf_s1,...] [--out VI_METRICS.json]
Inputs: ROOT/ref/W3_R1_smc_final.npz, ROOT/ref/W3_R1_smc_mass.npz, ROOT/runs/<tag>/{draws.npz,result.json,trace.jsonl,labels.json}.
Pathfinder runs yield two variants: <tag>:mix (pooled path draws) and <tag>:psis (PSIS-resampled).
Metrics per variant:
  k_hat, ELBO_abs, KL gap = SMC logZ_abs - ELBO_abs;
  per x-coordinate (432): median bias in SMC-sd units, 90 % width ratio, coverage of SMC particles by the VI 90 % / 50 % interval;
  along the SMC's principal directions in u (top 10 of the particle covariance): VI / SMC variance ratio;
  sliced W2 and MMD^2 in u (and in SMC-standardised u): VI 64-draw subsets vs SMC random halves (20 repeats), floors = SMC random
  64/64 halves and the ancestral-line split.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vi_lib


def lineage_split(anc):
    lines, cnt = np.unique(anc, return_counts=True)
    order = np.argsort(-cnt); best = None
    n = len(lines)
    for mask in range(1, 2 ** n - 1):                                                  # 12 lines: 4,094 subsets
        s = sum(cnt[i] for i in range(n) if mask >> i & 1)
        if best is None or abs(s - len(anc) / 2) < abs(best[1] - len(anc) / 2):
            best = (mask, s)
    A = [lines[i] for i in range(n) if best[0] >> i & 1]
    return np.isin(anc, A)


def dists(A, B, bw, rng):
    return vi_lib.sliced_w2(A, B, 500, rng), vi_lib.mmd2(A, B, bw)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', default='/mnt/e/Datasets/houfin/grid54/sandbox/VI')
    p.add_argument('--tags', default=''); p.add_argument('--out', default='')
    p.add_argument('--reps', type=int, default=20)
    a = p.parse_args(); R = Path(a.root)
    z = np.load(R / 'ref' / 'W3_R1_smc_final.npz'); m = np.load(R / 'ref' / 'W3_R1_smc_mass.npz')
    X = np.asarray(z['x'], np.float64); anc = np.asarray(z['anc'])
    ev, V, cal = m['eig_ev'], m['eig_V'], m['cal_s']
    Lw = V / np.sqrt(np.maximum(np.abs(ev), 1.0))[None, :] * cal[None, :]; xc = m['x0']
    toU = lambda XX: np.linalg.solve(Lw, (XX - xc[None]).T).T
    Us = toU(X); sd_u = Us.std(0, ddof=1)
    q = lambda A, p_: np.quantile(A, p_, axis=0)
    smc_med, smc_sd = np.median(X, 0), X.std(0, ddof=1)
    smc_w90 = q(X, .95) - q(X, .05)
    # principal directions of the SMC particles in u
    Cs = np.cov(Us.T); evs, Vs = np.linalg.eigh(Cs); Vs = Vs[:, ::-1][:, :10]; evs = evs[::-1][:10]
    bw = vi_lib.median_bw(Us); bw_s = vi_lib.median_bw(Us / sd_u)
    rng = np.random.default_rng(20261203)
    # ---------------- floors
    fl = dict(random=[], lineage=None)
    for r in range(a.reps):
        perm = rng.permutation(len(Us)); A_, B_ = perm[:64], perm[64:]
        fl['random'].append(dists(Us[A_], Us[B_], bw, rng) + dists(Us[A_] / sd_u, Us[B_] / sd_u, bw_s, rng))
    msk = lineage_split(anc)
    fl['lineage'] = list(dists(Us[msk], Us[~msk], bw, rng) + dists(Us[msk] / sd_u, Us[~msk] / sd_u, bw_s, rng))
    fl['lineage_sizes'] = [int(msk.sum()), int((~msk).sum())]
    frand = np.mean(fl['random'], 0); fsd = np.std(fl['random'], 0)
    out = dict(smc=dict(n=len(X), n_lines=int(np.unique(anc).size), logZ_abs=float(z['logZ_abs']), bw_u=bw, bw_std=bw_s,
                        u_sd_quantiles=[float(v) for v in np.percentile(sd_u, [0, 50, 90, 99, 100])], top_var_u=[float(v) for v in evs]),
               floor=dict(random_mean=dict(zip(['sw_u', 'mmd_u', 'sw_std', 'mmd_std'], [float(v) for v in frand])),
                          random_sd=dict(zip(['sw_u', 'mmd_u', 'sw_std', 'mmd_std'], [float(v) for v in np.std(fl['random'], 0)])),
                          lineage=dict(zip(['sw_u', 'mmd_u', 'sw_std', 'mmd_std'], [float(v) for v in fl['lineage']])), lineage_sizes=fl['lineage_sizes']),
               methods={})
    labels = None
    tags = [t for t in a.tags.split(',') if t] or sorted(d.name for d in (R / 'runs').iterdir() if (d / 'draws.npz').exists())
    for tag in tags:
        d = R / 'runs' / tag
        if labels is None and (d / 'labels.json').exists():
            labels = json.load(open(d / 'labels.json'))['labels']
        D = dict(np.load(d / 'draws.npz')); res = json.load(open(d / 'result.json')) if (d / 'result.json').exists() else {}
        variants = [(tag, np.arange(len(D['x'])))]
        if 'psis_idx' in D:
            variants = [(tag + ':mix', np.arange(len(D['x']))), (tag + ':psis', np.asarray(D['psis_idx']))]
        for vt, idx in variants:
            fin = np.isfinite(D['U_abs'][idx]); XV = D['x'][idx][fin]; UV = D['u'][idx][fin]
            med = np.median(XV, 0); lo90, hi90 = q(XV, .05), q(XV, .95); lo50, hi50 = q(XV, .25), q(XV, .75)
            bias = (med - smc_med) / smc_sd; wr = (hi90 - lo90) / smc_w90
            cov90 = ((X >= lo90) & (X <= hi90)).mean(0); cov50 = ((X >= lo50) & (X <= hi50)).mean(0)
            Uc = UV - UV.mean(0); varr = np.array([np.var(Uc @ Vs[:, k]) / evs[k] for k in range(Vs.shape[1])])
            ds = []
            for r in range(a.reps):
                iv = rng.choice(len(UV), 64, replace=len(UV) < 64); ih = rng.permutation(len(Us))[:64]
                ds.append(dists(UV[iv], Us[ih], bw, rng) + dists(UV[iv] / sd_u, Us[ih] / sd_u, bw_s, rng))
            dm = np.mean(ds, 0)
            worst = np.argsort(-np.abs(bias))[:8]
            mm = dict(k_hat=float(D['k_hat']), k_hat_own=float(D['k_hat_own']) if 'k_hat_own' in D else None, elbo_abs=float(D['elbo_abs']),
                      kl_gap=float(z['logZ_abs']) - float(D['elbo_abs']), n_draws=int(len(XV)), n_unique=int(len(np.unique(idx[fin]))),
                      n_nonfinite=int((~fin).sum()),
                      bias_sd_abs_median=float(np.median(np.abs(bias))), bias_sd_abs_q90=float(np.quantile(np.abs(bias), .9)),
                      share_bias_gt_05=float((np.abs(bias) > .5).mean()),
                      width90_ratio_median=float(np.median(wr)), width90_ratio_q10_q90=[float(np.quantile(wr, .1)), float(np.quantile(wr, .9))],
                      cov90_median=float(np.median(cov90)), share_cov90_lt_075=float((cov90 < .75).mean()), cov50_median=float(np.median(cov50)),
                      pc_var_ratio_top10=[round(float(v), 3) for v in varr],
                      sw_u=float(dm[0]), mmd_u=float(dm[1]), sw_std=float(dm[2]), mmd_std=float(dm[3]),
                      sw_u_over_floor=float(dm[0] / frand[0]), mmd_u_z=float((dm[1] - frand[1]) / max(fsd[1], 1e-12)), mmd_std_z=float((dm[3] - frand[3]) / max(fsd[3], 1e-12)),
                      sw_std_over_floor=float(dm[2] / frand[2]), sw_u_over_lineage=float(dm[0] / fl['lineage'][0]),
                      sw_std_over_lineage=float(dm[2] / fl['lineage'][2]),
                      worst_bias=[(labels[j] if labels else int(j), round(float(bias[j]), 2), round(float(wr[j]), 2)) for j in worst],
                      fit=dict((k, res.get(k)) for k in ('n_grad_fit', 'n_val', 'sec_total', 'sec_grad', 'sec_val', 'lr', 'nonfin', 'budget')))
            out['methods'][vt] = mm
            print(vt, json.dumps({k: mm[k] for k in ('k_hat', 'kl_gap', 'bias_sd_abs_median', 'width90_ratio_median', 'cov90_median',
                                                    'sw_u_over_floor', 'sw_std_over_floor')}), flush=True)
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
    return out


if __name__ == '__main__':
    main()
