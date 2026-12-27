"""laplace_fit_smc_pws11.py (12-14) = laplace_fit_smc_pws10.py + a checkpoint after every move sweep inside a tempering stage (user 12-14).
pws10 wrote smc_state.npz only at stage ends, so a job that ended mid-stage lost the whole stage (~4 h on 3 GPUs; island 1 stage 14).
pws11 (SMC_CKPT_SWEEP=1, default ON; 0 = pws10 exactly) also writes smc_state.npz after each sweep of a b < 1 stage, with the stage's
progress under mid_* keys (post-resample bookkeeping, metric, sd, counters, sweeps done). A resume that finds mid_* keys skips the
reweight / resample already done and continues with the next sweep. Every draw is keyed (seed, stage, sweep, particle), so the
resumed run reproduces the uninterrupted one. The time budget (--hmc_hours) is now also checked after each sweep: once it is spent
and the stage needs more sweeps, the run stops at that sweep (row smc_time_limit_mid), so a leg loses at most the sweep in progress.
Test hook SMC_STOP_AFTER_SWEEP=STAGE:SWEEP stops right after that sweep's checkpoint (STAGE = completed stages before it, 0-based).
The stage-end save writes no mid_* keys, so stage-boundary checkpoints are pws10's.

laplace_fit_smc_pws10.py (11-29) = laplace_fit_smc_pws8.py + SMC_COV_DEDUP (default off = pws8 exactly).
SMC_COV_DEDUP=1: the Ledoit-Wolf particle covariance that sets the HMC metric (SMC_REWHITEN=1) is computed from DISTINCT particles
only (first copy of each identical row, its own weight), so resampled copies cannot collapse the metric (W3_R2 11-29: 79 copies of one
frozen point drove cond 29 -> 42,000 and the step size .03 -> .003). This changes only the between-stage adaptation, not the target
or any move's acceptance rule. Logged as rewhiten.n_rows. Everything else, including SMC_DR / SMC_DR_K / SMC_DR_LMAX, is pws8's.
"""
"""(pws6 11-26: pws5 + optional preconditioning of known stiff x-coordinates in the HMC kinetic metric; pws5 11-25: pws4 +
multi-GPU particle parallelism; pws4 11-24: five switched cliff-crossing changes; pws3 11-23: fixed whitening map + resume guard)
Laplace-initialised adaptive tempered SMC on the laplace_fit_diag HMC target. Usage as pws4:
python laplace_fit_smc_pws6.py <laplace_fit_diag.py args, incl. --hmc --init MODE --out DIR --seed S --hmc_hours H>.

PRECONDITIONING (pws6; default OFF = pws5 bit for bit, same trajectories, same log rows)
  SMC_PRECOND_GROUPS  comma-separated x-coordinate name prefixes, each optionally ':scale' (e.g. "w_scale_raw,lk_:0.3").
                      Names are the element labels '<site>[j]' (model sites, ravel order) and the tail blocks (bbl_report[j], ...),
                      as hmc/diag_nonfinite_w1.py labels them. Empty (default) = no preconditioning.
  SMC_PRECOND_SCALE   default factor s (< 1) for groups without ':scale' (default 0.5). A coordinate in several groups takes the
                      smallest factor.
  Construction (whitened-subspace contraction): with x = xc + Lw u, the u-directions that move a listed coordinate x_j are
  spanned by the row Lw[j, :]. Q = orthonormal basis of the span of the listed rows; D = I - (1 - s) Q Q^T (symmetric; with
  several factors, nested orthogonal subspaces, smallest factor first). The kinetic metric in u-space becomes M^-1 = D Sigma D
  (Sigma = the rewhitening covariance, or diag(minv)). Then every listed coordinate's velocity is exactly s times pws5's for the
  same momentum noise, u-directions that leave the listed coordinates fixed keep pws5's metric, and since D has eigenvalues in
  [s, 1] no leapfrog frequency can rise. Momentum draws p = (D C)^-T z (C = chol Sigma; the SAME standard-normal z and draw order
  as pws5), kinetic energy .5 p^T M^-1 p (H0, H1, the DR energies and therefore the acceptance and the step adaptation all use
  it), position update q + h M^-1 p. The target is untouched; any fixed SPD metric leaves pi_b invariant, so switching it on
  mid-run is a legal kernel change. D is built once per process (rank 0) and travels in the move context, like Sigma.
  A prefix that matches no coordinate, or unverifiable labels, REFUSE.
  Log: one 'smc_precond' row per process start, and a 'precond' entry in every smc_stage / smc_final_partial row (only when on).

Every pws4 switch is kept with the same meaning (SMC_REF_MODE, SMC_REWHITEN, SMC_DR, SMC_JUMP_TARGET, SMC_POCKETS, ...; see
laplace_fit_smc_pws4.py and smc/pws4/README.md).

PARALLELISM (pws5)
  W ranks = the coordinator (rank 0, this process, its own GPU) + W-1 worker processes (one GPU each). Each rank loads the
  model once (a worker re-runs this file with the same laplace_fit_diag arguments, --out suffixed _w<rank>, and runs
  worker_entry instead of run_smc) and keeps its own jitted potential / value_and_grad / pocket forward.
  - Rank 0 does everything that is not per particle: reference mode (L-BFGS), the Hessian (434 HVPs), eigendecomposition,
    calibration, tempering / ESS bisection, resampling, rewhitening (Ledoit-Wolf), step adaptation, the jump / frozen sweep
    rule, checkpointing, logging.
  - Per-particle work is split statically, particle i on rank i % W: initial potentials, every HMC / RW move of every sweep,
    and the pocket forward passes. Ranks synchronise after every sweep, so step adaptation and the sweep rule see all
    particles' acceptance, exactly as in pws4.
  Env: SMC_W (number of ranks; default 1 + number of ids in SMC_WORKER_GPUS), SMC_WORKER_GPUS ("1,2": the GPU id each worker
  pins via CUDA_VISIBLE_DEVICES; the coordinator keeps the CUDA_VISIBLE_DEVICES it was started with, which must be ONE GPU),
  SMC_WORKER_START_TIMEOUT (s, 5400), SMC_WORKER_TIMEOUT (s per batch, 7200), SMC_WORKER_TOL (abs tolerance on the worker's
  U(x_ref) vs the coordinator's, 1e-6; larger = REFUSE: the ranks would not be sampling the same target).
  Worker logs: SMC_DIR/worker_<rank>.log. SMC_WORKER_CMD (JSON argv list) overrides the worker command (tests only).

RNG (the one intended difference to pws4): pws4 drew everything from ONE stream (np.random.default_rng(seed), reseeded on
resume). pws5 derives every draw from a key, so results do not depend on W or on which rank moves a particle:
  initial particle i         default_rng([seed, 1, i])                (MIX: component draw, then the normal draws)
  resampling of stage s      default_rng([seed, 2, s]).random()
  move of particle i         default_rng([seed, 3, s, k, i]), k = sweep index within the stage (b < 1), 100000 + kf_done at b = 1
  (s = number of completed stages when the stage starts). Within a move the draw order is pws4's (momentum, jitter, accept
  uniform, DR uniform). Consequences: W = 1 and W = 3 give bit-identical particles (given deterministic per-rank arithmetic);
  a resumed run reproduces the uninterrupted run exactly (a stage restarts from its start-of-stage checkpoint with the same
  keys), so resume with a different W is also identical. pws5 W = 1 is pws4 with this RNG layout; nothing else differs.
ROBUSTNESS: a worker that dies, errors or times out fails the run with a clear SystemExit; all workers are terminated; the
checkpoint (written only at stage ends / final sweeps, atomically) stays intact and the run resumes, with any W.
Workers exit on their own when the coordinator's connection closes (and get SIGKILL via PR_SET_PDEATHSIG on Linux).
SMC_STOP_AFTER_STAGE=n: stop cleanly (smc_stop row) once n stages are complete (tests / budgeting).
SMC_TEST_CRASH="rank:stage:sweep": worker <rank> exits hard at that move batch (tests only). SMC_TEST_IDENTITY_HESS as pws4.
"""
import json, os, sys, time, signal, secrets, subprocess, threading, traceback, atexit
from pathlib import Path
import numpy as np
_ARGV = list(sys.argv[1:])
import laplace_fit_diag as L


# ------------------------------------------------------------------------------------------------ pws4 helpers (unchanged)
def jdiag(jl):
    if not jl: return None
    j = np.array([r[0] for r in jl]); ac = np.array([r[1] for r in jl]); dH = np.array([r[2] for r in jl]); pi = np.array([r[3] for r in jl])
    out = {}
    for lo, hi in ((0, .1), (.1, .3), (.3, 1.01)):
        m = (j >= lo) & (j < hi); out['acc_j%g_%g' % (lo, min(hi, 1))] = [int(m.sum()), round(float(ac[m].mean()), 3) if m.any() else None]
    rj = ~ac; f = np.isfinite(dH) & rj
    out['rejected_dH_q50_90_99'] = [round(float(np.percentile(dH[f], q)), 1) for q in (50, 90, 99)] if f.any() else None
    out['rejected_nonfinite'] = int((rj & ~np.isfinite(dH)).sum())
    sm = set(pi[ac & (j < .2)].tolist()); bg = set(pi[ac & (j >= .2)].tolist())
    out['moved_only_by_short_steps'] = len(sm - bg)
    return out


def leapfrog(q, p, hh, LF, grad_phi, qstep, g=None):
    if g is None:
        g, _ = grad_phi(q)
    p = p - .5 * hh * g
    Uq = np.inf
    for l in range(LF):
        q = qstep(q, p, hh)
        g, Uq = grad_phi(q)
        if not np.isfinite(Uq) or not np.all(np.isfinite(g)):
            return q, p, np.inf, False, g
        if l < LF - 1: p = p - hh * g
    p = p - .5 * hh * g
    return q, p, Uq, True, g


def log1m_alpha(dH0):
    d = min(0.0, dH0)
    if d == 0.0:
        return -np.inf
    return float(np.log(-np.expm1(d)))


def dr_second_stage(q0, p0, g0, H0, H1, hh, LF, K, Lmax, grad_phi, qstep, energy, lu):
    h2 = hh / K; L2 = min(K * LF, Lmax)
    q2, p2, U2, ok2, g2 = leapfrog(q0, p0, h2, L2, grad_phi, qstep, g=g0)
    ng = L2
    if not ok2:
        return dict(acc=False, q=None, U=None, H2=np.inf, ghost=False, nonfinite=True, n_grad=ng, log_a2=-np.inf)
    H2 = energy(q2, U2, p2)
    if not np.isfinite(H2):
        return dict(acc=False, q=None, U=None, H2=np.inf, ghost=False, nonfinite=True, n_grad=ng, log_a2=-np.inf)
    la1 = log1m_alpha(H0 - H1)
    logA = H0 - H2 - la1
    if lu >= min(0.0, logA):
        return dict(acc=False, q=None, U=None, H2=H2, ghost=False, nonfinite=False, n_grad=ng, log_a2=min(0.0, logA))
    qg, pg, Ug, okg, _ = leapfrog(q2, -p2, hh, LF, grad_phi, qstep, g=g2)
    ng += LF
    Hg = energy(qg, Ug, pg) if okg else np.inf
    lg = log1m_alpha(H2 - Hg if np.isfinite(Hg) else -np.inf)
    la2 = min(0.0, logA + lg)
    acc = bool(lu < la2)
    return dict(acc=acc, q=q2 if acc else None, U=U2 if acc else None, H2=H2, ghost=True, nonfinite=False, n_grad=ng, log_a2=la2)


def _cov_rows(X, w):
    """pws9: rows/weights for the metric covariance. SMC_COV_DEDUP=1 -> first copy of each distinct row with its own weight."""
    if os.environ.get('SMC_COV_DEDUP', '0') != '1':
        return X, w
    _, first = np.unique(np.round(np.asarray(X), 12), axis=0, return_index=True); first = np.sort(first)
    return np.asarray(X)[first], np.asarray(w, np.float64)[first]


def lw_shrink(X, w, floor2, lmin):
    w = np.asarray(w, np.float64); w = w / w.sum()
    m = w @ X; D = X - m[None]
    S = (D * w[:, None]).T @ D; S = .5 * (S + S.T)
    T = np.diag(np.maximum(np.diag(S), floor2))
    nd = (D ** 2).sum(1); dSd = np.einsum('ij,jk,ik->i', D, S, D)
    beta2 = float((w ** 2 * (nd ** 2 - 2 * dSd + (S ** 2).sum())).sum())
    delta2 = float(((S - T) ** 2).sum())
    lam = 1.0 if delta2 <= 0 else min(1.0, max(beta2, 0.0) / delta2)
    lam = max(lam, lmin)
    return lam * T + (1 - lam) * S, lam, S, T


class Metric:
    def __init__(self, minv=None, Sigma=None):
        self.minv = minv; self.S = Sigma
        if Sigma is not None:
            self.C = np.linalg.cholesky(Sigma)
            from scipy.linalg import solve_triangular
            self._st = solve_triangular

    def draw_p(self, rng, n):
        if self.S is None:
            return rng.standard_normal(n) / np.sqrt(self.minv)
        return self._st(self.C.T, rng.standard_normal(n), lower=False)

    def qstep(self, q, p, hh):
        if self.S is None:
            return q + hh * self.minv * p
        return q + hh * (self.S @ p)

    def kin(self, p):
        if self.S is None:
            return .5 * float(p @ (self.minv * p))
        return .5 * float(p @ (self.S @ p))


class PrecondMetric:
    """pws6: kinetic metric M^-1 = F F^T with F = D C (C = chol(Sigma), or diag(sqrt(minv)) without rewhitening). Momentum
    p = F^-T z ~ N(0, M) from the same single standard_normal(n) call as Metric.draw_p; velocity M^-1 p = F z = D (C z)."""
    def __init__(self, D, minv=None, Sigma=None):
        C = np.linalg.cholesky(Sigma) if Sigma is not None else np.diag(np.sqrt(np.asarray(minv, np.float64)))
        self.F = np.asarray(D, np.float64) @ C
        S = self.F @ self.F.T; self.S = .5 * (S + S.T); self.minv = None

    def draw_p(self, rng, n):
        return np.linalg.solve(self.F.T, rng.standard_normal(n))

    def qstep(self, q, p, hh):
        return q + hh * (self.S @ p)

    def kin(self, p):
        return .5 * float(p @ (self.S @ p))


def element_labels(coords, parts, a, n):
    """One label per x coordinate (= hmc/diag_nonfinite_w1.py): '<site>[j]' for the model coordinates (ravel_pytree order =
    sorted site names), then the unconstrained tail blocks in laplace_fit_diag.main()'s append order. ok=False if the count
    does not reach n."""
    labs = []
    for k in coords.names:
        m = int(np.asarray(coords.initial[k]).size)
        labs += [k] if m == 1 else [f'{k}[{j}]' for j in range(m)]
    fv = dict(zip(parts.__code__.co_freevars, (c.cell_contents for c in parts.__closure__)))
    if not a.fix_sigma: labs.append('log_sigma')
    if a.route_mean: labs.append('route_mean')
    if fv.get('crate') is not None: labs += ['cbc_rate.log_s', 'cbc_rate.p', 'cbc_rate.log_phi']
    if fv.get('bbl') is not None: labs += [f'bbl_report[{j}]' for j in range(12)]
    if fv.get('ccnt') is not None: labs += [f'cbc_counts[{j}]' for j in range(int(fv['ccnt']['npar']))]
    if fv.get('ywg') is not None: labs += [f'year_wiggle[{j}]' for j in range(int(fv['ywg']['n']))]
    if fv.get('nat') is not None: labs += ['natal.gamma_raw', 'natal.g_adult']
    if fv.get('spc') is not None:
        labs += ['specimens.log_s0', 'specimens.log_s1', 'specimens.logit_beta'] + (['specimens.x3'] if a.specimen_counts else [])
    if getattr(a, 'route_skew', False): labs.append('route_skew')
    if hasattr(parts, '_keep'):   # pws7: labels of the kept coordinates only
        labs = [labs[i] for i in parts._keep] if len(labs) == parts._nfull else labs
    return labs, len(labs) == n


def parse_precond(groups=None, scale=None):
    """[(prefix, factor)] from SMC_PRECOND_GROUPS / SMC_PRECOND_SCALE (or the given strings)."""
    groups = os.environ.get('SMC_PRECOND_GROUPS', '') if groups is None else groups
    s0 = float(os.environ.get('SMC_PRECOND_SCALE', 0.5) if scale is None else scale)
    out = []
    for t in groups.split(','):
        t = t.strip()
        if not t:
            continue
        pre, _, f = t.partition(':')
        f = float(f) if f.strip() else s0
        if not (0.0 < f <= 1.0):
            raise SystemExit(f'REFUSE: SMC_PRECOND factor {f} for "{pre}" must be in (0, 1]')
        out.append((pre.strip(), f))
    return out


def precond_setup(labels, Lw, spec):
    """Symmetric u-space contraction D = I - sum_g (1 - s_g) Q_g Q_g^T, Q_g an orthonormal basis of the u-directions that move
    group g's x-coordinates (span of the rows Lw[j, :], j in g), the Q_g mutually orthogonal (Gram-Schmidt from the smallest
    factor up). Then Lw[j] D = s_g Lw[j] for every listed j (the listed coordinates' velocity is exactly s_g times pws5's for the
    same z) and D = I on every u-direction that leaves all listed coordinates fixed. Eigenvalues of D are in [min s, 1], so
    M^-1 = D Sigma D never raises a leapfrog frequency. (11-26 test: the x-space alternative D = Lw^-1 P Lw, which keeps every
    unlisted coordinate's velocity, broke the whitening of correlated pairs: dH 3.9 -> 14,374 over 3 steps on R1 particle 66.)
    Returns (D, json-able summary); spec empty -> (None, None)."""
    if not spec:
        return None, None
    n = Lw.shape[0]; d = np.ones(n); hits = {}; grp = {}
    for pre, f in spec:
        idx = [j for j, l in enumerate(labels) if l == pre or l.startswith(pre)]
        if not idx:
            raise SystemExit(f'REFUSE: SMC_PRECOND_GROUPS prefix "{pre}" matches no x-coordinate')
        d[idx] = np.minimum(d[idx], f); hits[pre] = len(idx)
    for j in np.flatnonzero(d < 1.0):
        grp.setdefault(float(d[j]), []).append(int(j))
    D = np.eye(n); Qall = np.zeros((n, 0)); ranks = {}
    for f in sorted(grp):                                                             # smallest factor first
        A = Lw[grp[f], :].T                                                           # n x m: u-directions moving these x_j
        A = A - Qall @ (Qall.T @ A)                                                   # orthogonal to earlier groups
        Uq, sv, _ = np.linalg.svd(A, full_matrices=False)
        Q = Uq[:, sv > 1e-10 * max(sv.max(), 1e-300)]
        D -= (1.0 - f) * (Q @ Q.T); Qall = np.hstack([Qall, Q]); ranks[f'{f:g}'] = int(Q.shape[1])
    D = .5 * (D + D.T)
    sel = np.flatnonzero(d < 1.0)
    err = float(np.abs(Lw[sel] @ D - d[sel, None] * Lw[sel]).max() / max(np.abs(Lw[sel]).max(), 1e-300))
    evD = np.linalg.eigvalsh(D)
    info = dict(groups=[f'{p}:{f:g}' for p, f in spec], n_coords=int(sel.size), matches=hits, subspace_rank=ranks,
                coords=[f'{labels[j]}:{d[j]:g}' for j in sel[:40]] + (['...'] if sel.size > 40 else []), map_rel_err=err,
                eig_D=[float(evD[0]), float(evD[-1])])
    if not (err < 1e-6 and evD[0] > 0 and evD[-1] < 1 + 1e-9):
        raise SystemExit(f'REFUSE: SMC_PRECOND check failed (map error {err:.3g}, eig D {evD[0]:.3g}..{evD[-1]:.3g})')
    return D, info


def pocket_setup(parts, path, nc, small, jax, jnp, coords):
    spec = json.load(open(path))
    fv = dict(zip(parts.__code__.co_freevars, (c.cell_contents for c in parts.__closure__)))
    log_density, array_model, arrays = fv['log_density'], fv['array_model'], fv['arrays']
    years = None
    if 'years' in arrays:
        years = np.asarray(arrays['years'])
    else:
        am = getattr(array_model, '__closure__', None)
        if am:
            afv = dict(zip(array_model.__code__.co_freevars, (c.cell_contents for c in am)))
            if isinstance(afv.get('static'), dict) and 'years' in afv['static']:
                years = np.asarray(afv['static']['years'])
    if years is None:
        years = np.asarray(spec['years'])
    yl = [int(round(float(y))) for y in years]
    thr0 = spec.get('threshold')
    cells = []
    for c in spec['cells']:
        r, cc, yr = int(c[0]), int(c[1]), int(c[2]); t = c[3] if len(c) > 3 else thr0
        if yr not in yl:
            raise SystemExit(f'SMC_POCKETS: year {yr} not in the model years {yl[0]}..{yl[-1]}')
        if t is None:
            raise SystemExit('SMC_POCKETS: no threshold for cell %s' % (c,))
        cells.append((r, cc, yl.index(yr), yr, float(t)))
    tI = np.array([c[2] for c in cells]); rI = np.array([c[0] for c in cells]); cI = np.array([c[1] for c in cells])

    def pN(x, bg):
        _, tr = log_density(array_model, (), {'arrays': {**small, **bg}}, coords.constrain(x[:nc]))
        G = tr['Na_grid']['value'] + tr['Nj_grid']['value']
        return G[tI, rI, cI]
    return jax.jit(pN), dict(cells=np.array([[c[0], c[1], c[3]] for c in cells]), thr=np.array([c[4] for c in cells]))


# ------------------------------------------------------------------------------------------------ pws5: shared per-rank pieces
def prng(seed, *key):
    return np.random.default_rng([int(seed)] + [int(k) for k in key])


class PsiFn:
    """Reference potential Psi(u) = -log q(u) and its gradient; picklable spec so every rank has the same function."""
    def __init__(self, spec):
        self.spec = spec; self.kind = spec['kind']; self.S0 = spec['S0']
        if self.kind == 'mix':
            for k in ('cA', 'MA', 'ldA', 'lwA_', 'lwB', 'lgauss'):
                setattr(self, k, spec[k])

    def _mix(self, u):
        v = self.cA + self.MA @ u; S0 = self.S0
        la, lb = self.lwA_ + self.lgauss + self.ldA - .5 * float(v @ v) / S0 ** 2, self.lwB + self.lgauss - .5 * float(u @ u) / S0 ** 2
        m = max(la, lb); lq = m + np.log(np.exp(la - m) + np.exp(lb - m))
        return lq, v, np.exp(la - lq), np.exp(lb - lq)

    def __call__(self, u):
        if self.kind == 'gauss':
            return .5 * float(u @ u) / self.S0 ** 2
        return -self._mix(u)[0]

    def grad(self, u):
        if self.kind == 'gauss':
            return u / self.S0 ** 2
        _, v, ra, rb = self._mix(u); return rb * u / self.S0 ** 2 + ra * (self.MA.T @ v) / self.S0 ** 2


def build_target(a, parts, coords, jax, jnp, need_vg=True):
    """potential_b exactly as pws3/pws4, with the arrays split into closed-over small and argument big ones."""
    FS = bool(a.fix_sigma); OFF = 0 if FS else 1
    fv = dict(zip(parts.__code__.co_freevars, (c.cell_contents for c in parts.__closure__)))
    arrays = fv['arrays']; thr = max(float(a.arg_min_mb), 0.) * 2 ** 20
    bigk = sorted(k for k, v in arrays.items() if getattr(v, 'nbytes', 0) >= thr)
    small = {k: v for k, v in arrays.items() if k not in bigk}; big = {k: jax.device_put(arrays[k]) for k in bigk}
    nc = int(np.asarray(coords.x0).size)
    _tp = [tuple(float(v) for v in t.split(':')) for t in os.environ.get('HMC_TAIL_PRIOR', '').split(',') if t.strip()]
    if hasattr(parts, '_keep'):   # pws7: drop tail priors on fixed slots, re-index the rest into the reduced vector
        _km = {int(f): r for r, f in enumerate(parts._keep)}
        _tp = [(_km[nc + OFF + int(i)] - nc - OFF, mu, sd) for i, mu, sd in _tp if (nc + OFF + int(i)) in _km]

    def potential_b(x, bg):
        xs = x[:nc]; lsg = 0.0 if FS else x[nc]
        _pp = sum(.5 * ((x[nc + OFF + int(i)] - mu) / sd) ** 2 for i, mu, sd in _tp) if _tp else 0.0
        return parts(x, None, {**small, **bg})[0] - coords.log_jacobian(xs) - lsg + _pp
    return dict(potential_b=potential_b, pot=jax.jit(potential_b), small=small, big=big, nc=nc, FS=FS, OFF=OFF)


class Evaluator:
    """Potential (minus U0) and its whitened gradient for particles u: x = xc + Lw u. Same arithmetic as pws4's Ux / vgx."""
    def __init__(self, tg, jax, jnp, xc, Lw, U0, need_vg):
        self.pot, self.big, self.jnp = tg['pot'], tg['big'], jnp
        self.xc, self.Lw, self.LwT, self.U0 = xc, Lw, Lw.T, U0; self.n_grad = 0
        self._vg = jax.jit(jax.value_and_grad(tg['potential_b'])) if need_vg else None

    def Ux(self, u):
        v = float(self.pot(self.jnp.asarray(self.xc + self.Lw @ u), self.big)) - self.U0
        return v if np.isfinite(v) else np.inf

    def vgx(self, u):
        self.n_grad += 1
        v, gx = self._vg(self.jnp.asarray(self.xc + self.Lw @ u), self.big); v = float(v) - self.U0
        return (v if np.isfinite(v) else np.inf), self.LwT @ np.asarray(gx, np.float64)


def metric_from_ctx(ctx):
    if ctx.get('precond_D') is not None:                                              # pws6 (absent when off: pws5 path)
        return PrecondMetric(ctx['precond_D'], Sigma=ctx['Sigma']) if ctx.get('Sigma') is not None else \
            PrecondMetric(ctx['precond_D'], minv=ctx['minv'])
    return Metric(Sigma=ctx['Sigma']) if ctx.get('Sigma') is not None else Metric(minv=ctx['minv'])


def move_batch(items, ctx, ev, psi):
    """Move each (i, u_i, U_i) once under ctx (one sweep). Arithmetic and draw order per particle are pws4's; the generator
    is keyed by (seed, 3, stage, sweep, i). Returns one result dict per particle."""
    out = []; b = ctx['b']; h = ctx['h']; LF = ctx['LF']; n = ctx['n']
    met = metric_from_ctx(ctx) if ctx['MOVE'] == 'hmc' else None
    for i, q0, Ui in items:
        rng = prng(ctx['seed'], 3, ctx['stage'], ctx['sweep_key'], i); ng0 = ev.n_grad
        r = dict(i=i, u=None, U=None, acc=False, acc1=False, jj=1.0, dH=np.inf, nonfin=0, bigdH=0, dr_try=0, dr_acc=0, dr_ghost=0,
                 dr_nonfin=0, dr_la=None, ng=0)
        if ctx['MOVE'] == 'hmc':
            def grad_phi(v):
                Uv_, gU = ev.vgx(v); return (1 - b) * psi.grad(v) + b * gU, Uv_
            energy = lambda q_, U_, p_: (1 - b) * psi(q_) + b * U_ + met.kin(p_)
            q = np.array(q0, copy=True); p = met.draw_p(rng, n)
            JMIN, JFULL = ctx['JMIN'], ctx['JFULL']
            jj = float(np.exp(rng.uniform(np.log(JMIN), 0.0))) if (JMIN < 1.0 and rng.random() >= JFULL) else 1.0; hh = h * jj
            qs, ps = q, p
            g, _ = grad_phi(q); H0 = (1 - b) * psi(q) + b * Ui + met.kin(p); g0 = g
            q, p, Uq, ok, g = leapfrog(q, p, hh, LF, grad_phi, met.qstep, g=g)
            r['jj'] = jj
            if not ok:
                r['nonfin'] = 1
            H1 = np.inf
            if ok:
                H1 = (1 - b) * psi(q) + b * Uq + met.kin(p)
                if not np.isfinite(H1) or H1 - H0 > 1000.:
                    r['bigdH'] = 1
                r['dH'] = float(H1 - H0) if np.isfinite(H1) else np.inf
                if np.isfinite(H1) and np.log(rng.random()) < H0 - H1:
                    r.update(u=q, U=Uq, acc=True, acc1=True)
            if ctx['DR'] and not r['acc1']:
                r2 = dr_second_stage(qs, ps, g0, H0, H1 if np.isfinite(H1) else np.inf, hh, LF, ctx['DRK'], ctx['DRLMAX'], grad_phi,
                                     met.qstep, energy, float(np.log(rng.random())))
                r.update(dr_try=1, dr_ghost=int(r2['ghost']), dr_nonfin=int(r2['nonfinite']), dr_la=r2['log_a2'])
                if r2['acc']:
                    r.update(u=r2['q'], U=r2['U'], acc=True, dr_acc=1)
        else:                                                                         # rw (pws3/pws4 'rw' move)
            up = q0 + h * ctx['sd'] * rng.standard_normal(n); Up = ev.Ux(up)
            la = -((1 - b) * (psi(up) - psi(q0)) + b * (Up - Ui))
            if not np.isfinite(Up):
                r['nonfin'] = 1
            if np.isfinite(Up) and np.log(rng.random()) < la:
                r.update(u=up, U=Up, acc=True, acc1=True)
        r['ng'] = ev.n_grad - ng0
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ pws5: worker pool (rank 0 side)
class WorkerLost(Exception):                                                          # pws8
    def __init__(self, rank, why):
        super().__init__(why); self.rank = rank; self.why = why


def _remote_workers(start=1):
    """pws8: SMC_REMOTE_WORKERS='node:gpu,...' -> {rank: (node, gpu)} for ranks start..; entries naming this host are dropped
    (local GPUs are SMC_WORKER_GPUS, ranks 1..len; remote ranks follow them)."""
    import socket
    me = socket.gethostname().split('.')[0]; out = {}; r = start
    for t in [t.strip() for t in os.environ.get('SMC_REMOTE_WORKERS', '').split(',') if t.strip()]:
        node, gpu = (t.rsplit(':', 1) + ['0'])[:2]
        if node.split('.')[0] == me:
            continue
        out[r] = (node, gpu); r += 1
    return out


class Pool:
    def __init__(self, W, out, a):
        self.W = W; self.out = out; self.procs = {}; self.conns = {}; self.closed = False
        self.t_start = float(os.environ.get('SMC_WORKER_START_TIMEOUT', 5400)); self.t_batch = float(os.environ.get('SMC_WORKER_TIMEOUT', 7200))
        gpus = [g for g in os.environ.get('SMC_WORKER_GPUS', '').split(',') if g.strip()]
        n_remote = len(_remote_workers(len(gpus) + 1))
        if gpus and len(gpus) < W - 1 - n_remote:
            raise SystemExit(f'SMC_W={W} needs {W - 1 - n_remote} local worker GPUs, SMC_WORKER_GPUS has {len(gpus)}')
        from multiprocessing.connection import Listener
        import socket, shlex
        self.key = secrets.token_bytes(16); self.dead = set(); self.log = None; self.speed = {}
        self.remote = _remote_workers(len(gpus) + 1)                                  # pws8: {rank: (node, gpu)} after local GPU ranks
        self.listener = Listener((('0.0.0.0' if self.remote else '127.0.0.1'), 0), authkey=self.key)
        port = self.listener.address[1]
        host = socket.gethostname() if self.remote else '127.0.0.1'
        base = json.loads(os.environ['SMC_WORKER_CMD']) if os.environ.get('SMC_WORKER_CMD') else None
        for r in range(1, W):
            env = dict(os.environ, SMC_WORKER_RANK=str(r), SMC_WORKER_ADDR=f'{host}:{port}', SMC_WORKER_AUTH=self.key.hex())
            if gpus and r not in self.remote:
                env['CUDA_VISIBLE_DEVICES'] = gpus[r - 1]
            cmd = base if base else [sys.executable, os.path.abspath(__file__)] + _worker_argv(_ARGV, r)
            if r in self.remote:                                                      # pws8: ssh launch on the remote node
                node, gpu = self.remote[r]
                # forward the WHOLE environment (DATA_CONFIG, WORK/SCRATCH, OMP_*, module paths ... all shape the model) except
                # node/session-specific and shell-internal entries; values with newlines (exported shell functions) are skipped
                _drop_pre = ('SLURM', 'SSH_', 'BASH_FUNC_', 'XDG_', 'DBUS_', '__LMOD', '_ModuleTable', 'LMOD_SH_DBG')
                _drop_eq = {'PWD', 'OLDPWD', 'SHLVL', 'HOSTNAME', '_', 'TERM', 'CUDA_VISIBLE_DEVICES', 'SMC_WORKER_GPUS', 'SMC_W'}
                keep = {k: v for k, v in env.items() if k.isidentifier() and not k.startswith(_drop_pre) and k not in _drop_eq and chr(10) not in str(v)}
                keep['CUDA_VISIBLE_DEVICES'] = str(gpu)
                inner = 'cd ' + shlex.quote(os.getcwd()) + ' && exec env ' + ' '.join(f'{k}={shlex.quote(str(v))}' for k, v in keep.items()) \
                        + ' ' + ' '.join(shlex.quote(c) for c in cmd)
                # stale workers of an EARLIER launch of this same run (its coordinator was stopped while the worker was mid-batch) would share
                # the GPU and halve this worker's speed: remove them first (match: this run's directory + '_w' worker suffix, not our new one)
                # (this remote shell's own command line contains the new worker's argv, so its PID $$ is excluded)
                _run_dir = str(out); _stale = f"pgrep -u $USER -f 'laplace_fit_smc_pws[89].py.*{_run_dir}/launch_.*_w' | grep -vx $$ | xargs -r kill -TERM; sleep 5; "
                inner = _stale + inner
                cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=4', '-o', 'ConnectTimeout=30', node, inner]
                env = dict(os.environ)
            fh = open(out / f'worker_{r}.log', 'a')
            self.procs[r] = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=os.getcwd())
        self._pending = {}
        self._acc = threading.Thread(target=self._accept_loop, daemon=True); self._acc.start()
        atexit.register(self.close, True)

    def _accept_loop(self):
        while len(self._pending) < self.W - 1:
            try:
                c = self.listener.accept(); msg = c.recv()
                if msg[0] == 'hello':
                    self._pending[int(msg[1])] = c
            except Exception:
                return

    def fail(self, msg):
        self.close(True)
        raise SystemExit('SMC WORKER FAILURE: ' + msg + ' (checkpoint unchanged; resume with any SMC_W)')

    def _check_alive(self, only=None):
        for r, p in self.procs.items():
            if r in self.dead or (only is not None and r != only):
                continue
            rc = p.poll()
            if rc is not None:
                raise WorkerLost(r, f'worker {r} exited with rc {rc} (see {self.out}/worker_{r}.log)')

    def _drop(self, r, why):                                                          # pws8
        self.dead.add(r); c = self.conns.pop(r, None)
        try:
            c is not None and c.close()
        except Exception:
            pass
        p = self.procs.get(r)
        try:
            p is not None and p.poll() is None and p.kill()
        except Exception:
            pass
        msg = dict(stage='smc_worker_fallback', rank=r, reason=why[:400], live_ranks=sorted(self.conns), t=time.strftime('%m-%d %H:%M:%S'))
        print(json.dumps(msg), flush=True)
        if self.log is not None:
            try:
                self.log(msg)
            except Exception:
                pass

    def setup(self, payload, U0, log):
        self.log = log; t0 = time.time()
        while len(self._pending) + len(self.dead) < self.W - 1:
            for r in range(1, self.W):
                if r in self._pending or r in self.dead:
                    continue
                try:
                    self._check_alive(only=r)
                except WorkerLost as e:
                    self._drop(r, f'before connecting: {e.why}')
            if time.time() - t0 > self.t_start:
                for r in range(1, self.W):
                    if r not in self._pending and r not in self.dead:
                        self._drop(r, f'did not connect within {self.t_start:.0f} s')
                break
            time.sleep(1.0)
        self.conns = {r: c for r, c in self._pending.items() if r not in self.dead}
        diffs = {}
        for r in list(self.conns):
            try:
                self.conns[r].send(('setup', payload)); diffs[r] = float(self._recv(r)[2] - U0)
            except WorkerLost as e:
                self._drop(r, f'setup: {e.why}')
            except (OSError, ConnectionError) as e:
                self._drop(r, f'setup send: {type(e).__name__}')
        tol = float(os.environ.get('SMC_WORKER_TOL', 1e-6))
        for r, d in list(diffs.items()):
            if not abs(d) <= tol:
                self._drop(r, f'different U at the reference point: {d} (tol {tol})')
        log(dict(stage='smc_workers', W=self.W, ranks=sorted(self.conns), dead=sorted(self.dead), load_wait_sec=round(time.time() - t0),
                 U_ref_diff=diffs, gpus=os.environ.get('SMC_WORKER_GPUS', ''), remote={str(k): v for k, v in self.remote.items()}))

    def _recv(self, r):
        c = self.conns[r]; t0 = time.time()
        while True:
            try:
                if c.poll(5.0):
                    msg = c.recv(); break
            except (EOFError, OSError, ConnectionError) as e:
                raise WorkerLost(r, f'lost connection: {type(e).__name__}')
            self._check_alive(only=r)
            if time.time() - t0 > self.t_batch:
                raise WorkerLost(r, f'no answer within {self.t_batch:.0f} s')
        if msg[0] == 'error':
            raise WorkerLost(r, f'worker raised: {msg[2][-300:]}')
        return msg

    def _note(self, r, payload, sec):
        """pws8 balance: EMA of particles per second for rank r (move requests only carry enough work to time)."""
        items = payload[1] if (isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], dict)) else payload
        n = len(items) if hasattr(items, '__len__') else 0
        if n >= 4 and sec > 1.0:
            s = n / sec; old = self.speed.get(r)
            self.speed[r] = s if old is None else .5 * old + .5 * s

    def shares(self, n_items):
        """pws8 balance: particle counts per rank proportional to measured speed (live ranks only; >= 2 each so speed stays measured).
        Assignment does not change results (per-particle RNG keys). None until every live rank has a speed."""
        for r in list(self.conns):                                                    # pws10: drop workers that died between requests
            try:
                self._check_alive(only=r)
            except WorkerLost as e:
                self._drop(r, f'before sharing: {e.why}')
        live = [0] + sorted(self.conns)
        if os.environ.get('SMC_BALANCE', '1') != '1' or any(self.speed.get(r) is None for r in live) or n_items < 2 * len(live):
            return None
        tot = sum(self.speed[r] for r in live); cnt = {r: max(2, int(round(n_items * self.speed[r] / tot))) for r in live}
        d = n_items - sum(cnt.values()); cnt[0] += d                                     # rank 0 absorbs rounding
        return cnt

    def map(self, kind, per_rank, local_fn, local_any=None, local_pay=None):
        """per_rank: {rank: payload}. Sends remote payloads, computes rank 0 locally, gathers. Returns {rank: result}.
        pws8: local_any(r) computes rank r's share on rank 0; used for dead ranks and for any rank that fails mid-request."""
        sent = []
        for r, c in list(self.conns.items()):
            try:
                c.send((kind, per_rank[r])); sent.append(r)
            except (OSError, ConnectionError) as e:
                self._drop(r, f'cannot send: {type(e).__name__}')
        _t0 = time.time(); res = {0: local_fn(per_rank[0])}
        if kind == 'move':                                                            # time MOVE batches only (pot / pockets are ~40x cheaper)
            self._note(0, per_rank[0], time.time() - _t0)
        for r in sent:
            try:
                msg = self._recv(r); res[r] = msg[1]
                if len(msg) > 2 and kind == 'move':                                   # pws8 balance: worker-reported compute seconds
                    self._note(r, per_rank[r], float(msg[2]))
            except WorkerLost as e:
                self._drop(r, f'{kind}: {e.why}')
        missing = [r for r in range(1, self.W) if r not in res]
        if missing and local_pay is not None and os.environ.get('SMC_REDIST', '1') == '1':
            res.update(self._redistribute(kind, [per_rank[r] for r in missing], missing, local_pay))
            return res
        for r in missing:
            if local_any is None:
                self.fail(f'rank {r} lost and no local fallback for {kind}')
            res[r] = local_any(r)
        return res

    def map_pull(self, ctx, items, local_items, chunk=2):
        """pws12 (default off, SMC_PULL=1): pull-based MOVE dispatch. items are handed out in chunks of `chunk`; whichever rank
        finishes asks for the next chunk, so no rank waits at the end of a pass for a slower one. Rank 0 computes its chunks in a
        helper thread while this thread serves the workers. Results are unchanged (per-particle RNG keys; move_batch is a per-particle
        loop). A lost worker's in-flight chunk goes back to the queue. Returns (flat results, {rank: n_items})."""
        todo = list(items); out = []; lock = threading.Lock(); done = {0: 0}; err = []
        def take():
            with lock:
                if not todo:
                    return None
                ch = todo[:chunk]; del todo[:chunk]; return ch
        def give_back(ch):
            with lock:
                todo[:0] = ch
        def r0():
            try:
                while True:
                    ch = take()
                    if ch is None:
                        return
                    res = local_items(ch)
                    with lock:
                        out.extend(res); done[0] += len(ch)
            except BaseException as e:
                err.append(e)
        inflight = {}
        for r in list(self.conns):
            ch = take()
            if ch is None:
                break
            try:
                self.conns[r].send(('move', (ctx, ch))); inflight[r] = (ch, time.time()); done.setdefault(r, 0)
            except (OSError, ConnectionError) as e:
                self._drop(r, f'pull send: {type(e).__name__}'); give_back(ch)
        th = threading.Thread(target=r0, daemon=True); th.start()
        while inflight:
            got = False
            for r in list(inflight):
                ch, t0 = inflight[r]; c = self.conns.get(r)
                try:
                    if c is None:
                        raise WorkerLost(r, 'connection gone')
                    try:
                        ready = c.poll(0)
                    except (EOFError, OSError, ConnectionError) as e:
                        raise WorkerLost(r, f'lost connection: {type(e).__name__}')
                    if not ready:
                        self._check_alive(only=r)
                        if time.time() - t0 > self.t_batch:
                            raise WorkerLost(r, f'no answer within {self.t_batch:.0f} s')
                        continue
                    try:
                        msg = c.recv()
                    except (EOFError, OSError, ConnectionError) as e:
                        raise WorkerLost(r, f'lost connection: {type(e).__name__}')
                    if msg[0] == 'error':
                        raise WorkerLost(r, f'worker raised: {msg[2][-300:]}')
                    with lock:
                        out.extend(msg[1]); done[r] = done.get(r, 0) + len(ch)
                    del inflight[r]; got = True
                    if len(msg) > 2:
                        self._note(r, (ctx, ch), float(msg[2]))
                except WorkerLost as e:
                    inflight.pop(r, None); self._drop(r, f'move (pull): {e.why}'); give_back(ch); continue
                nxt = take()
                if nxt is not None:
                    try:
                        c.send(('move', (ctx, nxt))); inflight[r] = (nxt, time.time())
                    except (OSError, ConnectionError) as e:
                        self._drop(r, f'pull send: {type(e).__name__}'); give_back(nxt)
            if not got and inflight:                                                   # wake as soon as any worker answers
                try:
                    from multiprocessing.connection import wait as _wait
                    _wait([self.conns[r] for r in inflight if r in self.conns], timeout=1.0)
                except Exception:
                    time.sleep(0.2)
        th.join()
        if err:
            raise err[0]
        if todo:                                                                       # chunks returned after rank 0's thread ended
            rest = list(todo); del todo[:]; out.extend(local_items(rest)); done[0] += len(rest)
        return out, done

    @staticmethod
    def _items(pay):
        return (pay[0], list(pay[1])) if (isinstance(pay, tuple) and len(pay) == 2 and isinstance(pay[0], dict)) else (None, list(pay))

    def _redistribute(self, kind, pays, missing, local_pay):
        """pws10: run the lost ranks' payloads on rank 0 + live workers in parallel; repeat with what is lost again."""
        ctx = None; items = []
        for p in pays:
            c, its = self._items(p); ctx = c if c is not None else ctx; items += its
        wrap = (lambda its: (ctx, its)) if ctx is not None else (lambda its: its)
        out = []; rnd = 0
        while items:
            live = sorted(self.conns); k = 1 + len(live); chunks = [items[j::k] for j in range(k)]
            self.log and self.log(dict(stage='smc_redistribute', kind=kind, lost_ranks=missing, n_items=len(items), live_ranks=live, round=rnd))
            sent, left = [], []
            for r, ch in zip(live, chunks[1:]):
                if not ch:
                    continue
                try:
                    self.conns[r].send((kind, wrap(ch))); sent.append((r, ch))
                except (OSError, ConnectionError) as e:
                    self._drop(r, f'redistribute send: {type(e).__name__}'); left += ch
            if chunks[0]:
                out += list(local_pay(wrap(chunks[0])))
            for r, ch in sent:
                try:
                    out += list(self._recv(r)[1])
                except WorkerLost as e:
                    self._drop(r, f'redistribute {kind}: {e.why}'); left += ch
            items = left; rnd += 1
        res = {r: [] for r in missing}; res[missing[0]] = out
        return res

    def close(self, kill=False):
        if self.closed:
            return
        self.closed = True
        for r, c in list(self.conns.items()):
            try:
                if not kill: c.send(('quit', None))
                c.close()
            except Exception:
                pass
        for r, p in self.procs.items():
            try:
                p.wait(timeout=30 if not kill else 2)
            except Exception:
                pass
            if p.poll() is None:
                p.kill()
        try:
            self.listener.close()
        except Exception:
            pass


def _worker_argv(argv, r):
    """laplace_fit_diag arguments for worker r: identical except --out gets the suffix _w<r> (main() mkdirs --out exist_ok=False)."""
    out = list(argv)
    for k, v in enumerate(out):
        if v == '--out' and k + 1 < len(out):
            out[k + 1] = out[k + 1].rstrip('/') + f'_w{r}'
        elif v.startswith('--out='):
            out[k] = v.rstrip('/') + f'_w{r}'
    return out


# ------------------------------------------------------------------------------------------------ pws5: worker process
def _maybe_reduce(a, parts, coords, x0, jnp):
    """pws7: SMC_FIX_TAIL = comma list of element labels (e.g. 'cbc_counts[3],natal.gamma_raw,natal.g_adult') held at their init values."""
    spec = [t.strip() for t in os.environ.get('SMC_FIX_TAIL', '').split(',') if t.strip()]
    if not spec:
        return parts, x0
    x0 = np.asarray(x0, np.float64); labs, ok = element_labels(coords, parts, a, x0.size)
    if not ok:
        raise SystemExit(f'REFUSE (SMC_FIX_TAIL): labels ({len(labs)}) do not cover x ({x0.size})')
    miss = [t for t in spec if t not in labs]
    if miss:
        raise SystemExit(f'REFUSE (SMC_FIX_TAIL): unknown labels {miss}')
    fixed = sorted(labs.index(t) for t in spec); keep = np.array([i for i in range(x0.size) if i not in fixed])
    if any(i < int(np.asarray(coords.x0).size) for i in fixed):
        raise SystemExit('REFUSE (SMC_FIX_TAIL): only tail (non-model) coordinates may be fixed')
    p0 = parts; _names = p0.__code__.co_freevars; fv = dict(zip(_names, (c.cell_contents for c in p0.__closure__)))
    full_j = jnp.asarray(x0); keep_j = jnp.asarray(keep)
    # every free variable of the original parts() stays in the wrapper's closure (build_target, element_labels, pocket_setup read them)
    _src = "\n".join(['def _mk(' + ', '.join(_names + ('_p0', '_full', '_keep')) + '):',
                      '    def parts_red(x, e_init=None, arr=None, apc=None):',
                      '        _ = (' + ', '.join(_names) + ',)',
                      '        return _p0(_full.at[_keep].set(x), e_init, arr, apc)',
                      '    return parts_red', ''])
    _ns = {}; exec(_src, {}, _ns)
    parts_red = _ns['_mk'](*[fv[n] for n in _names], p0, full_j, keep_j)
    parts_red._keep = keep; parts_red._nfull = int(x0.size); parts_red._fixed = fixed
    print(json.dumps(dict(stage='smc_fix_tail', fixed=[labs[i] for i in fixed], fixed_idx=fixed, values=[float(x0[i]) for i in fixed],
                          n_full=int(x0.size), n_sampled=int(keep.size))), flush=True)
    return parts_red, x0[keep]


def worker_entry(a, parts, coords, x0, jax, jnp, *rest):
    parts, x0 = _maybe_reduce(a, parts, coords, x0, jnp)   # pws7
    rank = int(os.environ['SMC_WORKER_RANK']); host, port = os.environ['SMC_WORKER_ADDR'].rsplit(':', 1)
    try:                                                                              # die with the coordinator (Linux)
        import ctypes; ctypes.CDLL('libc.so.6').prctl(1, signal.SIGKILL)
    except Exception:
        pass
    from multiprocessing.connection import Client
    conn = Client((host, int(port)), authkey=bytes.fromhex(os.environ['SMC_WORKER_AUTH']))
    conn.send(('hello', rank))
    crash = os.environ.get('SMC_TEST_CRASH', '')
    crash = tuple(int(v) for v in crash.split(':')) if crash else None
    tg = None; ev = None; psi = None; pockN = None
    try:
        while True:
            try:
                kind, pay = conn.recv()
            except (EOFError, OSError):
                os._exit(0)                                                           # coordinator gone: leave quietly
            if kind == 'quit':
                conn.close(); os._exit(0)
            if kind == 'setup':
                tg = build_target(a, parts, coords, jax, jnp)
                ev = Evaluator(tg, jax, jnp, pay['xc'], pay['Lw'], pay['U0'], pay['MOVE'] == 'hmc'); psi = PsiFn(pay['psi'])
                if pay.get('pockets'):
                    pockN, _ = pocket_setup(parts, pay['pockets'], tg['nc'], tg['small'], jax, jnp, coords)
                Uw = float(tg['pot'](jnp.asarray(pay['xc']), tg['big']))
                print(json.dumps(dict(stage='worker_ready', rank=rank, U_ref=Uw)), flush=True)
                conn.send(('ready', rank, Uw))
            elif kind == 'pot':
                conn.send(('pot', [(i, ev.Ux(u)) for i, u in pay]))
            elif kind == 'move':
                ctx, items = pay
                if crash and crash[0] == rank and crash[1] == ctx['stage'] and crash[2] == ctx['sweep_key']:
                    print(json.dumps(dict(stage='worker_test_crash', rank=rank, at=crash)), flush=True); os._exit(3)
                _tw = time.time(); _mv = move_batch(items, ctx, ev, psi)
                conn.send(('move', _mv, time.time() - _tw))                          # pws8 balance: compute seconds
            elif kind == 'pockets':
                conn.send(('pockets', [(i, np.asarray(pockN(jnp.asarray(x), tg['big']), np.float64)) for i, x in pay]))
            else:
                raise ValueError(f'unknown request {kind}')
    except SystemExit:
        raise
    except BaseException:
        tb = traceback.format_exc(); print(tb, flush=True)
        try:
            conn.send(('error', rank, tb))
        except Exception:
            pass
        os._exit(1)


# ------------------------------------------------------------------------------------------------ coordinator
def run_smc(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):
    import gc as _gc
    parts, x0 = _maybe_reduce(a, parts, coords, x0, jnp)   # pws7
    if a.route_mean:
        raise SystemExit('SMC supports the no-route-mean candidate only')
    N = int(os.environ.get('SMC_N', 48)); K = int(os.environ.get('SMC_K', 8)); ESSF = float(os.environ.get('SMC_ESS', .5))
    JMIN = float(os.environ.get('SMC_JMIN', 1.0)); JFULL = float(os.environ.get('SMC_JFULL', .5)); ESS0 = ESSF; FZMAX = float(os.environ.get('SMC_FROZEN_MAX', .10)); KX = int(os.environ.get('SMC_KX', K)); ACCLOW = float(os.environ.get('SMC_ACC_LOW', .4))
    S0 = float(os.environ.get('SMC_S0', 1.0)); FLOOR = float(os.environ.get('SMC_FLOOR', 1.0)); KF = int(os.environ.get('SMC_KFINAL', 40))
    REFM = os.environ.get('SMC_REF_MODE', '0') == '1'; RWH = os.environ.get('SMC_REWHITEN', '0') == '1'
    DR = os.environ.get('SMC_DR', '0') == '1'; DRK = int(os.environ.get('SMC_DR_K', 5)); DRLMAX = int(os.environ.get('SMC_DR_LMAX', 10 ** 9))
    JT = float(os.environ.get('SMC_JUMP_TARGET', 0) or 0); KMAX = int(os.environ.get('SMC_KMAX', 4 * K))
    POCK = os.environ.get('SMC_POCKETS', ''); RWLMIN = float(os.environ.get('SMC_RW_LMIN', .05))
    STOPAFTER = int(os.environ.get('SMC_STOP_AFTER_STAGE', 0) or 0)
    CKPT_SWEEP = os.environ.get('SMC_CKPT_SWEEP', '1') != '0'                         # pws11
    _ssw = os.environ.get('SMC_STOP_AFTER_SWEEP', '')
    STOPSWEEP = tuple(int(v) for v in _ssw.split(':')) if _ssw else None             # pws11 test hook (stage, sweep)
    _g = [g for g in os.environ.get('SMC_WORKER_GPUS', '').split(',') if g.strip()]
    W = int(os.environ.get('SMC_W', 1 + len(_g)))
    if os.environ.get('SMC_REMOTE_WORKERS', '').strip():                             # pws8: local GPU workers + one rank per non-self remote
        W = 1 + len(_g) + len(_remote_workers(len(_g) + 1))
    MOVE = os.environ.get('SMC_MOVE', 'rw'); LF = int(os.environ.get('SMC_LF', 10)); SEED = int(a.seed)
    out = Path(os.environ.get('SMC_DIR', str(a.out))); out.mkdir(parents=True, exist_ok=True)
    pool = Pool(W, out, a) if W > 1 else None                                         # workers load the model while rank 0 works
    try:
        return _run(a, parts, coords, x0, jax, jnp, t0, locals(), pool)
    finally:
        if pool is not None:
            pool.close(False)


def _run(a, parts, coords, x0, jax, jnp, t0, cfg, pool):
    import gc as _gc
    N, K, ESSF, JMIN, JFULL, ESS0, FZMAX, KX, ACCLOW = (cfg[k] for k in ('N', 'K', 'ESSF', 'JMIN', 'JFULL', 'ESS0', 'FZMAX', 'KX', 'ACCLOW'))
    S0, FLOOR, KF, REFM, RWH, DR, DRK, DRLMAX, JT, KMAX, POCK, RWLMIN, STOPAFTER, W, MOVE, LF, SEED, out = (
        cfg[k] for k in ('S0', 'FLOOR', 'KF', 'REFM', 'RWH', 'DR', 'DRK', 'DRLMAX', 'JT', 'KMAX', 'POCK', 'RWLMIN', 'STOPAFTER', 'W',
                         'MOVE', 'LF', 'SEED', 'out'))
    CKPT_SWEEP, STOPSWEEP = cfg['CKPT_SWEEP'], cfg['STOPSWEEP']                         # pws11
    tg = build_target(a, parts, coords, jax, jnp)
    potential_b, pot, small, big, nc, FS = tg['potential_b'], tg['pot'], tg['small'], tg['big'], tg['nc'], tg['FS']
    n = int(np.asarray(x0).size)
    st_path = out / 'smc_state.npz'; mpath = out / 'smc_mass.npz'
    log = lambda row: (open(out / 'smc_trace.jsonl', 'a').write(json.dumps(row) + '\n'), print(json.dumps(row), flush=True))
    x_init = np.asarray(x0)
    # ---------------- reference point, Hessian, whitening (rank 0 only; identical to pws4)
    if mpath.exists():
        z = np.load(mpath)
        if REFM:
            if 'x0_init' not in z.files or not np.allclose(z['x0_init'], x_init):
                raise SystemExit('REFUSE: SMC_REF_MODE=1 but smc_mass.npz was not built by SMC_REF_MODE from this --init')
            x0 = z['x0']
        elif 'x0_init' in z.files:
            raise SystemExit('REFUSE: smc_mass.npz was built with SMC_REF_MODE=1; set it again to resume')
        H = z['H']; assert np.allclose(z['x0'], np.asarray(x0)), 'resume: init differs from the saved mass'
    else:
        _ref_extra = {}
        if REFM:
            from scipy.optimize import minimize
            _vgr = jax.jit(jax.value_and_grad(potential_b)); _nev = [0]
            def _fg(xx):
                _nev[0] += 1
                v, g = _vgr(jnp.asarray(xx), big); v = float(v); g = np.asarray(g, np.float64)
                if not np.isfinite(v) or not np.all(np.isfinite(g)):
                    return 1e300, np.zeros_like(g)
                return v, g
            tr0 = time.time(); U_init, g_init = _fg(np.asarray(x_init, np.float64))
            res = minimize(_fg, np.asarray(x_init, np.float64), jac=True, method='L-BFGS-B',
                           options=dict(maxiter=int(os.environ.get('SMC_REF_MAXITER', 1000)), maxcor=int(os.environ.get('SMC_REF_MAXCOR', 30)),
                                        gtol=float(os.environ.get('SMC_REF_GTOL', 1e-3)), ftol=float(os.environ.get('SMC_REF_FTOL', 1e-12)),
                                        maxfun=10 ** 7))
            xr = np.asarray(res.x, np.float64); U_ref, g_ref = _fg(xr)
            if not (U_ref <= U_init):
                xr, U_ref, g_ref = np.asarray(x_init, np.float64), U_init, g_init
            _ref_extra = dict(x0_init=x_init, ref_U_init=U_init, ref_U=U_ref, ref_converged=bool(res.success), ref_nit=int(res.nit),
                              ref_gmax=float(np.abs(g_ref).max()), ref_message=str(res.message))
            log(dict(stage='smc_ref_mode', U_init=U_init, U_ref=U_ref, U_drop=U_init - U_ref, nit=int(res.nit), nfev=_nev[0],
                     converged=bool(res.success), message=str(res.message), grad_absmax_init=float(np.abs(g_init).max()),
                     grad_absmax_ref=float(np.abs(g_ref).max()), x_move_absmax=float(np.abs(xr - x_init).max()),
                     sec=round(time.time() - tr0)))
            del _vgr; jax.clear_caches(); _gc.collect()
            x0 = xr
        if os.environ.get('SMC_TEST_IDENTITY_HESS') == '1':
            H = np.eye(n)
        else:
            gfun = jax.grad(potential_b); hvp1 = jax.jit(lambda x, v, bg: jax.jvp(lambda y: gfun(y, bg), (x,), (v,))[1])
            xj = jnp.asarray(x0); I = np.eye(n); th = time.time()
            H = np.stack([np.asarray(hvp1(xj, jnp.asarray(I[i]), big), np.float64) for i in range(n)], 1); H = .5 * (H + H.T)
            del hvp1; jax.clear_caches(); _gc.collect()
            print(json.dumps(dict(stage='smc_hessian', n=n, sec=round(time.time() - th))), flush=True)
        np.savez_compressed(mpath, H=H, x0=np.asarray(x0), names=np.asarray(list(coords.names) + ([] if FS else ['log_sigma'])), **_ref_extra)
    _zm = dict(np.load(mpath))
    if 'eig_V' in _zm:
        V = _zm['eig_V']; ev = _zm['eig_ev']
    else:
        ev, V = np.linalg.eigh(H); _zm['eig_V'] = V; _zm['eig_ev'] = ev; np.savez_compressed(mpath, **_zm)
    if REFM:
        tol = float(os.environ.get('SMC_NEG_TOL', 1e-6 * float(np.abs(ev).max())))
        row = dict(stage='smc_ref_hessian', eig_min=float(ev[0]), eig_max=float(ev[-1]), n_negative=int((ev < -tol).sum()),
                   n_floored=int((np.abs(ev) < FLOOR).sum()), neg_tol=tol, converged=bool(_zm.get('ref_converged', False)),
                   U_drop=float(_zm['ref_U_init'] - _zm['ref_U']) if 'ref_U' in _zm else None)
        log(row)
        if ev[0] < -tol and os.environ.get('SMC_ALLOW_NEG') != '1':
            raise SystemExit('REFUSE (SMC_REF_MODE): Hessian at the minimised SMC target has eig_min %.6g < -%.3g (%d negative '
                             'directions; L-BFGS converged=%s, %s). The reference point is not a strict local minimum. Set '
                             'SMC_ALLOW_NEG=1 to floor |eig| as pws3 does.' % (ev[0], tol, row['n_negative'], row['converged'],
                                                                                _zm.get('ref_message', '')))
    evc = np.maximum(np.abs(ev), FLOOR)
    Lw = V / np.sqrt(evc)[None, :]
    xc = np.asarray(x0, np.float64)
    U0 = float(pot(jnp.asarray(xc), big))
    def Ux(u):
        v = float(pot(jnp.asarray(xc + Lw @ u), big)) - U0
        return v if np.isfinite(v) else np.inf
    cal = np.load(mpath)['cal_s'] if 'cal_s' in np.load(mpath).files else None
    if cal is None and os.environ.get('SMC_CAL', '1') == '1':
        cal = np.ones(n); CAL_IT = int(os.environ.get('SMC_CAL_IT', 6)); tc = time.time(); rises = np.zeros(n)
        for k in range(n):
            s = 1.0
            for _ in range(CAL_IT):
                e = np.zeros(n); e[k] = s
                r = .5 * (Ux(e) + Ux(-e))
                if np.isfinite(r) and r <= max(2.0, s * s):
                    break
                s *= .5
            cal[k] = s; rises[k] = r
        z = dict(np.load(mpath)); z['cal_s'] = cal; np.savez_compressed(mpath, **z)
        print(json.dumps(dict(stage='smc_calibration', sec=round(time.time() - tc), n_shrunk=int((cal < 1).sum()),
                              s_quantiles=[float(np.percentile(cal, q)) for q in (0, 5, 25, 50)],
                              shrunk_dirs=[(int(k), float(cal[k]), float(ev[k])) for k in np.argsort(cal)[:12]])), flush=True)
    if cal is not None:
        Lw = Lw * np.asarray(cal)[None, :]
    MIX = os.environ.get('SMC_MIX_MASS', '')
    lgauss = -n * np.log(S0) - .5 * n * np.log(2 * np.pi)
    if MIX:
        zm = np.load(MIX); xA = np.asarray(zm['x0'], np.float64); HA = np.asarray(zm['H'], np.float64); HA = .5 * (HA + HA.T)
        evA, VA = np.linalg.eigh(HA); evcA = np.maximum(np.abs(evA), FLOOR); LwA = VA / np.sqrt(evcA)[None, :]
        zz = dict(np.load(mpath))
        if 'cal_s_mix' in zz and np.allclose(zz.get('x0_mix', np.zeros(1)), xA):
            calA = zz['cal_s_mix']
        elif os.environ.get('SMC_CAL', '1') != '1':
            calA = np.ones(n)
        else:
            calA = np.ones(n); UA0 = float(pot(jnp.asarray(xA), big)) - U0; tc = time.time()
            for k in range(n):
                s = 1.0
                for _ in range(int(os.environ.get('SMC_CAL_IT', 6))):
                    e = s * LwA[:, k]
                    r = .5 * (float(pot(jnp.asarray(xA + e), big)) + float(pot(jnp.asarray(xA - e), big))) - U0 - UA0
                    if np.isfinite(r) and r <= max(2.0, s * s):
                        break
                    s *= .5
                calA[k] = s
            zz['cal_s_mix'] = calA; zz['x0_mix'] = xA; np.savez_compressed(mpath, **zz)
        LwA = LwA * calA[None, :]
        LwA_inv = (np.sqrt(evcA) / calA)[:, None] * VA.T
        MA = LwA_inv @ Lw; cA = LwA_inv @ (xc - xA)
        ldA = float(np.linalg.slogdet(MA)[1]); wA = float(os.environ.get('SMC_MIX_W', .5))
        psi_spec = dict(kind='mix', S0=S0, cA=cA, MA=MA, ldA=ldA, lwA_=np.log(wA), lwB=np.log(1 - wA), lgauss=lgauss)
        logZ0 = 0.0
    else:
        psi_spec = dict(kind='gauss', S0=S0)
        logZ0 = -lgauss
    psi = PsiFn(psi_spec); Psi = psi
    logdetLw = float(np.linalg.slogdet(Lw)[1])
    absZ = lambda lz: lz + logZ0 + logdetLw - U0
    PSPEC = parse_precond() if MOVE == 'hmc' else []                                  # pws6
    PD, PINFO = None, None
    if PSPEC:
        _labs, _lok = element_labels(coords, parts, a, n)
        if not _lok:
            raise SystemExit(f'REFUSE: SMC_PRECOND_GROUPS set but the coordinate labels ({len(_labs)}) do not cover n = {n}')
        PD, PINFO = precond_setup(_labs, Lw, PSPEC)
        log(dict(stage='smc_precond', **PINFO))
    elif os.environ.get('SMC_PRECOND_GROUPS', '').strip():
        log(dict(stage='smc_precond', ignored=f'SMC_MOVE={MOVE} (preconditioning applies to hmc only)'))
    _pc = dict(precond=dict(groups=PINFO['groups'], n_coords=PINFO['n_coords'])) if PD is not None else {}
    ev0 = Evaluator(tg, jax, jnp, xc, Lw, U0, MOVE == 'hmc')                           # rank 0's own evaluator
    if POCK:
        pockN, pmeta = pocket_setup(parts, POCK, nc, small, jax, jnp, coords)
        ppath = out / 'smc_pockets.npz'
    if pool is not None:
        pool.setup(dict(xc=xc, Lw=Lw, U0=U0, psi=psi_spec, MOVE=MOVE, pockets=POCK or None), U0, log)
    rank_of = lambda i: i % W

    def dist(kind, items, local_fn, ctx=None):
        """items: list of (i, ...). Split by rank (i % W), run, return results flattened and sorted by particle index. With ctx the
        remote payload is (ctx, items) (move requests)."""
        per = {r: [it for it in items if rank_of(it[0]) == r] for r in range(W)}
        if pool is not None and kind == 'move' and ctx is not None and os.environ.get('SMC_PULL', '0') == '1':   # pws12 (default off)
            flat, done = pool.map_pull(ctx, sorted(items, key=lambda t: t[0]), local_fn, chunk=max(1, int(os.environ.get('SMC_PULL_CHUNK', '2'))))
            print(json.dumps(dict(stage='smc_balance', mode='pull', counts={str(r): n for r, n in sorted(done.items())})), flush=True)
            return sorted(flat, key=lambda t: t['i'] if isinstance(t, dict) else t[0])
        cnt = pool.shares(len(items)) if (pool is not None and kind == 'move') else None
        if cnt is not None:                                                           # pws8 balance: speed-proportional split
            srt = sorted(items, key=lambda t: t[0]); per = {r: [] for r in range(W)}; k = 0
            for r in sorted(cnt):
                per[r] = srt[k:k + cnt[r]]; k += cnt[r]
            print(json.dumps(dict(stage='smc_balance', counts={str(r): len(per[r]) for r in per},
                                  speed={str(r): round(v, 4) for r, v in pool.speed.items()})), flush=True)
        if pool is None:
            res = {0: local_fn(per[0])}
        else:
            res = pool.map(kind, {r: (per[r] if ctx is None else (ctx, per[r])) for r in range(W)}, lambda _p: local_fn(per[0]),
                           local_any=lambda r: local_fn(per[r]), local_pay=lambda p: local_fn(p[1] if ctx is not None else p))
        flat = [x for r in range(W) for x in res[r]]
        return sorted(flat, key=lambda t: t['i'] if isinstance(t, dict) else t[0])

    def potentials(U_rows):
        return np.array([v for _, v in dist('pot', [(i, U_rows[i]) for i in range(len(U_rows))], lambda its: [(i, ev0.Ux(u)) for i, u in its])])

    if POCK:
        def record_pockets(stage_, b_, anc_):
            tp = time.time()
            X = xc[None] + u @ Lw.T
            got = dist('pockets', [(i, X[i]) for i in range(N)], lambda its: [(i, np.asarray(pockN(jnp.asarray(x), big), np.float64)) for i, x in its])
            Nv = np.stack([v for _, v in got])
            pers = (Nv > pmeta['thr'][None]).mean(0)
            old = dict(np.load(ppath)) if ppath.exists() else None
            rec = dict(b=np.array([b_]), stage=np.array([stage_]), N=Nv[None], persist=pers[None], anc=np.asarray(anc_)[None])
            if old is not None:
                keep = old['stage'] < stage_ if 'stage' in old else np.ones(len(old['b']), bool)
                rec = {k: np.concatenate([old[k][keep], rec[k]]) for k in rec}
            _tmp = str(ppath) + '.tmp.npz'
            np.savez(_tmp, cells=pmeta['cells'], threshold=pmeta['thr'], **rec); os.replace(_tmp, ppath)
            log(dict(stage='smc_pockets', n_stage=stage_, b=b_, persist=[round(float(v), 3) for v in pers],
                     N_q50=[float(np.median(Nv[:, j])) for j in range(Nv.shape[1])], sec=round(time.time() - tp, 1)))
    # ---------------- particles: resume or initialise (keyed draws)
    if st_path.exists():
        z = np.load(st_path); u, Uv, b, logZ, h, stage = z['u'], z['U'], float(z['b']), float(z['logZ']), float(z['h']), int(z['stage'])
        if 'x' in z.files:
            _xs = z['x']; _dev = float(np.abs(xc[None] + u @ Lw.T - _xs).max())
            if _dev > 1e-6:
                _un = np.linalg.solve(Lw, (_xs - xc[None]).T).T
                _rel = float(np.max(np.abs((_un ** 2).sum(1) - (u ** 2).sum(1)) / np.maximum((u ** 2).sum(1), 1.0)))
                print(json.dumps(dict(stage='smc_map_repair', max_x_dev=_dev, max_rel_norm_change=_rel)), flush=True)
                if _rel > 1e-6:
                    raise SystemExit(f'REFUSE: saved particles do not map onto this whitening (x dev {_dev:.3g}, norm change {_rel:.3g})')
                u = _un
        kf_done = int(z['kf_done']) if 'kf_done' in z.files else 0
        ESSF = float(z['essf']) if 'essf' in z.files else ESSF                         # pws5: the adaptive ESS target is state
        anc = z['anc'] if 'anc' in z.files else np.arange(N); comp = z['comp'] if 'comp' in z.files else np.zeros(N, int)
        MID = {k[4:]: z[k] for k in z.files if k.startswith('mid_')} or None             # pws11: checkpoint taken inside a stage
        if MID is not None and not CKPT_SWEEP:
            raise SystemExit('REFUSE: smc_state.npz is a mid-stage checkpoint; resume it with SMC_CKPT_SWEEP=1')
        log(dict(stage='smc_resume', b=b, n_stage=stage, logZ=logZ, anc_reset=('anc' not in z.files), kf_done=kf_done, W=W,
                 mid_stage_sweeps=(int(MID['sw']) if MID is not None else None)))
        if os.environ.get('SMC_CHECK_RESUME'):
            _ck = [(float(Uv[i]), Ux(u[i])) for i in range(min(6, N))]
            print(json.dumps(dict(stage='resume_check', stored_vs_recomputed=_ck, max_abs_diff=max(abs(p - q) for p, q in _ck))), flush=True)
            raise SystemExit(0)
    else:
        kf_done = 0; MID = None
        comp = np.zeros(N, int); anc = np.arange(N)
        rows = []
        for i in range(N):
            ri = prng(SEED, 1, i)
            if MIX:
                comp[i] = int(ri.random() < wA)
                rows.append(S0 * ri.standard_normal(n) if comp[i] == 0 else np.linalg.solve(Lw, xA - xc + LwA @ (S0 * ri.standard_normal(n))))
            else:
                rows.append(S0 * ri.standard_normal(n))
        u = np.stack(rows)
        Uv = potentials(u); b, logZ, stage = 0.0, 0.0, 0
        h = float(os.environ.get('SMC_H0', 0.1)) if MOVE == "hmc" else 2.38 / np.sqrt(n)
        log(dict(stage='smc_init', N=N, K=K, S0=S0, floor=FLOOR, n=n, U0=U0, eig_min=float(ev[0]), eig_max=float(ev[-1]),
                 n_floored=int((np.abs(ev) < FLOOR).sum()), U_init_q=[float(np.percentile(Uv, q)) for q in (5, 50, 95)],
                 nonfinite=int((~np.isfinite(Uv)).sum()), mix=bool(MIX), mix_share=float(comp.mean()), W=W,
                 pws4=dict(ref_mode=REFM, rewhiten=RWH, dr=DR, dr_k=DRK, dr_lmax=DRLMAX, jump_target=JT, kmax=KMAX, pockets=POCK)))
        if POCK:
            record_pockets(0, 0.0, anc)
    def save(mid=None):
        _tmp = str(st_path) + '.tmp.npz'
        _mx = {} if mid is None else {'mid_' + k: v for k, v in mid.items()}           # pws11: in-stage progress
        np.savez(_tmp, u=u, U=Uv, b=b, logZ=logZ, h=h, stage=stage, x=xc[None] + u @ Lw.T, anc=anc, comp=comp,
                 kf_done=kf_done, essf=ESSF, rng='pws5-keyed', **_mx); os.replace(_tmp, st_path)
    # ---------------- stages
    while (time.time() - t0) / 3600. < a.hmc_hours:
        if STOPAFTER and stage >= STOPAFTER:
            log(dict(stage='smc_stop', n_stage=stage, b=b)); return
        ts = time.time(); ng_tot = 0; t_moves = 0.0
        rw_info = None
        _res, MID = MID, None                                                           # pws11: resuming inside this stage
        if _res is not None:
            nuniq = int(_res['nuniq'])
            if RWH and MOVE == 'hmc':
                _Sig, _lam = np.asarray(_res['Sig']), float(_res['lam']); _cu = np.zeros((int(_res['ncu']), 1))
        elif b < 1.0:
            ps = np.array([Psi(x) for x in u]); dlt = Uv - ps
            def ess(db):
                lw = -db * dlt; lw = np.where(np.isfinite(lw), lw, -np.inf); lw -= lw.max(); w = np.exp(lw); return w.sum() ** 2 / (w ** 2).sum()
            lo, hi = 0.0, 1.0 - b
            if ess(hi) >= ESSF * N:
                db = hi
            else:
                for _ in range(60):
                    mid = .5 * (lo + hi)
                    lo, hi = (mid, hi) if ess(mid) >= ESSF * N else (lo, mid)
                db = lo if lo > 0 else hi * 1e-6
            lw = -db * dlt; lw = np.where(np.isfinite(lw), lw, -np.inf); m = lw.max(); w = np.exp(lw - m)
            logZ += m + np.log(w.mean()); w /= w.sum(); b = min(1.0, b + db)
            if RWH and MOVE == 'hmc':
                _cu, _cw = _cov_rows(u, w)
                _Sig, _lam, _, _ = lw_shrink(_cu, _cw, (float(os.environ.get('SMC_SDFLOOR', 0.25)) * S0) ** 2, RWLMIN)
            pos = (prng(SEED, 2, stage).random() + np.arange(N)) / N; idx = np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)
            u, Uv = u[idx], Uv[idx]; nuniq = int(np.unique(idx).size); anc, comp = anc[idx], comp[idx]
        else:
            nuniq = N
            if RWH and MOVE == 'hmc':
                _cu, _cw = _cov_rows(u, np.ones(N))
                _Sig, _lam, _, _ = lw_shrink(_cu, _cw, (float(os.environ.get('SMC_SDFLOOR', 0.25)) * S0) ** 2, RWLMIN)
        sd = np.asarray(_res['sd']) if _res is not None else np.maximum(u.std(0), float(os.environ.get('SMC_SDFLOOR', 0.25)) * S0)
        acc = 0; nprop = 0; kk = K if b < 1.0 else KF - kf_done
        moved = np.zeros(N, bool); n_wall_nonfinite = 0; n_wall_bigdH = 0
        jump_info = None; dr_info = None; jl = []
        ctx0 = dict(seed=SEED, stage=stage, b=b, LF=LF, n=n, MOVE=MOVE, JMIN=JMIN, JFULL=JFULL, DR=DR, DRK=DRK, DRLMAX=DRLMAX)
        if MOVE == 'hmc':
            if RWH:
                ctx0['Sigma'] = _Sig; _evs = np.linalg.eigvalsh(_Sig)
                rw_info = dict(shrink=round(float(_lam), 4), cond=float(_evs[-1] / _evs[0]), eig_min=float(_evs[0]), eig_max=float(_evs[-1]), n_rows=int(len(_cu)))
            else:
                ctx0['minv'] = sd ** 2
            if PD is not None:
                ctx0['precond_D'] = PD                                                # pws6
        else:
            ctx0['sd'] = sd
        JUMP = JT > 0 and b < 1.0 and MOVE == 'hmc'
        u_start = u.copy() if JUMP else None; msjd = 0.0
        dr_n = dr_acc = dr_ghost = dr_nonfin = 0; dr_la = []
        _sw = 0; n_extra = 0
        if _res is not None:                                                            # pws11: restore the stage's progress
            acc, nprop = int(_res['acc']), int(_res['nprop']); moved = np.asarray(_res['moved']).astype(bool).copy()
            n_wall_nonfinite, n_wall_bigdH = int(_res['wnf']), int(_res['wbig'])
            dr_n, dr_acc, dr_ghost, dr_nonfin = (int(v) for v in _res['dr']); dr_la = [float(v) for v in _res['dr_la']]
            jl = [(float(r[0]), bool(r[1]), float(r[2]), int(r[3])) for r in np.asarray(_res['jl']).reshape(-1, 4)]   # acc1 is a bool (jdiag inverts it)
            _sw, n_extra, ng_tot, t_moves = int(_res['sw']), int(_res['n_extra']), int(_res['ng']), float(_res['t_moves'])
            if JUMP:
                u_start = np.asarray(_res['u_start']).copy(); msjd = float(_res['msjd'])
            log(dict(stage='smc_resume_mid', n_stage=stage, b=b, sweeps_done=_sw, n_extra=n_extra))
        def _mid():                                                                     # pws11: everything the stage needs to continue
            return dict(nuniq=nuniq, Sig=(_Sig if RWH and MOVE == 'hmc' else np.zeros((0, 0))), lam=(_lam if RWH and MOVE == 'hmc' else 0.0),
                        ncu=(len(_cu) if RWH and MOVE == 'hmc' else 0), sd=sd, acc=acc, nprop=nprop, moved=moved,
                        wnf=n_wall_nonfinite, wbig=n_wall_bigdH, dr=np.array([dr_n, dr_acc, dr_ghost, dr_nonfin]),
                        dr_la=np.asarray(dr_la, float), jl=np.asarray(jl, float).reshape(-1, 4), sw=_sw, n_extra=n_extra,
                        ng=ng_tot, t_moves=t_moves, u_start=(u_start if JUMP else np.zeros((0, 0))), msjd=msjd)
        def _more():
            if JUMP:
                return _sw < K or (_sw < KMAX and (msjd < JT or (~moved).mean() > FZMAX))
            if MOVE == 'hmc':
                return _sw < kk or (b < 1.0 and (~moved).mean() > FZMAX and n_extra < KX)
            return _sw < kk
        while _more():
            if _sw >= (K if JUMP else kk): n_extra += 1
            ctx = dict(ctx0, h=h, sweep_key=(_sw if b < 1.0 else 100000 + kf_done))
            _sw += 1
            tm = time.time()
            res = dist('move', [(i, u[i], float(Uv[i])) for i in range(N)], lambda its: move_batch(its, ctx, ev0, psi), ctx=ctx)
            t_moves += time.time() - tm
            a_sw = 0; a_big = 0; n_big = 0
            for r in res:
                i = r['i']
                if r['u'] is not None:
                    u[i], Uv[i] = r['u'], r['U']
                acc += r['acc']; moved[i] |= r['acc']; a_sw += r['acc1']; n_wall_nonfinite += r['nonfin']; n_wall_bigdH += r['bigdH']
                dr_n += r['dr_try']; dr_acc += r['dr_acc']; dr_ghost += r['dr_ghost']; dr_nonfin += r['dr_nonfin']
                if r['dr_try']: dr_la.append(r['dr_la'])
                nprop += 1; ng_tot += r['ng']
                if MOVE == 'hmc':
                    jl.append((r['jj'], r['acc1'], r['dH'], i)); n_big += r['jj'] >= .3; a_big += (r['jj'] >= .3) and r['acc1']
            if MOVE == 'hmc':
                h = float(np.clip(h * np.exp((a_big / n_big if n_big else a_sw / N) - .65), 1e-4, 2.0))
            else:
                h = float(np.clip(h * np.exp(a_sw / N - .25), 1e-3, 3.0))
            if JUMP:
                msjd = float(((u - u_start) ** 2).sum(1).mean())
            if b < 1.0 and CKPT_SWEEP:                                                  # pws11: checkpoint after every sweep
                save(_mid())
                if STOPSWEEP is not None and (stage, _sw) == STOPSWEEP:
                    log(dict(stage='smc_stop_sweep', n_stage=stage, sweeps_done=_sw, b=b)); return
                if (time.time() - t0) / 3600. >= a.hmc_hours and _more():
                    log(dict(stage='smc_time_limit_mid', n_stage=stage, sweeps_done=_sw, b=b, hours=round((time.time() - t0) / 3600., 2))); return
            if b >= 1.0:
                kf_done += 1; save()
                if (time.time() - t0) / 3600. >= a.hmc_hours:
                    break
        if MOVE != 'hmc':
            n_extra = 0
        ar = acc / max(nprop, 1)
        if JUMP:
            _tr = float(np.trace(np.cov(u_start.T))) if N > 1 else np.nan
            jump_info = dict(sweeps=_sw, msjd=round(msjd, 4), msjd_rel=round(msjd / (2 * _tr), 4) if _tr > 0 else None, target=JT, kmax=KMAX)
        if DR and MOVE == 'hmc':
            _la = np.array(dr_la)
            dr_info = dict(stage2_tries=dr_n, stage2_acc=dr_acc, ghosts=dr_ghost, stage2_nonfinite=dr_nonfin, k=DRK,
                           l2=min(DRK * LF, DRLMAX), mean_alpha2=round(float(np.exp(_la).mean()), 4) if dr_n else None)
        if b >= 1.0 and kf_done < KF:
            log(dict(stage='smc_final_partial', jitter=jdiag(jl) if MOVE == 'hmc' else None, kf_done=kf_done, KF=KF, accept=round(ar, 3), h=round(h, 4),
                     frozen=int((~moved).sum()), wall_nonfinite=n_wall_nonfinite, wall_bigdH=n_wall_bigdH,
                     n_ancestral_lines=int(np.unique(anc).size), hours=round((time.time() - t0) / 3600., 2),
                     n_grad=ng_tot, rewhiten=rw_info, dr=dr_info, W=W, sec_moves=round(t_moves), **_pc))
            return
        stage += 1
        jitter_diag = jdiag(jl) if MOVE == 'hmc' else None
        if b < 1.0:
            ESSF = min(.8, ESSF + .1) if ar < ACCLOW else max(ESS0, ESSF - .05)
        save()
        log(dict(stage='smc_stage', n_stage=stage, b=b, logZ=logZ, accept=round(ar, 3), h=round(h, 4), unique_after_resample=nuniq,
                 U_q=[round(float(np.percentile(Uv, q)), 2) for q in (5, 50, 95)], u_rms=round(float(np.sqrt((u ** 2).mean())), 4),
                 sec=round(time.time() - ts), hours=round((time.time() - t0) / 3600., 2),
                 n_ancestral_lines=int(np.unique(anc).size), mix_share=float(comp.mean()),
                 frozen=int((~moved).sum()), extra_sweeps=n_extra, ess_target_next=ESSF, wall_nonfinite=n_wall_nonfinite, wall_bigdH=n_wall_bigdH,
                 distinct_after_moves=int(np.unique(np.round(u, 12), axis=0).shape[0]), logZ_abs=absZ(logZ), jmin=JMIN, jfull=JFULL, jitter=jitter_diag,
                 n_grad=ng_tot, rewhiten=rw_info, dr=dr_info, jump=jump_info, W=W, sweeps=_sw, sec_moves=round(t_moves), **_pc))
        if POCK:
            record_pockets(stage, b, anc)
        if b >= 1.0:
            X = xc[None] + u @ Lw.T
            np.savez_compressed(out / 'smc_final.npz', x=X, U=Uv + U0, logZ=logZ, logZ_abs=absZ(logZ), n_coords=nc, anc=anc, comp=comp)
            log(dict(stage='smc_done', logZ=logZ, logZ_abs=absZ(logZ), stages=stage, n_ancestral_lines=int(np.unique(anc).size),
                     hours=round((time.time() - t0) / 3600., 2))); return
    log(dict(stage='smc_time_limit', b=b, n_stage=stage))


L.run_hmc = worker_entry if os.environ.get('SMC_WORKER_RANK') else run_smc
if __name__ == '__main__':
    sys.argv = ['laplace_fit_diag.py'] + sys.argv[1:]
    L.main()
