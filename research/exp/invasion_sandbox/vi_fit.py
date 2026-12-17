"""vi_fit.py (12-03): variational approximations of the final-model posterior on the SAME target and coordinates as the SMC-HMC
posterior of record (W3_R1, laplace_fit_smc_pws9.py). Plan: DESK_REFIT_PLAN_2026-12.md 'VI vs SMC-HMC posterior comparison';
pre-registration: SANDBOX_INVASION_SHAPE_2026-11.md (VI comparison, 12-03).

Usage = the SMC runner's: python vi_fit.py <laplace_fit_diag args incl. --hmc --init MAP --out DIR --seed S>, with the SMC's env
(SMC_FIX_TAIL, HMC_TAIL_PRIOR, HOUFIN_* ...). laplace_fit_diag.main() builds parts/coords/x0 exactly as for the SMC; this file then
replaces run_hmc by run_vi.

Target (identical to the SMC): laplace_fit_smc_pws9._maybe_reduce (SMC_FIX_TAIL held sites) -> build_target (potential_b incl.
HMC_TAIL_PRIOR) -> Evaluator (Ux / vgx: x = xc + Lw u). xc, Lw are rebuilt from the SMC's own reference file (VI_MASS =
SMC_W3_R1/smc_mass.npz): xc = x0 (re-optimised mode), Lw = V diag(1/sqrt(max(|ev|, SMC_FLOOR))) diag(cal_s). Every family is
defined in u; log p(u) = -Ux(u) (+ const).

VI_METHOD:
  smoke       U(x) at the SMC reference and at every smc_final particle vs the SMC's stored U; timing of value / value+grad;
              5 steps of every family and a 10-iterate Pathfinder (plumbing only).
  laplace     N(0, diag(1/cal^2)) in u (= N(x0, H^-1) with the SMC's eigenvalue floor); eval phase only.
  mf fr lr flow   reparameterised reverse-KL ADVI, Adam, pilot step-size choice, then the main run (budget VI_BUDGET).
  pathfinder  multi-path Pathfinder (Zhang et al. 2022), VI_PF_PATHS paths; draws with and without PSIS resampling.
  fkl_flow    flow fitted by forward KL to the SMC particles (upper-bound reference only; uses the SMC answer); eval phase only.
  renyi       Renyi alpha (VI_ALPHA, default .5) fine-tuning of a finished flow (VI_FROM = its state.pkl), K = VI_K samples/step.
Eval phase (all methods): VI_NEVAL draws from q, value-only U for each -> draws.npz (u, x, logq_u, U_abs) and PSIS k-hat.
Resumable: state.pkl every VI_CKPT steps (theta, Adam state, step, phase, pilot results, trace position); RNG keyed per step.
"""
import json, os, sys, time, pickle
from pathlib import Path
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import laplace_fit_smc_pws9 as S
import vi_lib
L = S.L

N_FULL_SMC = 432


# ------------------------------------------------------------------------------------------------ families (JAX)
def make_family(kind, n, jax, jnp, seed, cal, rank=10, n_layers=6, hidden=128, cap=3.0, m_init=None):
    """Returns dict(init=theta0, n_eps, fwd(theta, eps) -> (u, logq), name). theta0 = the Laplace approximation in u:
    N(0, diag(1/cal^2)). log q by change of variables (exact). m_init (mf / flow only; VI_INIT_GAUGE, vi_gauge.py): initial mean
    in u instead of 0 (None = unchanged)."""
    rho0 = -jnp.log(jnp.asarray(cal))
    lg2pi = 0.5 * n * np.log(2 * np.pi)

    def logn(e):
        return -0.5 * jnp.sum(e ** 2) - 0.5 * e.size * np.log(2 * np.pi)
    if kind == 'mf':
        th = dict(m=jnp.zeros(n) if m_init is None else jnp.asarray(m_init), rho=rho0)
        def fwd(t, e):
            return t['m'] + jnp.exp(t['rho']) * e, logn(e) - jnp.sum(t['rho'])
        return dict(init=th, n_eps=n, fwd=fwd)
    if kind == 'fr':
        # fr v2 (12-04): VI_FR_INIT = state.pkl of a finished mf run -> (m, rho) warm start (fr_s1 cold start: KL gap 13,673, bias .58 sd)
        m0, r0 = jnp.zeros(n), rho0
        if os.environ.get('VI_FR_INIT'):
            src = pickle.load(open(os.environ['VI_FR_INIT'], 'rb'))
            if src.get('phase') != 'done':
                raise SystemExit('REFUSE: VI_FR_INIT run is not finished')
            m0, r0 = jnp.asarray(src['theta']['m']), jnp.asarray(src['theta']['rho'])
        th = dict(m=m0, rho=r0, Lo=jnp.zeros((n, n)))
        def fwd(t, e):
            Lm = jnp.tril(t['Lo'], -1) + jnp.diag(jnp.exp(t['rho']))
            return t['m'] + Lm @ e, logn(e) - jnp.sum(t['rho'])
        return dict(init=th, n_eps=n, fwd=fwd)
    if kind == 'lr':
        r = rank; key = jax.random.PRNGKey(seed)
        th = dict(m=jnp.zeros(n), rho=rho0, B=1e-2 * jax.random.normal(key, (n, r)))
        def fwd(t, e):
            u = t['m'] + jnp.exp(t['rho']) * e[:n] + t['B'] @ e[n:]
            Sig = jnp.diag(jnp.exp(2 * t['rho'])) + t['B'] @ t['B'].T
            C = jnp.linalg.cholesky(Sig)
            z = jax.scipy.linalg.solve_triangular(C, u - t['m'], lower=True)
            return u, -0.5 * jnp.sum(z ** 2) - jnp.sum(jnp.log(jnp.diag(C))) - lg2pi
        return dict(init=th, n_eps=n + r, fwd=fwd)
    if kind == 'flow':
        # RealNVP: eps -> n_layers affine couplings (fixed random permutation before each; tanh-capped log-scales; zero-init output
        # layer = identity at init) -> elementwise affine (m, exp rho) initialised at the Laplace approximation.
        # flow v2 (12-03, after flow_s1 diverged: 9,714 / 10,000 steps non-finite): Adam moves every one of the ~55k zero-init output
        # weights by ~lr per step, so the uncapped shifts and the e^3-per-layer scales sent draws far into the non-finite region within
        # ~100 steps. Env (defaults = v1): VI_FLOW_CAP log-scale cap per layer; VI_FLOW_SHCAP shift cap (tanh, standardised units;
        # 0 = uncapped); VI_FLOW_OUTSCALE multiplies the coupling output (smaller effective Adam step on it); VI_FLOW_INIT = state.pkl of a
        # finished mf run whose (m, rho) become the base affine (the flow then learns only the non-Gaussian correction).
        cap = float(os.environ.get('VI_FLOW_CAP', cap)); shcap = float(os.environ.get('VI_FLOW_SHCAP', 0))
        osc = float(os.environ.get('VI_FLOW_OUTSCALE', 1.0))
        rng = np.random.default_rng([seed, 77]); h = n // 2
        perms = [rng.permutation(n) for _ in range(n_layers)]
        def dense(k, i, o, zero=False):
            if zero:
                return dict(W=jnp.zeros((i, o)), b=jnp.zeros(o))
            return dict(W=jax.random.normal(k, (i, o)) * np.sqrt(1.0 / i), b=jnp.zeros(o))
        keys = jax.random.split(jax.random.PRNGKey(seed), 3 * n_layers)
        layers = [dict(l1=dense(keys[3 * j], h, hidden), l2=dense(keys[3 * j + 1], hidden, hidden),
                       l3=dense(keys[3 * j + 2], hidden, 2 * (n - h), zero=True)) for j in range(n_layers)]
        m0, r0 = (jnp.zeros(n) if m_init is None else jnp.asarray(m_init)), rho0
        if os.environ.get('VI_FLOW_INIT'):
            if m_init is not None:
                raise SystemExit('REFUSE: VI_INIT_GAUGE and VI_FLOW_INIT both set (two initial means)')
            src = pickle.load(open(os.environ['VI_FLOW_INIT'], 'rb'))
            if src.get('phase') != 'done':
                raise SystemExit('REFUSE: VI_FLOW_INIT run is not finished')
            m0, r0 = jnp.asarray(src['theta']['m']), jnp.asarray(src['theta']['rho'])
        th = dict(m=m0, rho=r0, layers=layers)
        def fwd(t, e):
            z = e; ld = 0.0
            for j, lay in enumerate(t['layers']):
                z = z[perms[j]]
                a_, b_ = z[:h], z[h:]
                hh = jnp.tanh(a_ @ lay['l1']['W'] + lay['l1']['b'])
                hh = jnp.tanh(hh @ lay['l2']['W'] + lay['l2']['b'])
                o = osc * (hh @ lay['l3']['W'] + lay['l3']['b'])
                s = cap * jnp.tanh(o[:n - h] / cap); sh = o[n - h:]
                if shcap > 0:
                    sh = shcap * jnp.tanh(sh / shcap)
                b_ = b_ * jnp.exp(s) + sh; ld = ld + jnp.sum(s)
                z = jnp.concatenate([a_, b_])
            return t['m'] + jnp.exp(t['rho']) * z, logn(e) - ld - jnp.sum(t['rho'])
        return dict(init=th, n_eps=n, fwd=fwd)
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ helpers
def jlog(out, row):
    row = dict(row, t=round(time.time(), 1))
    with open(out / 'trace.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def save_pickle(path, obj):
    tmp = str(path) + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def to_np(tree, jax):
    return jax.tree_util.tree_map(lambda v: np.asarray(v), tree)


class Counter:
    def __init__(self, ev):
        self.ev = ev; self.n_val = 0; self.t_grad = 0.0; self.t_val = 0.0; self.n_grad_extra = 0

    def vg(self, u):
        t = time.time(); U, g = self.ev.vgx(np.asarray(u, np.float64)); self.t_grad += time.time() - t
        return U, g

    def val(self, u):
        t = time.time(); U = self.ev.Ux(np.asarray(u, np.float64)); self.t_val += time.time() - t; self.n_val += 1
        return U

    @property
    def n_grad(self):
        return self.ev.n_grad


# ------------------------------------------------------------------------------------------------ ADVI / flow (reverse KL)
def advi(kind, fam, C, out, seed, jax, jnp, state_path, budget, cfg):
    import optax
    n_eps = fam['n_eps']
    fwd = jax.jit(fam['fwd'])

    def _bwd(t, e, g_u):
        (u, lq), vjp = jax.vjp(lambda tt: fam['fwd'](tt, e), t)
        return vjp((g_u, -jnp.ones_like(lq)))[0]                                  # d/dtheta [log p(u(theta)) - log q]
    bwd = jax.jit(_bwd)
    LRS = cfg['lrs']; PILOT = cfg['pilot']; CLIP = cfg['clip']
    st = pickle.load(open(state_path, 'rb')) if state_path.exists() else None
    if st is None:
        st = dict(phase='pilot', j_lr=0, step=0, theta=to_np(fam['init'], jax), opt=None, pilot=[], ng_used=0, nonfin=0, elbos=[])
    unravel = None

    def make_opt(lr, n_steps):
        sch = optax.cosine_decay_schedule(lr, max(n_steps, 1), alpha=0.1) if n_steps > 0 else lr
        return optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(sch))
    t_last = time.time()
    while True:
        if st['phase'] == 'pilot':
            if st['j_lr'] >= len(LRS):
                best = int(np.argmax([p['elbo_tail'] for p in st['pilot']]))
                st.update(phase='main', lr=LRS[best], step=0, theta=to_np(fam['init'], jax), opt=None, elbos=[],
                          n_main=budget - st['ng_used'])
                jlog(out, dict(stage='pilot_choice', lr=LRS[best], pilot=st['pilot'], ng_used=st['ng_used'], n_main=st['n_main']))
                continue
            lr = LRS[st['j_lr']]; n_steps = PILOT; ph_key = 100 + st['j_lr']
        elif st['phase'] == 'main':
            lr = st['lr']; n_steps = st['n_main']; ph_key = 200
        else:
            break
        opt = make_opt(lr, n_steps if st['phase'] == 'main' else 0)
        theta = jax.tree_util.tree_map(jnp.asarray, st['theta'])
        ostate = opt.init(theta) if st['opt'] is None else jax.tree_util.tree_map(jnp.asarray, st['opt'])
        while st['step'] < n_steps:
            k = st['step']; rng = np.random.default_rng([seed, ph_key, k])
            e = jnp.asarray(rng.standard_normal(n_eps))
            u, lq = fwd(theta, e); u = np.asarray(u, np.float64); lq = float(lq)
            U, gu = C.vg(u); st['ng_used'] += 1
            ok = np.isfinite(U) and np.all(np.isfinite(gu)) and np.isfinite(lq)
            if ok:
                g = bwd(theta, e, jnp.asarray(-gu))
                gn = jax.tree_util.tree_map(lambda v: -v, g)                         # minimise -ELBO
                if all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree_util.tree_leaves(gn)):
                    upd, ostate = opt.update(gn, ostate, theta); theta = optax.apply_updates(theta, upd)
                else:
                    ok = False
            if not ok:
                st['nonfin'] += 1
            st['elbos'].append(float(-U - lq) if ok else None)
            st['step'] += 1
            if st['step'] % cfg['log_every'] == 0 or st['step'] == n_steps:
                tail = [v for v in st['elbos'][-cfg['log_every']:] if v is not None]
                jlog(out, dict(stage='advi', method=kind, phase=st['phase'], lr=lr, step=st['step'], n_steps=n_steps,
                               elbo_mean=float(np.mean(tail)) if tail else None, elbo_sd=float(np.std(tail)) if tail else None,
                               n_nonfinite=st['nonfin'], ng_used=st['ng_used'], sec_per_step=round((time.time() - t_last) / cfg['log_every'], 3)))
                t_last = time.time()
            if st['step'] % cfg['ckpt'] == 0 or st['step'] == n_steps:
                st['theta'] = to_np(theta, jax); st['opt'] = to_np(ostate, jax); save_pickle(state_path, st)
        st['theta'] = to_np(theta, jax); st['opt'] = None
        if st['phase'] == 'pilot':
            tail = [v for v in st['elbos'][-cfg['pilot_tail']:] if v is not None]
            okv = bool(tail) and len(tail) >= cfg.get('pilot_minvalid', 0.0) * cfg['pilot_tail']   # VI_PILOT_MINVALID (default 0 = v1)
            st['pilot'].append(dict(lr=lr, elbo_tail=float(np.mean(tail)) if okv else -np.inf, n_valid=len(tail)))
            jlog(out, dict(stage='pilot_done', lr=lr, elbo_tail=st['pilot'][-1]['elbo_tail'], ng_used=st['ng_used']))
            st.update(j_lr=st['j_lr'] + 1, step=0, theta=to_np(fam['init'], jax), elbos=[])
        else:
            st['phase'] = 'done'
        save_pickle(state_path, st)
    return jax.tree_util.tree_map(jnp.asarray, st['theta']), st


def renyi(fam, theta0, C, out, seed, jax, jnp, state_path, budget, cfg):
    """VR bound (Li & Turner 2016), alpha in (0,1): gradient = sum_k wbar_k grad_theta[log p - log q](u_k),
    wbar ~ exp((1-alpha)(log p - log q)) normalised over the K samples of the step."""
    import optax
    alpha = cfg['alpha']; K = cfg['K']; n_eps = fam['n_eps']; fwd = jax.jit(fam['fwd'])

    def _bwd(t, e, g_u):
        (u, lq), vjp = jax.vjp(lambda tt: fam['fwd'](tt, e), t)
        return vjp((g_u, -jnp.ones_like(lq)))[0]
    bwd = jax.jit(_bwd)
    n_steps = budget // K
    st = pickle.load(open(state_path, 'rb')) if state_path.exists() else dict(phase='renyi', step=0, theta=to_np(theta0, jax), opt=None,
                                                                              ng_used=0, nonfin=0, vals=[])
    opt = optax.chain(optax.clip_by_global_norm(cfg['clip']), optax.adam(optax.cosine_decay_schedule(cfg['lr'], n_steps, alpha=0.1)))
    theta = jax.tree_util.tree_map(jnp.asarray, st['theta'])
    ostate = opt.init(theta) if st['opt'] is None else jax.tree_util.tree_map(jnp.asarray, st['opt'])
    t_last = time.time()
    while st['step'] < n_steps:
        rng = np.random.default_rng([seed, 300, st['step']]); es = []; lws = []; gus = []
        for k in range(K):
            e = jnp.asarray(rng.standard_normal(n_eps)); u, lq = fwd(theta, e)
            U, gu = C.vg(np.asarray(u, np.float64)); st['ng_used'] += 1
            if np.isfinite(U) and np.all(np.isfinite(gu)):
                es.append(e); lws.append(-U - float(lq)); gus.append(gu)
            else:
                st['nonfin'] += 1
        if es:
            lw = np.array(lws); a_ = (1 - alpha) * lw; wb = np.exp(a_ - a_.max()); wb /= wb.sum()
            g = None
            for e, gu, w in zip(es, gus, wb):
                gi = bwd(theta, e, jnp.asarray(-gu))
                g = jax.tree_util.tree_map(lambda v: -w * v, gi) if g is None else jax.tree_util.tree_map(lambda a, v: a - w * v, g, gi)
            upd, ostate = opt.update(g, ostate, theta); theta = optax.apply_updates(theta, upd)
            m = a_.max(); st['vals'].append(float((m + np.log(np.mean(np.exp(a_ - m)))) / (1 - alpha)))   # VR bound estimate
        st['step'] += 1
        if st['step'] % cfg['log_every'] == 0 or st['step'] == n_steps:
            tail = st['vals'][-cfg['log_every']:]
            jlog(out, dict(stage='renyi', step=st['step'], n_steps=n_steps, vr_mean=float(np.mean(tail)) if tail else None,
                           ng_used=st['ng_used'], n_nonfinite=st['nonfin'], sec_per_step=round((time.time() - t_last) / cfg['log_every'], 2)))
            t_last = time.time()
        if st['step'] % max(1, cfg['ckpt'] // K) == 0 or st['step'] == n_steps:
            st['theta'] = to_np(theta, jax); st['opt'] = to_np(ostate, jax); save_pickle(state_path, st)
    st['phase'] = 'done'; st['theta'] = to_np(theta, jax); save_pickle(state_path, st)
    return theta, st


def fkl_flow(fam, Usmc, out, seed, jax, jnp, cfg):
    """Forward KL: maximise sum_i log q(u_i) over the SMC particles (inverse pass by bisection-free design: the flow is fitted by
    maximising log q via the change of variables requires T^-1; RealNVP couplings are invertible in closed form)."""
    import optax
    n = Usmc.shape[1]
    # inverse of make_family('flow') fwd, rebuilt here with the same permutations / caps
    rng = np.random.default_rng([seed, 77]); h = n // 2; perms = [rng.permutation(n) for _ in range(cfg['n_layers'])]
    cap = 3.0

    def logq(t, u):
        z = (u - t['m']) * jnp.exp(-t['rho']); ld = jnp.sum(t['rho'])
        for j in reversed(range(len(t['layers']))):
            lay = t['layers'][j]
            a_, b_ = z[:h], z[h:]
            hh = jnp.tanh(a_ @ lay['l1']['W'] + lay['l1']['b']); hh = jnp.tanh(hh @ lay['l2']['W'] + lay['l2']['b'])
            o = hh @ lay['l3']['W'] + lay['l3']['b']; s = cap * jnp.tanh(o[:n - h] / cap); sh = o[n - h:]
            b_ = (b_ - sh) * jnp.exp(-s); ld = ld + jnp.sum(s)
            z = jnp.concatenate([a_, b_]); inv = np.argsort(perms[j]); z = z[inv]
        return -0.5 * jnp.sum(z ** 2) - 0.5 * n * np.log(2 * np.pi) - ld
    X = jnp.asarray(Usmc)
    def loss(t):
        return -jnp.mean(jax.vmap(lambda u: logq(t, u))(X)) + cfg['l2'] * sum(jnp.sum(l['l1']['W'] ** 2) + jnp.sum(l['l2']['W'] ** 2) + jnp.sum(l['l3']['W'] ** 2) for l in t['layers'])
    # init: Gaussian part at the SMC particle moments (diagonal), couplings at identity
    th = fam['init']; th = dict(th, m=jnp.asarray(Usmc.mean(0)), rho=jnp.log(jnp.asarray(Usmc.std(0)) + 1e-6))
    opt = optax.adam(cfg['lr']); os_ = opt.init(th); vg = jax.jit(jax.value_and_grad(loss))
    for k in range(cfg['steps']):
        v, g = vg(th); upd, os_ = opt.update(g, os_, th); th = optax.apply_updates(th, upd)
        if k % 200 == 0 or k == cfg['steps'] - 1:
            jlog(out, dict(stage='fkl', step=k, nll=float(v)))
    return th, logq


# ------------------------------------------------------------------------------------------------ Pathfinder (Zhang et al. 2022)
def lbfgs_inv_hessian(S_, Y_, alpha):
    """BNS compact inverse BFGS with H0 = diag(alpha): H = H0 + W M W^T, W = [S, H0 Y]."""
    S_ = np.asarray(S_).T; Y_ = np.asarray(Y_).T                                       # n x m
    m = S_.shape[1]
    H0Y = alpha[:, None] * Y_
    SY = S_.T @ Y_; R = np.triu(SY); D = np.diag(np.diag(SY))
    Ri = np.linalg.inv(R)
    M = np.block([[Ri.T @ (D + Y_.T @ H0Y) @ Ri, -Ri.T], [-Ri, np.zeros((m, m))]])
    W = np.hstack([S_, H0Y])
    H = np.diag(alpha) + W @ M @ W.T
    return .5 * (H + H.T)


def pathfinder_path(C, u0, J, Lmax, K, rng, log, gtol):
    from scipy.optimize import minimize
    cache = {}
    def fg(x):
        U, g = C.vg(x)
        if not np.isfinite(U) or not np.all(np.isfinite(g)):
            return 1e300, np.zeros_like(x)
        cache[x.tobytes()] = (U, g.copy()); return U, g
    xs = [np.asarray(u0, np.float64)]; U0_, g0_ = fg(xs[0]); gs = [g0_]; Us = [U0_]
    def cb(xk):
        key = np.asarray(xk, np.float64).tobytes()
        if key in cache:
            U, g = cache[key]
        else:
            U, g = fg(np.asarray(xk, np.float64))
        xs.append(np.asarray(xk, np.float64).copy()); gs.append(g); Us.append(U)
    res = minimize(fg, xs[0], jac=True, method='L-BFGS-B', callback=cb,
                   options=dict(maxiter=Lmax, maxcor=J, gtol=gtol, ftol=1e-12, maxfun=4 * Lmax))
    n = xs[0].size; alpha = np.ones(n); Sh, Yh = [], []
    best = None; elbos = []
    for l in range(1, len(xs)):
        s = xs[l] - xs[l - 1]; y = gs[l] - gs[l - 1]                                    # gradients of U = -log p
        b = float(y @ s)
        if b > 2.2e-16 * float(y @ y):
            Sh.append(s); Yh.append(y); Sh = Sh[-J:]; Yh = Yh[-J:]
            a = float(y @ (alpha * y)); c = float(s @ (s / alpha))
            inv_new = a / (b * alpha) + y ** 2 / b - a * (s / alpha) ** 2 / (b * c)
            al_new = 1.0 / inv_new
            if np.all(np.isfinite(al_new)) and np.all(al_new > 0):
                alpha = al_new
        if not Sh:
            continue
        try:
            H = lbfgs_inv_hessian(Sh, Yh, alpha); Ch = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            continue
        mu = xs[l] - H @ gs[l]
        z = rng.standard_normal((K, n)); draws = mu[None] + z @ Ch.T
        lq = -0.5 * (z ** 2).sum(1) - np.log(np.diag(Ch)).sum() - 0.5 * n * np.log(2 * np.pi)
        Uv = np.array([C.val(d) for d in draws])
        e = float(np.mean(-Uv - lq)) if np.all(np.isfinite(Uv)) else -np.inf
        elbos.append((l, e))
        if best is None or e > best[1]:
            best = (l, e, mu, Ch)
    log(dict(stage='pf_path', n_iter=len(xs) - 1, lbfgs_msg=str(res.message), U_start=float(Us[0]), U_end=float(Us[-1]),
             best_l=None if best is None else best[0], best_elbo=None if best is None else best[1],
             elbo_trace=[(int(l), round(float(e), 3)) for l, e in elbos[::max(1, len(elbos) // 40)]]))
    return best, elbos


# ------------------------------------------------------------------------------------------------ main entry (replaces run_hmc)
def run_vi(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):
    parts, x0 = S._maybe_reduce(a, parts, coords, x0, jnp)
    METHOD = os.environ['VI_METHOD']; SEED = int(a.seed)
    out = Path(os.environ['VI_DIR']); out.mkdir(parents=True, exist_ok=True)
    mass = np.load(os.environ['VI_MASS'])
    if not np.allclose(mass['x0_init'], np.asarray(x0, np.float64)):
        raise SystemExit('REFUSE: --init does not reproduce the SMC reference file x0_init (not the same target start)')
    names = list(coords.names) + ([] if a.fix_sigma else ['log_sigma'])
    if [str(s) for s in mass['names']] != names:
        raise SystemExit(f'REFUSE: coordinate names differ from smc_mass.npz')
    tg = S.build_target(a, parts, coords, jax, jnp)
    n = int(np.asarray(x0).size)
    # 12-04 (LGz port): the coordinate count is checked against the given reference file (and VI_N_EXPECT when set), not the W3_R1
    # constant; for the W3_R1 file (432 everywhere) this is the old check
    n_ref = {k: int(np.asarray(mass[k]).shape[0]) for k in ('x0_init', 'x0', 'eig_ev', 'cal_s')}
    if any(v != n for v in n_ref.values()) or np.asarray(mass['eig_V']).shape != (n, n):
        raise SystemExit(f'REFUSE: {n} sampled coordinates, the reference file has {n_ref} / eig_V {np.asarray(mass["eig_V"]).shape}')
    if os.environ.get('VI_N_EXPECT') and n != int(os.environ['VI_N_EXPECT']):
        raise SystemExit(f'REFUSE: {n} sampled coordinates, VI_N_EXPECT = {os.environ["VI_N_EXPECT"]}')
    FLOOR = float(os.environ.get('SMC_FLOOR', 1.0))
    ev, V, cal = mass['eig_ev'], mass['eig_V'], mass['cal_s']
    Lw = V / np.sqrt(np.maximum(np.abs(ev), FLOOR))[None, :] * np.asarray(cal)[None, :]
    xc = np.asarray(mass['x0'], np.float64)
    U0 = float(tg['pot'](jnp.asarray(xc), tg['big']))
    logdetLw = float(np.linalg.slogdet(Lw)[1])
    E = S.Evaluator(tg, jax, jnp, xc, Lw, U0, True); C = Counter(E)
    log = lambda row: jlog(out, row)
    if not (out / 'labels.json').exists():
        labs, lok = S.element_labels(coords, parts, a, n)
        json.dump(dict(labels=labs, ok=bool(lok), n_model=int(tg['nc'])), open(out / 'labels.json', 'w'))
    log(dict(stage='vi_start', method=METHOD, seed=SEED, n=n, U0=U0, ref_U=float(mass['ref_U']), U0_minus_refU=U0 - float(mass['ref_U']),
             floor=FLOOR, logdetLw=logdetLw, hmc_tail_prior=os.environ.get('HMC_TAIL_PRIOR'), fix_tail=os.environ.get('SMC_FIX_TAIL'),
             code=os.environ.get('TAKEOVER_CODE_ROOT'), host=os.uname().nodename, cuda=os.environ.get('CUDA_VISIBLE_DEVICES')))
    budget = int(os.environ.get('VI_BUDGET', 10000)); NEVAL = int(os.environ.get('VI_NEVAL', 1000))
    cfg = dict(lrs=[float(v) for v in os.environ.get('VI_LRS', '0.003,0.01,0.03').split(',')], pilot=int(os.environ.get('VI_PILOT', 200)),
               pilot_tail=int(os.environ.get('VI_PILOT_TAIL', 100)), clip=float(os.environ.get('VI_CLIP', 100.)),
               log_every=int(os.environ.get('VI_LOG_EVERY', 50)), ckpt=int(os.environ.get('VI_CKPT', 100)),
               pilot_minvalid=float(os.environ.get('VI_PILOT_MINVALID', 0)))
    state_path = out / 'state.pkl'
    t_fit0 = time.time(); ng_fit0 = E.n_grad

    def eval_phase(sample_fn, tag='', extra=None):
        """sample_fn(rng, N) -> (u (N,n), logq_u (N,)). Value-only U for every draw; PSIS."""
        dpath = out / f'draws{tag}.npz'
        if dpath.exists():
            return dict(np.load(dpath))
        rng = np.random.default_rng([SEED, 900]); u, lq = sample_fn(rng, NEVAL)
        extra = dict(extra or {}, **getattr(sample_fn, 'extra', {}))
        tv = time.time(); Uv = np.array([C.val(r) for r in u]); tv = time.time() - tv
        X = xc[None] + u @ Lw.T
        lw = -Uv - lq; lws, k = vi_lib.psis(lw)
        fin = np.isfinite(Uv)
        elbo_u = float(np.mean(lw[fin])); elbo_abs = elbo_u - U0 + logdetLw
        res = dict(u=u, x=X, logq_u=lq, U_abs=Uv + U0, logw=lw, logw_psis=lws, k_hat=k, elbo_abs=elbo_abs, n_nonfinite=int((~fin).sum()))
        if extra:
            res.update(extra)
        np.savez_compressed(dpath, **res)
        log(dict(stage='eval', tag=tag, n=NEVAL, k_hat=k, elbo_abs=elbo_abs, n_nonfinite=int((~fin).sum()), psis_ess=vi_lib.ess_from_logw(lws),
                 sec_values=round(tv, 1), sec_per_value=round(tv / max(NEVAL, 1), 3)))
        return res

    def finish(extra):
        r = dict(method=METHOD, seed=SEED, budget=budget, n_grad_fit=E.n_grad - ng_fit0, n_val=C.n_val, sec_total=round(time.time() - t_fit0, 1),
                 sec_grad=round(C.t_grad, 1), sec_val=round(C.t_val, 1), host=os.uname().nodename, **extra)
        json.dump(r, open(out / 'result.json', 'w'), indent=1, default=float); log(dict(stage='vi_done', **r))

    if METHOD == 'smoke':
        if os.environ.get('VI_SMC_FINAL'):
            z = np.load(os.environ['VI_SMC_FINAL']); X = np.asarray(z['x'], np.float64); Us = np.asarray(z['U'], np.float64)
            tv = time.time(); Ud = np.array([float(tg['pot'](jnp.asarray(x), tg['big'])) for x in X]); tv = time.time() - tv
            uu = np.linalg.solve(Lw, (X - xc[None]).T).T
            Uu = np.array([C.val(r) for r in uu]) + U0
            log(dict(stage='smoke_U', U0=U0, ref_U=float(mass['ref_U']), d_U0_refU=U0 - float(mass['ref_U']),
                     max_abs_dU_direct=float(np.max(np.abs(Ud - Us))), max_abs_dU_via_u=float(np.max(np.abs(Uu - Us))),
                     max_rel_dU=float(np.max(np.abs(Ud - Us) / np.abs(Us))), first=[(float(a_), float(b_)) for a_, b_ in zip(Us[:4], Ud[:4])],
                     sec_per_value=round(tv / len(X), 3), u_rms=float(np.sqrt((uu ** 2).mean()))))
        else:   # 12-04: no SMC particles (new model): U at the --init MAP and the reference point vs the file; draws from the Laplace q
            xi = np.asarray(x0, np.float64); tv = time.time(); U_init = float(tg['pot'](jnp.asarray(xi), tg['big'])); tv = time.time() - tv
            lj = float(coords.log_jacobian(jnp.asarray(xi[:tg['nc']])))
            npt = int(os.environ.get('VI_SMOKE_NPTS', 10))
            uu = np.random.default_rng([SEED, 3]).standard_normal((npt, n)) / np.asarray(cal)[None]
            log(dict(stage='smoke_U_noparticles', U0=U0, ref_U=float(mass['ref_U']), d_U0_refU=U0 - float(mass['ref_U']), U_init=U_init,
                     ref_U_init=float(mass['ref_U_init']) if 'ref_U_init' in mass.files else None, log_jacobian_init=lj,
                     U_init_plus_logjac=U_init + lj, sec_per_value=round(tv, 3)))
        tg_ = time.time()
        for i in range(len(uu[:10])):
            U, g = C.vg(uu[i])
            if not os.environ.get('VI_SMC_FINAL'):
                log(dict(stage='smoke_grad', i=i, U=float(U), grad_finite=bool(np.all(np.isfinite(g))), grad_norm=float(np.linalg.norm(g))))
        tg_ = (time.time() - tg_) / len(uu[:10])
        log(dict(stage='smoke_time', sec_per_grad=round(tg_, 3), grad_finite=bool(np.all(np.isfinite(g))), grad_norm=float(np.linalg.norm(g))))
        for kind in [k for k in os.environ.get('VI_SMOKE_FAMILIES', 'mf,fr,lr,flow').split(',') if k]:
            fam = make_family(kind, n, jax, jnp, SEED, cal)
            sp = out / f'smoke_state_{kind}.pkl'
            th, st = advi(kind, fam, C, out, SEED, jax, jnp, sp, 12, dict(cfg, lrs=[0.01], pilot=3, pilot_tail=3, log_every=3, ckpt=3))
            log(dict(stage='smoke_family', kind=kind, steps_ok=len([v for v in st['elbos'] if v is not None]), nonfin=st['nonfin']))
        if os.environ.get('VI_SMOKE_PF', '1') == '1':
            best, _ = pathfinder_path(C, np.random.default_rng([SEED, 1]).standard_normal(n), 6, 10, 3, np.random.default_rng(5), log, 1e-3)
        finish(dict(smoke=True))
        return

    if METHOD == 'laplace':
        sd = 1.0 / np.asarray(cal)
        def samp(rng, N):
            zz = rng.standard_normal((N, n)); u = zz * sd[None]
            return u, -0.5 * (zz ** 2).sum(1) + np.log(np.asarray(cal)).sum() - 0.5 * n * np.log(2 * np.pi)
        r = eval_phase(samp); finish(dict(k_hat=r['k_hat'], elbo_abs=r['elbo_abs'])); return

    if METHOD in ('mf', 'fr', 'lr', 'flow'):
        m_init = None
        if os.environ.get('VI_INIT_GAUGE') == '1':   # 12-04 vi_gauge.py: start on the amplitude-factor gauge at the Laplace-marginal scale
            if METHOD not in ('mf', 'flow'):
                raise SystemExit('REFUSE: VI_INIT_GAUGE is wired for mf and flow only')
            import vi_gauge
            from harness import ap as _ap
            _gs = vi_gauge.gauge_shift(xc, Lw, S.element_labels(coords, parts, a, n)[0], np.asarray(mass['H'], np.float64), _ap)
            m_init = _gs['u']
            log(dict(stage='vi_init_gauge', lam=_gs['lam'], lam_profile=_gs['lam_profile'], w_before=_gs['w_before'].tolist(),
                     w_after=_gs['w_after'].tolist(), u_norm=float(np.linalg.norm(m_init)), U_shift=float(C.val(m_init))))
        fam = make_family(METHOD, n, jax, jnp, SEED, cal, rank=int(os.environ.get('VI_RANK', 10)),
                          n_layers=int(os.environ.get('VI_FLOW_LAYERS', 6)), hidden=int(os.environ.get('VI_FLOW_HIDDEN', 128)),
                          m_init=m_init)
        th, st = advi(METHOD, fam, C, out, SEED, jax, jnp, state_path, budget, cfg)
        fwd = jax.jit(fam['fwd'])
        def samp(rng, N):
            us, lqs = [], []
            for _ in range(N):
                u, lq = fwd(th, jnp.asarray(rng.standard_normal(fam['n_eps']))); us.append(np.asarray(u, np.float64)); lqs.append(float(lq))
            return np.stack(us), np.array(lqs)
        r = eval_phase(samp)
        finish(dict(k_hat=r['k_hat'], elbo_abs=r['elbo_abs'], lr=st.get('lr'), pilot=st['pilot'], ng_used=st['ng_used'], nonfin=st['nonfin']))
        return

    if METHOD == 'renyi':
        fam = make_family('flow', n, jax, jnp, SEED, cal, n_layers=int(os.environ.get('VI_FLOW_LAYERS', 6)), hidden=int(os.environ.get('VI_FLOW_HIDDEN', 128)))
        src = pickle.load(open(os.environ['VI_FROM'], 'rb'))
        if src.get('phase') != 'done':
            raise SystemExit('REFUSE: VI_FROM flow is not finished')
        th0 = jax.tree_util.tree_map(jnp.asarray, src['theta'])
        # pre-registered: lr = 0.3 x the reverse-KL flow's pilot-chosen lr (fine-tuning), cosine decay to 0.1x
        rc = dict(alpha=float(os.environ.get('VI_ALPHA', .5)), K=int(os.environ.get('VI_K', 8)), lr=0.3 * float(src['lr']),
                  clip=cfg['clip'], log_every=10, ckpt=cfg['ckpt'])
        th, st = renyi(fam, th0, C, out, SEED, jax, jnp, state_path, budget, rc)
        fwd = jax.jit(fam['fwd'])
        def samp(rng, N):
            us, lqs = [], []
            for _ in range(N):
                u, lq = fwd(th, jnp.asarray(rng.standard_normal(n))); us.append(np.asarray(u, np.float64)); lqs.append(float(lq))
            return np.stack(us), np.array(lqs)
        r = eval_phase(samp); finish(dict(k_hat=r['k_hat'], elbo_abs=r['elbo_abs'], ng_used=st['ng_used'], nonfin=st['nonfin'], **{k: rc[k] for k in ('alpha', 'K', 'lr')}))
        return

    if METHOD == 'smc_gauss':
        # forward-KL-optimal Gaussian reference: mean and Ledoit-Wolf covariance of the SMC particles in u (reference only)
        z = np.load(os.environ['VI_SMC_FINAL']); X = np.asarray(z['x'], np.float64)
        Us_ = np.linalg.solve(Lw, (X - xc[None]).T).T
        Sig, lam, _, _ = S.lw_shrink(Us_, np.ones(len(Us_)), 1e-6, 0.0); Cg = np.linalg.cholesky(Sig); mg = Us_.mean(0)
        def samp(rng, N):
            zz = rng.standard_normal((N, n)); u = mg[None] + zz @ Cg.T
            return u, vi_lib.gauss_logpdf_chol(u, mg, Cg)
        r = eval_phase(samp); finish(dict(k_hat=r['k_hat'], elbo_abs=r['elbo_abs'], lw_shrink=float(lam), reference_only=True)); return

    if METHOD == 'fkl_flow':
        z = np.load(os.environ['VI_SMC_FINAL']); X = np.asarray(z['x'], np.float64)
        Usmc = np.linalg.solve(Lw, (X - xc[None]).T).T
        nl = int(os.environ.get('VI_FLOW_LAYERS', 6))
        fam = make_family('flow', n, jax, jnp, SEED, cal, n_layers=nl, hidden=int(os.environ.get('VI_FLOW_HIDDEN', 128)))
        th, _ = fkl_flow(fam, Usmc, out, SEED, jax, jnp, dict(n_layers=nl, lr=1e-3, steps=int(os.environ.get('VI_FKL_STEPS', 3000)), l2=1e-3))
        fwd = jax.jit(fam['fwd'])
        def samp(rng, N):
            us, lqs = [], []
            for _ in range(N):
                u, lq = fwd(th, jnp.asarray(rng.standard_normal(n))); us.append(np.asarray(u, np.float64)); lqs.append(float(lq))
            return np.stack(us), np.array(lqs)
        r = eval_phase(samp); finish(dict(k_hat=r['k_hat'], elbo_abs=r['elbo_abs'], reference_only=True)); return

    if METHOD == 'pathfinder':
        P = int(os.environ.get('VI_PF_PATHS', 4)); J = int(os.environ.get('VI_PF_J', 6)); LMAX = int(os.environ.get('VI_PF_LMAX', 400))
        K = int(os.environ.get('VI_PF_K', 5)); NPER = NEVAL // P
        pst = pickle.load(open(state_path, 'rb')) if state_path.exists() else dict(paths=[])
        for p in range(len(pst['paths']), P):
            u0 = np.random.default_rng([SEED, 10, p]).standard_normal(n) * float(os.environ.get('VI_PF_INIT_SD', 1.0))
            tp = time.time(); ng0 = E.n_grad; nv0 = C.n_val
            best, elbos = pathfinder_path(C, u0, J, LMAX, K, np.random.default_rng([SEED, 11, p]), log, float(os.environ.get('VI_PF_GTOL', 1e-3)))
            if best is None:
                pst['paths'].append(None); log(dict(stage='pf_path_failed', path=p)); save_pickle(state_path, pst); continue
            pst['paths'].append(dict(l=best[0], elbo=best[1], mu=best[2], Ch=best[3], n_grad=E.n_grad - ng0, n_val=C.n_val - nv0, sec=time.time() - tp))
            save_pickle(state_path, pst)
        ok = [q for q in pst['paths'] if q is not None]
        if not ok:
            finish(dict(failed=True)); return
        # draws: NPER from each path's best normal; log q under that path's normal (paper: per-path importance ratios), and the
        # mixture density for the no-PSIS pooled set
        def samp(rng, N):
            us, comp = [], []
            for j, q in enumerate(ok):
                zz = rng.standard_normal((N // len(ok), n)); us.append(q['mu'][None] + zz @ q['Ch'].T); comp += [j] * (N // len(ok))
            u = np.vstack(us); comp = np.array(comp)
            lq_each = np.stack([vi_lib.gauss_logpdf_chol(u, q['mu'], q['Ch']) for q in ok], 1)
            lq_own = lq_each[np.arange(len(u)), comp]
            m = lq_each.max(1); lq_mix = m + np.log(np.exp(lq_each - m[:, None]).mean(1))
            samp.extra = dict(comp=comp, logq_own=lq_own, logq_mix=lq_mix)
            return u, lq_mix
        r = eval_phase(samp)
        # PSIS resampling (multi-path Pathfinder): importance ratios with each draw's own path normal (Zhang et al. Alg. 1)
        dz = dict(np.load(out / 'draws.npz'))
        if 'psis_idx' not in dz:
            lw_own = -(dz['U_abs'] - U0) - dz['logq_own']; lws, k_own = vi_lib.psis(lw_own)
            idx = np.random.default_rng([SEED, 12]).choice(len(lws), size=len(lws), replace=True, p=np.exp(lws))
            dz.update(k_hat_own=k_own, psis_idx=idx)
            np.savez_compressed(out / 'draws.npz', **dz)
        log(dict(stage='pf_psis', k_hat_mix=float(dz['k_hat']), k_hat_own=float(dz['k_hat_own']), n_unique_resampled=int(np.unique(dz['psis_idx']).size)))
        finish(dict(k_hat=float(dz['k_hat']), k_hat_own=float(dz['k_hat_own']), elbo_abs=float(dz['elbo_abs']),
                    paths=[None if q is None else dict(l=q['l'], elbo=q['elbo'], n_grad=q['n_grad'], n_val=q['n_val'], sec=round(q['sec'])) for q in pst['paths']]))
        return
    raise SystemExit(f'unknown VI_METHOD {METHOD}')


L.run_hmc = run_vi
if __name__ == '__main__':
    sys.argv = ['laplace_fit_diag.py'] + sys.argv[1:]
    L.main()
