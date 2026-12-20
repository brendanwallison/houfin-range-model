"""Per-cell demographic fields from the latent habitat manifolds.

Local Z is projected onto four manifolds -- adult survival H_s, juvenile survival
H_sj, reproduction H_r, and capacity H_k, one w_env column each -- then passed
through link functions to per-cell adult/juvenile survival (S_a, S_j), max fecundity
(F_max), carrying capacity (K), and journey survival (Q). Runs as a checkpointed
``lax.scan`` over years to bound memory when differentiated.

K uses a SOFTPLUS link, applied in DENSITY space:

    K_base = softplus(alpha_k + gamma_k*H_k + k_trend_t)

``alpha_k`` is solved so the post-transformation prior MEDIAN of capacity equals the
measured 2.6183 route counts (``age_priors._softplus_loc_for_median``). Solving on
the median rather than the mean is deliberate: a mean target landed the realized
median 8.6% above the measured value. The measured spread is log sd 1.592, from
``scripts/diagnostics/bbs_abundance_quantiles.py``; ``config.population_model``'s
``_link_comment`` and ``capacity_level_prior`` carry the full derivation.

Each rate reads its OWN manifold. K previously reused H_r, making it a strictly
monotone function of F_max, so the disease term below was the ONLY way the two could
differ spatially -- and it duly saturated absorbing that disagreement. Likewise S_j
previously reused H_s. The four manifolds share a RANK-2 prior whose correlations are
ordered on purpose: Corr(F_max, K) ~ 0.85 sits above Corr(F_max, survival) ~ 0.70,
since fecundity and capacity are both productivity/resource axes. See
``age_priors.sample_priors``.
"""
import jax.numpy as jnp
import jax.nn as jnn
from jax import lax, checkpoint
from src.config_utils import load_age_model_config
from src.model.disease_onset import onset_gate, resolve_onset_spec, resolve_recovery_spec, recovery_fraction
_FLOOR = float(load_age_model_config()['population_model'].get('capacity_floor_internal',0.))
DISEASE_ONSET_SPEC = resolve_onset_spec(load_age_model_config()['population_model']['disease_prior'])
DISEASE_RECOVERY_SPEC = resolve_recovery_spec(load_age_model_config()['population_model']['disease_prior'])


def disease_severity(disease, K_base):
    """Per-cell PEAK fraction of carrying capacity the epizootic removes.

    DENSITY-DEPENDENT, via a Hill function of local capacity::

        severity = ceiling * modifier(x) * K_base^n / (K_base^n + K_half^n)

    Epidemics need hosts. Mass-action transmission makes R0 scale with host
    density, and below a threshold density the pathogen cannot persist -- so
    severity goes to 0 as ``K_base -> 0`` and saturates at the ceiling in dense
    populations. This matters beyond realism: the model carries an Allee effect, so
    a small ABSOLUTE reduction in an already-small K can push a sparse population
    to local extinction. A density-independent severity therefore does its most
    violent damage exactly where it is least biologically justified.

    Both shape parameters are FITTED, so the shape is learned rather than
    asserted: ``k_half`` is the density at half-maximum severity and ``n`` the
    steepness (n~1 smooth saturation, n~3 a sharp invasion threshold).

    ``modifier(x)`` retains the smooth regional field, the epidemic-attenuation
    coefficient, and the native-lineage coefficient, as a multiplicative
    adjustment in (0, 1] around the density-driven value. ``b_late`` (on decades
    since ``disease_start_year``, NOT since a cell's own local arrival -- a
    calendar-time pathogen-attenuation/host-adaptation trend, see the module
    docstring) is now strongly collinear with the density term (the east is both
    early-arriving and dense) and is priored tightly for that reason; it is kept
    because epidemic-history timing and density are genuinely distinct
    mechanisms, so a strong fitted ``b_late`` ALONGSIDE the density term would be
    informative rather than redundant. ``b_native`` is collinear with BOTH --
    the west is native, late-arriving, and sparse -- but states a mechanistically
    distinct claim again (population origin/genetic diversity, not epidemic
    timing or density) and is the only one of the three constrained in SIGN:
    native lineage can only lower severity (see the module docstring).

    The ``ceiling`` is load-bearing for identifiability, not just plausibility:
    ``K = K_base * (1 - severity(K_base))`` must be monotone in ``K_base``, else
    two habitat qualities map to one realized capacity. At 0.5 that holds for every
    n tested; at 0.7 it fails.

    Severity keys off ``K_base``, the potential density, rather than realized N --
    partly because all demographic fields are precomputed before the forward
    simulation runs, so N does not exist yet, and partly because epidemic
    establishment depends on sustained density rather than a single year's count.
    """
    # Regional/arrival-order modifier, a plain sigmoid in (0, 1). NOT clipped: an
    # earlier version used min(1, 2*sigmoid(.)) so that a zero logit meant "no
    # modification", but that put a zero-gradient boundary exactly where mu_sev's
    # prior is centered, and the clip also broke the land-centered field's
    # guarantee that it cannot shift the continental level. With a plain sigmoid the
    # ceiling stays a strict upper bound (severity <= ceiling * density_term), the
    # field remains level-neutral in logit space, and mu_sev's prior is instead
    # centered on the modifier value we actually believe.
    modifier = jnn.sigmoid(
        disease["mu_sev"]
        + disease["b_late"] * disease["onset_decades"]
        + disease["b_native"] * disease["native_shape"]
        + jnp.dot(disease["sev_basis"].T, disease["w_sev"]))
    n = disease["hill_n"]
    density_term = K_base ** n / (K_base ** n + disease["k_half"] ** n)
    return disease["ceiling"] * modifier * density_term


def disease_mortality_amplitude(disease, t_idx, onset_t=None):
    """Density-free part of the epizootic's ADDED MORTALITY (disease_prior.target = survival).

    m(cell, t, N) = ceiling * modifier(x) * gate(t - onset) * (1 - r(t - onset)) * hill(N): this
    returns everything but hill(N), which the forward simulation evaluates on the CURRENT local
    density (transmission needs hosts now, so mortality eases as a population thins and rises
    again if it rebounds). r is HOST RESISTANCE/TOLERANCE building with years since local
    arrival -- the same rec / tau_rec parameters disease_k_fraction calls recovery, here acting
    on per-capita mortality; one-way and density-blind, which is what separates it from the
    density easing. Shape (..., N_land) for scalar or broadcastable ``t_idx``.
    """
    onset_t = disease_onset_timestep(disease) if onset_t is None else onset_t
    modifier = jnn.sigmoid(
        disease["mu_sev"]
        + disease["b_late"] * disease["onset_decades"]
        + disease["b_native"] * disease["native_shape"]
        + jnp.dot(disease["sev_basis"].T, disease["w_sev"]))
    gate = onset_gate(t_idx - onset_t, disease["tau"], DISEASE_ONSET_SPEC)
    age = jnp.maximum(t_idx - onset_t, 0.0)
    resisted = recovery_fraction(age, disease["rec"], disease["tau_rec"], DISEASE_RECOVERY_SPEC, disease.get("delay_rec"))
    return disease["ceiling"] * modifier * gate * (1.0 - resisted)


def disease_onset_timestep(disease):
    """Per-cell front arrival in model-timestep units, with fitted slack.

    The arrival map (``scripts/build_disease_arrival_map.py``) is a smoothed
    reconstruction from the documented spread history, so its timing is coarse
    both continentally (``lag0``) and regionally (a smooth ``lag`` field). Fitting
    that slack is what keeps the map's imprecision from propagating into severity:
    without it, a one-year timing error in a region has to be absorbed by making
    the severity there wrong instead.
    """
    return (disease["onset"] + disease["lag0"]
            + jnp.dot(disease["lag_basis"].T, disease["w_lag"]))


def disease_k_fraction(disease, t_idx, K_base, onset_t=None, severity=None):
    """Fraction of K removed at ``t_idx``: severity * gate * (1 - recovery).

    Strictly in [0, 1), so ``K = K_base * (1 - fraction)`` can be driven toward
    zero only in the limit and never past it.

    ``recovery`` implements slowly increasing resilience after local arrival (from
    exposure, not necessarily evolution): the hit relaxes from its peak toward
    ``severity * (1 - rec)`` with an e-folding time of ``tau_rec`` years. Note
    ``age`` is clipped at 0, so a cell the front has not yet reached carries no
    recovery -- the gate is what suppresses it there, and the two must not
    double-count.
    """
    onset_t = disease_onset_timestep(disease) if onset_t is None else onset_t
    severity = disease_severity(disease, K_base) if severity is None else severity
    gate = onset_gate(t_idx - onset_t, disease["tau"], DISEASE_ONSET_SPEC)
    age = jnp.maximum(t_idx - onset_t, 0.0)
    recovered = recovery_fraction(age, disease["rec"], disease["tau_rec"], DISEASE_RECOVERY_SPEC, disease.get("delay_rec"))
    return severity * gate * (1.0 - recovered)


ADULT_JOURNEY = False   # code_mv: set by age_priors (population_model.adult_journey); adds Qa_flat to the outputs


def project_and_scatter_age_structured(
    time, Ny, Nx,
    land_rows, land_cols,
    Z_gathered, Z_disp_gathered,
    disease_timestep, disease,
    beta_s,           # 1D feature weights for Survival Suitability (Shape: M)
    beta_r,           # 1D feature weights for Reproductive Suitability (Shape: M)
    beta_k,           # 1D feature weights for Carrying Capacity (Shape: M)
    beta_sj,          # 1D feature weights for JUVENILE Survival Suitability (Shape: M)
    k_trend_basis,    # (n_trend, time) time-centered cosines, continental
    w_k_trend,        # (n_trend,) weights on that trend
    alpha_a, gamma_a, # Adult survival intercept & slope
    alpha_j, gamma_j, # Juvenile survival intercept & slope
    alpha_f, gamma_f, # Max fecundity intercept & slope
    alpha_k, gamma_k, # Carrying capacity intercept (inside the link) & slope
    k_link=None,      # callable: K = k_link(argument); default softplus
    capacity=None,    # callable (alpha_k, H, trend, Sa, Sj, Fmax) -> K_base; overrides k_link
    z_center=None,    # (M,) feature vector the habitat fields are centred at, or None
    juvenile_ratio=False,  # Sj = Sa * sigmoid(alpha_j + gamma_j*H_sj) (and Q likewise)
    disease_target="capacity",  # "capacity" (K depression) | "survival" (K disease-free)
    z_shrink=None,    # habitat_change: eta in (0,1) -- Z_eff = Z_mean + eta*(Z_t - Z_mean); None = raw Z
    Z_mean=None,      # (N_land, M) per-cell long-run mean of Z
    Z_disp_mean=None, # (N_land, K, M) same for the path features
    field_drift=None, # (time, 4) covariate_drift on the LINK scale, [adult surv, fecundity, capacity, juv surv]
    covariate_drift=None,  # (x (time, N_land, C), G (time, C, 4)): per-cell link-scale drift sum_c x[t,cell,c] G[t,c,field]
    split_readout=None,    # (Z_ref (N,M), Z_disp_ref (N,K,M), (beta_s_w, beta_r_w, beta_k_w, beta_sj_w)) -- readout.split
    st_correction=None,    # (S (N,nb), S_disp (N,K,nb), Gw (time,nb)) -- E067 shared habitat correction h = S.Gw[t]
    journey=None,          # (a_off, g_logratio, cost (K,) or (N_land, K)) -- population_model.journey: Q decoupled from S_j + mortality
    compounding=None,      # (lam, seg_len (K,) in units of l, Z_disp_seg (time, N_land, K, n_seg, M), reference) -- path_compounding
    trend_routing=None,    # (zdev (time, R, M), region (N_land,), eta): vital rates see only eta x each region's yearly-mean Z change
    k_discrepancy=None,    # (region (N_land,), D (time, R)): era-limited regional CAPACITY discrepancy on the K link argument
    fmax_calendar=None,    # (time,) code_diag population_model.calendar_term: Fmax(x,t) -> Fmax(x,t) exp(g(t)), same on every cell
    path_op=None,          # 11-16 learned_kernel.zdisp_mode pathkernel: dict(j=(fP, D, share), a=(...), rows, cols, Ly, Lx, floor)
    floor_k=None,          # patch_floor1214: capacity floor tied to n50 (HOUFIN_FLOOR_N50 = multiple); None = config constant
    herr=None,             # patch_herr 12-18: (S (N,M), G (N,M), tau (time,), tau_ref) persistent Z error
    compounding_pk=None,   # patch_pcpk1125: (lam, seg_len (K,) in units of length_km, n_seg); path_op carries 'jseg{i}'
):
    """Project Z → (S_a, S_j, F_max, K, Q) for every year, on the land cells.

    Adult survival uses a sigmoid link on H_s, juvenile survival a sigmoid on its own
    H_sj, fecundity a softplus on H_r, and capacity a softplus on its own H_k. Q
    (in-cohort journey survival) reuses the juvenile intercept/slope on the
    land-conditioned neighborhood/path habitat H_sj_disp. Each returned array is
    (time, N_land[, K]). ``Kbase_flat`` is capacity BEFORE the disease effect --
    returned because severity is a function of it, so any exact diagnostic of the
    disease term needs the undepressed value rather than the depressed one.

    ``disease`` bundles the epizootic term's inputs and parameters (see
    ``disease_k_fraction``). Timesteps before ``disease_timestep`` get K_base
    unmodified -- exactly, not approximately -- which is what pins ``k_level`` on
    the 1966-1993 BBS record the disease term cannot reach.
    """
    # The onset field does not depend on t, so compute it once rather than 124
    # times inside the scan. Severity now depends on K_base, which varies by year
    # through the continental trend, so it is computed per year.
    onset_t = disease_onset_timestep(disease)
    if herr is not None:   # patch_herr: Z_ref (1996-2025 mean) carries the static error and the drift's window mean
        _hS, _hG, _htau, _htref = herr
        if split_readout is None:
            if path_op is None:   # plain readout: z_t gets the error in process_year; Z_disp_gathered would not
                raise NotImplementedError('patch_herr without readout.split needs zdisp_mode pathkernel')
        else:
            split_readout = (split_readout[0] + _hS + _htref * _hG,) + tuple(split_readout[1:])

    # Habitat centring (population_model.habitat_centering): H = (z - z_center).beta, so
    # each intercept is the rate at z_center. Constant per field, so computed once; the
    # dispersal block uses the same offset, keeping Q's intercept on the same footing.
    if z_center is None:
        off_s = off_r = off_k = off_sj = 0.0
    else:
        off_s, off_r = jnp.dot(z_center, beta_s), jnp.dot(z_center, beta_r)
        off_k, off_sj = jnp.dot(z_center, beta_k), jnp.dot(z_center, beta_sj)

    # readout.split: H = z_ref.beta (level, centred as before) + (z_t - z_ref).beta_w (within-cell deviation,
    # its own weights/amplitude). The level part is time-invariant, so it is computed once here.
    if split_readout is not None:
        if z_shrink is not None:
            raise NotImplementedError("readout.split and habitat_change.shrink are alternatives, not both")
        Z_ref, Z_disp_ref, (bs_w, br_w, bk_w, bsj_w) = split_readout
        lvl_s, lvl_r = jnp.dot(Z_ref, beta_s), jnp.dot(Z_ref, beta_r)
        lvl_k, lvl_sj = jnp.dot(Z_ref, beta_k), jnp.dot(Z_ref, beta_sj)
        if path_op is None:   # 11-16: under zdisp_mode pathkernel the path levels are computed from Z_ref below
            lvl_sj_disp = jnp.dot(Z_disp_ref, beta_sj)
            lvl_s_disp = jnp.dot(Z_disp_ref, beta_s)

    if path_op is not None:
        # 11-16 zdisp_mode pathkernel: path habitat of projections v = Z.beta through the LEARNED pieces' path kernels,
        # conv(v, P_k) / conv(land, P_k) (own value where the land share < floor). Juvenile pieces -> Q, adult -> Qa.
        if z_shrink is not None or compounding is not None or st_correction is not None:
            raise NotImplementedError("zdisp_mode pathkernel is not combined with habitat_change / path_compounding / st_correction")
        _pr, _pc, _Ly, _Lx, _fl = path_op['rows'], path_op['cols'], path_op['Ly'], path_op['Lx'], path_op['floor']

        def _pk(V, tag):                           # V (N_land, F) -> (N_land, K, F)
            fP, Dk, sh = path_op[tag]
            g = jnp.zeros((_Ly, _Lx, V.shape[-1]), jnp.float64).at[_pr, _pc].set(V.astype(jnp.float64))
            fg = jnp.fft.fft2(g, axes=(0, 1))
            num = jnp.real(jnp.fft.ifft2(fP[:, :, :, None] * fg[None], axes=(1, 2)))[:, _pr, _pc, :]   # (K, N, F)
            num = jnp.transpose(num, (1, 0, 2))
            ok = (Dk > 1e-10) & (sh >= _fl)
            return jnp.where(ok[..., None], num / jnp.where(Dk > 1e-10, Dk, 1.0)[..., None], V[:, None, :].astype(jnp.float64))
        _pvec = (jnp.stack([bsj_w, bs_w], 1) if split_readout is not None else jnp.stack([beta_sj, beta_s], 1))   # (M, 2)
        if split_readout is not None:
            _Zr = split_readout[0]
            _lvlj = _pk(jnp.stack([jnp.dot(_Zr, beta_sj), jnp.dot(_Zr, beta_s)], 1), 'j')          # (N, K, 2) levels
            _refj = _pk(jnp.dot(_Zr, _pvec), 'j')
            lvl_sj_disp, lvl_s_disp = _lvlj[..., 0], _lvlj[..., 1]
            if compounding_pk is not None:   # patch_pcpk1125: segment levels / references of the split readout
                _seg_lvl = [_pk(jnp.dot(_Zr, beta_sj)[:, None], f'jseg{i}')[..., 0] for i in range(compounding_pk[2])]
                _seg_ref = [_pk(jnp.dot(_Zr, _pvec), f'jseg{i}')[..., 0] for i in range(compounding_pk[2])]
            if ADULT_JOURNEY:
                _lvla = _pk(jnp.dot(_Zr, beta_s)[:, None], 'a')[..., 0]
                _refa = _pk(jnp.dot(_Zr, _pvec), 'a')

    # Checkpoint: don't store this function's large intermediates for the
    # backward pass; recompute them instead.
    @checkpoint
    def process_year(carry, t_idx):
        # 1. Pull slices from CPU RAM -> GPU VRAM
        z_t = lax.optimization_barrier(jnp.take(Z_gathered, t_idx, axis=0))
        if herr is not None:
            z_t = z_t + _hS + jnp.take(_htau, t_idx) * _hG
        if path_op is not None:
            _vj = _pk(jnp.dot(z_t, _pvec), 'j')                                                  # (N, K, 2)
            z_disp_t = None
        elif isinstance(Z_disp_gathered, tuple):   # learnk: ('interp', (Z_0, ..), w) -> sum_i w_i Z_i(t)
            _Zs, _w = Z_disp_gathered[1], Z_disp_gathered[2]
            z_disp_t = sum(_w[_i] * lax.optimization_barrier(jnp.take(_Zs[_i], t_idx, axis=0)).astype(jnp.float64)
                           for _i in range(len(_Zs)))   # float64: float32 rounding varies with w and breaks line searches
        else:
            z_disp_t = lax.optimization_barrier(jnp.take(Z_disp_gathered, t_idx, axis=0))
        if z_shrink is not None:
            # Learned shrinkage of covariate CHANGE toward each cell's long-run mean (the DESK
            # features over-move in time ~2.2x against observed abundance change).
            z_t = Z_mean + z_shrink * (z_t - Z_mean)
            z_disp_t = Z_disp_mean + z_shrink * (z_disp_t - Z_disp_mean)

        # 2. Compute the 4 Correlated Habitat Manifolds (H_s, H_sj, H_r, H_k) --
        # purely covariate-driven (Z.beta), no spatiotemporal term mixed in.
        if split_readout is None:
            H_s_local = jnp.dot(z_t, beta_s) - off_s
            H_r_local = jnp.dot(z_t, beta_r) - off_r
        else:
            dz_t = z_t - Z_ref
            H_s_local = lvl_s - off_s + jnp.dot(dz_t, bs_w)
            H_r_local = lvl_r - off_r + jnp.dot(dz_t, br_w)
        # Juvenile survival reads its OWN manifold. It used to reuse H_s_local with only a
        # scalar shift (alpha_j) and scale (gamma_j), so "where juveniles survive" could not
        # differ in PATTERN from "where adults survive" -- zero independent spatial degrees of
        # freedom. The two are still tightly coupled, but now through a PRIOR on their
        # correlation (rank-2 manifold prior, target 0.85) rather than by identity.
        H_sj_local = (jnp.dot(z_t, beta_sj) - off_sj if split_readout is None
                      else lvl_sj - off_sj + jnp.dot(dz_t, bsj_w))
        # Capacity reads its OWN manifold. It used to reuse H_r, making K a strictly
        # monotone function of Fmax, so the disease term was the only way their
        # spatial patterns could differ -- see the module docstring.
        H_k_local = (jnp.dot(z_t, beta_k) - off_k if split_readout is None
                     else lvl_k - off_k + jnp.dot(dz_t, bk_w))
        if trend_routing is not None:
            # population_model.trend_routing: remove (1 - eta) of the cell's REGIONAL yearly-mean Z deviation from the
            # vital-rate fields (capacity keeps all of it); eta = 1 is the unrouted model exactly.
            _zr = jnp.take(trend_routing[0], t_idx, axis=0)[trend_routing[1]]          # (N_land, M)
            # eta: scalar, (R,) per region, or a dict {"s", "r", "sj"} per RATE (each scalar or (R,)) -- overnight 2026-11-07
            def _cutf(e):
                e = jnp.asarray(e)
                return 1.0 - (e[trend_routing[1]] if e.ndim == 1 else e)
            _e = trend_routing[2]
            _cs, _cr, _csj = ((_cutf(_e["s"]), _cutf(_e["r"]), _cutf(_e["sj"])) if isinstance(_e, dict)
                              else (_cutf(_e),) * 3)
            H_s_local = H_s_local - _cs * jnp.dot(_zr, beta_s)
            H_r_local = H_r_local - _cr * jnp.dot(_zr, beta_r)
            H_sj_local = H_sj_local - _csj * jnp.dot(_zr, beta_sj)
            _route_sj = _csj * jnp.dot(_zr, beta_sj)
        else:
            _route_sj = 0.0

        # 3. Path-Integrated Survival Suitability
        # z_disp_t is (N_land, K_kernels, M) -> dot with beta_s (M,) gives (N_land, K_kernels)
        # NOTE (Ružička contract): the "Z.Z^T ~= uncentered Ružička kernel + isotropic prior
        # => GP with the Ružička kernel" identity holds EXACTLY only for the LOCAL block
        # (H_s_local/H_r_local, raw Z). z_disp = A.Z is a land-normalized spatial convolution
        # of Z, so z_disp.z_disp^T ~= A.K_ružicka.A^T -- a spatially-SMOOTHED kernel, not
        # Ružička itself. Journey survival is tied to juvenile LOCAL survival (step 5 below),
        # so this uses beta_sj -- it previously used beta_s only because no juvenile manifold
        # existed. The exact GP-kernel interpretation remains only approximate on the dispersal
        # block. See kernel_contract note in model_inputs.py and the "dispersal-block prior"
        # future-work item.
        if path_op is not None:
            H_sj_disp = (_vj[..., 0] - off_sj if split_readout is None
                         else lvl_sj_disp - off_sj + _vj[..., 0] - _refj[..., 0])
        else:
            H_sj_disp = (jnp.dot(z_disp_t, beta_sj) - off_sj if split_readout is None
                         else lvl_sj_disp - off_sj + jnp.dot(z_disp_t - Z_disp_ref, bsj_w))
        if trend_routing is not None:
            H_sj_disp = H_sj_disp - _route_sj[:, None]      # journey survival: the origin region's routed trend

        # population_model.covariate_drift (P0, intercept form): a smooth, spatially uniform shift of
        # each rate's linear predictor -- the zero-order case of a drifting proxy -> niche relation.
        if field_drift is None:
            d_s = d_r = d_k = d_sj = 0.0
        else:
            d_s, d_r, d_k, d_sj = (field_drift[t_idx, i] for i in range(4))
        if st_correction is not None:
            # E067: one smooth spatiotemporal correction to habitat quality, shared by all four fields, and its path
            # image for journey survival (the correction is linear, so the path operator is applied to its basis).
            gw_t = st_correction[2][t_idx]
            h_loc = jnp.dot(st_correction[0], gw_t)                     # (N_land,)
            h_path = jnp.dot(st_correction[1], gw_t)                    # (N_land, K)
            d_s, d_r, d_k, d_sj = d_s + h_loc, d_r + h_loc, d_k + h_loc, d_sj + h_loc
        else:
            h_path = 0.0
        if covariate_drift is not None:
            # E057 P2: the covariate's effect drifts -- x(cell, t) * a_field * g(t) (proxy -> niche relation).
            x_t = jnp.take(covariate_drift[0], t_idx, axis=0)          # (N_land, C)
            dd = x_t @ covariate_drift[1][t_idx]                       # (N_land, 4)
            d_s, d_r, d_k, d_sj = d_s + dd[:, 0], d_r + dd[:, 1], d_k + dd[:, 2], d_sj + dd[:, 3]

        # 4. Map H_s and H_r to Demographic Rates using Intercepts and Slopes
        # Survival listens to H_s
        S_a_val = jnn.sigmoid(alpha_a + gamma_a * H_s_local + d_s)
        # juvenile_ratio: juvenile survival is a FRACTION of adult survival, so Sj < Sa at
        # every habitat value (run_21's fit had Sj 0.93 against Sa 0.42).
        S_j_val = jnn.sigmoid(alpha_j + gamma_j * H_sj_local + d_sj)
        if juvenile_ratio:
            S_j_val = S_a_val * S_j_val

        # Reproduction listens to H_r
        F_max_val = jnn.softplus(alpha_f + gamma_f * H_r_local + d_r)
        if fmax_calendar is not None:   # code_diag calendar term (F10): one shared continental multiplier per year
            F_max_val = F_max_val * jnp.exp(jnp.take(fmax_calendar, t_idx))

        # Continental, spatially uniform capacity drift. Time-centered basis, so
        # k_level still owns the level; this exists so "modern K below 1970s K" has
        # somewhere to go other than the disease term. Its prior is deliberately
        # near-zero -- it is a safety valve, not a mechanism.
        if k_discrepancy is not None:   # population_model.k_discrepancy: capacity-only, region x year, eras of change
            d_k = d_k + jnp.take(k_discrepancy[1], t_idx, axis=0)[k_discrepancy[0]]
        k_trend_t = jnp.dot(jnp.take(k_trend_basis, t_idx, axis=1), w_k_trend) + d_k

        # Baseline K with a SOFTPLUS link, applied in DENSITY space:
        #     K_base = softplus(alpha_k + gamma_k*H_k + trend)
        # alpha_k's location is solved so the post-transformation prior MEDIAN of capacity
        # is the measured 2.6183 route counts (age_priors._softplus_loc_for_median); see
        # config.population_model._link_comment for why the median and not the mean.
        #
        # One property of softplus is worth keeping in view: where its argument is
        # negative it behaves like exp(), so anything SUBTRACTED from the argument acts
        # multiplicatively and without a floor. Nothing is subtracted here any more --
        # the disease effect is applied to K_base as a bounded multiplier below, not to
        # this argument -- but that is why K collapsed regionally in early runs.
        # The link is a config switch (capacity_level_prior.link, via age_priors.k_link);
        # under exp, K = k_level * exp(H_k + trend) and the upper tail is not shrunk.
        _arg = alpha_k + gamma_k * H_k_local + k_trend_t
        if capacity is not None:
            # Growth-derived capacity (age_priors.crowding_capacity): K follows from this
            # cell's own R0, so it cannot be an independent absence switch.
            K_base_val = capacity(alpha_k, gamma_k * H_k_local, k_trend_t,
                                  S_a_val, S_j_val, F_max_val)
        else:
            K_base_val = jnn.softplus(_arg) if k_link is None else k_link(_arg)

        # 4b. Disease effect on K only: a bounded MULTIPLICATIVE rescale (see the
        # module docstring for why the earlier additive-inside-softplus form
        # annihilated eastern K instead of rescaling it). The severity and onset
        # fields are time-independent, so they are hoisted out of the scan.
        # (disease_target = survival: K stays disease-free; the epizootic is added
        # mortality applied in the forward simulation -- see disease_mortality_amplitude.)
        if disease_target == "survival":
            K_val = K_base_val
        else:
            k_fraction = jnp.where(
                t_idx >= disease_timestep,
                disease_k_fraction(disease, t_idx, K_base_val, onset_t=onset_t),
                0.0,
            )
            K_val = K_base_val * (1.0 - k_fraction)

        # Additive positive link floor after disease; raw baseline/native seed unchanged.
        K_val = K_val + (_FLOOR if floor_k is None else floor_k)   # patch_floor1214

        # 5. Map path habitat to Journey Survival (Q) using the JUVENILE manifold and rules.
        # This links movement mortality to juvenile local survival mortality -- the same field
        # S_j reads, so Q and S_j can no longer be driven by different spatial patterns.
        # per-cell drifts (P2) are (N_land,); path habitat is (N_land, K_kernels)
        # the local correction h does not belong on path habitat; its path image h_path does
        q_sj = (d_sj - (h_loc if st_correction is not None else 0.0))
        q_s = (d_s - (h_loc if st_correction is not None else 0.0))
        q_sj = (q_sj[..., None] if jnp.ndim(q_sj) else q_sj) + h_path
        q_s = (q_s[..., None] if jnp.ndim(q_s) else q_s) + h_path
        if journey is None:
            Q_val = jnn.sigmoid(alpha_j + gamma_j * H_sj_disp + q_sj)
        else:
            # population_model.journey: journey survival keeps the juvenile path-habitat field but gets its OWN
            # intercept offset and slope ratio (0, 0 = the coupled form exactly), times a per-kernel journey
            # mortality exp(-cost_k) that removes dispersers on long bands (not mass-preserving, unlike band_weights).
            j_off, j_lr, j_cost = journey
            # cost is per kernel (K,) or per destination and kernel (N_land, K) when the water hazard is on
            j_surv = jnp.exp(-j_cost)
            j_surv = j_surv[None, :] if j_surv.ndim == 1 else j_surv
            Q_val = jnn.sigmoid(alpha_j + j_off + gamma_j * jnp.exp(j_lr) * H_sj_disp + q_sj) * j_surv
        if juvenile_ratio:
            # The same juvenile-survival field, evaluated on path habitat.
            if path_op is not None:
                Hs_disp = (_vj[..., 1] - off_s if split_readout is None
                           else lvl_s_disp - off_s + _vj[..., 1] - _refj[..., 1])
            else:
                Hs_disp = (jnp.dot(z_disp_t, beta_s) - off_s if split_readout is None
                           else lvl_s_disp - off_s + jnp.dot(z_disp_t - Z_disp_ref, bs_w))
            Q_val = jnn.sigmoid(alpha_a + gamma_a * Hs_disp + q_s) * Q_val
        if compounding_pk is not None:   # patch_pcpk1125: stationary juvenile function, compounded over path segments
            _lam_pk, _seglen_pk, _nseg_pk = compounding_pk
            _lq = []
            for i in range(_nseg_pk):
                _vs = _pk(jnp.dot(z_t, _pvec), f'jseg{i}')[..., 0]
                _Hs = (_vs - off_sj if split_readout is None else _seg_lvl[i] - off_sj + _vs - _seg_ref[i])
                _lq.append(jnn.log_sigmoid(alpha_j + gamma_j * _Hs + q_sj))
            _lq = jnp.stack(_lq, -1)                                                              # (N_land, K, n_seg)
            _ref = jnp.maximum(_lq[..., 0], _lq[..., -1])[..., None]
            _dev = -jnp.logaddexp(0.0, 30.0 * (_ref - _lq[..., 1:-1])) / 30.0                    # smooth min(0, lq - ref)
            Q_val = Q_val * jnp.exp(_lam_pk * jnp.sum(_dev, -1) * (_seglen_pk / _nseg_pk)[None, :])
        if compounding is not None:
            # population_model.path_compounding: compound a crossing factor along path segments, relative to a
            # reference survival, on top of the annual coupled term. logQc(H) is the CURRENT coupled survival
            # function (same intercepts, slopes, weights and per-cell terms); lam = 0 -> factor exp(0) = 1 exactly.
            # DIAGNOSTIC copy (code_diag 2026-11-11): optional 5th/6th entries -- Zseg_ref (N_land, K, n_seg, M), the
            # segments' readout.split ref-window mean (None on the plain readout), and terms "coupled" (the full coupled
            # Q, as the original option) | "juvenile" (only the juvenile factor sigmoid(alpha_j + gamma_j H_sj)).
            lam_c, seg_len, Zseg, reference = compounding[:4]
            Zseg_ref = compounding[4] if len(compounding) > 4 else None
            terms = compounding[5] if len(compounding) > 5 else "coupled"
            if split_readout is not None and Zseg_ref is None:
                raise ValueError("path_compounding under readout.split needs Z_disp_seg_ref")
            use_adult = juvenile_ratio and terms == "coupled"
            zs_t = lax.optimization_barrier(jnp.take(Zseg, t_idx, axis=0))            # (N_land, K, n_seg, M)
            qj_e = q_sj[..., None] if jnp.ndim(q_sj) else q_sj
            qs_e = q_s[..., None] if jnp.ndim(q_s) else q_s

            def _logqc(Hsj, Hs, qj, qs):
                out = jnn.log_sigmoid(alpha_j + gamma_j * Hsj + qj)
                if use_adult:
                    out = out + jnn.log_sigmoid(alpha_a + gamma_a * Hs + qs)
                return out
            if split_readout is None:
                Hsj_seg = jnp.dot(zs_t, beta_sj) - off_sj
                Hs_seg = (jnp.dot(zs_t, beta_s) - off_s
                          if use_adult else 0.0)
            else:   # the split form of H_sj_disp / Hs_disp, segment by segment
                dzs = zs_t - Zseg_ref
                Hsj_seg = jnp.dot(Zseg_ref, beta_sj) - off_sj + jnp.dot(dzs, bsj_w)
                Hs_seg = (jnp.dot(Zseg_ref, beta_s) - off_s + jnp.dot(dzs, bs_w)
                          if use_adult else 0.0)
            lq_seg = _logqc(Hsj_seg, Hs_seg, qj_e, qs_e)                               # (N_land, K, n_seg)
            if reference == "mean":
                if use_adult:
                    Hs_bar = (jnp.dot(z_disp_t, beta_s) - off_s if split_readout is None
                              else lvl_s_disp - off_s + jnp.dot(z_disp_t - Z_disp_ref, bs_w))
                else:
                    Hs_bar = 0.0
                ref = _logqc(H_sj_disp, Hs_bar, q_sj, q_s)[..., None]
                dev = jnp.minimum(lq_seg - ref, 0.0)
            else:   # endpoint: interior segments against the better of the destination-end / origin-end segments
                ref = jnp.maximum(lq_seg[..., :1], lq_seg[..., -1:])
                dev = jnp.minimum(lq_seg[..., 1:-1] - ref, 0.0)
            n_seg = lq_seg.shape[-1]
            pen = jnp.sum(dev, axis=-1) * (seg_len / n_seg)[None, :]                   # (N_land, K), <= 0
            Q_val = Q_val * jnp.exp(lam_c * pen)

        # K_base_val is returned as well: severity is a function of it, so exact
        # diagnostics (and the severity map) need the UNDEPRESSED capacity. Using
        # the depressed K would be circular. Costs one more (time, N_land) float32
        # array, ~8 MB at production size.
        if ADULT_JOURNEY and path_op is not None:   # 11-16: the ADULT pieces' own path habitat
            _va = _pk(jnp.dot(z_t, _pvec[:, 1:2]), 'a')[..., 0]
            _Hs_dp = (_va - off_s if split_readout is None else _lvla - off_s + _va - _refa[..., 1])
            Qa_val = jnn.sigmoid(alpha_a + gamma_a * _Hs_dp + q_s)
            return None, (S_a_val, S_j_val, F_max_val, K_val, Q_val, K_base_val, Qa_val)
        if ADULT_JOURNEY:   # code_mv: adult-type journey factor on the juvenile pieces' path habitat
            _Hs_dp = (jnp.dot(z_disp_t, beta_s) - off_s if split_readout is None
                      else lvl_s_disp - off_s + jnp.dot(z_disp_t - Z_disp_ref, bs_w))
            Qa_val = jnn.sigmoid(alpha_a + gamma_a * _Hs_dp + q_s)
            return None, (S_a_val, S_j_val, F_max_val, K_val, Q_val, K_base_val, Qa_val)
        return None, (S_a_val, S_j_val, F_max_val, K_val, Q_val, K_base_val)

    # We scan over the range of time indices
    t_indices = jnp.arange(time)
    _, _outs = lax.scan(process_year, None, t_indices)
    return _outs   # (Sa, Sj, Fmax, K, Q, Kbase) [+ Qa when ADULT_JOURNEY]
