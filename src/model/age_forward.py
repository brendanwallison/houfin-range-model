"""Age-structured forward population simulation (JAX / lax.scan).

One model year advances the two age classes — adults ``N_a`` and juveniles
``N_j`` — through invasion seeding, density-dependent dispersal (FFT convolution
with the precomputed kernels), and survival + Beverton-Holt / Allee
reproduction. The whole time loop is a gradient-checkpointed ``lax.scan`` so it
can be differentiated through under NumPyro without storing every year's
activations. Returns total density (adults + juveniles) per year on the grid.
"""
import os
import jax.numpy as jnp
import jax.nn as jnn
from jax import lax
import jax
import jax.scipy.ndimage
from src.model.density_regulation import crowding_argument
from src.config_utils import load_age_model_config
from src.model.priority_overflow import departure_probabilities
_OVERFLOW = dict(load_age_model_config()['population_model'].get('retention_overflow') or {})
OVERFLOW_ENABLED = _OVERFLOW.get('mode','veit') != 'veit'
def overflow_probabilities(a,j,k):
    return departure_probabilities(a,j,k,_OVERFLOW['mode'],float(_OVERFLOW.get('width_fraction',.05)))
# population_model.departure_census (code_dep 2026-11-12, departure-rule study; default absent = current model exactly):
#   {"juvenile": "A" | "AJ" | "sA", "adult": "A" | "AJ", "s_j": float (pinned juvenile multiplier, "sA" only),
#    "s_j_free": bool (age_priors samples it; passed as juvenile_departure_mult)}
#   The density that DEPARTURE reads, per age: "A" = breeders A(t-1)/K (the 11-10 A3-4 census), "AJ" = (A + J)/K
#   (the pre-11-10 post-breeding total), "sA" = s_j A/K. Crowding / Allee / reproduction censuses are NOT changed.
_DEPC = dict(load_age_model_config()['population_model'].get('departure_census') or {})
DEPC_JUV = str(_DEPC.get('juvenile', 'A')); DEPC_AD = str(_DEPC.get('adult', 'A'))
DEPC_SJ = float(_DEPC.get('s_j', 1.0))
DEPC_CJ = float(_DEPC.get('c_j', 1.0))   # juvenile "C": density-independent natal departure x = c_j (Veit p = c_j < 1)
if DEPC_JUV not in ('A', 'AJ', 'sA', 'C') or DEPC_AD not in ('A', 'AJ'):
    raise ValueError(f'departure_census: juvenile in A/AJ/sA/C, adult in A/AJ; got {DEPC_JUV!r}, {DEPC_AD!r}')
DEPC_ON = (DEPC_JUV != 'A' or DEPC_AD != 'A')
# population_model.departure_form (code_mv 2026-11-12, movement-structure probe; default absent = current model exactly):
#   {"juvenile": {"form": F, <param>: float (pinned) | {"init", "beta": [a, b], "lo", "hi"} (learned)}, "adult": {...}}
#   x = A(t-1)/K (breeder census, as Veit), m(x) = Veit min(x, 1) (smoothed, k = 10), u(N) = 1 - mated fraction (the
#   reproduction's Allee mate-finding deficit at the breeder census; absolute unless allee_relative).
#   F: "veit" m(x) | "const" c | "floor" c0 + (1 - c0) m(x) | "negdd" c exp(-k x) | "ushape" m(x) + (1 - m(x)) cu u(N)
#   Parameter slots (p1, p2): const (c, -), floor (c0, -), negdd (c, k), ushape (cu, -). Learned values reach the forward as
#   juvenile_departure_mult = (j1, j2, a1, a2) (age_priors site depf_vec); pinned values are read from the config here.
_DEPF = dict(load_age_model_config()['population_model'].get('departure_form') or {})
DEPF_ON = bool(_DEPF.get('juvenile') or _DEPF.get('adult'))
DEPF_SLOTS = {'veit': (), 'const': ('c',), 'floor': ('c0',), 'negdd': ('c', 'k'), 'ushape': ('cu',), 'ceiling': ('cmax',),
              'colage': ('c', 'b'), 'logis': ('c', 'b')}   # patch_colage1125; patch_ddlogis (screen 12-03)
def _depf_spec(age):
    d = dict(_DEPF.get(age) or {'form': 'veit'}); f = str(d.get('form', 'veit'))
    if f not in DEPF_SLOTS:
        raise ValueError(f'departure_form.{age}.form {f!r} not in {sorted(DEPF_SLOTS)}')
    return f, d
DEPF_JUV, _DEPF_JD = _depf_spec('juvenile'); DEPF_AD, _DEPF_AD = _depf_spec('adult')
DEPF_X0 = float(_DEPF.get('x0', 0.5))   # patch_ddlogis: reference density of the 'logis' form
def depf_xref(form):
    return DEPF_X0 if form == 'logis' else 1.0
_SORTC = dict(load_age_model_config()['population_model'].get('spatial_sorting') or {})   # patch_sort1125
import numpy as _np_sr
Z_SORT_LAND = (-jnp.asarray(_np_sr.load(_SORTC['z_file'])['z_land']) if _SORTC.get('enabled') else None)
def sort_weights(s, y, u, m):
    """patch_sort1125: (K, ...) per-origin piece weights for youth y (...), piece log-distance scores u (K,), masses m (K,)."""
    e = jnp.exp(s * y[None] * u.reshape((-1,) + (1,) * y.ndim))
    return e / jnp.sum(m.reshape((-1,) + (1,) * y.ndim) * e, axis=0, keepdims=True)
ADVECT_DISPERSERS = bool((load_age_model_config()['population_model'].get('advection') or {}).get('dispersers_only', False))   # patch_advd1125
DISEASE_COHERENT = os.environ.get('HOUFIN_DISEASE_COHERENT', '0') == '1'   # patch_discoh 12-14
SETTLE_PERPIECE = os.environ.get('HOUFIN_SETTLE_PERPIECE', '0') == '1'   # refitfix 1: path survival at the settled cell (option b)
SETTLE_PP_AGES = os.environ.get('HOUFIN_SETTLE_PP_AGES', 'both')        # test only: both | juv | ad | none
SETTLE_PP_MASK = os.environ.get('HOUFIN_SETTLE_PP_MASK', '1') == '1'    # mask arrivals to land BEFORE settlement
NEST_NOALLEE = os.environ.get('HOUFIN_NEST_NOALLEE', '0') == '1'   # patch_nestA (12-09): nest readout without the mated fraction
PSI_ANNUAL = os.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1'      # B1 (12-08): mobile adults draw psi every year
SETTLE_FORCE_OFF = os.environ.get('HOUFIN_SETTLE_OFF', '0') == '1'      # test only: no settlement
SETTLE_WINDOW_R = int(((load_age_model_config()['population_model'].get('settlement') or {}).get('window_radius', 0)) or 0)   # patch_ifdw1125
ADVECT_DENSITY = bool((load_age_model_config()['population_model'].get('advection') or {}).get('density', True))   # patch_adv1125
# patch_colage1125: static colonisation-age field for the juvenile 'colage' form (T, N_land)
import numpy as _np_cg
Z_COLAGE_LAND = (jnp.asarray(_np_cg.load(_DEPF_JD['z_file'])['z_land']) if DEPF_JUV == 'colage' else None)
def depf_pinned_vec():
    """(j1, j2, a1, a2) with every parameter at its pinned value or its init (learned ones are replaced by age_priors)."""
    out = []
    for f, d in ((DEPF_JUV, _DEPF_JD), (DEPF_AD, _DEPF_AD)):
        sl = DEPF_SLOTS[f]
        for i in range(2):
            v = d.get(sl[i]) if i < len(sl) else 0.0
            out.append(float(v['init']) if isinstance(v, dict) else float(v if v is not None else 0.0))
    return out
if DEPF_ON and DEPC_ON:
    raise ValueError('departure_form (code_mv) and departure_census (code_dep) are exclusive')


import os as _os_dc
DEP_CAP = _os_dc.environ.get('HOUFIN_DEP_CAP', '0') == '1'   # patch_depcap (screen 12-03)
NO_DEPCAP = _os_dc.environ.get('HOUFIN_NO_DEPCAP', '0') == '1'   # patch_pars2: smooth .95 cap removed (C2)
def dep_cap(z):
    """patch_depcap: identity for z <= .95, .95 + .05 tanh((z - .95)/.05) above (C1, < 1).
    patch_pars2 HOUFIN_NO_DEPCAP: identity everywhere; every DEP_CAP call site (here, natal_lik, laplace_fit_diag) goes
    through this function, so the DEP_CAP=1 structure (incl. _res_dep_scale's separate mobile share) is unchanged."""
    if NO_DEPCAP:
        return z
    return jnp.where(z <= 0.95, z, 0.95 + 0.05 * jnp.tanh((z - 0.95) / 0.05))


DEP_LOGIT = _os_dc.environ.get('HOUFIN_DEP_LOGIT', '0') == '1'            # patch_deplogit (screen 12-03)
NATIVE_NEUTRAL = _os_dc.environ.get('HOUFIN_NATIVE_NEUTRAL', '0') == '1'  # patch_deplogit test only
DEP_NATIVE_ALT = DEP_LOGIT or NATIVE_NEUTRAL
if NO_DEPCAP and not (DEP_CAP and DEP_LOGIT):   # patch_pars2
    raise ValueError('HOUFIN_NO_DEPCAP needs HOUFIN_DEP_CAP=1 (its code path is kept) and HOUFIN_DEP_LOGIT=1 (sigmoid departure)')
def dep_native(p, s, form, p1, p2):
    """patch_deplogit: departure with the native scale s; product p s (flag off) or on the logit scale (HOUFIN_DEP_LOGIT)."""
    s = jnp.ones_like(jnp.asarray(s, jnp.float64)) if NATIVE_NEUTRAL else s
    if not DEP_LOGIT:
        return p * s
    _lg = lambda q: jnp.log(jnp.clip(q, 1e-9, 1 - 1e-9)) - jnp.log1p(-jnp.clip(q, 1e-9, 1 - 1e-9))
    p0 = depf_p(form, jnp.ones(()) * depf_xref(form), p1, p2)
    t = jnn.sigmoid(_lg(p) + _lg(p0 * s) - _lg(p0))
    return jnp.where(s == 1.0, p * s, t)


def _veit_m(x):
    return jnp.clip(x - jnn.softplus(10.0 * (x - 1.0)) / 10.0, 1e-6, 1.0)


def depf_p(form, x, p1, p2, unmated=None):
    """Departure probability of one age class under form ``form`` at relative density x (before the native scale)."""
    x = jnp.maximum(x, 0.0)
    if form == 'veit':
        p = _veit_m(x)
    elif form == 'const':
        p = jnp.broadcast_to(p1, x.shape) + 0.0 * x
    elif form == 'floor':
        p = p1 + (1.0 - p1) * _veit_m(x)
    elif form == 'negdd':
        p = p1 * jnp.exp(-p2 * jnp.minimum(x, 20.0))
    elif form == 'ushape':
        m = _veit_m(x)
        p = m + (1.0 - m) * p1 * unmated
    elif form == 'colage':   # patch_colage1125: 'unmated' carries the standardised colonisation-age z
        _lc = jnp.log(jnp.clip(p1, 1e-6, 1 - 1e-6)) - jnp.log1p(-jnp.clip(p1, 1e-6, 1 - 1e-6))
        p = jnn.sigmoid(_lc + p2 * unmated) + 0.0 * x
    elif form == 'logis':     # patch_ddlogis (screen 12-03): logistic crowding departure anchored at x0
        _lc = jnp.log(jnp.clip(p1, 1e-6, 1 - 1e-6)) - jnp.log1p(-jnp.clip(p1, 1e-6, 1 - 1e-6))
        p = jnn.sigmoid(_lc + p2 * (jnp.minimum(x, 20.0) - DEPF_X0))
    elif form == 'ceiling':   # code_mv 2026-11-13 (user-approved): Veit shape capped at cmax (cmax = 1 -> 'veit' exactly)
        p = p1 * _veit_m(x)
    else:
        raise ValueError(form)
    return jnp.clip(p, 1e-6, 1.0)


def depf_unmated(N, K, allee_gamma, allee_relative=False):
    xx = N / jnp.maximum(K, 1e-6) if allee_relative else N
    return 1.0 - allee_mated_fraction(allee_gamma * jnp.maximum(xx, 0.0))


def clip_safe(x, min_val=-10.0, max_val=10.0):
    """Clip to a safe logit range so sigmoids don't saturate to 0/1 (NaN grads)."""
    return jnp.clip(x, min_val, max_val)


def rightpad(A, Lx, Ly, pad_value=1e-9):
    """Pad ``A`` to (Ly, Lx) on the bottom/right edges only (for linear FFT conv)."""
    pad_y = Ly - A.shape[0]
    pad_x = Lx - A.shape[1]
    return jnp.pad(A, ((0, pad_y), (0, pad_x)), constant_values=pad_value)


# population_model.numerics (set by age_priors at import; defaults = the legacy behaviour).
#   FFT_PAD_VALUE: what the linear-convolution padding is filled with. Legacy 1e-9 is a pseudo-zero:
#     the kernel spreads it back into the grid every step -- a continent-wide trickle of immigration.
#   FFT_FLOOR_ULPS: if set, convolution output below FFT_FLOOR_ULPS * eps(dtype) * max(output) is set
#     to 0 -- values the FFT cannot resolve. float32 round-off otherwise leaves a positive floor
#     (~1e-6..3e-5 per land cell) that acts as phantom immigration ahead of the front (E054c).
FFT_PAD_VALUE = 1e-9
FFT_FLOOR_ULPS = None
#   FFT_FLOOR_SMOOTH: replace the floor's hard cut-off with the C1 soft threshold x^3 / (x^2 + tol^2) (x > 0; 0 below):
#     ~x well above tol, ~x^3/tol^2 (effectively 0) well below. Same purpose (no float32 phantom floor), but U stays
#     continuous: the hard version made U jump (+.45 nats along -grad at the 66b stall) and the refine exploited it.
FFT_FLOOR_SMOOTH = False
#   FFT_FLOOR_FLOAT32_ONLY: apply the floor only to float32 convolutions (the MAP stage, where the round-off floor is
#     phantom immigration) and never in float64 (the refine), where exact extinction creates the Allee establishment
#     switch the optimiser exploits (E069) and the ~1e-16 round-off is suppressed by the Allee factor anyway.
FFT_FLOOR_FLOAT32_ONLY = False
#   SMOOTH_ALLOC: if set, the fitness ideal-free allocations (fitness_settle, subcell_reproduction) use a
#     compact C1 positive part with width = SMOOTH_ALLOC x the cell's (K/c) scale,
#     instead of max(n, 0) switched off at each cell's lambda0. The hard version puts a corner in the
#     allocation at every cell/slice threshold; L-BFGS stalled on such corners with |grad| ~1e6 along a
#     non-descent direction (E058b/c gradient anatomy).
SMOOTH_ALLOC = None


def _positive_part(n, scale):
    """max(n, 0), or compact C1 smoothing at SMOOTH_ALLOC x ``scale`` when enabled."""
    if SMOOTH_ALLOC is None:
        return jnp.maximum(n, 0.0)
    w = jnp.maximum(SMOOTH_ALLOC * scale, 1e-12)
    # Compact C1 smoothing: unlike softplus this is EXACTLY zero below -w, so an
    # empty/near-zero-capacity slice cannot acquire a continent-wide numerical
    # population tail.  Clip before evaluating the quadratic so unselected
    # branches cannot overflow and poison reverse-mode through 0 * inf.
    nm = jnp.clip(n, -w, w)
    transition = (nm + w) ** 2 / (4.0 * w)
    return jnp.where(n >= w, n, jnp.where(n <= -w, 0.0, transition))
# Occupancy (E063): below this psi a cell is treated as empty (m = 0). Together with the closure's own
# consistency psi >= 1 - exp(-b N) (enforced in occupied_density) m stays <= ~1/b birds wherever N > 0,
# even when float32 rounding breaks the identity or underflows psi.
_PSI_FLOOR = 1e-30


def occupied_density(N, psi, b):
    """(psi_c, m): psi made consistent with N (psi >= 1 - exp(-b N)) and the occupied-conditional density
    m = N / psi_c, 0 where the cell is effectively empty -- safe for values and gradients."""
    psi_c = jnp.clip(jnp.maximum(psi, -jnp.expm1(-b * jnp.maximum(N, 0.0))), 0.0, 1.0)
    ok = psi_c > _PSI_FLOOR
    m = jnp.where(ok, N / jnp.where(ok, psi_c, 1.0), 0.0)
    return psi_c, m


def pairing_fraction(birds_occupied, n_iter=12):
    """Fraction of birds that can form a pair in an OCCUPIED realisation holding on average
    ``birds_occupied`` (>= 1) birds -- sex-ratio stochasticity at the scale of individual birds.

    Birds are Poisson(lam) with random sexes, conditioned on >= 1 bird, so the occupied mean is
    lam / (1 - exp(-lam)); lam solves lam = x (1 - exp(-lam)) (x = 1 -> lam = 0), by Newton from
    lam0 = 2 (x - 1) near one bird (the root's expansion there) and lam0 = x above.
    Males and females are independent Poisson(lam/2); pairs = min(M, F), and
    E[2 min(M, F)] / E[M + F] = 1 - exp(-lam) (I0(lam) + I1(lam))  (Skellam). A lone bird -> 0; large
    groups -> 1 - sqrt(2 / (pi lam)) -> 1, so the mean-field model is recovered as b -> infinity.
    """
    from jax.scipy.special import i0e, i1e
    x = jnp.maximum(birds_occupied, 1.0)
    lam = jnp.where(x < 2.0, 2.0 * (x - 1.0), x)
    for _ in range(n_iter):
        f = lam + x * jnp.expm1(-lam)
        df = jnp.maximum(1.0 - x * jnp.exp(-lam), 1e-6)
        lam = jnp.maximum(lam - f / df, 0.0)
    lam = jnp.maximum(lam, 1e-12)
    return jnp.clip(1.0 - i0e(lam) - i1e(lam), 0.0, 1.0)


def rightpad_convolution(pop, dispersal_kernel_pad):
    """Convolve a population grid with a (pre-FFT'd, padded) dispersal kernel.

    Right-pads ``pop`` to the kernel's padded size so the circular FFT product
    is a *linear* convolution, then crops back to the original grid shape.
    """
    Ly, Lx = dispersal_kernel_pad.shape
    pop_pad = rightpad(pop, Lx, Ly, FFT_PAD_VALUE)
    conv = jnp.fft.ifft2(jnp.fft.fft2(pop_pad) * dispersal_kernel_pad)
    out = jnp.real(conv)[:pop.shape[0], :pop.shape[1]]
    if FFT_FLOOR_ULPS is not None and not (FFT_FLOOR_FLOAT32_ONLY and out.dtype != jnp.float32):
        tol = FFT_FLOOR_ULPS * jnp.finfo(out.dtype).eps * lax.stop_gradient(jnp.max(jnp.abs(out)))
        if FFT_FLOOR_SMOOTH:
            pos = jnp.maximum(out, 0.0)
            # denominator floored at 1e-150 (was + tiny): on an all-zero grid (tol = 0; e.g. the lineage sub-pool before the
            # release) the derivative's denominator den^2 = tiny^2 underflows to 0 -> 0/0 NaN that the FFT spreads everywhere.
            # Grids with any O(1e-60+) mass have tol^2 >> 1e-150, so this is the old formula there.
            out = pos * pos * pos / jnp.maximum(pos * pos + tol * tol, 1e-150)
        else:
            out = jnp.where(out > tol, out, 0.0)
    return out

N_DIRECTIONS = 4   # build_kernels.make_radial_directional_kernels: index = direction * n_bands + band


def juvenile_band_weights(juvenile_fft_kernel_stack, band_logw):
    """Per-kernel multipliers that reweight the juvenile kernel's RADIAL BANDS, mass-preserving.

    ``band_logw`` (n_bands - 1,) are log-weights of the outer bands relative to the innermost
    (fixed 0). Band b's weight is w_b = exp(theta_b) / sum_b M_b exp(theta_b), M_b its current
    mass (every kernel's mass is the zero-frequency term of its FFT), so the reweighted kernel
    still integrates to 1 and theta = 0 is the current kernel exactly. Raising an outer band's
    weight fattens the tail -- long jumps that seed satellites ahead of the front -- WITHOUT new
    path features: each band keeps its own precomputed journey survival Q.
    """
    K = juvenile_fft_kernel_stack.shape[0]
    n_bands = K // N_DIRECTIONS
    mass = jnp.real(juvenile_fft_kernel_stack[:, 0, 0]).reshape(N_DIRECTIONS, n_bands).sum(0)
    theta = jnp.concatenate([jnp.zeros((1,), band_logw.dtype), band_logw])
    w = jnp.exp(theta) / jnp.sum(mass * jnp.exp(theta))
    return jnp.tile(w, N_DIRECTIONS)                                   # (K,), direction-major


def land_cross_correlation(x, kernel_fft):
    """sum_p K(p - o) x(p) for every origin o: the mass a kernel launched from o puts on the field x (x on the grid,
    zero-padded to the kernel frame; kernel_fft (..., Ly, Lx)). The edge correction is this with x = land."""
    Ly, Lx = kernel_fft.shape[-2:]
    Ny, Nx = x.shape
    x_pad = jnp.zeros((Ly, Lx), x.dtype).at[:Ny, :Nx].set(x)
    return jnp.real(jnp.fft.ifft2(jnp.fft.fft2(x_pad) * jnp.conj(kernel_fft)))[..., :Ny, :Nx]


def attraction_weights(N_total, K, land_mask, a, eps_attr, eps=1e-6):
    """Conspecific attraction (population_model.settlement_attraction): destination weight w = (eps_attr + x)^a,
    x = N/K before dispersal, softly capped at 1 (as the Veit departure rule). Returned as w - 1 = expm1(a log(eps_attr
    + x)), which is EXACTLY 0 at a = 0, so a = 0 reproduces the current model bit for bit."""
    x = N_total / jnp.maximum(K, eps)
    x = jnp.clip(x - jnn.softplus(10.0 * (x - 1.0)) / 10.0, 0.0, 1.0)
    return jnp.expm1(a * jnp.log(eps_attr + x)) * land_mask


def juvenile_band_mean_km(kernel_fft_stack, cell_km=54.0):
    """Mean distance (km) of each kernel band's real-space mass, wrapped FFT layout (patch_habk1125)."""
    kr = jnp.maximum(jnp.real(jnp.fft.ifft2(kernel_fft_stack)), 0.0)
    Ly, Lx = kr.shape[-2:]
    iy, ix = jnp.arange(Ly), jnp.arange(Lx)
    dy, dx = jnp.minimum(iy, Ly - iy), jnp.minimum(ix, Lx - ix)
    d = cell_km * jnp.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
    return jnp.sum(kr * d, axis=(-2, -1)) / jnp.maximum(jnp.sum(kr, axis=(-2, -1)), 1e-300)


def habitat_kernel_wm1(K, habk):
    """Per-band destination weights minus 1 for the habitat kernel (patch_habk1125): land * expm1(beta g_k (log K - log K_geo))."""
    _hb, _gk, _lm, _jlc = habk
    _lk = jnp.log(jnp.maximum(K, 1e-12))
    _lref = jnp.sum(_lm * _lk) / jnp.maximum(jnp.sum(_lm), 1.0)
    return _lm[None] * jnp.expm1((_hb * _gk)[:, None, None] * (_lk - _lref)[None])


def attraction_ratio(wm1, kernel_fft, land_corr, tiny=1e-12):
    """r(o) = sum_p K(p-o) land(p) w(p) / sum_p K(p-o) land(p): the mean attraction weight over the land a kernel
    launched from origin o reaches, as 1 + corr(land (w - 1)) / corr(land). Dividing the origin's dispersers by r makes
    the weighted allocation mass-preserving per origin and kernel; r = 1 exactly when w = 1."""
    num = land_cross_correlation(wm1, kernel_fft)
    ok = land_corr > tiny
    return jnp.maximum(1.0 + jnp.where(ok, num / jnp.where(ok, land_corr, 1.0), 0.0), 1e-6)


OPPOSITE_DIRECTION = (1, 0, 3, 2)   # N <-> S, E <-> W in the direction order N, S, E, W


def directional_choice_weights(signal, kernel_mass, kappa):
    """Directional choice (population_model.directional_choice): per-origin multipliers v (..., K) on the juvenile
    dispersers sent into each direction of each radial band, mass-preserving within a band.

    signal (..., K): habitat of each kernel's path field at the origin; the habitat AHEAD of a departure in direction d
    is the opposite direction's path feature (to_SOUTH's segments run north of the origin). Within band b,
    v_d = (1 + e_d) / (1 + sum_d' p_d' e_d'), e_d = expm1(kappa (A_d - sum_d' p_d' A_d')), A_d = signal of opposite(d),
    p_d = the direction's share of the band's kernel mass. So sum_d p_d v_d = 1 (the band keeps its mass) and
    kappa = 0 gives v = 1 EXACTLY (e = 0). Softmax-equivalent: v_d proportional to exp(kappa A_d)."""
    K = signal.shape[-1]
    nb = K // N_DIRECTIONS
    s = signal.reshape(signal.shape[:-1] + (N_DIRECTIONS, nb))
    A = s[..., jnp.asarray(OPPOSITE_DIRECTION), :]
    m = kernel_mass.reshape(N_DIRECTIONS, nb)
    p = m / jnp.sum(m, axis=0, keepdims=True)
    A_bar = jnp.sum(p * A, axis=-2, keepdims=True)
    e = jnp.expm1(kappa * (A - A_bar))
    v = (1.0 + e) / (1.0 + jnp.sum(p * e, axis=-2, keepdims=True))
    return v.reshape(signal.shape)


def juvenile_dispersal_vectorized(
    juvenile_dispersers: jnp.ndarray,       
    juvenile_fft_kernels: jnp.ndarray,      
    Q: jnp.ndarray,                         
    juvenile_edge_correction_stack: jnp.ndarray,
    eps: float = 1e-6,
    kernel_weights=None,
    attraction=None,
    origin_weights=None,
    alt=None,
    return_pieces=False,
):
    """Disperse juveniles through the directional/radial kernel stack.

    ``alt`` (optional (alt_kernels, alt_edge_stack, share (Ny, Nx))): population_model.kernel_ramp -- each origin sends a
    fraction ``share`` of its dispersers through the ALTERNATE kernel stack (same bands / labels), the rest through the
    base stack; journey survival Q is shared. alt=None is the current model exactly.

    ``origin_weights`` (optional (K, Ny, Nx)): per-origin multipliers on the dispersers sent into each kernel
    (directional choice; mass-preserving within each band, 1 = current).

    Each kernel is applied to the (edge-corrected) disperser field, the arrivals
    are scaled by the per-kernel journey-survival ``Q``, and the surviving
    settlers are summed across kernels. The edge correction divides out the
    fraction of each kernel's footprint that lay over land, so probability mass
    isn't lost to ocean/off-grid cells.
    """
    def single_kernel_prop(kernel_fft, land_fraction_map):
        boosted_source = juvenile_dispersers / (land_fraction_map + eps)
        settled = rightpad_convolution(boosted_source, kernel_fft)
        return settled

    if alt is not None and (origin_weights is not None or attraction is not None):
        raise NotImplementedError("kernel_ramp is not combined with directional_choice / settlement_attraction")
    if origin_weights is not None:
        def single_kernel_prop(kernel_fft, land_fraction_map, v_k):
            boosted_source = juvenile_dispersers * v_k / (land_fraction_map + eps)
            return rightpad_convolution(boosted_source, kernel_fft)
        potential_settlers = jax.vmap(single_kernel_prop)(
            juvenile_fft_kernels, juvenile_edge_correction_stack, origin_weights)
        if attraction is not None:
            raise NotImplementedError("directional_choice is not combined with settlement_attraction")
    elif attraction is None and alt is not None:
        alt_kernels, alt_edge, share = alt
        def split_prop(kernel_fft, land_fraction_map, part):
            return rightpad_convolution(juvenile_dispersers * part / (land_fraction_map + eps), kernel_fft)
        potential_settlers = (jax.vmap(lambda k, e: split_prop(k, e, 1.0 - share))(juvenile_fft_kernels, juvenile_edge_correction_stack)
                              + jax.vmap(lambda k, e: split_prop(k, e, share))(alt_kernels, alt_edge))
    elif attraction is None:
        potential_settlers = jax.vmap(single_kernel_prop)(
            juvenile_fft_kernels,
            juvenile_edge_correction_stack
        )
    else:
        # conspecific attraction: settlers from origin o via kernel k land at p in proportion to K_k(p-o) w(p) on land,
        # renormalised per (o, k) by r_k(o) (attraction_ratio); then journey survival Q_k(p) as before.
        wm1, juv_land_corr = attraction
        r = (jax.vmap(attraction_ratio)(wm1, juvenile_fft_kernels, juv_land_corr) if wm1.ndim == 3
             else attraction_ratio(wm1, juvenile_fft_kernels, juv_land_corr))           # (K, Ny, Nx); 3-D wm1 = per band (habk)
        def attracted_kernel_prop(kernel_fft, land_fraction_map, r_k):
            boosted_source = juvenile_dispersers / (land_fraction_map + eps) / r_k
            return rightpad_convolution(boosted_source, kernel_fft)
        potential_settlers = jax.vmap(attracted_kernel_prop)(
            juvenile_fft_kernels, juvenile_edge_correction_stack, r) * ((1.0 + wm1) if wm1.ndim == 3 else (1.0 + wm1)[None])
    
    if return_pieces:   # refitfix 1: per-piece arrivals BEFORE journey survival (K, Ny, Nx)
        return potential_settlers if kernel_weights is None else potential_settlers * kernel_weights[:, None, None]
    successful_settlers = potential_settlers * Q
    if kernel_weights is not None:          # radial-band reweighting (juvenile_band_weights)
        successful_settlers = successful_settlers * kernel_weights[:, None, None]
    return jnp.sum(successful_settlers, axis=0)

def departure_logit(x, intercept, slope, target_fraction, crowding_beta=None, crowding_kappa=5.0):
    """Departure log-odds at relative density ``x = N/K``: a free-sign linear arm, plus the optional
    non-negative crowding arm that switches on smoothly above capacity (x > 1)."""
    z = intercept + slope * (x - target_fraction)
    if crowding_beta is not None:
        z = z + crowding_beta * jnn.softplus(crowding_kappa * (x - 1.0)) / crowding_kappa
    return z


# patch_ajexact (12-06, default OFF; HOUFIN_AJ_MEMB_EXACT=1): age_priors stores the learned-kernel table's wedge x band
# memberships here (normalised over pieces); adult_journey_membership then returns them for any stack of the same shape.
EXACT_MEMB = None
AJ_EXACT_COUNT = {'exact': 0, 'computed': 0}


def adult_journey_membership(juvenile_fft_kernel_stack):
    if os.environ.get('HOUFIN_AJ_MEMB_EXACT', '0') == '1':
        if EXACT_MEMB is None:
            raise ValueError('HOUFIN_AJ_MEMB_EXACT=1 needs learned kernels (age_priors sets EXACT_MEMB from the kernel table)')
        if tuple(EXACT_MEMB.shape) == tuple(juvenile_fft_kernel_stack.shape):
            AJ_EXACT_COUNT['exact'] += 1
            return jnp.asarray(EXACT_MEMB, jnp.real(juvenile_fft_kernel_stack[:1, :1, :1]).dtype)
        AJ_EXACT_COUNT['computed'] += 1
        print(f"[patch_ajexact] WARNING: stack shape {tuple(juvenile_fft_kernel_stack.shape)} != stored memberships "
              f"{tuple(EXACT_MEMB.shape)}; membership computed from the kernel at this call", flush=True)
    """code_mv adult journey: the juvenile pieces' memberships (K, Ly, Lx) in the wrapped real-space layout; the adult
    kernel is split over the direction x distance pieces by these shares. Shared by the forward and both banding terms."""
    _jr = jnp.maximum(jnp.real(jnp.fft.ifft2(juvenile_fft_kernel_stack)), 0.0)                     # (K, Ly, Lx)
    if os.environ.get('HOUFIN_AJ_MEMB_SAFE', '0') == '1':
        # 11-17 HMC NaN fix (test switch): where the juvenile total underflows to FFT noise (0 or < 1e-150), the unselected
        # branch's derivative involves s**2 -> 0, i.e. 0/0 = NaN, which where() multiplies by 0 -> still NaN (finite value,
        # NaN reverse-mode gradient in the juvenile kernel's mean/shape; compile-dependent through FFT rounding). Double where:
        # the divided denominator is 1 off the ok set. Values change only in cells whose juvenile total is < 1e-150.
        _s = jnp.sum(_jr, axis=0, keepdims=True); _ok = _s > 1e-150
        return jnp.where(_ok, _jr / jnp.where(_ok, _s, 1.0), 1.0 / _jr.shape[0])
    _memb = _jr / jnp.maximum(jnp.sum(_jr, axis=0, keepdims=True), 1e-300)
    return jnp.where(jnp.sum(_jr, axis=0, keepdims=True) > 0, _memb, 1.0 / _jr.shape[0])


def adult_journey_pieces_fft(juvenile_fft_kernel_stack, adult_fft_kernel):
    """FFTs of the adult kernel's pieces, membership_k x adult kernel in real space, (K, Ly, Lx)."""
    _ad_real = jnp.real(jnp.fft.ifft2(adult_fft_kernel))
    return jnp.fft.fft2(adult_journey_membership(juvenile_fft_kernel_stack) * _ad_real[None])


def dispersal_step_age_structured(
    N_a, N_j, K, 
    dispersal_logit_intercept, dispersal_logit_slope, target_fraction,
    adult_edge_correction, juvenile_edge_correction_stack,
    adult_fft_kernel, juvenile_fft_kernel_stack,
    Q_grid,
    eps=1e-6,
    adult_logit_offset=0.0,
    crowding_beta=None,
    crowding_kappa=5.0,
    kernel_weights=None,
    return_adult_arrivals=False,
    veit_departure=False,
    departure_density=None,
    departure_probabilities_override=None,
    departure_scale=None,
    attraction=None,
    origin_weights=None,
    juvenile_alt=None,
    habk=None,
    return_probs=False,
    adult_region=None,
    juvenile_departure_density=None,
    juvenile_departure_mult=None,
    allee_gamma_dep=None,
    allee_relative_dep=False,
    adult_journey=None,
    juvenile_departure_z=None,
    return_pieces=False,
    origin_scale=None,
):
    """One dispersal step for both age classes, with density-dependent departure.

    code_dep (2026-11-12): population_model.departure_census picks the density each age's departure reads (see the module
    constants DEPC_*). ``juvenile_departure_density`` freezes the juvenile pool J used by an "AJ" census (as
    ``departure_density`` freezes A; for attribution replays); ``juvenile_departure_mult`` = s_j for "sA" (traced when
    free; default the config's pinned s_j).

    ``attraction`` (optional (a, eps_attr, land_mask, adult_land_corr (Ny, Nx) or None, juv_land_corr (K, Ny, Nx))):
    conspecific attraction in settlement (population_model.settlement_attraction). Each disperser cohort (adults:
    the isotropic kernel, if adult_land_corr is given; juveniles: each direction x band kernel) settles at
    destination p in proportion to kernel(p - o) x land(p) x w(p), w = (eps_attr + N/K)^a from the PRE-dispersal
    density, normalised per origin and kernel (so no birds are created or lost; it composes with the edge correction
    as edge_correction x r, r = the kernel-weighted mean of w over the reachable land). Journey survival Q_k(p) then
    multiplies the juvenile arrivals exactly as before. a = 0 is the current model exactly.

    Departure probability rises logistically with local density relative to K
    (``dispersal_logit_*``, ``target_fraction``); ``adult_logit_offset`` shifts the adult
    curve only (breeding vs natal dispersal; 0 = shared). ``crowding_beta`` (>= 0, None = off)
    adds the above-capacity arm ``crowding_beta * softplus(kappa*(N/K - 1)) / kappa``, so a
    cell over K sends a pulse even when the low-density slope is negative (see
    departure_logit). Adults use the single isotropic
    kernel; juveniles use the directional/radial stack with journey survival.
    Returns (adults after dispersal, juvenile stayers, juvenile arrivals).
    """
    N_a = jnp.maximum(N_a, 0.0)
    N_j = jnp.maximum(N_j, 0.0)
    N_total = N_a + N_j
    # population_model.occupancy: birds decide on the density where they actually are (the
    # occupied-conditional m), while the emigrant COUNTS stay expected values (N * p).
    # 2026-11-10 (audit A3-4, user "fix all"): density dependence uses ONE census, the breeders. The adult pool at the start of
    # the year (N_a = last summer's breeders A_{t-1}, plus any released adults) is that census, and K is the breeder capacity,
    # so departure p = min(A/K, 1) (Veit & Lewis eq. 18 on the breeder census). Before: (A + J)/K, the post-breeding total
    # against a K that was defined on a mixed pre/post-winter census.
    N_dep = N_a if departure_density is None else departure_density

    K_safe = jnp.maximum(K, eps)
    z_total = departure_logit(N_dep / K_safe, dispersal_logit_intercept, dispersal_logit_slope,
                              target_fraction, crowding_beta, crowding_kappa)
    z_total = clip_safe(z_total)
    p_total = jnn.sigmoid(z_total)
    p_adult = jnn.sigmoid(clip_safe(z_total + adult_logit_offset))
    if veit_departure:
        # Veit & Lewis (1996) eq. 18: p(N) = N / N* below capacity, 1 at or above it, both ages --
        # sparse populations stay together (mates), dense ones disperse. Smoothed (k = 10) for
        # gradients; no parameters.
        x = N_dep / K_safe
        p_v = jnp.clip(x - jnn.softplus(10.0 * (x - 1.0)) / 10.0, 1e-6, 1.0)
        p_total = p_adult = p_v
    if DEPC_ON or juvenile_departure_mult is not None:
        # code_dep departure census per age (default A for both = the branch above exactly)
        _Jc = N_j if juvenile_departure_density is None else juvenile_departure_density
        if DEPC_JUV == 'AJ':
            x_j = (N_dep + _Jc) / K_safe
        elif DEPC_JUV == 'sA':
            x_j = (DEPC_SJ if juvenile_departure_mult is None else juvenile_departure_mult) * N_dep / K_safe
        elif DEPC_JUV == 'C':
            x_j = jnp.full_like(N_dep, DEPC_CJ if juvenile_departure_mult is None else juvenile_departure_mult)
        else:
            x_j = N_dep / K_safe
        x_a = (N_dep + _Jc) / K_safe if DEPC_AD == 'AJ' else N_dep / K_safe
        if veit_departure:
            _pv = lambda x: jnp.clip(x - jnn.softplus(10.0 * (x - 1.0)) / 10.0, 1e-6, 1.0)
            p_total, p_adult = _pv(x_j), _pv(x_a)
        else:
            _z = lambda x: clip_safe(departure_logit(x, dispersal_logit_intercept, dispersal_logit_slope,
                                                     target_fraction, crowding_beta, crowding_kappa))
            p_total = jnn.sigmoid(_z(x_j)); p_adult = jnn.sigmoid(clip_safe(_z(x_a) + adult_logit_offset))
    if DEPF_ON:
        # code_mv departure forms (requires the Veit departure base); juvenile_departure_mult = (j1, j2, a1, a2)
        if not veit_departure:
            raise NotImplementedError('departure_form (code_mv) requires population_model veit departure')
        _pv = jnp.asarray(depf_pinned_vec()) if juvenile_departure_mult is None else juvenile_departure_mult
        _x = N_dep / K_safe
        _u = (depf_unmated(N_dep, K_safe, allee_gamma_dep, allee_relative_dep)
              if 'ushape' in (DEPF_JUV, DEPF_AD) else None)
        p_total = depf_p(DEPF_JUV, _x, _pv[0], _pv[1], juvenile_departure_z if DEPF_JUV == 'colage' else _u)
        p_adult = depf_p(DEPF_AD, _x, _pv[2], _pv[3], _u)
    if departure_probabilities_override is not None:
        p_adult,p_total=departure_probabilities_override
    elif OVERFLOW_ENABLED:
        p_adult,p_total=overflow_probabilities(N_a,N_j,K_safe)
    if departure_scale is not None:     # population_model.native_departure (E077): fewer leave the native range
        if isinstance(departure_scale, tuple) and DEP_NATIVE_ALT and DEPF_ON:   # patch_deplogit (cap after, residents after)
            _dl4 = len(departure_scale) == 4
            p_total = dep_native(p_total, departure_scale[0], DEPF_JUV, _pv[0], _pv[1])
            p_adult = dep_native(p_adult, departure_scale[2] if _dl4 else departure_scale[1], DEPF_AD, _pv[2], _pv[3])
            if DEP_CAP:
                p_total, p_adult = dep_cap(p_total), dep_cap(p_adult)
            if _dl4:
                p_adult = p_adult * departure_scale[3]
        elif isinstance(departure_scale, tuple) and DEP_CAP and len(departure_scale) == 4:   # patch_depcap + residents:
            p_total = dep_cap(p_total * departure_scale[0])                                   # (s_j, s_a mob, s_a, mob)
            p_adult = dep_cap(p_adult * departure_scale[2]) * departure_scale[3]
        elif isinstance(departure_scale, tuple):   # code_nleave 11-20: (juvenile, adult) native scales
            p_total, p_adult = p_total * departure_scale[0], p_adult * departure_scale[1]
            if DEP_CAP:   # patch_depcap
                p_total, p_adult = dep_cap(p_total), dep_cap(p_adult)
        else:
            p_total, p_adult = p_total * departure_scale, p_adult * departure_scale
            if DEP_CAP:   # patch_depcap
                p_total, p_adult = dep_cap(p_total), dep_cap(p_adult)

    adult_dispersers = N_a * p_adult
    adult_stayers = N_a * (1.0 - p_adult)
    juv_attr = None
    if attraction is not None:
        a_attr, eps_attr, land_m, adult_land_corr, juv_land_corr = attraction
        wm1 = attraction_weights(N_total, K, land_m, a_attr, eps_attr, eps)
        juv_attr = (wm1, juv_land_corr)
    if habk is not None:   # patch_habk1125: habitat-weighted redistribution kernel (juveniles)
        if attraction is not None:
            raise NotImplementedError("habitat_kernel is not combined with settlement_attraction")
        juv_attr = (habitat_kernel_wm1(K, habk), habk[3])
    if adult_region is not None:
        # population_model.region_kernels (regk 2026-11-11): adults leaving western-origin cells (weight m_W) use the
        # western adult kernel (adult_fft_kernel / adult_edge_correction), the rest the eastern one; each normalised
        # over land by its own edge correction. m_W = 1 everywhere with equal kernels is the current model exactly.
        if attraction is not None:
            raise NotImplementedError("region_kernels is not combined with settlement_attraction")
        mW, adult_fft_E, adult_edge_E = adult_region
        adult_arriving = (rightpad_convolution(adult_dispersers * mW / (adult_edge_correction + eps), adult_fft_kernel)
                          + rightpad_convolution(adult_dispersers * (1.0 - mW) / (adult_edge_E + eps), adult_fft_E))
    elif attraction is not None and adult_land_corr is not None:
        r_a = attraction_ratio(wm1, adult_fft_kernel, adult_land_corr)
        adult_boosted = adult_dispersers / (adult_edge_correction + eps) / r_a
        adult_arriving = rightpad_convolution(adult_boosted, adult_fft_kernel) * (1.0 + wm1)
    elif adult_journey is not None:
        # code_mv adult journey survival: the adult kernel split over the juvenile pieces; movers survive with the piece's
        # adult-type path factor Qa_k(dest) INSTEAD of the arrival cell's adult survival (applied later to every adult there)
        _pieces_fft, _Qa_g, _Sa_g = adult_journey
        adult_boosted = (adult_dispersers if origin_scale is None else adult_dispersers * origin_scale) / (adult_edge_correction + eps)
        _arr_k = jax.vmap(lambda kf: rightpad_convolution(adult_boosted, kf))(_pieces_fft)        # (K, Ny, Nx)
        adult_arriving = jnp.sum(_arr_k * _Qa_g, axis=0) / jnp.maximum(_Sa_g, 1e-6)
        if return_pieces:   # refitfix 1: (adult stayers, adult pieces, juvenile stayers, juvenile pieces), all pre-survival
            return (adult_stayers, _arr_k, N_j * (1.0 - p_total),
                    juvenile_dispersal_vectorized(N_j * p_total if origin_scale is None else N_j * p_total * origin_scale,
                                                  juvenile_fft_kernel_stack, Q_grid, juvenile_edge_correction_stack,
                                                  eps, kernel_weights=kernel_weights, attraction=juv_attr,
                                                  origin_weights=origin_weights, alt=juvenile_alt, return_pieces=True))
    else:
        adult_boosted = adult_dispersers / (adult_edge_correction + eps)
        adult_arriving = rightpad_convolution(adult_boosted, adult_fft_kernel)
    
    N_a_post = adult_stayers + adult_arriving
    
    juvenile_dispersers = N_j * p_total
    juvenile_stayers = N_j * (1.0 - p_total)
    juvenile_arriving = juvenile_dispersal_vectorized(
        juvenile_dispersers,
        juvenile_fft_kernel_stack,
        Q_grid,
        juvenile_edge_correction_stack,
        eps,
        kernel_weights=kernel_weights,
        attraction=juv_attr,
        origin_weights=origin_weights,
        alt=juvenile_alt,
    )

    out = (N_a_post, juvenile_stayers, juvenile_arriving) + ((adult_arriving,) if return_adult_arrivals else ())
    # return_probs (population_model.lineage): the departure probabilities actually used, so a lineage sub-pool can be
    # moved with the SAME per-cell departure (decided on the total density) -- dispersal is then linear in the sub-pool.
    return out + (((p_adult, p_total),) if return_probs else ())


def _relu_s(x):
    """patch_settle1125: smooth max(0, x) (softplus(10 x) / 10)."""
    return jnp.logaddexp(0.0, 10.0 * x) / 10.0


def settle_survival_smooth(z, m):
    """patch_settle1125: settlement survival of juvenile movers at destination quality z: exp(-m relu_s(-z)); m = 0 -> 1."""
    return jnp.exp(-m * _relu_s(-z))


def settle_z_land(mode, Sa, Sj, Fmax, K, eps=1e-6, clip=4.0):
    """patch_settle1125: destination quality on land arrays (..., N_land): 'lam' = log(Sa + Sj Fmax); 'K' = standardised log K."""
    if mode == 'lam':
        return jnp.log(jnp.maximum(Sa + Sj * Fmax, eps))
    ok = K > eps; lk = jnp.log(jnp.maximum(K, eps))
    n = jnp.maximum(jnp.sum(ok, axis=-1, keepdims=True), 1.0)
    mu = jnp.sum(jnp.where(ok, lk, 0.0), axis=-1, keepdims=True) / n
    sd = jnp.sqrt(jnp.sum(jnp.where(ok, (lk - mu) ** 2, 0.0), axis=-1, keepdims=True) / n) + 1e-12
    return jnp.where(ok, jnp.clip((lk - mu) / sd, -clip, clip), -clip)

def _res_init_share(psi, Sa0, land_rows, land_cols, like):
    """B1: stationary share under the annual rule at the first year's adult survival (stationary share under the annual rule)."""
    sa = jnp.zeros_like(like).at[land_rows, land_cols].set(jnp.clip(Sa0, 0.0, 1.0 - 1e-9))
    return 1.0 - (1.0 - psi) * (1.0 - sa) / (1.0 - sa * (1.0 - psi))


def forward_sim_age_structured(
    Sa_flat, Sj_flat, Fmax_flat, K_flat, c_flat, Q_flat,
    land_rows, land_cols,           
    land_mask,
    adult_fft_kernel, juvenile_fft_kernel_stack,
    adult_edge_correction, juvenile_edge_correction_stack,
    initpop_latent, dispersal_random, inv_pop,
    time, inv_locations, inv_timestep,
    dispersal_logit_intercept, dispersal_logit_slope,
    allee_gamma,
    target_fraction=0.8,
    allee_exempt_years=0,
    allee_relative=False,
    settle_block=0,
    dispersal_adult_offset=0.0,
    crowding_beta=None,
    crowding_kappa=5.0,
    settle_weight="capacity",
    settle_tau=0.0,
    strata_u=None,
    strata_a=None,
    subcell_beta_k=0.0,
    subcell_delta_f=0.0,
    subcell_sigma_s=None,
    subcell_survival_affects_allocation=True,
    disease_m_amp=None,
    disease_k_half=1.0,
    disease_hill_n=1.0,
    juvenile_kernel_weights=None,
    settle_dispersers_only=False,
    veit_departure=False,
    yearling_breeding=False,
    veit_reproduction=False,
    occupancy_b=None,
    process_noise=None,
    departure_scale=None,
    process_noise_low_density=None,
    process_noise_groups=None,
    state_warp=None,
    state_anchor=None,
    attraction=None,
    directional_weights=None,
    nest_cells=None,
    kernel_ramp=None,
    colonization_clock=None,
    urban_mating=None,
    survival_dd_c=None,
    lineage_delta=None,
    growth_kernel=None,
    init_adult_share=None,
    init_res_share=None,
    quasi_extinction=None,
    region_kernels=None,
    juvenile_departure_mult=None,
    adult_journey_Q=None,
    settle_mort=None,
    settle_mode='lam',
    advect=None,
    sort_in=None,
    habk=None,
    adult_resident=None,
    native_kernels=None,
):
    """Run the age-structured simulation for ``time`` years.

    ``juvenile_departure_mult`` (code_dep 2026-11-12): s_j for population_model.departure_census juvenile "sA" (traced
    when free); None = the config's pinned value.

    ``init_adult_share`` (optional (Ny, Nx), 2026-11-10 audit A3-3): adult share of ``initpop_latent`` at the start (the
    spin-up's own end-of-year age split). None = the legacy 50/50 split.

    ``growth_kernel`` (optional (eta_s (time, N_land), A_s (time, N_land, P), eta_r, A_r, k (time, N_land) | None, d_s,
    d_r, spec); population_model.growth_kernel, research prototype 2026-11-08, see src/model/growth_kernel.py): the
    density-dependent local update is LEARNED. Adult survival s = sigmoid(eta_s + A_s . phi(u) [+ d_s . psi(u_tot - k)])
    and births per breeder rho = exp(eta_r + A_r . phi(u) [+ d_r . psi(u_tot - k)]), u the log post-dispersal densities
    (adults, juveniles), replace Sa / (1 + c_s crowd), Beverton-Holt Fmax, Allee and K in
    the reproduction step; juvenile survival (Sj stayers, Q dispersers), dispersal and disease are unchanged. Yearling
    breeding only. Adds two outputs after the three density grids: realised s and rho on the land cells, (time, N_land),
    pre-disease. None = the original model exactly.

    ``lineage_delta`` (optional scalar; population_model.lineage, 2026-11-07): track the INTRODUCED lineage (birds descended
    from the release pulse) as a sub-population I of the total N. It shares everything with the total -- departure decided on
    the total density, the same kernels, Allee, crowding, survival, disease -- except that introduced BREEDERS produce
    e^lineage_delta times the native per-breeder births. Cell fecundity is the breeder-weighted mean (1 - q + q e^delta), q =
    the introduced share of breeders, and introduced newborns are q e^delta / (1 - q + q e^delta) of the births. Population
    structure, not geography: lineages mix wherever they meet. None = the original model exactly. The introduced total is
    returned after the three density grids (before any nest readout).

    ``survival_dd_c`` (optional, (time, N_land)): adult-survival density brake (population_model.adult_survival_dd);
    Sa_eff = Sa / (1 + c_s * crowding(N/K)) in the reproduction step. None = the original model exactly.

    ``colonization_clock`` (optional (d0, tau, theta, width); FINAL ROUND 2026-11-06, Badyaev 2009 / plan card A5): a cell's
    fecundity is multiplied by 1 - d0 exp(-A / tau), A = years the cell has been ESTABLISHED (smooth: A <- e (A + 1),
    e = sigmoid((mated - theta) / width), mated = the absolute Allee mated fraction at the year's end density). Newly
    established populations start as partial sinks and improve with local age -- a lag that travels with the front instead
    of following the calendar. Requires occupancy off (the age grid rides in the psi slot of the scan carry).

    ``kernel_ramp`` (optional (alt_juvenile_fft_kernel_stack, alt_juvenile_edge_correction_stack, share (time, Ny, Nx))):
    population_model.kernel_ramp, see juvenile_dispersal_vectorized. None is the current model exactly.

    Seeds the population from ``initpop_latent`` (split 50/50 adult/juvenile),
    injects the invasion pulse ``inv_pop`` (shape ``(n_sites, n_years)``) at each of
    ``inv_locations`` (shape ``(n_sites, 2)``, row/col pairs) starting at
    ``inv_timestep``, and scans year by year: invasion → scatter per-cell rates
    to the grid → dispersal → survival+reproduction → land-mask. The step is
    ``jax.checkpoint``-wrapped to bound memory when differentiating the scan.

    Multiple candidate sites (rather than one fixed release cell) exist because the
    historical record only documents ONE known sighting (Jones Beach, Long Island) --
    not that it was the only release -- so the model is given several nearby
    candidate cells and a per-(site, year) pulse, letting the fit allocate mass
    across sites and across years rather than assuming both in advance. A JAX
    scatter-add (``.at[rows, cols].add(...)``) naturally handles any number of sites
    in one vectorized op, including the ``n_sites=1`` case this replaces.

    ``allee_exempt_years`` switches the mate-finding Allee factor OFF (to 1) in the
    candidate release cells for that many years from ``inv_timestep``. The Allee term
    describes continental colonization: dispersers arriving thinly into a 27 km cell.
    The 1940 release was the opposite -- a small group of cage birds freed together,
    aggregated far below grid scale, for whom finding a mate was not the constraint.
    Applying the cell-averaged Allee factor to them made the fit manufacture extra
    founders to clear the threshold, and concentrating those founders in one
    (site, year) cell was the cheapest way to do that: the probe of MAP run_17 found 78
    of the 89 founder-reallocation directions curving downhill (a saddle at the even
    spread, with corner-shaped modes). 0 = legacy behaviour (no exemption); the
    no-release counterfactual in map_diagnostics relies on that default.

    Returns ``(total_densities, Na_densities, Nj_densities)``, each shape
    (time, Ny, Nx). The age-split outputs cost nothing extra during MAP/SVI
    optimization -- XLA's dead-code elimination strips them whenever the
    caller only uses the total (as ``build_model_2d``'s likelihood does); they
    only get materialized when explicitly requested via
    ``Predictive(..., return_sites=[...])`` for post-hoc age-structure
    diagnostics (see scripts/viz/map_diagnostics.py).

    ``departure_scale`` (optional, (N_land,)): static multiplier on departure probability, both ages
    (population_model.native_departure, E077).

    ``process_noise`` (optional, (time, N_land)): log multipliers eps applied to both age
    classes at the end of each year, N <- N * exp(eps) (population_model.process_noise, E070).
    Multiplicative, so it can only rescale birds that are already there -- it cannot seed
    empty cells, and spread stays the dispersal kernel's job.

    ``process_noise_low_density`` (optional float h): the noise acts only at LOW density -- eps is
    scaled by h / (h + N/K) per cell, so colonising / front cells (N/K << h) get the full nudge and
    established cells almost none (process_noise.target = low_density: an establishment correction).

    ``process_noise_groups`` (optional (group_ids (N_land,) int, n_groups)): the noise CONSERVES the birds in each
    group (region): eps is shifted per group by log(sum N e^eps / sum N), so it moves birds within a region but cannot
    create or remove them (process_noise.conserve). One group = continental conservation.

    ``state_warp`` (optional (dy, dx), each (time, N_land) in CELLS): a displacement reset (population_model.
    state_warp). At the end of year t both age classes are resampled at x - d(x) (bilinear), masked to land and
    rescaled to the pre-warp continental total: the bird distribution is MOVED (e.g. a front pulled back), never
    grown. Zero displacement is the identity.

    ``state_anchor`` (optional (t_anchor, A (N_land,), s (N_land,), alpha)): observation-anchored reset
    (population_model.state_anchor). At the end of year t_anchor the land state becomes (1 - alpha s) N + alpha s A,
    A = an observed abundance map (training counts of the first survey years / pop_scalar), s = 1 where surveyed;
    age classes keep their split (50/50 where the skeleton had none). No free spatial parameters.

    ``juvenile_kernel_weights`` may be (K,) or (time, K) (era-varying band weights).

    ``attraction`` (optional (a, eps_attr, adults: bool)): conspecific attraction in settlement, see
    dispersal_step_age_structured. a = 0 is the current model exactly.

    ``directional_weights`` (optional (time, N_land, K)): directional choice multipliers v at each ORIGIN (see
    directional_choice_weights); juveniles only. v = 1 is the current model exactly.

    ``nest_cells`` (optional (rows, cols), each (n_cells,)): also return the REALISED per-breeder fecundity F_actual
    (Beverton-Holt at the simulated density x mate finding x occupancy pairing; the births per breeder this year) at
    those cells, (time, n_cells), as the LAST element of the returned tuple (population_model.nest_likelihood).
    None = the current outputs exactly. Not wired into subcell_strata (raises).
    """
    Ny, Nx = land_mask.shape
    if nest_cells is not None and strata_u is not None:
        raise NotImplementedError("nest_cells (realised fecundity readout) is not wired into subcell_strata")
    inv_locations = jnp.asarray(inv_locations)
    inv_rows, inv_cols = inv_locations[:, 0], inv_locations[:, 1]

    if init_adult_share is None:
        init_N_a = initpop_latent * 0.5
        init_N_j = initpop_latent * 0.5
    else:
        init_N_a = initpop_latent * init_adult_share
        init_N_j = initpop_latent * (1.0 - init_adult_share)
    # population_model.occupancy (E063): psi = P(cell holds >= 1 bird) across realisations, with
    # birds Poisson at occupancy_b birds per density unit; seeded from the initial densities.
    occ = occupancy_b is not None
    if occ and DEPC_ON:
        raise NotImplementedError("departure_census (code_dep) is not combined with occupancy")
    init_psi = -jnp.expm1(-occupancy_b * (init_N_a + init_N_j)) if occ else jnp.zeros_like(init_N_a)
    if colonization_clock is not None and occ:
        raise NotImplementedError("colonization_clock uses the psi carry; occupancy must be off")
    LIN = lineage_delta is not None
    if LIN and (occ or settle_block or strata_u is not None or process_noise is not None or state_warp is not None
                or state_anchor is not None or attraction is not None or veit_reproduction or colonization_clock is not None):
        raise NotImplementedError("lineage: not combined with occupancy / settlement / subcell / process noise / warp / "
                                  "anchor / attraction / veit reproduction / colonization clock")
    if quasi_extinction is not None and (lineage_delta is not None or occupancy_b is not None):
        raise NotImplementedError("quasi_extinction: not combined with lineage / occupancy")
    GK = growth_kernel is not None
    if GK:
        if (LIN or occ or settle_block or strata_u is not None or veit_reproduction or colonization_clock is not None
                or urban_mating is not None or survival_dd_c is not None or not yearling_breeding):
            raise NotImplementedError("growth_kernel: yearling breeding only; not combined with lineage / occupancy / "
                                      "settlement / subcell / veit reproduction / colonization clock / urban mating / "
                                      "adult_survival_dd")
        from src.model import growth_kernel as _gkm
        # (eta_s, A_s, eta_r, A_r, k | None, d_s, d_r, spec): see growth_kernel.coefficient_fields
    def _um_rho(t):   # population_model.urban_mating: (u (time, N_land, S), a (S,), b) -> (rho (S, Ny, Nx), a)
        _u, _a, _b = urban_mating
        ug = jnp.zeros((_u.shape[-1], Ny, Nx), _u.dtype).at[:, land_rows, land_cols].set(jnp.take(_u, t, axis=0).T)
        e = jnp.exp(_b * ug)
        return e / jnp.sum(_a[:, None, None] * e, axis=0, keepdims=True), _a
    
    # Pre-allocate zero grid for scattering to avoid repeated memory allocations
    zero_grid = jnp.zeros((Ny, Nx))
    release_mask = zero_grid.at[inv_rows, inv_cols].set(1.0)
    
    _gs = lambda s_: jnp.ones((Ny, Nx), s_.dtype).at[land_rows, land_cols].set(s_)
    dep_scale_g = (None if departure_scale is None else
                   tuple(_gs(s_) for s_ in departure_scale) if isinstance(departure_scale, tuple) else _gs(departure_scale))

    attr_static = None
    if attraction is not None:
        a_attr, eps_attr, attr_adults = attraction
        lm = land_mask.astype(Sa_flat.dtype)
        attr_static = (a_attr, eps_attr, lm,
                       land_cross_correlation(lm, adult_fft_kernel) if attr_adults else None,
                       land_cross_correlation(lm, juvenile_fft_kernel_stack))

    habk_static = None
    if habk is not None:   # patch_habk1125
        _lmh = land_mask.astype(Sa_flat.dtype)
        _rk = juvenile_band_mean_km(juvenile_fft_kernel_stack)
        _gk = jnp.exp(-_rk / habk[1]) if habk[1] > 0 else jnp.ones_like(_rk)
        habk_static = (habk[0], _gk, _lmh, land_cross_correlation(_lmh, juvenile_fft_kernel_stack))

    # Pre-allocate the Q-grid to avoid creating it inside the scan loop
    K_kernels = Q_flat.shape[-1]
    zero_Q_grid = jnp.zeros((K_kernels, Ny, Nx))

    # population_model.region_kernels (regk 2026-11-11): the juvenile stack holds n_west western pieces then the eastern
    # pieces (each with its own Z_disp / Q and edge correction); origin cells send m_W of their dispersers into the western
    # pieces and 1 - m_W into the eastern ones (mass-preserving per origin). Adults likewise (adult_region).
    regk_ow, regk_adult = None, None
    if region_kernels is not None:
        if directional_weights is not None or kernel_ramp is not None or attraction is not None:
            raise NotImplementedError("region_kernels is not combined with directional_choice / kernel_ramp / attraction")
        _mW, _nw, _akE, _aeE = region_kernels
        _mW = jnp.asarray(_mW, Sa_flat.dtype)
        _nw = int(_nw)
        if not 0 < _nw < K_kernels:
            raise ValueError(f"region_kernels: n_west {_nw} vs {K_kernels} juvenile pieces")
        regk_ow = jnp.concatenate([jnp.broadcast_to(_mW, (_nw, Ny, Nx)),
                                   jnp.broadcast_to(1.0 - _mW, (K_kernels - _nw, Ny, Nx))], axis=0)
        regk_adult = (_mW, _akE, _aeE)

    # Added c_t to the scatter function
    if adult_journey_Q is not None:
        if region_kernels is not None or attraction is not None or occ:
            raise NotImplementedError("adult_journey (code_mv) is not combined with region_kernels / attraction / occupancy")
        adj_pieces_fft = adult_journey_pieces_fft(juvenile_fft_kernel_stack, adult_fft_kernel)          # (K, Ly, Lx)
    if native_kernels is not None:   # patch_natk: origin-weighted native kernel set
        if adult_journey_Q is None or not SETTLE_PERPIECE or SETTLE_PP_AGES != 'both':
            raise NotImplementedError('patch_natk: per-piece settlement (both ages) with the adult journey only')
        _nk_iota, _nk_juv, _nk_juve, _nk_ad, _nk_ade, _nk_Q, _nk_Qa = native_kernels
        _nk_iota = jnp.asarray(_nk_iota, zero_grid.dtype)
        adj_pieces_fft_n = adult_journey_pieces_fft(_nk_juv, _nk_ad)
    def scatter_t(Sa_t, Sj_t, Fmax_t, K_t, c_t, Q_t):
        Sa_g = zero_grid.at[land_rows, land_cols].set(Sa_t)
        Sj_g = zero_grid.at[land_rows, land_cols].set(Sj_t)
        Fmax_g = zero_grid.at[land_rows, land_cols].set(Fmax_t)
        K_g = zero_grid.at[land_rows, land_cols].set(K_t)
        c_g = zero_grid.at[land_rows, land_cols].set(c_t) # <-- Scattered to 2D
        
        # Scatter directly into the final (K_kernels, Ny, Nx) shape
        Q_g = zero_Q_grid.at[:, land_rows, land_cols].set(Q_t.T)
    
        return Sa_g, Sj_g, Fmax_g, K_g, c_g, Q_g

    # The step function inside lax.scan
    def step(pools, t):
        N_a, N_j, psi = pools[:3]
        R_res = None
        if adult_resident is not None:   # patch_adult_res: resident adults carried last
            if LIN or occ or GK or strata_u is not None or not SETTLE_PERPIECE or state_warp is not None or state_anchor is not None:
                raise NotImplementedError('adult_resident: per-piece base configuration only')
            R_res = pools[-1]
        if LIN:
            I_a, I_j = pools[3], pools[4]
        
        # 1. Invasion: one pulse value per site, this year, scattered to every
        # candidate site cell at once (a no-op add of 0 at every site outside the
        # window/inv_pop's year range).
        k = t - inv_timestep
        is_invading = (k >= 0) & (k < inv_pop.shape[1])
        val = jnp.where(is_invading, inv_pop[:, jnp.minimum(jnp.maximum(0, k), inv_pop.shape[1]-1)], 0.0)
        N_a = N_a.at[inv_rows, inv_cols].add(val * 0.5)
        N_j = N_j.at[inv_rows, inv_cols].add(val * 0.5)
        if LIN:     # the release pulse IS the introduced lineage
            I_a = I_a.at[inv_rows, inv_cols].add(val * 0.5)
            I_j = I_j.at[inv_rows, inv_cols].add(val * 0.5)
        if occ:     # released birds arrive as a Poisson group like any other arrivals
            psi = psi.at[inv_rows, inv_cols].set(
                1.0 - (1.0 - psi[inv_rows, inv_cols]) * jnp.exp(-occupancy_b * val))

        # 2. Scatter Parameters (Updated to include c_flat index)
        Sa_g, Sj_g, Fmax_g, K_g, c_g, Q_g = scatter_t(
            Sa_flat[t], Sj_flat[t], Fmax_flat[t], K_flat[t], c_flat[t], Q_flat[t]
        )

        # 3. Dispersal
        _disp = None if SETTLE_PERPIECE else dispersal_step_age_structured(
            N_a, N_j, K_g, 
            dispersal_logit_intercept + dispersal_random[t],
            dispersal_logit_slope, target_fraction,
            adult_edge_correction, juvenile_edge_correction_stack,
            adult_fft_kernel, juvenile_fft_kernel_stack,
            Q_grid=Q_g, eps=1e-6, adult_logit_offset=dispersal_adult_offset,
            crowding_beta=crowding_beta, crowding_kappa=crowding_kappa,
            kernel_weights=(juvenile_kernel_weights if juvenile_kernel_weights is None
                            or juvenile_kernel_weights.ndim == 1 else juvenile_kernel_weights[t]),
            return_adult_arrivals=settle_dispersers_only or occ or (advect is not None and ADVECT_DISPERSERS),
            veit_departure=veit_departure,
            departure_density=occupied_density(N_a + N_j, psi, occupancy_b)[1] if occ else None,
            departure_scale=dep_scale_g,
            attraction=attr_static,
            habk=habk_static,
            origin_weights=((sort_weights(sort_in[0], zero_grid.at[land_rows, land_cols].set(Z_SORT_LAND[t]), sort_in[1], sort_in[2])
                             if sort_in is not None else None) if (regk_ow is None and directional_weights is None) else
                            regk_ow if directional_weights is None else
                            jnp.ones((K_kernels, Ny, Nx), directional_weights.dtype).at[:, land_rows, land_cols].set(
                                directional_weights[t].T)),
            juvenile_alt=(None if kernel_ramp is None else (kernel_ramp[0], kernel_ramp[1], kernel_ramp[2][t])), adult_region=regk_adult,
            return_probs=LIN, juvenile_departure_mult=juvenile_departure_mult,
            allee_gamma_dep=allee_gamma, allee_relative_dep=allee_relative,
            adult_journey=(None if adult_journey_Q is None else
                           (adj_pieces_fft, zero_Q_grid.at[:, land_rows, land_cols].set(adult_journey_Q[t].T), Sa_g)),
            juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),
        )
        _mov_pre = None   # patch_discoh: settled movers before survival (both ages, both kernel sets)
        if SETTLE_PERPIECE:   # refitfix 1 (option b): settle each piece, then path survival of THAT piece at the settled cell
            if LIN or occ or advect is not None or settle_mort is not None or adult_journey_Q is None or not settle_dispersers_only:
                raise NotImplementedError('refitfix settle per-piece: base configuration only')
            _ast, _apcs, _jst, _jpcs = dispersal_step_age_structured(
                N_a, N_j, K_g, dispersal_logit_intercept + dispersal_random[t], dispersal_logit_slope, target_fraction,
                adult_edge_correction, juvenile_edge_correction_stack, adult_fft_kernel, juvenile_fft_kernel_stack,
                Q_grid=Q_g, eps=1e-6, adult_logit_offset=dispersal_adult_offset, crowding_beta=crowding_beta,
                crowding_kappa=crowding_kappa,
                kernel_weights=(juvenile_kernel_weights if juvenile_kernel_weights is None
                                or juvenile_kernel_weights.ndim == 1 else juvenile_kernel_weights[t]),
                veit_departure=veit_departure,
                departure_scale=(dep_scale_g if adult_resident is None else _res_dep_scale(dep_scale_g, N_a, R_res)),
                attraction=attr_static, habk=habk_static,
                origin_weights=((sort_weights(sort_in[0], zero_grid.at[land_rows, land_cols].set(Z_SORT_LAND[t]), sort_in[1], sort_in[2])
                                 if sort_in is not None else None) if (regk_ow is None and directional_weights is None) else
                                regk_ow if directional_weights is None else None),
                juvenile_alt=(None if kernel_ramp is None else (kernel_ramp[0], kernel_ramp[1], kernel_ramp[2][t])),
                adult_region=regk_adult, juvenile_departure_mult=juvenile_departure_mult,
                allee_gamma_dep=allee_gamma, allee_relative_dep=allee_relative,
                adult_journey=(adj_pieces_fft, zero_Q_grid.at[:, land_rows, land_cols].set(adult_journey_Q[t].T), Sa_g),
                juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),
                return_pieces=True, origin_scale=(None if native_kernels is None else 1.0 - _nk_iota))
            if native_kernels is not None:   # patch_natk: the native share of each origin's movers, native kernels
                _, _apcs_n, _, _jpcs_n = dispersal_step_age_structured(
                    N_a, N_j, K_g, dispersal_logit_intercept + dispersal_random[t], dispersal_logit_slope, target_fraction,
                    _nk_ade, _nk_juve, _nk_ad, _nk_juv,
                    Q_grid=Q_g, eps=1e-6, adult_logit_offset=dispersal_adult_offset, crowding_beta=crowding_beta,
                    crowding_kappa=crowding_kappa,
                    kernel_weights=(juvenile_kernel_weights if juvenile_kernel_weights is None
                                    or juvenile_kernel_weights.ndim == 1 else juvenile_kernel_weights[t]),
                    veit_departure=veit_departure,
                    departure_scale=(dep_scale_g if adult_resident is None else _res_dep_scale(dep_scale_g, N_a, R_res)),
                    attraction=attr_static, habk=habk_static, origin_weights=None, juvenile_alt=None, adult_region=None,
                    juvenile_departure_mult=juvenile_departure_mult, allee_gamma_dep=allee_gamma, allee_relative_dep=allee_relative,
                    adult_journey=(adj_pieces_fft_n, zero_Q_grid.at[:, land_rows, land_cols].set(_nk_Qa[t].T), Sa_g),
                    juvenile_departure_z=(None if Z_COLAGE_LAND is None else zero_grid.at[land_rows, land_cols].set(Z_COLAGE_LAND[t])),
                    return_pieces=True, origin_scale=_nk_iota)
            _Qa_g = zero_Q_grid.at[:, land_rows, land_cols].set(adult_journey_Q[t].T)
            _doset = bool(settle_block) and not SETTLE_FORCE_OFF
            if _doset and (SETTLE_WINDOW_R <= 0 or settle_weight != 'capacity'):
                raise NotImplementedError('refitfix settle per-piece: capacity window settlement only')
            if SETTLE_PP_MASK:   # birds landing off land die (Q = 0 there in the current code): never settle them onto land
                _jpcs, _apcs = _jpcs * land_mask[None], _apcs * land_mask[None]
            if SETTLE_PP_AGES in ('both', 'juv'):
                if _doset: _jpcs = window_settle_pieces((_jpcs,), K_g, SETTLE_WINDOW_R)[0]
                juvenile_arriving = jnp.sum(_jpcs * Q_g, axis=0)
            else:   # current convention: Q at landing, then settle the total
                juvenile_arriving = jnp.sum(_jpcs * Q_g, axis=0)
                if _doset: juvenile_arriving = window_settle((juvenile_arriving,), K_g, SETTLE_WINDOW_R)[0]
            if SETTLE_PP_AGES in ('both', 'ad'):
                if _doset: _apcs = window_settle_pieces((_apcs,), K_g, SETTLE_WINDOW_R)[0]
                adult_arriving = jnp.sum(_apcs * _Qa_g, axis=0) / jnp.maximum(Sa_g, 1e-6)   # x Sa(settled) below -> Qa_k(settled)
            else:   # current convention: Qa(landing)/Sa(landing), then settle
                adult_arriving = jnp.sum(_apcs * _Qa_g, axis=0) / jnp.maximum(Sa_g, 1e-6)
                if _doset: adult_arriving = window_settle((adult_arriving,), K_g, SETTLE_WINDOW_R)[0]
            if native_kernels is not None:   # patch_natk: native pieces settle and survive with their own Q / Qa
                if sort_in is not None or regk_ow is not None or directional_weights is not None or kernel_ramp is not None:
                    raise NotImplementedError('patch_natk: not combined with sorting / region kernels / directional choice / ramp')
                if SETTLE_PP_MASK:
                    _jpcs_n, _apcs_n = _jpcs_n * land_mask[None], _apcs_n * land_mask[None]
                if _doset:
                    _jpcs_n = window_settle_pieces((_jpcs_n,), K_g, SETTLE_WINDOW_R)[0]
                    _apcs_n = window_settle_pieces((_apcs_n,), K_g, SETTLE_WINDOW_R)[0]
                juvenile_arriving = juvenile_arriving + jnp.sum(_jpcs_n * zero_Q_grid.at[:, land_rows, land_cols].set(_nk_Q[t].T), axis=0)
                adult_arriving = adult_arriving + jnp.sum(_apcs_n * zero_Q_grid.at[:, land_rows, land_cols].set(_nk_Qa[t].T), axis=0) / jnp.maximum(Sa_g, 1e-6)
            juvenile_stayers = _jst
            if DISEASE_COHERENT:   # patch_discoh
                _mov_pre = jnp.sum(_jpcs, axis=0) + jnp.sum(_apcs, axis=0)
                if native_kernels is not None:
                    _mov_pre = _mov_pre + jnp.sum(_jpcs_n, axis=0) + jnp.sum(_apcs_n, axis=0)
            N_a_post = _ast + adult_arriving
            _disp = (N_a_post, juvenile_stayers, juvenile_arriving, adult_arriving)
        if LIN:
            _probs = _disp[-1]
            _disp = _disp[:-1]
            I_a_post, I_js, I_ja = dispersal_step_age_structured(
                I_a, I_j, K_g,
                dispersal_logit_intercept + dispersal_random[t],
                dispersal_logit_slope, target_fraction,
                adult_edge_correction, juvenile_edge_correction_stack,
                adult_fft_kernel, juvenile_fft_kernel_stack,
                Q_grid=Q_g, eps=1e-6, adult_logit_offset=dispersal_adult_offset,
                crowding_beta=crowding_beta, crowding_kappa=crowding_kappa,
                kernel_weights=(juvenile_kernel_weights if juvenile_kernel_weights is None
                                or juvenile_kernel_weights.ndim == 1 else juvenile_kernel_weights[t]),
                departure_probabilities_override=_probs, departure_scale=None,
                origin_weights=(regk_ow if directional_weights is None else
                                jnp.ones((K_kernels, Ny, Nx), directional_weights.dtype).at[:, land_rows, land_cols].set(
                                    directional_weights[t].T)),
                juvenile_alt=(None if kernel_ramp is None else (kernel_ramp[0], kernel_ramp[1], kernel_ramp[2][t])), adult_region=regk_adult,
            )[:3]
        if settle_dispersers_only or occ or (advect is not None and ADVECT_DISPERSERS):
            N_a_post, juvenile_stayers, juvenile_arriving, adult_arriving = _disp
        else:
            N_a_post, juvenile_stayers, juvenile_arriving = _disp
        if settle_mort is not None:   # patch_settle1125: settlement survival of juvenile movers at the destination
            _zs = settle_z_land(settle_mode, Sa_flat[t], Sj_flat[t], Fmax_flat[t], K_flat[t])
            juvenile_arriving = juvenile_arriving * zero_grid.at[land_rows, land_cols].set(settle_survival_smooth(_zs, settle_mort))
        if advect is not None:   # patch_adv1125: local gradient advection of all birds after dispersal
            _a_adv, _k_adv = advect
            _lm = (land_mask > 0.5)
            _Nt = N_a_post + juvenile_stayers + juvenile_arriving
            _lamd = (Sa_g + Sj_g * Fmax_g / (1.0 + c_g * crowding_argument(_Nt / jnp.maximum(K_g, 1e-12)))) if ADVECT_DENSITY else (Sa_g + Sj_g * Fmax_g)
            _gg = jnp.where(_lm, jnp.log(jnp.maximum(_lamd, 1e-9)), 0.0)
            _dirs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
            _e = []
            for _dy, _dx in _dirs:
                _nb_ok = jnp.roll(_lm, (-_dy, -_dx), axis=(0, 1)) & _lm
                _dg = jnp.clip(jnp.roll(_gg, (-_dy, -_dx), axis=(0, 1)) - _gg, -20.0, 20.0)
                _e.append(jnp.where(_nb_ok, jnp.exp(_k_adv * _dg), 0.0))
            _Zs = 1.0 + sum(_e)
            _out = [_a_adv * _ed / _Zs for _ed in _e]
            _keep = 1.0 - sum(_out)
            def _adv(Pp):
                return Pp * _keep + sum(jnp.roll(Pp * _od, (_dy, _dx), axis=(0, 1)) for _od, (_dy, _dx) in zip(_out, _dirs))
            if ADVECT_DISPERSERS:   # patch_advd1125: only this year's arrivals move along the gradient
                N_a_post = (N_a_post - adult_arriving) + _adv(adult_arriving)
                juvenile_arriving = _adv(juvenile_arriving)
            else:
                N_a_post, juvenile_stayers, juvenile_arriving = _adv(N_a_post), _adv(juvenile_stayers), _adv(juvenile_arriving)
        
        # 3b. Ideal-free settlement (settle_block > 0): within each block of cells, the
        # post-dispersal population is rearranged in proportion to capacity. See
        # ideal_free_settle.
        # settle_weight: "capacity" (shares in proportion to K), "uniform" (land cells
        # equally -- habitat-blind mixing, a control), "fitness" (equal realized lambda;
        # see fitness_settle), "capacity_fitness" (shares in proportion to K * lambda0^tau:
        # IMPERFECT sorting on empty-cell fitness; tau = 0 is capacity).
        if settle_block and not SETTLE_FORCE_OFF and not SETTLE_PERPIECE:
            # settle_dispersers_only (settlement.apply_to = dispersers): only the birds that
            # moved this year -- adult and juvenile ARRIVALS -- are allocated within the block;
            # residents keep their cells (site fidelity), so local vital rates accumulate in
            # each cell's own abundance instead of being re-averaged away every year.
            if settle_dispersers_only:
                adult_stay = N_a_post - adult_arriving
                pools = (adult_arriving, jnp.zeros_like(juvenile_stayers), juvenile_arriving)
            else:
                pools = (N_a_post, juvenile_stayers, juvenile_arriving)
            if settle_weight == "fitness":
                pools = fitness_settle(pools, K_g, Sa_g, Sj_g, Fmax_g, c_g, settle_block, t)
            else:
                if settle_weight == "capacity":
                    wgt = K_g
                elif settle_weight == "capacity_fitness":
                    lam0 = 0.5 * (Sa_g + jnp.sqrt(Sa_g ** 2 + 4.0 * Fmax_g * Sa_g * Sj_g))
                    wgt = K_g * jnp.exp(settle_tau * jnp.log(jnp.maximum(lam0, 1e-6)))
                elif settle_weight in ("capacity_r0", "r0"):
                    # R0 = Fmax * Sj / (1 - Sa): recruits per recruit at low density, the simplest
                    # closed-form breeding-quality signal a settler could follow.
                    r0 = jnp.maximum(Fmax_g * Sj_g / jnp.maximum(1.0 - Sa_g, 1e-6), 1e-6)
                    if settle_weight == "r0":
                        wgt = jnp.where(K_g > 1e-12, r0, 0.0)
                    else:
                        wgt = K_g * jnp.exp(settle_tau * jnp.log(r0))
                elif settle_weight == "r0pow":   # patch_ifdr1125: lifetime recruits per settler, R0^tau
                    _r0 = Fmax_g * Sj_g / jnp.maximum(1.0 - Sa_g, 1e-6)
                    wgt = jnp.where(K_g > 1e-12, jnp.exp(settle_tau * jnp.log(jnp.maximum(_r0, 1e-6))), 0.0)
                elif settle_weight == "capacity_dd":   # patch_ifdc1125: K * lambda_dd^tau at resident density; tau = 0 -> capacity
                    _Nres = (N_a_post - adult_arriving + juvenile_stayers) if settle_dispersers_only else (N_a_post + juvenile_stayers + juvenile_arriving)
                    _lamdd = Sa_g + Sj_g * Fmax_g / (1.0 + c_g * crowding_argument(_Nres / jnp.maximum(K_g, 1e-12)))
                    wgt = K_g * jnp.exp(settle_tau * jnp.log(jnp.maximum(_lamdd, 1e-6)))
                elif settle_weight == "lampot":   # patch_ifdl1125: potential growth (yearling form), tau = 0 -> uniform
                    wgt = jnp.where(K_g > 1e-12, jnp.exp(settle_tau * jnp.log(jnp.maximum(Sa_g + Sj_g * Fmax_g, 1e-6))), 0.0)
                else:
                    wgt = jnp.where(K_g > 1e-12, 1.0, 0.0)
                pools = (window_settle(pools, wgt, SETTLE_WINDOW_R) if SETTLE_WINDOW_R > 0
                         else ideal_free_settle(pools, wgt, settle_block, t))   # patch_ifdw1125
            if settle_dispersers_only:
                N_a_post = adult_stay + pools[0]
                juvenile_arriving = pools[2]
            else:
                N_a_post, juvenile_stayers, juvenile_arriving = pools

        # 3c. Occupancy merge (E063). Arrivals land in every realisation; an empty one becomes occupied
        # if >= 1 bird arrives (Poisson, mean b * arrivals). Expected densities are untouched; the
        # local dynamics below act on the occupied-conditional densities m = N / psi.
        if occ:
            arrivals = adult_arriving + juvenile_arriving
            psi = psi + (1.0 - psi) * (-jnp.expm1(-occupancy_b * jnp.maximum(arrivals, 0.0)))
            psi, _ = occupied_density(N_a_post + juvenile_stayers + juvenile_arriving, psi, occupancy_b)
            ok = psi > _PSI_FLOOR
            inv_psi = jnp.where(ok, 1.0 / jnp.where(ok, psi, 1.0), 0.0)
            N_a_post, juvenile_stayers, juvenile_arriving = (
                N_a_post * inv_psi, juvenile_stayers * inv_psi, juvenile_arriving * inv_psi)

        if colonization_clock is not None:     # local settling-in: young populations are partial sinks
            Fmax_g = Fmax_g * (1.0 - colonization_clock[0] * jnp.exp(-psi / colonization_clock[1]))
        if GK:   # learned local rates at this year's post-dispersal densities (before disease touches the arrivals)
            gk_s_l, gk_rho_l = _gkm.rates_at(_gkm.year_slice(growth_kernel, t), N_a_post[land_rows, land_cols],
                                             (juvenile_stayers + juvenile_arriving)[land_rows, land_cols])
            Sa_g = zero_grid.at[land_rows, land_cols].set(gk_s_l)
            Fmax_g = zero_grid.at[land_rows, land_cols].set(gk_rho_l)
        # 4. Survival & Reproduction. Release cells skip the Allee factor while
        # exempt (see allee_exempt_years in the docstring).
        allee_off = jnp.where((k >= 0) & (k < allee_exempt_years), release_mask, 0.0)
        # Epizootic ADDED MORTALITY (disease_prior.target = survival): m = amplitude(cell, t)
        # * hill(current local density). Applied to the survival of adults, juvenile stayers
        # and arrivers alike; c (computed upstream from the disease-free rates) is left
        # alone, so endemic mortality LOWERS the equilibrium below K instead of moving K.
        if disease_m_amp is not None:
            amp_g = zero_grid.at[land_rows, land_cols].set(disease_m_amp[t])
            Nloc = N_a_post + juvenile_stayers + juvenile_arriving
            if DISEASE_COHERENT:   # patch_discoh: Methods eq. 14a, movers counted before survival like stayers
                if _mov_pre is None:
                    raise NotImplementedError('HOUFIN_DISEASE_COHERENT needs HOUFIN_SETTLE_PERPIECE')
                Nloc = _ast + juvenile_stayers + _mov_pre
            hn = jnp.power(jnp.maximum(Nloc, 0.0) + 1e-12, disease_hill_n)
            m_g = amp_g * hn / (hn + disease_k_half ** disease_hill_n)
            Sa_g = Sa_g * (1.0 - m_g)
            Sj_g = Sj_g * (1.0 - m_g)
            juvenile_arriving = juvenile_arriving * (1.0 - m_g)
            if LIN:
                I_ja = I_ja * (1.0 - m_g)
        F_nest = None
        Fmax_rep = Fmax_g
        if LIN:     # breeder-weighted fecundity (see lineage_delta in the docstring)
            _Np = N_a_post + juvenile_stayers + juvenile_arriving
            Sa_e = Sa_g if survival_dd_c is None else Sa_g / (
                1.0 + zero_grid.at[land_rows, land_cols].set(survival_dd_c[t]) * crowding_argument(_Np / jnp.maximum(K_g, 1e-12)))
            I_a_new = I_a_post * Sa_e + I_js * Sj_g + I_ja
            Bn = N_a_post * Sa_e + ((juvenile_stayers * Sj_g + juvenile_arriving) if yearling_breeding else 0.0)
            Bi = I_a_new if yearling_breeding else I_a_post * Sa_e
            _okb = Bn > 1e-12     # double-where: an empty cell must not send a 1/1e-30 derivative (NaN gradients)
            q_b = jnp.where(_okb, jnp.clip(Bi / jnp.where(_okb, Bn, 1.0), 0.0, 1.0), 0.0)
            _ed = jnp.exp(lineage_delta if jnp.ndim(lineage_delta) == 0 else lineage_delta[t])   # scalar or (time,)
            _lmult = 1.0 - q_b + q_b * _ed
            Fmax_rep = Fmax_g * _lmult
        if GK:
            # learned update: adults survive at s (disease applied above), juveniles at the unchanged Sj (stayers) / 1
            # (arrivers, journey survival Q already applied in dispersal); every winter survivor breeds at rho.
            N_a_new = N_a_post * Sa_g + juvenile_stayers * Sj_g + juvenile_arriving
            N_j_new = N_a_new * Fmax_g
            if nest_cells is not None:
                F_nest = Fmax_g[nest_cells[0], nest_cells[1]]
        elif strata_u is None:
            _rep = reproduction_age_structured(
                N_a_post, juvenile_stayers, juvenile_arriving,
                Sa_g, Sj_g, Fmax_rep, K_g, c_g, allee_gamma, allee_off=allee_off,
                allee_relative=allee_relative, yearling_breeding=yearling_breeding,
                veit=veit_reproduction,
                mate_factor=(pairing_fraction(occupancy_b * (N_a_post + juvenile_stayers + juvenile_arriving))
                             if occ else None),
                return_F=nest_cells is not None,
                allee_rho=_um_rho(t) if urban_mating is not None else None,
                c_s=(None if survival_dd_c is None else zero_grid.at[land_rows, land_cols].set(survival_dd_c[t])),
            )
            N_a_new, N_j_new = _rep[0], _rep[1]
            if adult_resident is not None:   # resident share of the new adults (same survival for both classes at a cell)
                _rec = juvenile_stayers * Sj_g + juvenile_arriving
                _okp = N_a_post > 1e-30
                _fpost = jnp.where(_okp, R_res / jnp.where(_okp, N_a_post, 1.0), 0.0)
                _Rn = (_fpost * (N_a_new - _rec) + adult_resident * ((1.0 - _fpost) * (N_a_new - _rec) + _rec) if PSI_ANNUAL
                       else _fpost * (N_a_new - _rec) + adult_resident * _rec)
                _okn = N_a_new > 1e-30
                _fres = jnp.clip(jnp.where(_okn, _Rn / jnp.where(_okn, N_a_new, 1.0), 0.0), 0.0, 1.0)
            if nest_cells is not None:
                F_nest = _rep[2][nest_cells[0], nest_cells[1]]
        else:
            # within-cell urbanisation slices (population_model.subcell_strata)
            u_g = jnp.zeros((strata_u.shape[-1], Ny, Nx), strata_u.dtype).at[
                :, land_rows, land_cols].set(strata_u[t].T)
            def _subcell_effect_grid(value):
                """Scatter a time/cell interaction; preserve scalar/legacy-time inputs."""
                value = jnp.asarray(value)
                if value.ndim == 0:
                    return value
                if value.ndim == 1 and value.shape[0] == time:
                    return value[t]
                cell_value = value if value.ndim == 1 else value[t]
                return jnp.zeros((Ny, Nx), cell_value.dtype).at[
                    land_rows, land_cols].set(cell_value)
            beta_k_g = _subcell_effect_grid(subcell_beta_k)
            sigma_s_g = (None if subcell_sigma_s is None else
                         _subcell_effect_grid(subcell_sigma_s))
            N_a_new, N_j_new = subcell_reproduction(
                (N_a_post, juvenile_stayers, juvenile_arriving), Sa_g, Sj_g, Fmax_g, K_g,
                allee_gamma, u_g, strata_a, beta_k_g, subcell_delta_f,
                allee_off=allee_off, allee_relative=allee_relative,
                yearling_breeding=yearling_breeding, veit=veit_reproduction,
                sigma_s=sigma_s_g,
                survival_affects_allocation=subcell_survival_affects_allocation)
            
        # 5. Mask & Final Clip
        N_a_new = jnp.maximum(N_a_new * land_mask, 0.0)
        N_j_new = jnp.maximum(N_j_new * land_mask, 0.0)
        if LIN:
            I_j_new = N_j_new * q_b * _ed / _lmult
            I_a_new = jnp.minimum(jnp.maximum(I_a_new * land_mask, 0.0), N_a_new)
            I_j_new = jnp.minimum(jnp.maximum(I_j_new * land_mask, 0.0), N_j_new)
        if process_noise is not None:
            eps_t = process_noise[t]
            if process_noise_low_density is not None:
                rel = (N_a_new + N_j_new)[land_rows, land_cols] / jnp.maximum(K_g[land_rows, land_cols], 1e-12)
                eps_t = eps_t * process_noise_low_density / (process_noise_low_density + rel)
            if process_noise_groups is not None:
                gid, ng = process_noise_groups
                n_land = (N_a_new + N_j_new)[land_rows, land_cols]
                num = jax.ops.segment_sum(n_land * jnp.exp(eps_t), gid, num_segments=ng)
                den = jax.ops.segment_sum(n_land, gid, num_segments=ng)
                shift = jnp.where(den > 1e-30, jnp.log(jnp.maximum(num, 1e-300) / jnp.maximum(den, 1e-300)), 0.0)
                eps_t = eps_t - shift[gid]
            mult = jnp.ones((Ny, Nx), N_a_new.dtype).at[land_rows, land_cols].set(jnp.exp(eps_t))
            N_a_new, N_j_new = N_a_new * mult, N_j_new * mult
        if state_anchor is not None:
            t_anc, A_l, s_l, alpha = state_anchor
            na_l, nj_l = N_a_new[land_rows, land_cols], N_j_new[land_rows, land_cols]
            tot_l = na_l + nj_l
            tgt = (1.0 - alpha * s_l) * tot_l + alpha * s_l * A_l
            _pos = tot_l > 1e-12
            frac_a = jnp.where(_pos, na_l / jnp.where(_pos, tot_l, 1.0), 0.5)   # double-where: finite grads
            hit = t == t_anc
            N_a_new = N_a_new.at[land_rows, land_cols].set(jnp.where(hit, tgt * frac_a, na_l))
            N_j_new = N_j_new.at[land_rows, land_cols].set(jnp.where(hit, tgt * (1.0 - frac_a), nj_l))
        if state_warp is not None:
            dy_g = jnp.zeros((Ny, Nx), N_a_new.dtype).at[land_rows, land_cols].set(state_warp[0][t])
            dx_g = jnp.zeros((Ny, Nx), N_a_new.dtype).at[land_rows, land_cols].set(state_warp[1][t])
            iy, ix = jnp.meshgrid(jnp.arange(Ny, dtype=N_a_new.dtype), jnp.arange(Nx, dtype=N_a_new.dtype), indexing="ij")
            coords = [iy - dy_g, ix - dx_g]
            tot0 = jnp.sum(N_a_new + N_j_new)
            N_a_w = jax.scipy.ndimage.map_coordinates(N_a_new, coords, order=1, mode="constant", cval=0.0) * land_mask
            N_j_w = jax.scipy.ndimage.map_coordinates(N_j_new, coords, order=1, mode="constant", cval=0.0) * land_mask
            scale = tot0 / jnp.maximum(jnp.sum(N_a_w + N_j_w), 1e-300)
            N_a_new, N_j_new = N_a_w * scale, N_j_w * scale
        if quasi_extinction is not None:
            # population_model.quasi_extinction (2026-11-10 overnight, frozen-management stall; default OFF): smooth
            # density cutoff (the 'atto-fox' / Brunet-Derrida remedy for deterministic fronts): each cell's total density
            # N is multiplied by N^2 / (N^2 + c^2) at the end of every year -- ~1 well above c, ~(N/c)^2 below it. Removes
            # the sub-Allee 'ghost' densities the fat juvenile-kernel tail spreads continent-wide; their slow passage
            # past the Allee threshold made eastern take-off timing a knife edge (curvature ~1e15).
            _tq = N_a_new + N_j_new
            _fq = _tq * _tq / (_tq * _tq + quasi_extinction * quasi_extinction)
            N_a_new, N_j_new = N_a_new * _fq, N_j_new * _fq
        if occ:
            # back to expected densities, then chance extinction: an occupied realisation holding
            # Poisson(b * m) birds is empty with probability exp(-b * m). Empty realisations hold no
            # birds, so expected density is unchanged -- only psi falls and m rises.
            N_a_new, N_j_new = N_a_new * psi, N_j_new * psi
            psi, m_tot = occupied_density(N_a_new + N_j_new, psi, occupancy_b)
            psi = psi * (-jnp.expm1(-occupancy_b * m_tot)) * land_mask
        N_total_new = N_a_new + N_j_new
        if colonization_clock is not None:
            _mated = allee_mated_fraction(allee_gamma * N_total_new)
            _e = jax.nn.sigmoid((_mated - colonization_clock[2]) / colonization_clock[3])
            psi = _e * (psi + 1.0) * land_mask

        carry = (N_a_new, N_j_new, psi) + ((I_a_new, I_j_new) if LIN else ()) + (
            (_fres * N_a_new,) if adult_resident is not None else ())
        outs = (N_total_new, N_a_new, N_j_new, psi) + ((I_a_new + I_j_new,) if LIN else ()) + ((gk_s_l, gk_rho_l) if GK else ()) + (
            (_fres,) if adult_resident is not None else ())
        if DISEASE_COHERENT:   # patch_discoh: export this year's disease mortality m_d
            outs = outs + ((m_g if disease_m_amp is not None else jnp.zeros_like(N_a_new)),)
        if nest_cells is not None:
            return carry, outs + (F_nest,)
        return carry, outs

    checkpointed_step = jax.checkpoint(step)

    _init = (init_N_a, init_N_j, init_psi) + ((jnp.zeros_like(init_N_a), jnp.zeros_like(init_N_a)) if LIN else ()) + (
        ((init_res_share if init_res_share is not None   # patch_rescarry: the spin-up's own year-end resident share
          else _res_init_share(adult_resident, Sa_flat[0], land_rows, land_cols, init_N_a) if PSI_ANNUAL else adult_resident) * init_N_a,)
        if adult_resident is not None else ())
    _outs = lax.scan(checkpointed_step, _init, jnp.arange(time))[1]
    total_densities, Na_densities, Nj_densities, psi_t = _outs[:4]
    extra = ((_outs[4],) if LIN else ()) + ((_outs[4], _outs[5]) if GK else ()) + ((_outs[4],) if adult_resident is not None else ()) + (
        (_outs[-2] if nest_cells is not None else _outs[-1],) if DISEASE_COHERENT else ()) + (
        (_outs[-1],) if nest_cells is not None else ())

    if occ:
        return (total_densities, Na_densities, Nj_densities, psi_t) + extra
    return (total_densities, Na_densities, Nj_densities) + extra

def _box_sum(x, r):
    """Sum over the centred (2r+1)x(2r+1) window, zero outside the grid (patch_ifdw1125)."""
    H, W = x.shape
    p = jnp.pad(x, r)
    return sum(p[r + dy:r + dy + H, r + dx:r + dx + W] for dy in range(-r, r + 1) for dx in range(-r, r + 1))


def window_settle(fields, wgt, r):
    """Centred moving-window settlement (patch_ifdw1125): out_j = w_j * sum_{i in N(j)} A_i / S_i, S_i = sum_{k in N(i)} w_k.
    Mass-conserving exactly (the window is symmetric); arrivals in cells whose window holds no weight stay put."""
    S = _box_sum(wgt, r)
    ok = S > 1e-12
    Ssafe = jnp.where(ok, S, 1.0)
    out = []
    for A in fields:
        q = jnp.where(ok, A / Ssafe, 0.0)
        out.append(wgt * _box_sum(q, r) + jnp.where(ok, 0.0, A))
    return tuple(out)


def _box_sum3(x, r):
    """refitfix 1: _box_sum over the last two axes of a (..., H, W) stack."""
    H, W = x.shape[-2:]
    p = jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(r, r), (r, r)])
    return sum(p[..., r + dy:r + dy + H, r + dx:r + dx + W] for dy in range(-r, r + 1) for dx in range(-r, r + 1))


def _res_dep_scale(ds, N_a, R):
    """patch_adult_res: adult departure x (1 - resident share) so only mobile adults depart; juvenile scale unchanged."""
    ok = N_a > 1e-30
    mob = 1.0 - jnp.clip(jnp.where(ok, R / jnp.where(ok, N_a, 1.0), 0.0), 0.0, 1.0)
    if DEP_CAP:   # patch_depcap: carry the native scale and the mobile share separately (cap p s, then x mob)
        if ds is None:
            return (jnp.ones_like(mob), mob, jnp.ones_like(mob), mob)
        if isinstance(ds, tuple):
            return (ds[0], ds[1] * mob, ds[1], mob)
        return (ds, ds * mob, ds, mob)
    if ds is None:
        return (jnp.ones_like(mob), mob)
    if isinstance(ds, tuple):
        return (ds[0], ds[1] * mob)
    return (ds, ds * mob)


def window_settle_pieces(stacks, wgt, r):
    """refitfix 1: window_settle applied to each piece of (K, H, W) arrival stacks with the same weights."""
    S = _box_sum(wgt, r)
    ok = S > 1e-12
    Ssafe = jnp.where(ok, S, 1.0)
    return tuple(wgt[None] * _box_sum3(jnp.where(ok[None], A / Ssafe[None], 0.0), r) + jnp.where(ok[None], 0.0, A)
                 for A in stacks)


def ideal_free_settle(fields, K, b, t):
    """Ideal-free settlement after dispersal: each b x b block's population (each age component
    separately) is redistributed in proportion to capacity K -- an 'oracle' local settlement step
    with no parameters beyond the block size.

    Why: every refined fit so far needs lambda0 ~ 2 and a strong Allee effect. Arrivals that settle
    where capacity is locally highest fill cells and clear mate-finding without either (hypotheses
    H1/H2). Mass is conserved exactly within every block; blocks with no capacity are left as is.
    The block grid alternates between offset 0 and b//2 on even/odd years so no block edge is
    permanent.

    GPU form: the fields are stacked and placed on a FIXED-size zero canvas at a traced offset
    (dynamic_update_slice), block-summed by reshape, expanded back by broadcast+reshape (no
    gathers), and cut out again (dynamic_slice) -- one blocking per year, static shapes for lax.scan.
    """
    Ny, Nx = K.shape
    H = -(-(Ny + b // 2) // b) * b
    W = -(-(Nx + b // 2) // b) * b
    o = (t % 2) * (b // 2)
    stack = jnp.stack([K, *fields])                                    # (1 + n, Ny, Nx)
    canvas = lax.dynamic_update_slice(
        jnp.zeros((stack.shape[0], H, W), stack.dtype), stack, (0, o, o))
    blocks = canvas.reshape(-1, H // b, b, W // b, b).sum(axis=(2, 4))  # (1 + n, H/b, W/b)
    full = jnp.broadcast_to(blocks[:, :, None, :, None],
                            (blocks.shape[0], H // b, b, W // b, b)).reshape(-1, H, W)
    wsum, fsum = full[0], full[1:]
    w = canvas[0]
    ok = wsum > 1e-12
    share = jnp.where(ok, w / jnp.where(ok, wsum, 1.0), 0.0)
    moved = jnp.where(ok[None], share[None] * fsum, canvas[1:])
    out = lax.dynamic_slice(moved, (0, o, o), (moved.shape[0], Ny, Nx))
    return tuple(out[i] for i in range(len(fields)))


def _to_blocks(canvas, b):
    """(n, H, W) -> (n, H/b, W/b, b*b): each block's cells along the last axis (reshape only)."""
    n, H, W = canvas.shape
    return canvas.reshape(n, H // b, b, W // b, b).transpose(0, 1, 3, 2, 4).reshape(n, H // b, W // b, b * b)


def _from_blocks(blocks, b):
    n, bh, bw, _ = blocks.shape
    return blocks.reshape(n, bh, bw, b, b).transpose(0, 1, 3, 2, 4).reshape(n, bh * b, bw * b)


def fitness_settle(fields, K, Sa, Sj, Fmax, c, b, t, n_iter=40):
    """Ideal-free settlement on REALIZED FITNESS: within each b x b block, birds spread until local
    lambda at the settled density is equal across occupied cells; cells worse than that even when
    empty receive none.

    lambda_i(N) is the dominant eigenvalue of [[Sa, Sj], [F_i(N) Sa, 0]] with the model's own
    Beverton-Holt fecundity F_i(N) = Fmax / (1 + c N / K) -- the Allee factor is deliberately left
    out: with it lambda is humped and the IFD has multiple equilibria, and mate-finding is what
    settling birds avoid by choosing sites (the departure curve's low-density arm covers it).
    Its inverse is closed form: F* = w (w - Sa) / (Sa Sj), N_i(w) = (K/c)(Fmax/F* - 1)_+.
    The block level w* with sum_i N_i(w*) = block total is found by bisection (no gradient) and
    one Newton step from it (carries the implicit-function gradient). Because c depends only on
    vital rates, equal vital rates within a block give N_i proportional to K_i: this NESTS the
    capacity-weighted ideal_free_settle. At w = 1 each viable cell holds exactly K (c is solved
    so lambda = 1 at K). Mass is conserved exactly (shares of the block total); blocks with no
    capacity or no birds are left as is. Same fixed canvas / alternating offset as
    ideal_free_settle; all elementwise, no gathers.
    """
    Ny, Nx = K.shape
    H = -(-(Ny + b // 2) // b) * b
    W = -(-(Nx + b // 2) // b) * b
    o = (t % 2) * (b // 2)
    stack = jnp.stack([K, Sa, Sj, Fmax, c, *fields])
    canvas = lax.dynamic_update_slice(jnp.zeros((stack.shape[0], H, W), stack.dtype), stack, (0, o, o))
    blk = _to_blocks(canvas, b)
    Kb, Sab, Sjb, Fb, cb, fb = blk[0], blk[1], blk[2], blk[3], blk[4], blk[5:]
    tiny = 1e-12
    valid = (Kb > tiny) & (Sab > tiny) & (Sjb > tiny) & (Fb > tiny)
    Sa_s = jnp.where(valid, Sab, 0.5)
    Sj_s = jnp.where(valid, Sjb, 0.5)
    F_s = jnp.where(valid, Fb, 1.0)
    K_s = jnp.where(valid, Kb, 0.0)
    c_s = jnp.maximum(jnp.where(valid, cb, 1.0), 1e-6)
    lam0 = 0.5 * (Sa_s + jnp.sqrt(Sa_s ** 2 + 4.0 * F_s * Sa_s * Sj_s))
    M = fb.sum(axis=(0, -1))                                           # (bh, bw) block totals

    def density(w):                                                    # w (bh, bw) -> (bh, bw, b*b)
        ww = w[..., None]
        Fstar = jnp.maximum(ww * (ww - Sa_s) / (Sa_s * Sj_s), tiny)
        n = (K_s / c_s) * (F_s / Fstar - 1.0)
        if SMOOTH_ALLOC is not None:
            return jnp.where(valid & (ww > Sa_s), _positive_part(n, K_s / c_s), 0.0)
        return jnp.where(valid & (ww < lam0) & (ww > Sa_s), jnp.maximum(n, 0.0), 0.0)

    ok = valid.any(-1) & (M > tiny)
    lo0 = jnp.where(ok, jnp.max(jnp.where(valid, Sa_s, -jnp.inf), -1), 0.0)
    hi0 = jnp.where(ok, jnp.max(jnp.where(valid, lam0, -jnp.inf), -1), 1.0)
    Mg = lax.stop_gradient(M)

    def bisect(_, lh):
        lo, hi = lh
        mid = 0.5 * (lo + hi)
        over = density(mid).sum(-1) > Mg                               # too dense -> raise w
        return jnp.where(over, mid, lo), jnp.where(over, hi, mid)

    lo, hi = lax.fori_loop(0, n_iter, bisect, (lax.stop_gradient(lo0), lax.stop_gradient(hi0)))
    w0 = lax.stop_gradient(0.5 * (lo + hi))
    S0, dS = jax.jvp(lambda w: density(w).sum(-1), (w0,), (jnp.ones_like(w0),))
    step_ok = ok & (dS < -tiny)
    w = jnp.where(step_ok, w0 - (S0 - M) / jnp.where(step_ok, dS, -1.0), w0)
    n = density(w)
    tot = n.sum(-1, keepdims=True)
    good = ok[..., None] & (tot > tiny)
    share = jnp.where(good, n / jnp.where(good, tot, 1.0), 0.0)
    moved = jnp.where(good[None], share[None] * fb.sum(-1, keepdims=True), fb)
    out = lax.dynamic_slice(_from_blocks(moved, b), (0, o, o), (len(fields), Ny, Nx))
    return tuple(out[i] for i in range(len(fields)))


def subcell_reproduction(pools, Sa, Sj, Fmax, K, allee_gamma, u, a, beta_k, delta_f,
                         allee_off=None, allee_relative=False, n_iter=40,
                         yearling_breeding=False, veit=False, sigma_s=None,
                         survival_affects_allocation=True):
    """Survival + reproduction with the cell split into S within-cell urbanisation slices.

    The cell's birds are first redistributed among its slices by the fitness ideal-free rule
    (as fitness_settle, Allee excluded), then mate-finding and Beverton-Holt act on each slice's
    LOCAL density, and the slices are summed back to the cell. DESK's cell-level K and Fmax are
    preserved exactly: slice s (area a_s, standardised log built-up intensity u_s) gets the
    MEAN-PRESERVING tilts K_s = K e^{beta_k u_s} / sum_r a_r e^{beta_k u_r}, same for Fmax with
    delta_f, so sum_s a_s K_s = K. beta_k = delta_f = 0 (or u constant, e.g. cells without BUI
    coverage) gives every slice the cell's own rates, local density = cell density, and exactly
    the one-slice model. With delta_f > 0 the towns have the higher empty-cell lambda, so a
    sparse cell's birds concentrate there (high local density -> no Allee cost) and the
    countryside fills only once the towns crowd.

    ``sigma_s`` (scalar, this year's value; None = off): the TOWN SURVIVAL tilt -- adult and juvenile
    survival in slice s shift on the logit scale by sigma_s (u_s - sum_r a_r u_r), so towns can be where
    birds survive the winter (feeders) while the cell's area-mean survival stays ~DESK's.

    ``pools``: (N_a_post, juvenile_stayers, juvenile_arrivers) cell densities (Ny, Nx);
    ``u``: (S, Ny, Nx); ``a``: (S,). Returns (N_a_new, N_j_new) cell densities.
    """
    a = a[:, None, None]
    tiny = 1e-12

    def tilt(coef):
        e = jnp.exp(coef * u)
        return e / jnp.sum(a * e, axis=0, keepdims=True)

    K_s = K[None] * tilt(beta_k)
    F_s = Fmax[None] * tilt(delta_f)
    Sa_base = jnp.broadcast_to(Sa, K_s.shape)
    Sj_base = jnp.broadcast_to(Sj, K_s.shape)
    Sa_, Sj_ = Sa_base, Sj_base
    if sigma_s is not None:
        du = sigma_s * (u - jnp.sum(a * u, axis=0, keepdims=True))
        logit = lambda p: jnp.log(jnp.clip(p, 1e-6, 1 - 1e-6)) - jnp.log1p(-jnp.clip(p, 1e-6, 1 - 1e-6))
        Sa_ = jnn.sigmoid(logit(Sa_) + du)
        Sj_ = jnn.sigmoid(logit(Sj_) + du)
    c_s = jnp.maximum((F_s * Sa_ * Sj_) / (1.0 - Sa_ + 1e-6) - 1.0, 0.0)
    # Feeding/shelter can change survival without implying that birds know and
    # instantaneously ideal-free-sort on that survival difference.  Keeping the
    # allocation rates at their cell-level values isolates the physiological
    # mechanism and removes sigma_s from the implicit equal-fitness root.  E064's
    # survival-sorted version produced NaNs or gradients of 1e9--1e27; the no-sort
    # option is deliberately opt-in so historical models retain their semantics.
    Sa_alloc = Sa_ if survival_affects_allocation else Sa_base
    Sj_alloc = Sj_ if survival_affects_allocation else Sj_base
    c_alloc = jnp.maximum((F_s * Sa_alloc * Sj_alloc) /
                          (1.0 - Sa_alloc + 1e-6) - 1.0, 0.0)
    c_f = jnp.maximum(c_alloc, 1e-6)
    valid = (K_s > tiny) & (Sa_alloc > tiny) & (Sj_alloc > tiny) & (F_s > tiny)
    Sa_v = jnp.where(valid, Sa_alloc, 0.5)
    Sj_v = jnp.where(valid, Sj_alloc, 0.5)
    F_v = jnp.where(valid, F_s, 1.0)
    lam0 = 0.5 * (Sa_v + jnp.sqrt(Sa_v ** 2 + 4.0 * F_v * Sa_v * Sj_v))
    M = sum(pools)                                                     # (Ny, Nx) cell density

    def alloc(w):                                                      # cell-unit share per slice
        ww = w[None]
        Fstar = jnp.maximum(ww * (ww - Sa_v) / (Sa_v * Sj_v), tiny)
        n = a * (K_s / c_f) * (F_v / Fstar - 1.0)
        if SMOOTH_ALLOC is not None:
            return jnp.where(valid & (ww > Sa_v), _positive_part(n, a * K_s / c_f), 0.0)
        return jnp.where(valid & (ww < lam0) & (ww > Sa_v), jnp.maximum(n, 0.0), 0.0)

    ok = valid.any(0) & (M > tiny)
    lo0 = jnp.where(ok, jnp.max(jnp.where(valid, Sa_v, -jnp.inf), 0), 0.0)
    hi0 = jnp.where(ok, jnp.max(jnp.where(valid, lam0, -jnp.inf), 0), 1.0)
    Mg = lax.stop_gradient(M)

    def bisect(_, lh):
        lo, hi = lh
        mid = 0.5 * (lo + hi)
        over = alloc(mid).sum(0) > Mg
        return jnp.where(over, mid, lo), jnp.where(over, hi, mid)

    lo, hi = lax.fori_loop(0, n_iter, bisect, (lax.stop_gradient(lo0), lax.stop_gradient(hi0)))
    w0 = lax.stop_gradient(0.5 * (lo + hi))
    S0, dS = jax.jvp(lambda w: alloc(w).sum(0), (w0,), (jnp.ones_like(w0),))
    step_ok = ok & (dS < -tiny)
    w = jnp.where(step_ok, w0 - (S0 - M) / jnp.where(step_ok, dS, -1.0), w0)
    n = alloc(w)
    tot = n.sum(0, keepdims=True)
    good = ok[None] & (tot > tiny)
    # fallback (no birds / no capacity): uniform local density across slices
    share = jnp.where(good, n / jnp.where(good, tot, 1.0), a)
    local = [p[None] * share / a for p in pools]                       # slice LOCAL densities
    Na_s, Nj_s = reproduction_age_structured(
        local[0], local[1], local[2], Sa_, Sj_, F_s, K_s, c_s, allee_gamma,
        allee_off=allee_off, allee_relative=allee_relative,
        yearling_breeding=yearling_breeding, veit=veit)
    return jnp.sum(a * Na_s, axis=0), jnp.sum(a * Nj_s, axis=0)


# allee_prior.aggregation_k (set by age_priors at import; None = the Poisson-encounter form).
ALLEE_AGG_K = None
# allee_prior.per_capita (FINAL ROUND 2026-11-06, default False): with clumping (k > 0) use the BIRD-weighted mated
# fraction E[X m(X)] / E[X] = 1 - (1 + x/k)^-(k+1) (births come from birds, and clumped birds sit where density is high)
# instead of the LOCATION-averaged E[m(X)] = 1 - (1 + x/k)^-k. Same gamma-clumping assumption, applied per capita.
ALLEE_PER_CAPITA = False


def allee_mated_fraction(x, k=None):
    """Mate-finding success at encounter intensity ``x`` (= gamma * N, or gamma * N/K for the relative form).

    k None: random search with birds spread evenly in the cell, 1 - exp(-x) (Dennis 1989; the original form).
    k > 0: the same search averaged over CLUMPED local densities (gamma-distributed with shape k about the cell mean,
    i.e. negative-binomial aggregation): E[1 - exp(-gamma X)] = 1 - (1 + x/k)^(-k). k -> inf recovers the Poisson
    form; k = 1 is exactly the hyperbolic x / (1 + x) (Michaelis-Menten). Same slope at x -> 0 (still a strong Allee
    effect), but a broader, shallower transition -- birds do not experience the 27 km cell mean.
    """
    k = ALLEE_AGG_K if k is None else k
    if k is None:
        return 1.0 - jnp.exp(-x)          # bit-identical to the original expression (comparability with earlier runs)
    return -jnp.expm1(-(k + (1.0 if ALLEE_PER_CAPITA else 0.0)) * jnp.log1p(x / k))


# Below this capacity (density units; ~2e-7 route counts) N/K is not computed.
_RELATIVE_K_FLOOR = 1e-8
# exp(-gamma * ratio) is exactly 0 long before this for any plausible gamma.
_RELATIVE_RATIO_CAP = 1e4


def relative_density(N, K):
    """N/K for the relative Allee factor, finite in value AND gradient everywhere.

    Run_22's first MAP died inside the forward scan (TACC 3511184/3511695): FFT round-off
    left N ~ -1e-9 before the post-reproduction clamp, and N / max(K, 1e-12) turned it into
    a huge negative ratio, so exp(-gamma*ratio) overflowed. Cells where K underflows to ~0
    also give ratios whose gradient carries 1/K^2, and 0/0 in empty cells. The double-where
    keeps the division off those cells entirely: no capacity with birds present means
    mates are not limiting (ratio at the cap, factor 1); no birds means ratio 0. The cap
    leaves the factor unchanged (exactly 1) while bounding the argument.
    """
    ok = K > _RELATIVE_K_FLOOR
    ratio = N / jnp.where(ok, K, 1.0)
    ratio = jnp.where(ok, ratio, jnp.where(N > 0, _RELATIVE_RATIO_CAP, 0.0))
    # The FFT dispersal step leaves round-off densities ~ -1e-9 that are clamped only AFTER
    # reproduction. Under the absolute form exp(+gamma*1e-9) ~ 1 is harmless; divided by a
    # small K they became a large NEGATIVE ratio and exp(-gamma*ratio) overflowed to inf --
    # the exact failure JAX_DEBUG_INFS located in run_22 (TACC 3511695). Hence [0, cap].
    return jnp.clip(ratio, 0.0, _RELATIVE_RATIO_CAP)


def reproduction_age_structured(
    N_a_post, N_j_stayers, N_j_arrivers,
    S_a, S_j, F_max, K, c, allee_gamma, eps=1e-12, allee_off=None, allee_relative=False,
    yearling_breeding=False, veit=False, mate_factor=None, return_F=False, allee_rho=None, c_s=None,
    ):
    """Advance one year of survival + reproduction to next-year (N_a, N_j).

    ``return_F``: also return F_actual, the realised births per breeder (adults under the standard form; all winter
    survivors under yearling_breeding) -- the quantity nest records measure (population_model.nest_likelihood).

    Fecundity is Beverton-Holt density-dependent (``c`` precomputed from the
    local Leslie matrix) and multiplied by a mate-finding Allee factor
    ``1 - exp(-allee_gamma * N)``. The local linearized matrix is
    ``[[S_a, S_j], [F*S_a, 0]]``: adults are surviving adults plus surviving
    juveniles, and the surviving adults produce the next juvenile cohort.

    ``allee_off`` (optional, broadcastable to N, values in [0, 1]) removes that share
    of the Allee limitation: 1 = mate-finding never limits (the release cells during
    their exemption window), 0 = the normal Allee factor.

    ``allee_relative`` replaces N by N/K in the Allee factor (mate-finding relative to
    capacity; see age_priors' allee_prior.form).

    CENSUS (2026-11-10, audit A3-4 / P3, user "fix all"): crowding and mate finding act on the BREEDERS, everyone counted
    at the same point -- after the winter (and any epizootic mortality, already folded into S_a, S_j and the arrivers by
    the caller): B = A' S_a + J^s S_j + J^m under yearling breeding (all winter survivors breed), B = A' S_a otherwise.
    Then F_eff = F_max / (1 + c (B/K)^p) * A(B) and births = B * F_eff. K is therefore the breeder capacity: with
    lambda = S_a + S_j F_eff per breeder (yearling) the closed-cell equilibrium B* = K needs S_a + S_j F / (1 + c) = 1 --
    the same c as before (age_priors.equilibrium_age_quantities; likewise for delayed breeding). Before this date the
    census was the post-movement, PRE-winter total A' + J^s + J^m (arrivers already through journey survival Q, adults and
    stayers not yet through S_a / S_j), i.e. mixed timing.
    """
    K_safe = jnp.maximum(K, eps)
    if c_s is not None:   # adult_survival_dd (not in the base model): survival is braked by the PRE-winter total, since
        # the breeder census is not known until survival has acted
        S_a = S_a / (1.0 + c_s * crowding_argument((N_a_post + N_j_stayers + N_j_arrivers) / K_safe))
    surviving_adults = N_a_post * S_a
    surviving_stayers = N_j_stayers * S_j
    surviving_arrivers = N_j_arrivers

    N_a_new = surviving_adults + surviving_stayers + surviving_arrivers
    census = N_a_new if (yearling_breeding or veit) else surviving_adults     # the breeders

    F_eff = F_max / (1.0 + c * crowding_argument(census / K_safe))
    # allee_relative: mate-finding by N/K (age_priors' allee_prior.form = relative).
    allee_factor = allee_mated_fraction(allee_gamma * (relative_density(census, K)
                                                      if allee_relative else census))
    if allee_rho is not None:
        # population_model.urban_mating: birds sit in within-cell slices s (area a_s) at relative density rho_s
        # (sum_s a_s rho_s = 1); mate-finding acts on slice density and births are bird-weighted:
        # sum_s a_s rho_s m(gamma N rho_s). rho = 1 recovers the cell-mean factor exactly.
        _rho, _a = allee_rho
        allee_factor = jnp.sum(_a[:, None, None] * _rho * allee_mated_fraction(allee_gamma * census[None] * _rho), axis=0)
    if allee_off is not None:
        allee_factor = allee_factor + allee_off * (1.0 - allee_factor)
    F_actual = F_eff * allee_factor
    if mate_factor is not None:      # occupancy: pairing stochasticity at the scale of birds (E063)
        F_actual = F_actual * mate_factor
    if veit:
        # reproduction.form = veit (Veit & Lewis 1996 eqs. 5-8): ALL winter survivors breed
        # (yearlings included). Breeders B form pairs by random search, P = B^2/(r + 2B) with
        # r = 2*n50 (half of breeders mated at B = n50); pairs compete for nest sites,
        # H = P/(1 + P/delta) with delta = K/2 site-pairs (K is the habitat's site capacity in
        # breeder units, NOT the population equilibrium -- that is emergent); births = 2*Fmax*H,
        # so Fmax is per-breeder output when neither mates nor sites limit. The release
        # exemption sets the mated fraction to 1 (P = B/2).
        B = N_a_new
        r = 2.0 * jnp.log(2.0) / jnp.maximum(allee_gamma, eps)
        if allee_relative:          # n50 declared in N/K units
            r = r * K
        P = B * B / (r + 2.0 * B + eps)
        if allee_off is not None:
            P = P + allee_off * (0.5 * B - P)
        H = P / (1.0 + 2.0 * P / jnp.maximum(K, eps))
        N_j_new = 2.0 * F_max * H * (1.0 if mate_factor is None else mate_factor)
    elif yearling_breeding:
        # reproduction.yearling_breeding: yearlings breed in their first summer (House Finch),
        # so births come from ALL winter survivors; lambda = Sa + Sj*F (c re-solved upstream).
        N_j_new = N_a_new * F_actual
    else:
        N_j_new = surviving_adults * F_actual

    if return_F:
        return N_a_new, N_j_new, (F_eff if NEST_NOALLEE else F_actual)   # patch_nestA: nests exist only where pairs formed
    return N_a_new, N_j_new
