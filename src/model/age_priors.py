"""Priors and the NumPyro model for the age-structured range-expansion model.

:func:`build_model_2d` is the full probabilistic model: it samples parameters
(:func:`sample_priors`), maps the latent habitat manifold (Z) to spatial
demographic-rate fields (survival/fecundity/carrying capacity, via
``age_fields``), runs the age-structured dispersal forward simulation
(``age_forward``), and scores BBS counts under a negative-binomial (NB2)
observation model. ``prior_scale`` implements prior continuation: values below
one deliberately tighten scale priors during early optimization. See
docs/TEMPORAL.md for the invasion-timestep convention.
"""
import math

import jax
import jax.numpy as jnp
import jax.nn as jnn
import numpy as np
import numpyro
import numpyro.distributions as dist
import os as _os_sk
NO_BLATE = _os_sk.environ.get('HOUFIN_NO_BLATE', '0') == '1'   # patch_noblate (12-09, B16): drop the epizootic late-arrival term
_SMOOTH_KINKS = _os_sk.environ.get('HOUFIN_SMOOTH_KINKS') == '1'   # 11-23 patch_smooth.py
_ALLEE_K_LEARN = _os_sk.environ.get('HOUFIN_ALLEE_K_LEARN') == '1'   # 12-20 learnable Allee aggregation k (default off)
_ALLEE_K_LOC = float(_os_sk.environ.get('HOUFIN_ALLEE_K_LOC', '2.0'))
_ALLEE_K_SD = float(_os_sk.environ.get('HOUFIN_ALLEE_K_SD', '0.3'))
_BRAKE_TAU = float(_os_sk.environ.get('HOUFIN_BRAKE_TAU', '.01'))
REC_PRIOR = _os_sk.environ.get('HOUFIN_REC_PRIOR', '0') == '1'   # 12-04 patch_recprior (default off)
REC_PRIOR_K = [float(v) for v in _os_sk.environ.get('HOUFIN_REC_PRIOR_K', '10,20').split(',')]
REC_PRIOR_MU = [float(v) for v in _os_sk.environ.get('HOUFIN_REC_PRIOR_MU', '.14,.25').split(',')]
REC_PRIOR_SD = [float(v) for v in _os_sk.environ.get('HOUFIN_REC_PRIOR_SD', '.04,.05').split(',')]
assert len(REC_PRIOR_K) == len(REC_PRIOR_MU) == len(REC_PRIOR_SD), 'HOUFIN_REC_PRIOR_K/_MU/_SD lengths differ'
def _sk_floor(x, f):
    import jax.numpy as _jsk
    return (x ** 4 + f ** 4) ** 0.25 if _SMOOTH_KINKS else _jsk.maximum(x, f)
def _sk_pos(x):
    import jax as _jx
    return _BRAKE_TAU * _jx.nn.softplus(x / _BRAKE_TAU) if _SMOOTH_KINKS else _jx.numpy.maximum(x, 0.0)

from src.config_utils import load_age_model_config
from src.model.age_fields import (DISEASE_ONSET_SPEC, DISEASE_RECOVERY_SPEC as _DISEASE_RECOVERY_SPEC, disease_mortality_amplitude, disease_severity,
                                  project_and_scatter_age_structured)
from src.model.age_forward import allee_mated_fraction, forward_sim_age_structured, juvenile_band_weights
from src.model.habitat_geometry import capacity_demography_coefficients, capacity_demography_loadings, survival_breeding_loadings
from src.model.habitat_geometry import field_corr_coefficients, field_scale_correlation
from src.model import growth_kernel as _gkm

# Prior settings read from config so they can be retuned without editing model
# code -- these are the knobs most likely to be revisited between runs. See
# sample_priors for the semantics of each.
_POP_SPEC = load_age_model_config()["population_model"]
_DISEASE_PRIOR = dict(_POP_SPEC["disease_prior"])
_MANIFOLD_PRIOR = dict(_POP_SPEC["manifold_prior"])
_K_TREND = dict(_POP_SPEC["k_trend"])
_CAPACITY_LEVEL = dict(_POP_SPEC["capacity_level_prior"])
_INVASION_PULSE = dict(_POP_SPEC["invasion_pulse_prior"])
_INITPOP_SEED = dict(_POP_SPEC["initpop_seed"])
_ALLEE_PRIOR = dict(_POP_SPEC["allee_prior"])
_RELEASE_ALLEE_EXEMPT_YEARS = int(_POP_SPEC.get("release_allee_exemption_years", 0))
#   trend_routing             {"enabled": bool, "region_col_breaks": [48, 56], "eta_a", "eta_b"} (FINAL ROUND 2026-11-06,
#                             default off): each region's yearly-mean Z change reaches the vital rates (Sa, Sj, Fmax, Q)
#                             only through a learned share eta ~ Beta(eta_a, eta_b); capacity reads it fully. eta = 1 is
#                             the current model exactly. R55: the regional Z trend carries both the inflation and the
#                             forecast skill -- this routes it rather than removing it.
#   colonization_clock        {"enabled", "d0_a", "d0_b", "tau_median_years", "tau_log_scale", "theta", "width"} (default
#                             off): fecundity x (1 - d0 exp(-A / tau)), A = years established (see age_forward).
#   urban_mating              {"enabled", "file": subcell_strata npz, "b_scale"} (default off): birds in a cell are spread
#                             over its HISDAC built-up slices at relative density exp(b u_s) / sum a exp(b u); mate-finding
#                             acts per slice and births are bird-weighted. b ~ HalfNormal(b_scale); b = 0 is the leader exactly.
_URBAN = dict(_POP_SPEC.get("urban_mating") or {})
URBAN_MATING = bool(_URBAN.get("enabled", False))
_COLON = dict(_POP_SPEC.get("colonization_clock") or {})
COLON_CLOCK = bool(_COLON.get("enabled", False))
#   k_discrepancy             {"enabled", "start_year": 1994, "knot_step": 4, "sd": 0.3} (FINAL ROUND 2026-11-06, default off):
#                             per-region (trend_routing regions) piecewise-linear curve on the CAPACITY link argument, zero
#                             before start_year, knots every knot_step years, weights ~ N(0, sd): a misspecification outlet
#                             for eras of change the joint model cannot represent (disease, feeders), routed to K only.
_KDISC = dict(_POP_SPEC.get("k_discrepancy") or {})
K_DISC = bool(_KDISC.get("enabled", False))


def _trend_eta(data=None):
    """trend_routing eta: one shared Beta(eta_a, eta_b) (default; the original site), or, with "per_region": true, one
    per region (west / plains / east by region_col_breaks), priors from eta_a_region / eta_b_region lists (else eta_a / eta_b).
    Overnight 2026-11-06: the per-row decomposition put ~2/3 of the BBS preference for eta 1 in the WEST."""
    a0, b0 = float(_TREND_ROUTE.get("eta_a", 1.0)), float(_TREND_ROUTE.get("eta_b", 1.0))
    if _TREND_ROUTE.get("smooth_km"):   # smooth routing: eta(col) = eta_w + (eta_e - eta_w) * sigmoid((col - mid) / width)
        _ew = numpyro.sample("trend_route_eta_w", dist.Beta(a0, b0))
        _ee = numpyro.sample("trend_route_eta_e", dist.Beta(a0, b0))
        _mid = numpyro.sample("trend_route_mid", dist.Normal(float(_TREND_ROUTE.get("mid_col_loc", 52.0)), float(_TREND_ROUTE.get("mid_col_sd", 6.0))))
        _wd = numpyro.sample("trend_route_width", dist.LogNormal(float(np.log(_TREND_ROUTE.get("width_col_loc", 4.0))), 0.5))
        return numpyro.deterministic("trend_route_eta_cell", _ew + (_ee - _ew) * jnn.sigmoid((data["trend_col"] - _mid) / _wd))
    if bool(_TREND_ROUTE.get("per_rate", False)):   # one eta per vital rate (adult survival s, fecundity r, juvenile sj)
        return {k: numpyro.sample(f"trend_route_eta_{k}", dist.Beta(a0, b0)) for k in ("s", "r", "sj")}
    if not bool(_TREND_ROUTE.get("per_region", False)):
        return numpyro.sample("trend_route_eta", dist.Beta(a0, b0))
    R = len(_TREND_ROUTE.get("region_col_breaks", [48, 56])) + 1
    ar = jnp.asarray([float(v) for v in _TREND_ROUTE.get("eta_a_region", [a0] * R)])
    br = jnp.asarray([float(v) for v in _TREND_ROUTE.get("eta_b_region", [b0] * R)])
    return numpyro.sample("trend_route_eta", dist.Beta(ar, br).to_event(1))


def _kdisc_D(data):
    yrs = jnp.asarray(data['years']).astype(float)
    y0 = float(_KDISC.get("start_year", 1994)); step = float(_KDISC.get("knot_step", 4))
    y1 = float(_KDISC.get("end_year", 2025))
    knots = jnp.asarray(np.arange(y0 + step, y1 + step, step))                     # static grid; curve is 0 at y0
    # hat basis: B[t, j] = max(0, 1 - |y - knot_j| / step), with the curve pinned to 0 for y <= y0
    B = jnp.maximum(0.0, 1.0 - jnp.abs(yrs[:, None] - knots[None, :]) / step) * (yrs[:, None] > y0)
    R = len(_TREND_ROUTE.get("region_col_breaks", [48, 56])) + 1                     # static: regions of trend_routing
    if str(_KDISC.get("form", "iid")) == "rw":
        # SHRINKAGE form (user 2026-11-06: iid N(0,.3) knots are too expressive): random-walk increments with ONE learned
        # scale tau ~ HalfNormal(tau_scale) shared by all regions -> the curve collapses to 0 unless the data need it
        tau = numpyro.sample("k_disc_tau", dist.HalfNormal(float(_KDISC.get("tau_scale", 0.05))))
        z = numpyro.sample("k_disc_z", dist.Normal(0.0, 1.0).expand([R, knots.shape[0]]).to_event(2))
        w = jnp.cumsum(tau * z, axis=1)                                            # non-centred random walk from 0
    else:
        w = numpyro.sample("k_disc_w", dist.Normal(0.0, float(_KDISC.get("sd", 0.3))).expand([R, knots.shape[0]]).to_event(2))
    D = B @ w.T                                                                      # (time, R)
    numpyro.deterministic("k_disc_D", D)
    return D


_TREND_ROUTE = dict(_POP_SPEC.get("trend_routing") or {})
TREND_ROUTING = bool(_TREND_ROUTE.get("enabled", False))
# Structural switches. Each default reproduces the model before the switch existed, so a
# config without the key fits the same model it always did.
#   manifold_prior.form       "rank2" (two coupled groups) | "exchangeable" (one coupling)
#   capacity_level_prior.link "softplus" | "exp"
#   dispersal_random_enabled  per-year dispersal noise on/off
_MANIFOLD_FORM = str(_MANIFOLD_PRIOR.get("form", "rank2"))
_K_LINK = str(_CAPACITY_LEVEL.get("link", "softplus"))
#   capacity_level_prior.form "field" (K from its own habitat field) | "crowding"
_K_FORM = str(_CAPACITY_LEVEL.get("form", "field"))
_CROWDING = dict(_CAPACITY_LEVEL.get("crowding", {}))
if _K_FORM not in {"field", "crowding"}:
    raise ValueError(f"capacity_level_prior.form must be field or crowding, got {_K_FORM!r}")
_DISPERSAL_RANDOM = bool(_POP_SPEC.get("dispersal_random_enabled", True))
#   habitat_centering         "none" | "occupied" (fields centred at mean occupied-cell Z)
_HABITAT_CENTERING = str(_POP_SPEC.get("habitat_centering", "none"))
#   allee_prior.form          "absolute" (mates by density N) | "relative" (by N/K)
_ALLEE_FORM = str(_ALLEE_PRIOR.get("form", "absolute"))
if _ALLEE_FORM not in {"absolute", "relative"}:
    raise ValueError(f"allee_prior.form must be absolute or relative, got {_ALLEE_FORM!r}")
ALLEE_RELATIVE = _ALLEE_FORM == "relative"
#   allee_prior.aggregation_k   None (default) = Poisson-encounter mate finding; k > 0 = encounter averaged over
#                               negative-binomial within-cell aggregation (k = 1: hyperbolic). See age_forward.allee_mated_fraction.
ALLEE_AGG_K = None if _ALLEE_PRIOR.get("aggregation_k") is None else float(_ALLEE_PRIOR["aggregation_k"])
from src.model import age_fields as _afld_mod
_ADJ = dict((load_age_model_config().get("population_model") or {}).get("adult_journey") or {})
ADULT_JOURNEY = bool(_ADJ.get("enabled", False)); _afld_mod.ADULT_JOURNEY = ADULT_JOURNEY
_ENC = dict((load_age_model_config().get("population_model") or {}).get("encounter_type") or {})
ENCOUNTER_TYPE = bool(_ENC.get("enabled", False))   # code_mv: movement records split live recapture / public report
_LEFF = dict(_ENC.get("live_effort") or {})   # patch_leff1127
#   juvenile_survival.form    "independent" (own sigmoid) | "ratio" (Sj = Sa * sigmoid(...))
_JUV = dict(_POP_SPEC.get("juvenile_survival", {}))
_JUV_FORM = str(_JUV.get("form", "independent"))
if _JUV_FORM not in {"independent", "ratio"}:
    raise ValueError(f"juvenile_survival.form must be independent or ratio, got {_JUV_FORM!r}")
JUVENILE_RATIO = _JUV_FORM == "ratio"
#   pinned_sites              {site: value} held FIXED (numpyro condition) -- for profiling
#                             what the data resist. Values are on each site's raw scale
#                             (e.g. alpha_a is a logit; with habitat_centering, at typical
#                             occupied habitat). Pinned sites are not fitted at all.
#                             A list pins a vector site (e.g. w_scale_raw, one value per field); it is kept
#                             as a tuple so the dict stays JSON-serialisable.
PINNED = {k: (tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else float(v))
          for k, v in dict(_POP_SPEC.get("pinned_sites", {})).items() if not k.startswith("_")}
#   settlement                {"form": "none" | "ideal_free", "block": cells}
_SETTLE = dict(_POP_SPEC.get("settlement", {}))
SETTLE_BLOCK = int(_SETTLE.get("block", 3)) if _SETTLE.get("form", "none") == "ideal_free" else 0
#                             "weight": "capacity" (default; shares in proportion to K) |
#                             "fitness" (equal realized lambda, Allee excluded; nests capacity
#                             when vital rates are equal within a block) | "uniform" (control)
SETTLE_WEIGHT = _SETTLE.get("weight", "capacity")
#                             "apply_to": "all" (default: every bird in the block is rearranged each
#                             year) | "dispersers" (only this year's arrivals; residents stay put)
SETTLE_DISPERSERS = _SETTLE.get("apply_to", "all") == "dispersers"
#   disease_prior.target      "capacity" (default: the epizootic depresses K) | "survival" (it is ADDED
#                             MORTALITY on adults and juveniles, Hill on CURRENT density, host
#                             resistance via rec/tau_rec; K disease-free; ceiling =
#                             disease_prior.mortality_ceiling, default 0.8)
_DISEASE_SPEC = dict(_POP_SPEC.get("disease_prior", {}))
DISEASE_TARGET = _DISEASE_SPEC.get("target", "capacity")
if DISEASE_TARGET not in {"capacity", "survival"}:
    raise ValueError(f"disease_prior.target must be capacity or survival, got {DISEASE_TARGET!r}")
_CEIL_PRIOR = dict(_DISEASE_SPEC.get("ceiling_prior") or {})
_DISEASE_CEILING = float(_DISEASE_SPEC.get("mortality_ceiling", 0.8) if DISEASE_TARGET == "survival"
                         else _DISEASE_SPEC.get("severity_ceiling", 0.5))
#   subcell_strata            {"enabled": bool, "beta_k_scale", "delta_f_scale"}: split each cell
#                             into within-cell urbanisation slices (data: subcell_strata.npz from
#                             src/data/preprocess/subcell_strata.py), fitness ideal-free among them,
#                             Allee + Beverton-Holt per slice; mean-preserving tilts of K
#                             (subcell_beta_k) and Fmax (subcell_delta_f), both 0 = the one-slice model.
#   dispersal_kernel          {"band_weights": bool, "band_logw_scale", "time_knots", "time_scale"}
#                             (time_knots, e.g. [1940, 1960, 1980, 2000, 2020]: era-varying band log-weights,
#                             band_logw + linear-hat-interpolated deviations ~ N(0, time_scale) at each knot): learn the juvenile kernel's
#                             radial-band weights (mass-preserving; 0 = current kernel) -- tail
#                             weight without new path features (age_forward.juvenile_band_weights)
_KERNEL_SPEC = dict(_POP_SPEC.get("dispersal_kernel", {}))
BAND_WEIGHTS = bool(_KERNEL_SPEC.get("band_weights", False))
#   year_effects              {"enabled": bool, "sd_scale"}: continental per-year multipliers on expected
#                             counts (survey-wide fluctuation: weather, observer turnover), sd learned
#                             ~ HalfNormal(sd_scale), centred over observed years -- so a deterministic
#                             model need not chase annual swings with fast dynamics.
#   observation               {"form": "post_breeding" (default: count ~ adults + ALL of the year's new
#                             juveniles) | "breeding" (count ~ the BREEDING population of year t -- the
#                             post-winter adults A_t = Na_grid[t] (2026-11-10; was the previous year's
#                             end-of-year total, before winter survival) -- plus a learned
#                             fraction phi ~ Beta(a, b) of year t's fledglings)}. BBS runs in June and
#                             counts mostly breeding adults; under post_breeding, juveniles outnumber
#                             adults ~F*Sa:1 at low density, so modelled counts in a colonising cell grow
#                             SLOWER than the breeders and the fit needs a higher lambda0.
_OBS_SPEC = dict(_POP_SPEC.get("observation", {}))
OBS_BREEDING = _OBS_SPEC.get("form", "post_breeding") == "breeding"
#   observation.route_occupancy {"enabled", "m_loc", "m_scale"} (E072): mean-preserving route-level zero inflation.
#   A route samples a patch of its 27 km cell; with cell mean mu (route counts) the route is EMPTY with probability
#   pi = exp(-mu / m) (Poisson patches of mean size m counts), and an occupied route counts NB with mean mu / (1 - pi),
#   so E[y] = mu is unchanged: sparse cells may show mostly empty routes without their capacity collapsing.
#   log m ~ Normal(log m_loc, m_scale).
_ROUTE_OCC = dict(_OBS_SPEC.get("route_occupancy") or {})
ROUTE_OCCUPANCY = bool(_ROUTE_OCC.get("enabled", False))
#   observation.observer_effect {"enabled" (default false), "sigma_u", "sigma_mode": "fixed" | "prior",
#   "sigma_prior_scale", "eta_prior_scale"}: BBS observer x route random effect + first-year effect on real
#   counts (bbsBayes2). See observer_log_offset. Read at CALL time from this dict, so tests can patch it.
_OBSERVER_SPEC = dict(_OBS_SPEC.get("observer_effect") or {})


def _hat_basis(years, knots):
    """(time, n_knots) linear-hat interpolation weights over the knot years, constant beyond the end knots."""
    y = np.clip(np.asarray(years, float), knots[0], knots[-1]); k = np.asarray(knots, float)
    B = np.zeros((len(y), len(k)))
    j = np.clip(np.searchsorted(k, y, side="right") - 1, 0, len(k) - 2)
    f = (y - k[j]) / (k[j + 1] - k[j])
    B[np.arange(len(y)), j] = 1.0 - f
    B[np.arange(len(y)), j + 1] += f
    return B


def observer_effect_spec(spec=None):
    """Validated ``population_model.observation.observer_effect`` (defaults: OFF, fixed sigma)."""
    s = dict(_OBSERVER_SPEC if spec is None else spec)
    out = {
        "enabled": bool(s.get("enabled", False)),
        "sigma_u": float(s.get("sigma_u", 0.0)),
        "sigma_mode": str(s.get("sigma_mode", "fixed")),
        "sigma_prior_scale": float(s.get("sigma_prior_scale", 1.0)),
        "eta_prior_scale": float(s.get("eta_prior_scale", 1.0)),
    }
    if out["sigma_mode"] not in {"fixed", "prior"}:
        raise ValueError(f"observer_effect.sigma_mode must be fixed or prior, got {out['sigma_mode']!r}")
    if out["sigma_u"] < 0 or out["sigma_prior_scale"] <= 0 or out["eta_prior_scale"] <= 0:
        raise ValueError(f"observer_effect scales must be positive: {out}")
    return out


def observer_log_offset(data, spec):
    """Per-observation log multiplier ``eta * first_year + u[obsroute]``; exactly 0 for pseudo-zeros.

    The observer submodel of Sauer & Link (2011) / bbsBayes2, as the age model needs it: one global
    first-year coefficient ``eta`` and one effect per observer x ROUTE (bbsBayes2's ``obs_route``;
    Mexico has no observer id -> one effect per Mexico route). Ids: data["obs_obsroute_idx"] (-1 =
    pseudo-zero), data["obs_first_year"] (0/1), static size data["n_obsroute"] (data_loading).

        u = sigma_u * eps,  eps ~ ZeroSumNormal(1)      (non-centred, as bbsBayes2's sdobs * obs_raw
                                                         with sum_to_zero_vector obs_raw)

    * ZERO-SUM rather than a -sigma^2/2 lognormal correction. The capacity level is anchored on a
      MEDIAN in route counts (docs/PRIORS.md#capacity-level). Zero-sum makes the geometric mean of
      the observer-route multipliers exactly 1 and, the effects being symmetric, the median ~1, so
      density * pop_scalar keeps meaning "the count of a typical observer-route". A -sigma^2/2 offset
      preserves the ARITHMETIC mean instead and moves the median observer-route down by
      exp(-sigma^2/2) (-34% at sigma 0.9). Zero-sum also removes the common-shift direction of u that
      would otherwise trade against the capacity level.
    * sigma FIXED by default. At a JOINT mode (AutoDelta MAP, then float64 L-BFGS, age_refine_map) a
      hierarchical scale is degenerate: centred u ~ N(0, sigma) drives sigma -> 0; non-centred
      rewards inflating sigma (for fixed u the eps penalty u^2 / (2 sigma^2) falls as sigma grows)
      until sigma's prior stops it -- observation.route_effects' free obs_route_sd went to 7.5 in
      run_41 for exactly this reason (map_run59a pinned it). sigma_u is estimated beforehand with the
      effects integrated out (research/age_model/exp/obsroute_sigma.py). sigma_mode "prior" samples
      sigma ~ HalfNormal(sigma_prior_scale): for HMC ONLY, never for a mode-finding fit.
    * eta is an ordinary fixed effect (bbsBayes2: eta ~ std_normal), so the joint-mode problem does
      not arise; ``density`` then refers to an experienced observer. pinned_sites may pin
      observer_first_year_eta / observer_route_sigma like any other site.
    * sigma_u == 0 in fixed mode creates no eps site at all.
    """
    for key in ("obs_obsroute_idx", "obs_first_year"):
        if data.get(key) is None:
            raise ValueError(f"observation.observer_effect needs data[{key!r}]: ingest a BBS npz with "
                             "observer ids, or build obs_observer_ids.npz "
                             "(research/age_model/exp/build_observer_ids.py)")
    idx = data["obs_obsroute_idx"]
    real = idx >= 0
    fy = jnp.where(real, data["obs_first_year"], 0)
    if "observer_first_year_eta" in PINNED:
        eta = numpyro.deterministic("observer_first_year_eta", jnp.asarray(PINNED["observer_first_year_eta"]))
    else:
        eta = numpyro.sample("observer_first_year_eta", dist.Normal(0.0, spec["eta_prior_scale"]))
    offset = eta * fy
    if spec["sigma_mode"] == "prior":
        if "observer_route_sigma" in PINNED:
            sigma = numpyro.deterministic("observer_route_sigma", jnp.asarray(PINNED["observer_route_sigma"]))
        else:
            sigma = numpyro.sample("observer_route_sigma", dist.HalfNormal(spec["sigma_prior_scale"]))
    else:
        sigma = spec["sigma_u"]
    if spec["sigma_mode"] == "prior" or sigma > 0:
        n = data.get("n_obsroute")            # a plain int recorded at load time: it sets a shape
        if n is None:
            n = int(np.asarray(idx).max()) + 1
        eps = numpyro.sample("observer_route_eps", dist.ZeroSumNormal(1.0, event_shape=(int(n),)))
        offset = offset + jnp.where(real, sigma * eps[jnp.maximum(idx, 0)], 0.0)
    return offset


def route_occupancy_parts(mu, m):
    """(gate, occupied-route mean, gate logits) for observation.route_occupancy; finite in value and gradient as
    mu -> 0. The logits are exact (gate is within 1e-11 of 1 in empty cells, where 1 - gate loses its digits)."""
    x = jnp.maximum(mu, 1e-12) / m
    occ = -jnp.expm1(-x)                                   # 1 - pi, accurate for small x
    return 1.0 - occ, m * x / occ, -x - jnp.log(occ)       # mu / (1 - pi) -> m as mu -> 0
_YEAR_FX = dict(_POP_SPEC.get("year_effects", {}))
YEAR_EFFECTS = bool(_YEAR_FX.get("enabled", False))
#   habitat_change            {"shrink": "learned", "eta_a", "eta_b"}: Z_eff(t) = Z_mean + eta*(Z(t) - Z_mean),
#                             eta ~ Beta(a, b) learned (1 = raw covariates, 0 = static habitat); applied
#                             to local and path features alike. Default off.
_HABCHG = dict(_POP_SPEC.get("habitat_change", {}))
HABITAT_SHRINK = _HABCHG.get("shrink") == "learned"
_SUBCELL = dict(_POP_SPEC.get("subcell_strata", {}))
SUBCELL = bool(_SUBCELL.get("enabled", False))
SUBCELL_SURVIVAL_AFFECTS_ALLOCATION = bool(
    _SUBCELL.get("survival_affects_allocation", True))
#                             | "capacity_fitness" (K * lambda0^tau, tau >= 0 learned with prior
#                             HalfNormal(settlement.tau_scale, default 2); tau = 0 is capacity)
#                             | "capacity_r0" (K * R0^tau, R0 = Fmax*Sj/(1-Sa), tau learned) | "r0" (R0)
if SETTLE_WEIGHT not in {"capacity", "fitness", "uniform", "capacity_fitness", "capacity_r0", "r0", "lampot", "capacity_dd", "r0pow"}:
    raise ValueError("settlement.weight must be capacity, fitness, uniform, capacity_fitness, "
                     f"capacity_r0 or r0, got {SETTLE_WEIGHT!r}")
#   dispersal_departure       {"form": "shared" | "age", "adult_offset_loc", "adult_offset_scale",
#                              "crowding_arm": bool, "crowding_scale", "crowding_sharpness"}
#                             "age" adds a logit offset to the ADULT departure probability
#                             (breeding dispersal) on top of the shared density-dependent curve,
#                             so adults can be site-faithful without making juveniles so.
#                             crowding_arm adds + beta_hi * softplus(kappa (N/K - 1)) / kappa,
#                             beta_hi >= 0: departure pulses from cells ABOVE capacity, while the
#                             existing free-sign slope stays the low-density arm. beta_hi = 0 is
#                             exactly the one-slope curve. kappa (sharpness) is fixed.
_DEPART = dict(_POP_SPEC.get("dispersal_departure", {}))
_DEPART_FORM = _DEPART.get("form", "shared")
#                             | "veit" (Veit & Lewis 1996 eq. 18: p = min(N/K, 1) for both ages, no
#                             parameters; the logit intercept/slope sites are then unused)
if _DEPART_FORM not in {"shared", "age", "veit"}:
    raise ValueError(f"dispersal_departure.form must be shared, age or veit, got {_DEPART_FORM!r}")
VEIT_DEPARTURE = _DEPART_FORM == "veit"
#   reproduction              {"form": "standard" | "veit", "yearling_breeding": bool}. standard: Beverton-
#                             Holt on fecundity with K the no-dispersal equilibrium; yearling_breeding lets
#                             yearlings breed (House Finch; the default lets only adults breed, i.e. first
#                             breeding at ~2 y). veit: Veit & Lewis 1996 pair formation + nest-site limitation
#                             (K = site capacity, equilibrium emergent; yearlings breed).
#   covariate_drift           {"form": "intercept", "fields": [...], "n_basis", "budget", "window_start"}: a
#                             weak, smooth, time-varying shift of each listed rate's linear predictor
#                             (fields from adult_survival, fecundity, capacity, juvenile_survival). P0 of
#                             the E057 proxy-drift ladder; REPLACES k_trend when capacity is listed.
_DRIFT = dict(_POP_SPEC.get("covariate_drift", {}))
DRIFT_ON = bool(_DRIFT.get("form"))
if DRIFT_ON and _DRIFT["form"] not in ("intercept", "covariate"):
    raise NotImplementedError(f"covariate_drift.form {_DRIFT['form']!r}: 'intercept' (P0) or 'covariate' (P2)")
DRIFT_FIELDS = ("adult_survival", "fecundity", "capacity", "juvenile_survival")
# "fields" entries may be lists: a list is a TIED group sharing one set of weights (e.g. both survivals).
_DRIFT_GROUPS = tuple(tuple(g) if isinstance(g, (list, tuple)) else (g,)
                      for g in (_DRIFT.get("fields", DRIFT_FIELDS) if DRIFT_ON else ()))
_DRIFT_ON_FIELDS = tuple(f for g in _DRIFT_GROUPS for f in g)
if not set(_DRIFT_ON_FIELDS) <= set(DRIFT_FIELDS):
    raise ValueError(f"covariate_drift.fields must be a subset of {DRIFT_FIELDS}")
#   numerics                  {"fft_pad", "fft_floor_ulps", "smooth_allocation"}: zero-pad the dispersal FFT
#                             (legacy pads 1e-9, a pseudo-zero immigration) and drop convolution output
#                             below the FFT's resolution (float32 phantom floor, E054c). Absent = legacy.
_NUMERICS = dict(_POP_SPEC.get("numerics", {}))
if _NUMERICS:
    import src.model.age_forward as _af
    _af.FFT_PAD_VALUE = float(_NUMERICS.get("fft_pad", 1e-9))
    _af.FFT_FLOOR_ULPS = (None if _NUMERICS.get("fft_floor_ulps") is None
                          else float(_NUMERICS["fft_floor_ulps"]))
    _af.FFT_FLOOR_SMOOTH = bool(_NUMERICS.get("fft_floor_smooth", False))
    _af.FFT_FLOOR_FLOAT32_ONLY = bool(_NUMERICS.get("fft_floor_float32_only", False))
    _af.SMOOTH_ALLOC = (None if _NUMERICS.get("smooth_allocation") is None
                        else float(_NUMERICS["smooth_allocation"]))
import src.model.age_forward as _af_allee                    # allee_prior.aggregation_k (always set: no stale value)


# population_model.learned_kernel (nucal 2026-11-12, DIAGNOSTIC joint ladder; default off). Requires region_kernels. Kernel
# masters are interpolated (bilinear in a x log b) from a table of V&L cell-integrated masters (nucal/lk_table.py); juvenile
# pieces = master x the 12 wedge x band memberships (regk_build.wedges), each piece land-normalised by its own recomputed edge
# correction; every piece keeps its stored journey survival Q (Z_disp of the base input). Modes (log-multipliers s ~ N(0, sd)):
#   fixed: base (a, b) | shared: one s on all four b | region: s_W on juvW & adW, s_E on juvE & adE (juv:adult ratio fixed)
#   four: one s per kernel | four_shapes: four + log-multipliers on the juvenile and adult shapes (shared by region).
_LK = dict(_POP_SPEC.get("learned_kernel") or {})
_LKT = None
if _LK.get("enabled"):
    with np.load(_LK["table"]) as _z:
        _LKT = {k: _z[k] for k in _z.files}
    if 'logtable' in _LKT:   # patch_logtab 12-16: log-domain exact table (no float32 underflow cliffs; ledger 1043/1044)
        _LKT['_logtab'] = jnp.asarray(_LKT['logtable'].astype(np.float64))
    else:
        _LKT['_logtab'] = jnp.asarray(np.log(np.maximum(_LKT['table'].astype(np.float64), 1e-300)))


# refitfix 2 (12-02): zero-distance piece + finer radial bins (default off)
PATH_FINE = _os_sk.environ.get('HOUFIN_PATH_FINE', '0') == '1'
JUV_WHOLE_RENORM = _os_sk.environ.get('HOUFIN_JUV_WHOLE_RENORM', '0') == '1'   # patch_juvwhole 12-14: juvenile pieces use the whole kernel's land share
PATH_FINE_EDGES = tuple(float(v) for v in _os_sk.environ.get('HOUFIN_PATH_FINE_EDGES', '1.5,2.5').split(','))


# persistent adult site fidelity (patch_adult_res, 12-03; default off): resident / mobile adult classes
ADULT_RES = _os_sk.environ.get('HOUFIN_ADULT_RES', '0') == '1'
PSI_ANNUAL = _os_sk.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1'   # B1 (12-08): one yearly settling probability psi
ADULT_RES_BETA = (3.0, 12.0) if PSI_ANNUAL else (14.0, 6.0)
# patch_natk (12-04; default off): native-range juvenile and adult kernels = introduced x exp(delta)
NATK = _os_sk.environ.get('HOUFIN_NATK', '0') == '1'
NATK_SD = (float(_os_sk.environ.get('HOUFIN_NATK_SD_COMMON', '0.2')), float(_os_sk.environ.get('HOUFIN_NATK_SD_AGE', '0.1')))
# patch_natkshape1215 (default off): native shape a_n = a + NATK_SHAPE_SD z_k, z_k ~ N(0, 1) per age (port of the 12-05 option)
NATK_SHAPE = _os_sk.environ.get('HOUFIN_NATK_SHAPE', '0') == '1'
NATK_SHAPE_SD = float(_os_sk.environ.get('HOUFIN_NATK_SHAPE_SD', '0.1'))
# patch_popleave 12-04 (default off): adult leaving IG priors on the whole-population leaving (1 - psi) L_mobile; see the sites
LEAVE_REAL = _os_sk.environ.get('HOUFIN_LEAVE_REAL', '0') == '1'   # A1 exact (12-08): leaving priors on realized leaving after settlement
LEAVE_RATIO = _os_sk.environ.get('HOUFIN_LEAVE_RATIO', '0') == '1'   # patch_lratio 12-10: native leaving prior on the native / introduced ratio
LEAVE_RATIO_MU = float(_os_sk.environ.get('HOUFIN_LEAVE_RATIO_MED', '0.67')); LEAVE_RATIO_SD = float(_os_sk.environ.get('HOUFIN_LEAVE_RATIO_SD', '0.25'))
if LEAVE_RATIO and not LEAVE_REAL:
    raise ValueError('HOUFIN_LEAVE_RATIO needs HOUFIN_LEAVE_REAL=1')
SPINUP_RES_CARRY = _os_sk.environ.get('HOUFIN_SPINUP_RES_CARRY', '0') == '1'   # patch_rescarry 12-14 (Z7): 1902 starts with the spin-up's resident share
DISP_ORDER = _os_sk.environ.get('HOUFIN_DISP_ORDER', '0') == '1'   # patch_dorder 12-10: realized juvenile / adult displacement prior
DISP_ORDER_R0 = float(_os_sk.environ.get('HOUFIN_DISP_ORDER_R0', '3.0')); DISP_ORDER_SD = float(_os_sk.environ.get('HOUFIN_DISP_ORDER_SD', '0.35'))
if DISP_ORDER and not LEAVE_REAL:
    raise ValueError('HOUFIN_DISP_ORDER needs HOUFIN_LEAVE_REAL=1')
_A1X = {}
POP_LEAVE_PRIOR = _os_sk.environ.get('HOUFIN_POP_LEAVE_PRIOR', '0') == '1'
if POP_LEAVE_PRIOR and not ADULT_RES:
    raise ValueError('HOUFIN_POP_LEAVE_PRIOR needs HOUFIN_ADULT_RES=1 (it re-bases the adult prior on the mobile share)')


def fine_memberships(m, ring_edges=PATH_FINE_EDGES, n_dir=4):
    """(12, Ly, Lx) direction-major memberships (index d * nb + b) -> (1 + n_dir * (len(ring_edges) + 1 + nb - 1), Ly, Lx):
    piece 0 = the own cell's whole mass; per direction the first band split into rings by centre distance (cells), then the
    other bands unchanged. Exact re-partition: the sum over pieces is unchanged at every offset."""
    m = np.asarray(m, np.float64); K, Ly, Lx = m.shape; nb = K // n_dir
    assert nb * n_dir == K, K
    iy, ix = np.arange(Ly), np.arange(Lx)
    dy = np.where(iy < Ly // 2, iy, iy - Ly)[:, None]; dx = np.where(ix < Lx // 2, ix, ix - Lx)[None, :]
    r = np.sqrt(dy ** 2 + dx ** 2); own = (dy == 0) & (dx == 0)
    e = [0.0] + list(ring_edges) + [np.inf]
    out = [np.where(own, m.sum(0), 0.0)]
    for d in range(n_dir):
        b1 = np.where(own, 0.0, m[d * nb])
        for j in range(len(e) - 1):
            out.append(np.where((r > e[j]) & (r <= e[j + 1]), b1, 0.0))
        for b in range(1, nb):
            out.append(np.where(own, 0.0, m[d * nb + b]))
    out = np.stack(out)
    assert np.allclose(out.sum(0), m.sum(0), rtol=0, atol=1e-12)
    return out


def fine_parent(n_coarse=12, ring_edges=PATH_FINE_EDGES, n_dir=4):
    """Coarse parent piece of every fine piece (-1 for the zero piece), in fine_memberships' order."""
    nb = n_coarse // n_dir; nr = len(ring_edges) + 1
    par = [-1]
    for d in range(n_dir):
        par += [d * nb] * nr + [d * nb + b for b in range(1, nb)]
    return np.asarray(par)


def fine_edges(e_coarse, own_coarse, parent, eps=1e-6):
    """Juvenile edge corrections of the fine pieces such that the fine partition delivers EXACTLY the coarse pieces'
    arrivals (a re-partition for survival bookkeeping, not a change of where birds land): each ring / band piece uses its
    coarse parent's land normalisation; the zero piece (a point at the origin, mass own_0 = sum_c own_c) uses
    edge_0 = own_0 / sum_c (own_c / (edge_c + eps)) - eps, so that D own_0 / (edge_0 + eps) = sum_c D own_c / (edge_c + eps)
    with the forward's / natal_lik's regulariser eps = 1e-6 (edge_0 in (0, 1]; 1 off land).
    e_coarse (12, Ny, Nx) (1 off land), own_coarse (12,) the coarse pieces' mass at offset 0."""
    z = jnp.sum(own_coarse) / jnp.sum(own_coarse[:, None, None] / (e_coarse + eps), axis=0) - eps
    return jnp.concatenate([z[None], e_coarse[jnp.asarray(parent[1:])]], 0)


if _LKT is not None and PATH_FINE:
    _LKT['memb_orig'] = _LKT['memb']
    _LKT['memb'] = fine_memberships(_LKT['memb'])
    FINE_PARENT = fine_parent(_LKT['memb_orig'].shape[0])

if _LKT is not None:   # patch_ajexact 12-06: the adult journey's exact piece memberships (read only under HOUFIN_AJ_MEMB_EXACT=1)
    import src.model.age_forward as _af_aj
    _m_aj = np.asarray(_LKT['memb'], np.float64); _s_aj = _m_aj.sum(0, keepdims=True)
    _af_aj.EXACT_MEMB = np.where(_s_aj > 0, _m_aj / np.where(_s_aj > 0, _s_aj, 1.0), 1.0 / _m_aj.shape[0])


def _lk_master(a, logb):
    """Bicubic Catmull-Rom interpolation of the LOG master over (a, log b) (error ~1e-4 relative per offset; linear was ~1e-1
    in the far tail), renormalised to unit mass."""
    ag, bg = jnp.asarray(_LKT['a_grid']), jnp.asarray(_LKT['logb_grid'])
    ltab = _LKT['_logtab']
    if _LK.get('log_floor') is not None:
        # HMC tractability 2026-11-16 (default off): the float32 table underflows to 0 in the far tail (52% of entries; smallest
        # positive 1e-45), stored as log 1e-300 = -690.8. Cubic weights (min ~ -.06) on a -690 neighbour overshoot finite tail
        # cells by tens of nats: at adult mean 100 km, a = 1.14 puts 99.6% of the master beyond 1,500 km. Flooring the log table
        # at log_floor (e.g. -103.6 = log 1e-45, the float32 limit) bounds the overshoot; the added mass is < 3e4 x 1e-45.
        ltab = jnp.maximum(ltab, float(_LK['log_floor']))
    def w4(t):
        return jnp.stack([.5 * (-t + 2 * t ** 2 - t ** 3), .5 * (2 - 5 * t ** 2 + 3 * t ** 3), .5 * (t + 4 * t ** 2 - 3 * t ** 3), .5 * (-t ** 2 + t ** 3)])
    ia = jnp.clip(jnp.searchsorted(ag, a) - 1, 0, ag.size - 2); ib = jnp.clip(jnp.searchsorted(bg, logb) - 1, 0, bg.size - 2)
    fa = jnp.clip((a - ag[ia]) / (ag[ia + 1] - ag[ia]), 0.0, 1.0); fb = jnp.clip((logb - bg[ib]) / (bg[ib + 1] - bg[ib]), 0.0, 1.0)
    wa, wb = w4(fa), w4(fb)
    if str(_LK.get('a_interp', 'catmull_uniform')) == 'hermite_nonuniform':
        # HMC tractability 2026-11-16 (default off): the uniform Catmull-Rom weights in a ignore the NON-uniform a grid, so the
        # a-slope jumps at every node where the neighbouring spacings differ (.468: 2551 vs 1691; .95: 351 vs 614). Cubic Hermite
        # with finite-difference tangents on the true spacing, m_i = (y_{i+1} - y_{i-1}) / (a_{i+1} - a_{i-1}), is C1 in a and
        # identical at the nodes. Edge ghosts a_{-1} = a_0 - h_0, a_N = a_{N-1} + h_{N-2} (y clipped as before) keep the old edge
        # tangents; on a uniform grid this reduces exactly to Catmull-Rom. log b (uniform grid) is unchanged.
        _ge = jnp.concatenate([ag[:1] - (ag[1] - ag[0]), ag, ag[-1:] + (ag[-1] - ag[-2])])
        xm1, xa0, xa1, xa2 = _ge[ia], _ge[ia + 1], _ge[ia + 2], _ge[ia + 3]
        _h = xa1 - xa0; r0 = _h / (xa1 - xm1); r1 = _h / (xa2 - xa0); t = fa
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t; h01 = -2 * t ** 3 + 3 * t ** 2; h11 = t ** 3 - t ** 2
        wa = jnp.stack([-h10 * r0, h00 - h11 * r1, h01 + h10 * r0, h11 * r1])
    lm = 0.0
    for i in range(4):
        ii = jnp.clip(ia - 1 + i, 0, ag.size - 1)
        for j in range(4):
            jj = jnp.clip(ib - 1 + j, 0, bg.size - 1)
            lm = lm + wa[i] * wb[j] * ltab[ii, jj]
    m = jnp.exp(lm - jnp.max(lm))
    return m / jnp.sum(m)


def _learned_kernels_continental(data, prior_scale=1.0):
    """family='continental' (learnk 11-12): base = dict(juv=[a, b], ad=[a, b]) (V&L-faithful area density exp(-(r/b)^a)/r).
    mode fixed | L1 (log-multipliers on the juvenile and adult scale b) | L2 (L1 + log-multipliers on the juvenile and adult
    shape a). Priors: log-scale multipliers N(0, log_scale_sd), log-shape multipliers N(0, log_shape_sd). Juvenile pieces =
    master x the 12 stored wedge x band memberships, each with its own recomputed edge correction; every piece keeps the stored
    journey survival Q of the base input (verified against full rebuilds at J110 / J330 scales, learnk record)."""
    base = _LK["base"]; mode = _LK.get("mode", "L1"); sd = float(_LK.get("log_scale_sd", 2.0)) * prior_scale
    z = jnp.zeros(())
    s = {'juv': z, 'ad': z}; ta = {'juv': z, 'ad': z}
    if 'fixed_log_scale' in _LK:      # verification: fixed multipliers (no sample sites)
        s = {k: jnp.asarray(float(v)) for k, v in _LK['fixed_log_scale'].items()}
    if mode == 'L2':   # shapes (sensitivity rungs only): TruncatedNormal(base a, shape_sd) kept inside the table's a range
        ssd = float(_LK.get("shape_sd", 0.1))
        _ag = _LKT['a_grid']
        # shapefat 2026-11-15 (default off; per age, unlisted ages keep the whitened Normal below):
        #   shape_fixed = {k: a}: shape pinned at a (no sample site);
        #   shape_prior = {k: {lo, hi, mode, kappa}}: bounded Beta prior on a, built as mean_prior: q ~ Beta(1 + mpos (kappa - 2),
        #   1 + (1 - mpos)(kappa - 2)), mpos = (mode - lo)/(hi - lo), a = lo + (hi - lo) q (same table-range clip as the Normal).
        _sfix = dict(_LK.get("shape_fixed") or {}); _spr = dict(_LK.get("shape_prior") or {})
        for k in ('juv', 'ad'):
            if k in _sfix:
                _a = jnp.clip(jnp.asarray(float(_sfix[k])), float(_ag[0]) + 1e-3, float(_ag[-1]) - 1e-3)
            elif k in _spr:
                _sp = _spr[k]; _lo, _hi, _kap = float(_sp['lo']), float(_sp['hi']), float(_sp['kappa'])
                _mp = (float(_sp['mode']) - _lo) / (_hi - _lo)
                _qs = numpyro.sample(f"lk_shape_q_{k}", dist.Beta(1.0 + _mp * (_kap - 2.0), 1.0 + (1.0 - _mp) * (_kap - 2.0)))
                _a = jnp.clip(_lo + (_hi - _lo) * _qs, float(_ag[0]) + 1e-3, float(_ag[-1]) - 1e-3)
            else:
                # whitened Normal site (MapCoordinates whitens Normals; TruncatedNormal has no variance): a = base + sd z,
                # clipped to the table's a range (juvenile lower edge = -2.1 sd)
                _z = numpyro.sample(f"lk_shape_z_{k}", dist.Normal(0.0, 1.0))
                _a = jnp.clip(float(base[k][0]) + ssd * _z, float(_ag[0]) + 1e-3, float(_ag[-1]) - 1e-3)
            numpyro.deterministic(f"lk_shape_{k}", _a)
            ta[k] = jnp.log(_a / float(base[k][0]))
    if mode in ('L1', 'L2'):
        # bounded mean-distance priors: q ~ Beta with mode at the base mean's position in [lo, hi], concentration kappa;
        # dbar = lo + (hi - lo) q; b = dbar Gamma(1/a) / Gamma(2/a) (2-D V&L area density exp(-(r/b)^a)/r: the radial
        # distance density is exp(-(r/b)^a), mean b Gamma(2/a)/Gamma(1/a)). The Beta site's logit Jacobian is added by the fit.
        from jax.scipy.special import gammaln as _gl
        bp = _LK.get("mean_prior", dict(juv=dict(lo=50.0, hi=400.0, kappa=8.0), ad=dict(lo=30.0, hi=200.0, kappa=8.0)))
        dbar = {}
        for k in ('juv', 'ad'):
            a0 = float(base[k][0]); b0 = float(base[k][1])
            import math as _m; m0 = b0 * _m.exp(_m.lgamma(2.0 / a0) - _m.lgamma(1.0 / a0))           # base mean (J200 200.4 km; adult 98.3 km)
            lo, hi, kap = float(bp[k]['lo']), float(bp[k]['hi']), float(bp[k]['kappa'])
            mpos = (m0 - lo) / (hi - lo); al = 1.0 + mpos * (kap - 2.0); be = 1.0 + (1.0 - mpos) * (kap - 2.0)
            q = numpyro.sample(f"lk_q_{k}", dist.Beta(al, be))
            dbar[k] = lo + (hi - lo) * q
            a_k = a0 * jnp.exp(ta[k])
            b_k = dbar[k] * jnp.exp(_gl(1.0 / a_k) - _gl(2.0 / a_k))
            s[k] = jnp.log(b_k / b0)
            numpyro.deterministic(f"lk_mean_km_{k}", dbar[k])
        rsd = float(_LK.get("ratio_sd", 0.2))
        if rsd > 0:   # natal > breeding dispersal (Greenwood & Harvey 1982; Paradis et al. 1998): soft one-sided penalty
            lr = jnp.log(dbar['juv'] / dbar['ad'])
            numpyro.factor("lk_ratio_prior", -0.5 * (jnp.minimum(lr, 0.0) / rsd) ** 2)
    s_n = None
    if NATK:   # patch_natk: native mean distance = introduced x exp(d_common + d_age), shapes shared
        if mode not in ('L1', 'L2') or (_LK.get("short_mix") or {}).get("enabled"):
            raise NotImplementedError("patch_natk needs learned_kernel mode L1/L2 and no short_mix")
        from jax.scipy.special import gammaln as _gln
        _dcm = numpyro.sample("natk_dlog_common", dist.Normal(0.0, NATK_SD[0]))
        _dag = {k: numpyro.sample(f"natk_dlog_{k}", dist.Normal(0.0, NATK_SD[1])) for k in ('juv', 'ad')}
        s_n = {}; a_n = {}
        for k in ('juv', 'ad'):
            _dn = numpyro.deterministic(f"natk_mean_km_{k}", dbar[k] * jnp.exp(_dcm + _dag[k]))
            _an = float(base[k][0]) * jnp.exp(ta[k])
            if NATK_SHAPE:   # patch_natkshape1215: native shape deviation, kept inside the table's a range
                _agn = _LKT['a_grid']
                _an = numpyro.deterministic(f"natk_shape_{k}", jnp.clip(_an + NATK_SHAPE_SD * numpyro.sample(f"natk_shape_z_{k}", dist.Normal(0.0, 1.0)),
                                                                       float(_agn[0]) + 1e-3, float(_agn[-1]) - 1e-3))
            a_n[k] = _an
            s_n[k] = jnp.log(_dn * jnp.exp(_gln(1.0 / _an) - _gln(2.0 / _an)) / float(base[k][1]))
        if rsd > 0:
            numpyro.factor("natk_ratio_prior", -0.5 * (jnp.minimum(_dag['juv'] - _dag['ad'] + jnp.log(dbar['juv'] / dbar['ad']), 0.0) / rsd) ** 2)
    memb = jnp.asarray(_LKT['memb']); land_f = jnp.fft.fft2(jnp.asarray(_LKT['land_pad'], jnp.float64))
    Ny, Nx = data['land_mask'].shape; landm = jnp.asarray(data['land_mask']) > 0.5
    def edges(k):
        kn = k / jnp.sum(k, axis=(-2, -1), keepdims=True)
        e = jnp.real(jnp.fft.ifft2(land_f * jnp.conj(jnp.fft.fft2(kn))))[..., :Ny, :Nx]
        return jnp.where(landm, jnp.maximum(e, 1e-12), 1.0)
    ms = {}
    for k in ('juv', 'ad'):
        a = float(base[k][0]) * jnp.exp(ta[k]); logb = jnp.log(float(base[k][1])) + s[k]
        numpyro.deterministic(f"lk_b_{k}", jnp.exp(logb)); numpyro.deterministic(f"lk_a_{k}", a)
        ms[k] = _lk_master(a, logb)
    ms_n = None if s_n is None else {k: _lk_master(a_n[k], jnp.log(float(base[k][1])) + s_n[k]) for k in ('juv', 'ad')}   # patch_natkshape1215: a_n = shared shape unless NATK_SHAPE
    numpyro.deterministic("lk_logb_juv", jnp.log(float(base['juv'][1])) + s['juv'])
    _GMR = dict(_POP_SPEC.get("leaver_gm_ratio") or {})
    if _GMR.get("enabled"):   # code_nleave 11-20: juvenile / adult geometric-mean LEAVER distance (own cell excluded), weak prior
        _Ly, _Lx = ms['juv'].shape[-2:]
        _iy = jnp.arange(_Ly); _ix = jnp.arange(_Lx)
        _dy = jnp.minimum(_iy, _Ly - _iy)[:, None]; _dx = jnp.minimum(_ix, _Lx - _ix)[None, :]
        _dkm = float(_GMR.get("cell_km", 54.0)) * jnp.sqrt((_dy ** 2 + _dx ** 2).astype(jnp.float64))
        _off = _dkm > 0
        _logd = jnp.where(_off, jnp.log(jnp.where(_off, _dkm, 1.0)), 0.0)
        _gm = {}
        for _k in ('juv', 'ad'):
            _m = jnp.where(_off, ms[_k], 0.0)
            _gm[_k] = numpyro.deterministic(f"lk_gm_leaver_km_{_k}", jnp.exp(jnp.sum(_m * _logd) / jnp.maximum(jnp.sum(_m), 1e-300)))
        _lr = jnp.log(_gm['juv'] / _gm['ad'])
        numpyro.factor("leaver_gm_ratio_prior", -0.5 * ((_lr - float(_GMR.get("mean", 0.6931471805599453))) / float(_GMR.get("sd", 0.7))) ** 2)
        if ms_n is not None:   # patch_natk: the same age-ratio prior within the native range
            _gmn = {}
            for _k in ('juv', 'ad'):
                _m = jnp.where(_off, ms_n[_k], 0.0)
                _gmn[_k] = numpyro.deterministic(f"natk_gm_leaver_km_{_k}", jnp.exp(jnp.sum(_m * _logd) / jnp.maximum(jnp.sum(_m), 1e-300)))
            numpyro.factor("natk_leaver_gm_ratio_prior", -0.5 * ((jnp.log(_gmn['juv'] / _gmn['ad']) - float(_GMR.get("mean", 0.6931471805599453))) / float(_GMR.get("sd", 0.7))) ** 2)
    _sm = dict(_LK.get("short_mix") or {})   # patch_short1125
    if _sm.get("enabled"):
        _Ly, _Lx = ms['juv'].shape[-2:]
        _short = np.zeros((_Ly, _Lx))
        for _dy, _dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            _short[_dy % _Ly, _dx % _Lx] = 1.0 / 8.0
        _pl = (numpyro.deterministic("lk_short_logit_juv", jnp.asarray(PINNED["lk_short_logit_juv"])) if "lk_short_logit_juv" in PINNED
               else numpyro.sample("lk_short_logit_juv", dist.Normal(float(_sm.get("loc", -1.0)), float(_sm.get("sd", 1.5)) * prior_scale)))
        _pi = numpyro.deterministic("lk_short_pi_juv", jax.nn.sigmoid(_pl))
        ms['juv'] = (1.0 - _pi) * ms['juv'] + _pi * jnp.asarray(_short, ms['juv'].dtype)
    jr = memb.astype(jnp.float64) * ms['juv'][None]
    if PATH_FINE:   # refitfix 2: fine pieces keep the coarse pieces' land normalisation (same arrivals as the 12 pieces)
        _jr12 = jnp.asarray(_LKT['memb_orig'], jnp.float64) * ms['juv'][None]
        je = fine_edges(edges(_jr12), _jr12[:, 0, 0], FINE_PARENT)
    else:
        je = edges(jr)
    if JUV_WHOLE_RENORM:   # patch_juvwhole: one land share per origin, that of the whole juvenile kernel (as adults)
        je = jnp.broadcast_to(edges(ms['juv'][None])[0][None], je.shape)
    ade = edges(ms['ad'][None])[0]
    numpyro.deterministic("lk_juv_real", jr); numpyro.deterministic("lk_juv_edge", je)
    numpyro.deterministic("lk_ad_real", ms['ad'][None]); numpyro.deterministic("lk_ad_edge", ade[None])
    # learnk 20:20: keep the learned kernels' FFTs in complex128 (a complex64 cast makes the objective a noisy function of
    # the kernel parameters, ~O(.1) nats, and L-BFGS stalled after 1-3 iterations)
    _zd_key = jnp.log(float(base['juv'][1])) + s['juv']
    if str(_LK.get('zdisp_key', 'b')) == 'mean':   # 11-15 fix: key Z_disp on mean distance at the base shape
        if mode not in ('L1', 'L2'):
            raise ValueError("zdisp_key 'mean' needs learned_kernel mode L1/L2 (bounded mean)")
        from jax.scipy.special import gammaln as _gl2
        _a0j = float(base['juv'][0])
        _zd_key = jnp.log(dbar['juv']) + _gl2(1.0 / _a0j) - _gl2(2.0 / _a0j)
    numpyro.deterministic('lk_zdisp_key', _zd_key)
    cdt = jnp.complex128; edt = jnp.float64; adt = jnp.float64
    _out = dict(juv=jnp.fft.fft2(jr).astype(cdt), juve=je.astype(edt),
                ad=jnp.fft.fft2(ms['ad']).astype(cdt), ade=ade.astype(adt),
                juv_logb=_zd_key, juv_real=jr, ad_pieces_real=memb.astype(jnp.float64) * ms['ad'][None],
                own_juv=ms['juv'][0, 0], own_ad=ms['ad'][0, 0])   # code_prior 11-18: own-cell share of each unit-mass master
    if ms_n is not None:   # patch_natk: the native set, built exactly as the introduced one
        jr_n = memb.astype(jnp.float64) * ms_n['juv'][None]
        if PATH_FINE:
            _jr12n = jnp.asarray(_LKT['memb_orig'], jnp.float64) * ms_n['juv'][None]
            je_n = fine_edges(edges(_jr12n), _jr12n[:, 0, 0], FINE_PARENT)
        else:
            je_n = edges(jr_n)
        if JUV_WHOLE_RENORM:   # patch_juvwhole: native set likewise
            je_n = jnp.broadcast_to(edges(ms_n['juv'][None])[0][None], je_n.shape)
        ade_n = edges(ms_n['ad'][None])[0]
        numpyro.deterministic("lk_juv_real_n", jr_n); numpyro.deterministic("lk_juv_edge_n", je_n)
        numpyro.deterministic("lk_ad_real_n", ms_n['ad'][None]); numpyro.deterministic("lk_ad_edge_n", ade_n[None])
        numpyro.deterministic("natk_own_juv", ms_n['juv'][0, 0]); numpyro.deterministic("natk_own_ad", ms_n['ad'][0, 0])
        _out.update(juv_n=jnp.fft.fft2(jr_n).astype(cdt), juve_n=je_n.astype(edt), ad_n=jnp.fft.fft2(ms_n['ad']).astype(cdt),
                    ade_n=ade_n.astype(adt), juv_real_n=jr_n, ad_pieces_real_n=memb.astype(jnp.float64) * ms_n['ad'][None],
                    own_juv_n=ms_n['juv'][0, 0], own_ad_n=ms_n['ad'][0, 0])
    return _out


def _lk_pathop(data, lkc, sfx=''):
    """11-16 zdisp_mode 'pathkernel': path kernels of the learned juvenile and adult pieces (see age_fields.path_op)."""
    from src.model.build_path_features import resize_kernel_stack
    _sp = data.get('dispersal_spec') or {}
    S = int(_sp.get('path_integration_steps', 20)) if isinstance(_sp, dict) else 20
    rows, cols = jnp.asarray(data['land_rows']), jnp.asarray(data['land_cols'])
    Ny, Nx = data['land_mask'].shape
    out = {}
    for tag, st in (('j', lkc['juv_real']), ('a', lkc['ad_pieces_real'])):
        st = jnp.asarray(st, jnp.float64); Ly, Lx = st.shape[-2:]
        P = sum(resize_kernel_stack(st, s) for s in np.linspace(1.0 / S, 1.0, S)) / S          # (K, Ly, Lx)
        fP = jnp.fft.fft2(P).astype(jnp.complex128)
        lp = jnp.zeros((Ly, Lx), jnp.float64).at[:Ny, :Nx].set(jnp.asarray(data['land_mask'], jnp.float64) > 0.5)
        D = jnp.real(jnp.fft.ifft2(jnp.fft.fft2(lp)[None] * fP))[:, rows, cols].T                # (N_land, K)
        share = D / jnp.maximum(jnp.sum(P, axis=(1, 2)), 1e-300)[None, :]
        out[tag] = (fP, D, share)
        numpyro.deterministic(f"pathop_min_share_{tag}{sfx}", jnp.min(share))
    res = dict(j=out['j'], a=out['a'], rows=rows, cols=cols, Ly=int(Ly), Lx=int(Lx), floor=1e-4)
    if _PCPK.get("enabled"):   # patch_pcpk1125: juvenile path kernel split into consecutive path segments
        st = jnp.asarray(lkc['juv_real'], jnp.float64); Ly, Lx = st.shape[-2:]
        nseg = int(_PCPK.get("n_seg", 4)); chunks = np.array_split(np.linspace(1.0 / S, 1.0, S), nseg)
        lp = jnp.zeros((Ly, Lx), jnp.float64).at[:Ny, :Nx].set(jnp.asarray(data['land_mask'], jnp.float64) > 0.5)
        for i, ch in enumerate(chunks):
            Pi = sum(resize_kernel_stack(st, s) for s in ch) / len(ch)
            fPi = jnp.fft.fft2(Pi).astype(jnp.complex128)
            Di = jnp.real(jnp.fft.ifft2(jnp.fft.fft2(lp)[None] * fPi))[:, rows, cols].T
            res[f'jseg{i}'] = (fPi, Di, Di / jnp.maximum(jnp.sum(Pi, axis=(1, 2)), 1e-300)[None, :])
        iy, ix = np.arange(Ly), np.arange(Lx)
        dy = np.where(iy < Ly // 2, iy, iy - Ly)[:, None]; dx = np.where(ix < Lx // 2, ix, ix - Lx)[None, :]
        dkm = jnp.asarray(54.0 * np.sqrt(dy ** 2 + dx ** 2))
        Lk = jnp.sum(st * dkm[None], axis=(1, 2)) / jnp.maximum(jnp.sum(st, axis=(1, 2)), 1e-300)
        res['jseg_n'] = nseg; res['seg_len'] = Lk / float(_PCPK.get("length_km", 100.0))
        numpyro.deterministic("pcpk_piece_km", Lk)
    return res


def _lk_zdisp(data, logb):
    """learnk: (Z_disp argument, Z_disp_ref) interpolated piecewise-linearly in log b_J between the zdisp_nodes."""
    x = jnp.asarray(np.asarray(data['lk_Zd_logb'], np.float64)); n = int(x.shape[0])
    if n == 3 and _LK.get("zdisp_interp", "quadratic") == "quadratic":
        # learnk 20:00: Lagrange quadratic in log b through the three nodes -- smooth (the piecewise-linear form has a kink
        # AT the J200 node where every fit starts, which stalled L-BFGS after 1-3 iterations); exact at the nodes
        xs = [x[i] for i in range(3)]
        w = jnp.stack([jnp.prod(jnp.stack([(logb - xs[j]) / (xs[i] - xs[j]) for j in range(3) if j != i])) for i in range(3)])
    else:
        k = jnp.clip(jnp.searchsorted(x, logb) - 1, 0, n - 2)
        t = (logb - x[k]) / (x[k + 1] - x[k])
        w = (1.0 - t) * jax.nn.one_hot(k, n, dtype=jnp.float64) + t * jax.nn.one_hot(k + 1, n, dtype=jnp.float64)
    numpyro.deterministic("lk_zdisp_w", w)
    Zs, refs = [], []
    for i in range(n):
        v = data[f'lk_Zd{i}']
        if isinstance(v, str):
            Zs.append(data['Z_disp_gathered']); refs.append(data.get('Z_disp_ref'))
        else:
            Zs.append(v); refs.append(data.get(f'lk_Zd{i}_ref'))
    ref = None if refs[0] is None else sum(w[i].astype(refs[i].dtype) * refs[i] for i in range(n))
    return ('interp', tuple(Zs), w), ref


def _learned_kernels(data, prior_scale=1.0):
    base = _LK["base"]; mode = _LK.get("mode", "four"); sd = float(_LK.get("log_scale_sd", 2.0)) * prior_scale
    names = ('juvW', 'juvE', 'adW', 'adE')
    z = jnp.zeros(())
    if mode == 'fixed':
        s = {k: z for k in names}
    elif mode == 'shared':
        g = numpyro.sample("lk_log_scale", dist.Normal(0.0, sd)); s = {k: g for k in names}
    elif mode == 'region':
        gW = numpyro.sample("lk_log_scale_W", dist.Normal(0.0, sd)); gE = numpyro.sample("lk_log_scale_E", dist.Normal(0.0, sd))
        s = dict(juvW=gW, adW=gW, juvE=gE, adE=gE)
    else:
        s = {k: numpyro.sample(f"lk_log_scale_{k}", dist.Normal(0.0, sd)) for k in names}
    ta = {'juv': z, 'ad': z}
    if mode == 'four_shapes':
        ssd = float(_LK.get("log_shape_sd", 0.5)) * prior_scale
        ta = {'juv': numpyro.sample("lk_log_shape_juv", dist.Normal(0.0, ssd)), 'ad': numpyro.sample("lk_log_shape_ad", dist.Normal(0.0, ssd))}
    memb = jnp.asarray(_LKT['memb']); land_f = jnp.fft.fft2(jnp.asarray(_LKT['land_pad'], jnp.float64))
    Ny, Nx = data['land_mask'].shape; landm = jnp.asarray(data['land_mask']) > 0.5
    def edges(k):            # edge_correction_from_fft on the normalised kernel(s), (P, Ny, Nx)
        kn = k / jnp.sum(k, axis=(-2, -1), keepdims=True)
        e = jnp.real(jnp.fft.ifft2(land_f * jnp.conj(jnp.fft.fft2(kn))))[..., :Ny, :Nx]
        return jnp.where(landm, jnp.maximum(e, 1e-12), 1.0)
    out_p, out_e, ad_k = [], [], {}
    for k in names:
        grp = 'juv' if k.startswith('juv') else 'ad'
        a = float(base[k][0]) * jnp.exp(ta[grp]); logb = jnp.log(float(base[k][1])) + s[k]
        numpyro.deterministic(f"lk_b_{k}", jnp.exp(logb)); numpyro.deterministic(f"lk_a_{k}", a)
        m = _lk_master(a, logb)
        if grp == 'juv':
            pcs = memb.astype(jnp.float64) * m[None]; out_p.append(pcs); out_e.append(edges(pcs))
        else:
            ad_k[k] = (m, edges(m[None])[0])
    jr = jnp.concatenate(out_p); je = jnp.concatenate(out_e)
    numpyro.deterministic("lk_juv_real", jr); numpyro.deterministic("lk_juv_edge", je)
    numpyro.deterministic("lk_ad_real", jnp.stack([ad_k['adW'][0], ad_k['adE'][0]]))
    numpyro.deterministic("lk_ad_edge", jnp.stack([ad_k['adW'][1], ad_k['adE'][1]]))
    cdt = data['juvenile_fft_kernel_stack'].dtype; edt = data['juvenile_edge_correction_stack'].dtype
    adt = data['adult_edge_correction'].dtype
    return dict(juv=jnp.fft.fft2(jr).astype(cdt), juve=je.astype(edt),
                ad=jnp.fft.fft2(ad_k['adW'][0]).astype(data['adult_fft_kernel'].dtype), ade=ad_k['adW'][1].astype(adt),
                adE=jnp.fft.fft2(ad_k['adE'][0]).astype(data['adult_fft_kernel'].dtype), adeE=ad_k['adE'][1].astype(adt))
_af_allee.ALLEE_AGG_K = ALLEE_AGG_K
_af_allee.ALLEE_PER_CAPITA = bool(_ALLEE_PRIOR.get("per_capita", False))   # FINAL ROUND: bird-weighted mated fraction
#   occupancy                 {"enabled": bool, "birds_per_route_count": float}: E063 occupancy closure --
#                             each cell carries psi = P(>= 1 bird) across realisations; departure, disease and
#                             reproduction act on the occupied-conditional density m = N / psi; arrivals
#                             establish by Poisson chance. birds_per_route_count: birds in a 27-km cell per
#                             unit of expected route count (default 58 = 729/25 km2 sampled / detection .5).
#   readout                   {"split": bool, "ref_window": [y0, y1], "rank": int}: SPLIT readout -- the cell's
#                             long-run DESK level z-bar and its within-cell deviation z(t) - z-bar get separate
#                             manifold weights and amplitudes (DESK E059e/E012: one amplitude makes the temporal
#                             coefficients the spatial ones). rank: leading DESK features used (data_loading).
_READOUT = dict(_POP_SPEC.get("readout", {}))
SPLIT_READOUT = bool(_READOUT.get("split", False))
#   st_correction             {"enabled", "scale", "time": "linear"|"cosine", "n_time", "window_start"}: E067 smooth
#                             spatiotemporal habitat correction h(cell,t) = sum_b S_b(cell) w_b(t), shared by all four
#                             fields, carried into path habitat through the path operator; held before window_start.
_ST = dict(_POP_SPEC.get("st_correction", {}))
ST_CORRECTION = bool(_ST.get("enabled", False))
#   process_noise             {"enabled", "sigma", "n_freq", "window_start", "window_end", "detrend_degree",
#                             "active_years"}: E070 process error on
#                             abundance, N <- N * exp(eps_t), eps_t = sum_b S_b u_{b,t}, S a land-centred cosine basis
#                             scaled to unit land-RMS (data_loading), u iid N(0, sigma^2) per year inside the window
#                             (zero outside, and in held-out forecast years). sigma is PINNED (point estimates collapse or
#                             explode a learned noise scale); sampled non-centred as u = sigma * u_raw.
#   native_departure          {"enabled", "beta_a", "beta_b"} (E077): departure probability x (1 - r w(x)), w = the
#                             native core/margin map scaled to [0, 1], r ~ Beta(a, b). Western House Finches are largely
#                             sedentary; the continental kernel (Veit & Lewis) comes from the eastern invasion, whose
#                             population became partly migratory. r = 0 is the current model.
#   settlement_attraction     {"enabled", "a_scale" (.25), "eps" (.1), "adults" (true)}: conspecific attraction in
#                             settlement -- dispersers settle among the destinations their kernel reaches in proportion
#                             to kernel x (eps + N/K)^a (pre-dispersal N/K, capped at 1), mass-preserving per origin and
#                             kernel; journey survival unchanged. a ~ HalfNormal(a_scale), pinnable; a = 0 = current.
#   directional_choice        {"enabled", "kappa_scale" (.3)}: departing juveniles split across the 4 direction kernels
#                             of each band by softmax(kappa A) (mass-preserving per band; age_forward.
#                             directional_choice_weights), A = the juvenile-survival habitat logit AHEAD of the origin
#                             = the opposite direction's path feature: gamma_j Z_disp.beta_sj (+ gamma_a Z_disp.beta_s
#                             under juvenile_survival.form ratio). kappa ~ HalfNormal(kappa_scale) per logit unit,
#                             pinnable; kappa = 0 = current. Journey survival stays coupled.
#   path_compounding          {"enabled", "n_seg" (4), "reference" ("endpoint" | "mean"), "lambda_scale" (.25),
#                             "length_km" (100), "cell_km" (54)}: compounding path survival (DISPERSAL_EXPRESSIVENESS_PLAN
#                             design note): log Q += lambda sum_seg (L_k / (n_seg l)) min(0, log Qc(H_seg) - ref), Qc the
#                             current coupled survival, ref = the better END segment (interior segments costed) or the
#                             path mean (all segments). lambda ~ HalfNormal(lambda_scale), pinnable; 0 = current.
#   nest_likelihood           {"enabled", "path", "year_range", "max_precision", "broods": {"form": "pinned" | "lognormal",
#                             "values": [East, Plains, West], "log_sd"}, "cycle_days", "covariates", "mean_scale",
#                             "surv_scale", "dsr_logit_loc", "dsr_logit_scale", "log_conc_loc", "log_conc_scale",
#                             "floor_sharpness"}: a joint NestWatch nest-record block (FECUNDITY_CONSTRAINT_SCOPING_2026-10-31
#                             sec. 5). Mean fledged per attempt m = 2 F_real(cell, year) / B_region * exp(X delta_m), F_real the
#                             REALISED per-breeder fecundity of the forward simulation (density-dependent, Allee, at the
#                             simulated N), B = attempts per female per season (pinned per region from the literature, or
#                             lognormal about it). Hurdle: daily nest survival s = sigmoid(a_s + X delta_s) by logistic
#                             exposure (s^e_pre, failures x (1 - s^d_last)); full-cycle success pi = s^cycle_days; successful
#                             nests fledge 1 + NB2(mu1, phi) with mu1 = softplus_k(m / pi - 1), so pi (1 + mu1) = m. Nuisance
#                             delta_m ~ N(0, mean_scale) (tight), delta_s ~ N(0, surv_scale). Off = the current model exactly.
_NEST = dict(_POP_SPEC.get("nest_likelihood", {}))
# patch_pars2 switches (default off)
NO_AGEPRIOR = _os_sk.environ.get('HOUFIN_NO_AGEPRIOR', '0') == '1'   # drop local_age_structure_regularizer
RH_ONE = _os_sk.environ.get('HOUFIN_RH_ONE', '0') == '1'             # one HYDE reporting slope (rh_q_report) for bbl + natal
NO_WSEV = _os_sk.environ.get('HOUFIN_NO_WSEV', '0') == '1'           # no regional disease-severity field (disease_w_sev = 0)
DROP_DEAD = _os_sk.environ.get('HOUFIN_DROP_DEAD', '0') == '1'       # unread coordinates leave the model
# nest_mean_delta columns whose covariate has no COUNT rows (m = 2F/B exp(X delta_m) enters only the count term):
# substrate_unknown, card (laplace_fit_diag verifies X[w_cnt > 0, col] == 0 on the loaded data and refuses otherwise)
_NEST_MEAN_DEAD = (tuple(i for i, c in enumerate(_NEST.get("covariates", [])) if c in ("substrate_unknown", "card"))
                   if DROP_DEAD else ())
NEST_LIKELIHOOD = bool(_NEST.get("enabled", False))
_COMP = dict(_POP_SPEC.get("path_compounding", {}))
_PCPK = dict(_POP_SPEC.get("path_compounding_pk") or {})   # patch_pcpk1125
PATH_COMPOUNDING = bool(_COMP.get("enabled", False))
if PATH_COMPOUNDING and _COMP.get("reference", "endpoint") not in ("endpoint", "mean"):
    raise ValueError("path_compounding.reference must be endpoint or mean")
_DIRCH = dict(_POP_SPEC.get("directional_choice", {}))
DIRECTIONAL_CHOICE = bool(_DIRCH.get("enabled", False))
_ATTR = dict(_POP_SPEC.get("settlement_attraction", {}))
_ADV = dict(_POP_SPEC.get("advection") or {})   # patch_adv1125
_HABK = dict(_POP_SPEC.get("habitat_kernel") or {})   # patch_habk1125
# patch_settle1125: settlement mortality of juvenile movers (see age_forward.settle_z_land / settle_survival_smooth)
_SMO = dict(_POP_SPEC.get("settle_mortality", {}))
SETTLE_MORT = bool(_SMO.get("enabled", False))
ATTRACTION = bool(_ATTR.get("enabled", False))
_NATDEP = dict(_POP_SPEC.get("native_departure", {}))
NATIVE_DEPARTURE = bool(_NATDEP.get("enabled", False))
_NATW = dict(_POP_SPEC.get("native_weight") or {})   # code_nleave 11-20 (user): range + taper departure weight
_NATW_CACHE = {}
def native_departure_weight_grid(ip_grid):
    """Native departure weight on the full grid (numpy). Default: initpop_latent / max (core 1, margin .5).
    native_weight.mode = range_taper: 1 where initpop_latent > 0 (core + margin = pre-1970 native range), linear taper to 0
    over taper_km beyond it."""
    ip = np.asarray(ip_grid, dtype=np.float64)
    mode = _NATW.get("mode")
    if mode is None:
        return ip / max(float(ip.max()), 1e-12)
    if mode != "range_taper":
        raise ValueError(f"native_weight.mode {mode!r}")
    key = (ip.shape, float(ip.sum()), float(_NATW["taper_km"]))
    if key not in _NATW_CACHE:
        from scipy.ndimage import distance_transform_edt
        nat = ip > 0
        d = distance_transform_edt(~nat) * float(_NATW.get("cell_km", 54.0))
        _NATW_CACHE[key] = np.clip(1.0 - d / float(_NATW["taper_km"]), 0.0, 1.0)
    return _NATW_CACHE[key]
_NLV = dict(_POP_SPEC.get("native_leave") or {})   # code_nleave 11-20
NATIVE_LEAVE = bool(_NLV.get("enabled", False))
# population_model.departure_census (code_dep 2026-11-12; read by age_forward): juvenile "sA" with s_j_free samples
# log(s_j) ~ HalfNormal(prior_sd) (s_j >= 1); its value reaches the forward as juvenile_departure_mult.
_DEPC = dict(_POP_SPEC.get("departure_census") or {})
DEPC_SJ_FREE = bool(_DEPC.get("s_j_free", False)) and _DEPC.get("juvenile") == "sA"
# population_model.departure_global (2026-11-07, default off; DIAGNOSTIC): ONE scale g ~ Beta(a, b) on the departure
# probability everywhere (both ages): departure x g x (1 - r w(x)) with native_departure. Anchor: BBL natal dispersal --
# central / eastern young leave a 54-km cell ~25-60% (raw; more with recovery bias) where Veit departure sends ~all out at K.
_DEPG = dict(_POP_SPEC.get("departure_global") or {})
DEPARTURE_GLOBAL = bool(_DEPG.get("enabled", False))
_PN = dict(_POP_SPEC.get("process_noise", {}))
PROCESS_NOISE = bool(_PN.get("enabled", False))
#   process_noise.target      "abundance" (default: N <- N e^eps) | "fecundity" (Fmax <- Fmax e^eps inside the forward
#                             simulation only: a transient deviation of the growth rate that compounds through
#                             reproduction; Fmax_flat, c and every lambda readout stay the skeleton's)
#                             | "low_density" (N <- N e^{eps h/(h + N/K)}, h = low_density_h, default .05: the nudge
#                             acts on colonising / front cells only -- an establishment correction)
#   process_noise.conserve    "none" (default) | "total" (continental bird count preserved by every nudge/reset) |
#                             "regional" (preserved within square blocks of conserve_block cells): the correction can
#                             MOVE birds but not create or remove them, so it cannot stand in for growth.
#   process_noise.skeleton_tau  (optional float): skeleton-consistency penalty. The forward simulation is also run
#                             WITHOUT the correction; every cell-year from the window start to the last fitted year
#                             adds -0.5 w (d / tau)^2, d = log(N_full + n0) - log(N_skeleton + n0), w = N_full / (N_full + n0),
#                             n0 = skeleton_n0 (default 1e-3 relative density): takeover is costed in the objective.
PN_TARGET = str(_PN.get("target", "abundance"))
if PN_TARGET not in {"abundance", "fecundity", "low_density"}:
    raise ValueError(f"process_noise.target must be abundance, fecundity or low_density, got {PN_TARGET!r}")
#   obs_region_effects        {"enabled", "sigma", "n_freq", "detrend_degree"}: year x region multipliers on EXPECTED
#                             COUNTS only (dynamics untouched): eff = sigma * u_t S^T, S land cosines, u iid N(0, 1)
#                             per year 1966 to the last fitted year (zero in held-out years); detrended per coefficient
#                             (default degree 1) so it carries transient regional count swings, not trends.
#   state_warp                {"enabled", "sigma_cells", "n_freq", "active_years"}: displacement reset -- in the listed
#                             years the state is moved by a smooth field d(x) = sigma_cells * (S u_y, S u_x), S land
#                             cosines (unit land-RMS), u ~ N(0, 1); total birds preserved (age_forward state_warp).
#   state_anchor              {"enabled", "year", "obs_years", "alpha_a", "alpha_b"}: observation-anchored reset -- at the
#                             end of `year` the state is blended toward the abundance the TRAINING counts of `obs_years`
#                             show (cell mean / pop_scalar; surveyed cells only), weight alpha ~ Beta(a, b).
_ANCHOR = dict(_POP_SPEC.get("state_anchor", {}))
STATE_ANCHOR = bool(_ANCHOR.get("enabled", False))
#   journey                   {"decouple": bool, "band_cost": bool, "offset_scale", "log_ratio_scale", "cost_scale"}:
#                             journey survival Q = sigmoid(alpha_j + a_off + gamma_j e^{g} H_path) * exp(-c_band). decouple
#                             frees a_off ~ N(0, offset_scale), g ~ N(0, log_ratio_scale) (0, 0 = Q tied to juvenile
#                             survival, the current model); band_cost adds c_band ~ HalfNormal(cost_scale) per radial band
#                             (journey mortality that grows with distance class; kernel k's band = k % n_bands).
_JOURNEY = dict(_POP_SPEC.get("journey", {}))
#                             distance_hazard (DISPERSAL_EXPRESSIVENESS_PLAN J1): ONE parameter h ~ HalfNormal(hazard_scale,
#                             default .05) per 100 km; band b's journey survival x exp(-h dbar_b / 100), dbar_b = band_mean_km
#                             (the kernel's mean distance within each radial band; required). h = 0 is the current model.
#                             water_hazard (J2): ONE parameter hw ~ HalfNormal(water_scale, default 1); kernel k's journey
#                             survival at destination p x exp(-hw W[p, k]), W = water share along the cohort's paths
#                             (mask-only, src/data/preprocess/journey_water_share.py; data['journey_water_W']).
#                             hw = 0 is the current model.
JOURNEY = bool(_JOURNEY.get("decouple", False) or _JOURNEY.get("band_cost", False)
               or _JOURNEY.get("distance_hazard", False) or _JOURNEY.get("water_hazard", False))
_WARP = dict(_POP_SPEC.get("state_warp", {}))
STATE_WARP = bool(_WARP.get("enabled", False))
_ORE = dict(_POP_SPEC.get("obs_region_effects", {}))
OBS_REGION_EFFECTS = bool(_ORE.get("enabled", False))
_OCC = dict(_POP_SPEC.get("occupancy", {}))
OCCUPANCY = bool(_OCC.get("enabled", False))
OCC_BIRDS_PER_COUNT = float(_OCC.get("birds_per_route_count", 58.0))
_REPRO = dict(_POP_SPEC.get("reproduction", {}))
VEIT_REPRO = _REPRO.get("form", "standard") == "veit"
YEARLING = bool(_REPRO.get("yearling_breeding", False)) or VEIT_REPRO
# population_model.adult_survival_dd (overnight 2026-11-07, default off): the density brake at K is SHARED between adult
# survival and fecundity. theta ~ Beta(theta_a, theta_b) is the survival share: c_s = theta * c_s1, where c_s1 is the
# survival brake that alone would give lambda = 1 at K; fecundity's brake c is re-solved for the rest. theta = 0 is the
# current model exactly. Sa_eff = Sa / (1 + c_s * crowding(N/K)) in the forward step (standard reproduction form only).
# population_model.spinup (2026-11-07, default off): run the model S years (fixed, not fitted) at its OWN early-1900s rates
# (every time-varying input held at its mean over the first habitat_years model years; no disease, no release) from the
# native seed, and start 1902 from that state -- the 1902 native range is then consistent with the fitted life cycle instead
# of being a seed map at local capacity (user: "lambda starts too low"; the seeded West shrank 22% in 1902-15).
_SPIN = dict(_POP_SPEC.get("spinup") or {})
# population_model.quasi_extinction (2026-11-10 overnight; default OFF): {"enabled": true, "c": <density units>} -- smooth
# end-of-year cutoff N -> N * N^2 / (N^2 + c^2) in the forward (and the spin-up); see age_forward.forward_sim_age_structured.
_QEXT = dict(_POP_SPEC.get("quasi_extinction") or {})
QUASI_EXT_C = float(_QEXT["c"]) if _QEXT.get("enabled") else None
# code_diag 2026-11-11 (F10 DIAGNOSTIC, default OFF): population_model.calendar_term {"enabled": true, "knots": [1902, 1933, 1964,
# 1994, 2025], "rw_sd": .5} -- ONE shared continental calendar multiplier on fecundity, Fmax(x,t) -> Fmax(x,t) exp(g(t)) on every
# cell (record R7b form). g piecewise linear between the knots (hat basis; flat outside), g(last knot) = 0 (modern level anchors
# alpha_f), random-walk prior on the increments g_k - g_{k+1} ~ N(0, rw_sd) (site calendar_increments); deterministic sites
# calendar_g (time,) and calendar_g_knots. Applied inside the habitat fields, so it reaches potential and realised growth and every
# readout that rebuilds the model from the overlay. An explicit clock (continent-wide unexplained change), not a covariate.
_CAL = dict(_POP_SPEC.get("calendar_term") or {})
CALENDAR = bool(_CAL.get("enabled", False))
CAL_KNOTS = [float(k) for k in _CAL.get("knots", [1902, 1933, 1964, 1994, 2025])]
if CALENDAR and (len(CAL_KNOTS) < 2 or any(b <= a for a, b in zip(CAL_KNOTS, CAL_KNOTS[1:]))):
    raise ValueError("calendar_term.knots must be >= 2 increasing years")
SPINUP = bool(_SPIN.get("enabled", False))
_DDS = dict(_POP_SPEC.get("adult_survival_dd") or {})
DD_SURVIVAL = bool(_DDS.get("enabled", False))
# population_model.growth_kernel (research prototype 2026-11-08, default OFF): the density-dependent local update (adult
# survival brake, Beverton-Holt fecundity, Allee, K) is replaced by learned s(Z, u), rho(Z, u) with a Z x density
# interaction (src/model/growth_kernel.py). It overrides adult_survival_dd (no c_s site) and drops the local age-structure
# regulariser (both describe the mechanistic rates). Dispersal (incl. its K), juvenile / journey survival, disease, the
# native seed and the observation model are unchanged.
_GK_SPEC = _gkm.spec_from_config(_POP_SPEC.get("growth_kernel"))
GROWTH_KERNEL = bool(_GK_SPEC["enabled"])
# population_model.lineage (2026-11-07, default off): the introduced (released) lineage is tracked as a sub-population that
# shares density dependence, dispersal, survival and disease with the native birds; its breeders' births are e^delta times the
# native per-breeder births, delta ~ Normal(loc, sd) -- ONE constant parameter (population structure, not geography; see
# age_forward.forward_sim_age_structured lineage_delta). Motivation: a pinned early native West breaks the post-1980 East when
# both must share one habitat -> rate map (SANDBOX_INVASION_SHAPE_2026-11 "LOCALISATION of the presence tension").
_LIN = dict(_POP_SPEC.get("lineage") or {})
LINEAGE = bool(_LIN.get("enabled", False))
DEPART_BY_AGE = _DEPART_FORM == "age"
CROWDING_ARM = bool(_DEPART.get("crowding_arm", False))
CROWDING_KAPPA = float(_DEPART.get("crowding_sharpness", 5.0))
if _HABITAT_CENTERING not in {"none", "occupied"}:
    raise ValueError(f"habitat_centering must be none or occupied, got {_HABITAT_CENTERING!r}")
if _MANIFOLD_FORM not in {"rank2", "exchangeable", "capacity_demography", "survival_breeding", "field_corr"}:
    raise ValueError(f"unsupported manifold_prior.form: {_MANIFOLD_FORM!r}")
if _K_LINK not in {"softplus", "exp"}:
    raise ValueError(f"capacity_level_prior.link must be softplus or exp, got {_K_LINK!r}")
# THE GAUGE. Every absolute-scale prior is declared in expected BBS ROUTE COUNTS in
# config and divided by this at exactly one boundary, so changing the gauge cannot
# change any prior's meaning. (n50 already followed this convention; the capacity
# level, the Hill threshold, initpop and the invasion pulse now do too.) The old
# name said "birds", which it never was -- a BBS count is a 50-stop roadside index.
_POP_SCALAR = float(_POP_SPEC.get("population_scale_route_counts_per_relative_unit",
                                  _POP_SPEC.get("population_scale_birds_per_relative_unit")))


def smooth_mu_floor(mu, floor=1e-3):
    """C-infinity floor for the NB2 concentration's mean dependence: (mu^4 + floor^4)^(1/4) (= floor at mu = 0, ~mu above
    ~3 floor). Replaces max(mu, floor) (2026-11-10, audit A5-1); shared with laplace_fit.row_ll so both stay identical."""
    return (mu ** 4 + floor ** 4) ** 0.25


def _softplus_loc_for_median(target_route_counts, pop_scalar):
    """Prior location for a softplus-linked quantity, calibrated on its MEDIAN in ROUTE COUNTS.

    softplus is monotone, so median(softplus(X)) == softplus(median(X)) exactly for any scale.
    The location is therefore closed-form -- softplus^-1(target / pop_scalar) -- with no
    quadrature and no dependence on alpha_k_scale.

    Median, not mean: the empirical anchor is the median occupied cell (see
    scripts/diagnostics/bbs_abundance_quantiles.py), and matching a mean instead required
    converting through a lognormal ratio that softplus only approximates -- which landed the
    realized median 8.6% above the measured value. Matching the median directly is exact.

    Stating the target in counts and solving for the raw location is what keeps the "declare
    beliefs in route counts" rule: softplus does not commute with scaling, so unlike exp it
    cannot absorb the gauge as a shift, and changing pop_scalar re-derives the location rather
    than silently changing what the prior asserts.
    """
    density = float(target_route_counts) / float(pop_scalar)
    if density <= 0:
        raise ValueError(f"target must be positive; got {target_route_counts}")
    return float(np.log(np.expm1(density)))


def counts_to_relative(route_counts):
    """Convert an expected-BBS-route-count quantity to model density units.

    The single boundary where the gauge is applied. See the _scale_comment in
    config/age_model_config.json: the likelihood is exactly invariant to the gauge,
    so any prior stated in relative units is silently gauge-dependent and will
    change meaning when the gauge changes. State priors in counts; convert here.
    """
    return route_counts / _POP_SCALAR


# alpha_k's prior location, solved so the level's MEDIAN matches the configured target in
# route counts. Closed form, evaluated at import, so it tracks pop_scalar automatically.
# Under the exp link the median of exp(alpha_k) is exp(loc), so loc = log(target density).
# Under the crowding form alpha_k is log(kappa0), capacity per unit of surplus growth, so
# the target is met at the reference R0: K = kappa0 * (R0_ref - 1) = target.
_TARGET_DENSITY = float(_CAPACITY_LEVEL["target_level_median_route_counts"]) / _POP_SCALAR
if _K_FORM == "crowding":
    _ALPHA_K_LOC = float(np.log(_TARGET_DENSITY / (float(_CROWDING["reference_R0"]) - 1.0)))
elif _K_LINK == "exp":
    _ALPHA_K_LOC = float(np.log(_TARGET_DENSITY))
else:
    _ALPHA_K_LOC = _softplus_loc_for_median(
        _CAPACITY_LEVEL["target_level_median_route_counts"], _POP_SCALAR)


def k_link(x, link=None):
    """Capacity link: K = link(alpha_k + gamma_k*H_k + trend), in density space."""
    return jnp.exp(x) if (link or _K_LINK) == "exp" else jnn.softplus(x)


def crowding_capacity(alpha_k, H, trend, Sa, Sj, Fmax, bound=None, softness=None):
    """Growth-derived capacity: K = kappa(x) * exp(trend) * (R0 - 1)_+.

    R0 = Fmax*Sa*Sj/(1 - Sa) is the cell's mate-unlimited net reproductive number --
    the same quantity reproduction_age_structured's Beverton-Holt term uses as c + 1.
    With this K that term's c/K reduces to 1/kappa: classic Beverton-Holt crowding,
    F_eff = Fmax / (1 + N/kappa), equilibrium N* = kappa * (R0 - 1). So a cell can only
    hold birds by being a source; absence comes from R0 <= 1 (a sink), never from an
    independent capacity field driven to zero (the run_18/19 'K switch': 40% of
    lambda-suitable cells Allee-dead).

    kappa(x) = exp(alpha_k + B*tanh(H/B)): the habitat field H (K's manifold column) can
    shift abundance by at most a factor e^B around what growth implies, and cannot create
    absence. B = 0 drops it (constant crowding). (x)_+ is smoothed at scale ``softness`` so
    the potential stays differentiable at R0 = 1.
    """
    bound = float(_CROWDING.get("modifier_bound", 0.0)) if bound is None else bound
    softness = float(_CROWDING.get("softness", 0.02)) if softness is None else softness
    R0 = Fmax * Sa * Sj / (1.0 - Sa + 1e-6)
    surplus = softness * jnn.softplus((R0 - 1.0) / softness)
    modifier = bound * jnp.tanh(H / bound) if bound > 0 else 0.0
    return jnp.exp(alpha_k + modifier + trend) * surplus


def validate_environment_kernel_contract(data):
    """Reject model inputs that would not represent the intended GP feature map."""
    from src.community_encoder.cube_contract import validate_model_feature_contract
    contract = data.get("z_kernel_contract")
    if not contract:
        raise ValueError("model inputs lack z_kernel_contract; rerun scripts/ingest_model_data.py")
    actual = int(data["Z_gathered"].shape[-1])
    return validate_model_feature_contract(contract, actual)


def age_structure_log_prior(rho_k, alpha=1.01, beta=1.01, effective_sites=100.0):
    """Resolution-invariant weak distributional prior for local age structure.

    ``mean(log p(rho))`` is the spatial/temporal integral for a uniformly chosen
    representative land cell-year. ``effective_sites`` is a fixed power-prior
    strength, not the number of raster cells, so changing grid resolution does
    not silently multiply the prior.
    """
    rho_safe = jnp.clip(rho_k, 1e-5, 1.0 - 1e-5)
    return float(effective_sites) * jnp.mean(
        dist.Beta(float(alpha), float(beta)).log_prob(rho_safe))


# DIAGNOSTIC copy (code_diag, 2026-11-11): path_compounding is allowed under readout.split. Each path segment is read
# exactly as the path feature H_sj_disp is under the split: level = (segment's ref-window mean) . beta, deviation =
# (segment(t) - its ref-window mean) . beta_w (data_loading builds Z_disp_seg_ref). Not combined with trend_routing.
if PATH_COMPOUNDING and (HABITAT_SHRINK or _JOURNEY.get("decouple", False) or TREND_ROUTING):
    raise NotImplementedError("path_compounding is tied to the coupled survival "
                              "(not habitat_change, journey.decouple or trend_routing)")
if PATH_COMPOUNDING and str(_COMP.get("terms", "coupled")) not in ("coupled", "juvenile"):
    raise ValueError("path_compounding.terms must be coupled or juvenile")
if DIRECTIONAL_CHOICE and (ATTRACTION or SPLIT_READOUT or HABITAT_SHRINK or ST_CORRECTION):
    raise NotImplementedError("directional_choice is wired for the plain readout without attraction / split / "
                              "habitat_change / st_correction")
if ATTRACTION and (SETTLE_BLOCK or OCCUPANCY):
    raise NotImplementedError("settlement_attraction is not combined with ideal-free settlement or occupancy")
if OCCUPANCY and (SETTLE_BLOCK or SUBCELL):
    raise NotImplementedError("occupancy is not wired into ideal-free settlement or subcell_strata")

if NEST_LIKELIHOOD and (VEIT_REPRO or SUBCELL):
    raise NotImplementedError("nest_likelihood reads F_actual of the standard reproduction form (not veit / subcell_strata)")
if NEST_LIKELIHOOD and str(dict(_NEST.get("broods") or {}).get("form", "pinned")) not in ("pinned", "lognormal"):
    raise ValueError("nest_likelihood.broods.form must be pinned or lognormal")


def nest_log_likelihood(F_i, B_i, X, delta_m, a_s, delta_s, log_conc, outcome, fledged, e_pre, d_last, w_exp, w_cnt,
                        cycle_days=32.0, sharpness=10.0):
    """Per-attempt nest log-likelihood terms (exposure, count) and (m, pi, mu1). Pure: tests call it directly.

    m = 2 F / B exp(X delta_m) fledged per attempt; log s = log_sigmoid(a_s + X delta_s) daily nest survival;
    exposure: w_exp [e_pre log s + 1[failed] log(1 - s^d_last)]; pi = s^cycle_days; count (successful nests with a
    fledged count): w_cnt log NB2(fledged - 1 | mu1, phi), mu1 = softplus(k (m/pi - 1)) / k.
    """
    m = 2.0 * F_i / B_i * jnp.exp(X @ delta_m)
    logs = jax.nn.log_sigmoid(a_s + X @ delta_s)
    failed = outcome == 0
    d_safe = jnp.where(failed & (w_exp > 0), d_last, 1.0)
    ll_exp = w_exp * (e_pre * logs + jnp.where(failed, jnp.log(-jnp.expm1(d_safe * logs)), 0.0))
    pi = jnp.exp(cycle_days * logs)
    mu1 = jax.nn.softplus(sharpness * (m / pi - 1.0)) / sharpness
    y1 = jnp.where(w_cnt > 0, fledged - 1, 0)
    ll_cnt = w_cnt * dist.NegativeBinomial2(mean=_sk_floor(mu1, 1e-12), concentration=jnp.exp(log_conc)).log_prob(y1)
    return ll_exp, ll_cnt, m, pi, mu1


def _nest_site(name, d):
    if name in PINNED:
        return numpyro.deterministic(name, jnp.asarray(PINNED[name]))
    return numpyro.sample(name, d)


# Paths whose growth algebra still assumes adult-only breeding (lambda0 from the 2x2 delayed-
# maturity matrix): refuse them rather than mix life cycles silently.
if YEARLING and (SETTLE_WEIGHT not in ("capacity", "uniform", "lampot", "capacity_dd", "r0pow") or SUBCELL or _K_FORM == "crowding"):
    raise NotImplementedError(
        "reproduction.yearling_breeding / form=veit is not wired into fitness/r0 settlement, "
        "subcell_strata or crowding capacity (they assume adult-only breeding)")


def equilibrium_age_quantities(Sa, Sj, Fmax, K, allee_gamma, dd_theta=None):
    """Return density brake, fecundity-at-K, growth rate, and juvenile fraction.

    K is the capacity of the BREEDER census (2026-11-10, audit A3-4: crowding and Allee act on the winter survivors that
    breed, see age_forward.reproduction_age_structured). Per breeder lambda = Sa + Sj*F_eff (yearling) or the delayed-
    breeding equivalent, so c is the same expression as under the earlier mixed census.

    Algebra matches :func:`reproduction_age_structured`: surviving adults
    reproduce, so the local projection matrix is ``[[Sa,Sj],[F*Sa,0]]``.
    """
    # Relative Allee: mate-finding depends on N/K, which is 1 at K.
    allee_at_K = allee_mated_fraction(allee_gamma * (1.0 if ALLEE_RELATIVE else K))   # default: 1 - exp(-x), as before
    if VEIT_REPRO:
        # pairs + nest sites: per-breeder births at B = K (K is site capacity, not N*)
        r = 2.0 * jnp.log(2.0) / allee_gamma * (K if ALLEE_RELATIVE else 1.0)
        P = K * K / (r + 2.0 * K + 1e-12)
        F_at_K = 2.0 * Fmax * P / (1.0 + 2.0 * P / jnp.maximum(K, 1e-12)) / jnp.maximum(K, 1e-12)
        c = _sk_pos((Fmax * Sj) / (1.0 - Sa + 1e-6) - 1.0)
        lam = Sa + Sj * F_at_K
        return c, F_at_K, lam, F_at_K / (1.0 + F_at_K)
    if YEARLING:
        # yearlings breed: lambda = Sa + Sj*F, replacement F = (1 - Sa)/Sj. (Under veit the
        # brake c is unused by the forward model; reported for the age-structure prior only.)
        if dd_theta is not None:   # adult_survival_dd, yearling form: survival alone would need Sa_K = 1 - Sj*Fmax
            _sak_min = jnp.clip(1.0 - Sj * Fmax, 0.05, 1.0)
            c_s = dd_theta * _sk_pos(Sa / _sak_min - 1.0)
            Sa = Sa / (1.0 + c_s)
        c = _sk_pos((Fmax * Sj) / (1.0 - Sa + 1e-6) - 1.0)
        F_at_K = Fmax / (1.0 + c) * allee_at_K
        lam = Sa + Sj * F_at_K
        rho = F_at_K / (1.0 + F_at_K)
        if dd_theta is not None:
            return c, F_at_K, lam, rho, c_s
        return c, F_at_K, lam, rho
    if dd_theta is not None:   # adult_survival_dd: survival takes share theta of the brake (see DD_SURVIVAL)
        c_s = dd_theta * _sk_pos(Sa * (1.0 + Fmax * Sj) - 1.0)
        Sa = Sa / (1.0 + c_s)                                   # survival AT K; fecundity's brake re-solved below
    c = jnp.maximum((Fmax * Sa * Sj) / (1.0 - Sa + 1e-6) - 1.0, 0.0)
    F_at_K = Fmax / (1.0 + c) * allee_at_K
    lam = (Sa + jnp.sqrt(Sa**2 + 4.0 * F_at_K * Sa * Sj)) / 2.0
    rho = (F_at_K * Sa) / (F_at_K * Sa + lam)
    if dd_theta is not None:
        return c, F_at_K, lam, rho, c_s
    return c, F_at_K, lam, rho


def _exchangeable_w_env(M_features, w_scale, prior_scale):
    """EXCHANGEABLE manifold prior: one coupling rho shared by all four fields.

        beta_j = w_scale_j * (sqrt(rho) * f + sqrt(1 - rho) * eps_j),  f, eps iid over features

    so Var(beta_j) = w_scale_j^2 and Corr(j, k) = rho for EVERY pair, exactly. The
    uncentered-Ruzicka GP contract holds unchanged: f and eps are iid across features.

    Why it replaced rank-2 for run_19: under rank-2 each field has its own communality and
    angle, so the fit could decouple ONE field -- the run_18 HMC descent took reproduction's
    communality from 0.76 to 0.27 and juvenile survival's to 0.43 while adult survival and
    capacity stayed coupled, which is what let lambda and K come apart (K turned into an
    absence switch). With a single rho, loosening one field's coupling loosens all of them.
    Loses: within-group vs cross-group structure (all pairs share rho) and trade-offs
    (rho > 0). Also drops the angle/rotation directions that made up part of the
    manifold block's negative curvature at the run_17/18 MAP.
    """
    _m = _MANIFOLD_PRIOR
    fixed = _m.get("fixed_coupling")
    if fixed is not None:
        # SINGLE HABITAT FIELD at fixed_coupling = 1: beta_j = w_scale_j * f, so every rate
        # reads the same field H = Z.f with its own positive sensitivity w_scale_j. No
        # private parts are sampled (they would carry zero weight).
        rho_c = numpyro.deterministic("manifold_coupling", jnp.asarray(float(fixed)))
    else:
        target = float(_m["coupling_target"])
        logit_target = math.log(target / (1.0 - target))
        rho_c = numpyro.deterministic("manifold_coupling", jnn.sigmoid(numpyro.sample(
            "manifold_coupling_logit",
            dist.Normal(logit_target, float(_m["coupling_logit_scale"]) * prior_scale))))
    with numpyro.plate("env_features", M_features, dim=-2):
        f_shared = numpyro.sample("manifold_factor", dist.Normal(0.0, 1.0))   # (M, 1)
        if fixed is None or float(fixed) < 1.0:
            with numpyro.plate("manifolds", 4, dim=-1):
                eps_idio = numpyro.sample("manifold_idio", dist.Normal(0.0, 1.0))  # (M, 4)
        else:
            eps_idio = jnp.zeros((M_features, 4))
    w_env = numpyro.deterministic(
        "w_env", w_scale[None, :] * (jnp.sqrt(rho_c) * f_shared + jnp.sqrt(1.0 - rho_c) * eps_idio))
    # The rank-2 reporting names, filled with their exchangeable equivalents (every field at
    # communality sqrt(rho) on one factor, angle 0), so diagnostics read unchanged.
    r = jnp.sqrt(rho_c) * jnp.ones(4)
    numpyro.deterministic("manifold_communality", r)
    L_load = numpyro.deterministic("manifold_loadings", jnp.stack([r, jnp.zeros(4)], axis=-1))
    return w_env, L_load @ L_load.T


def _capacity_demography_w_env(M_features, w_scale, prior_scale):
    """One shared demographic direction and a distinct capacity direction.

    Unlike exchangeable, only K can depart from the demographic direction.
    Unlike rank2, Fmax stays with survival. Existing fixed_coupling settings do
    not configure this form: its separate correlation must be explicit.
    """
    spec = _MANIFOLD_PRIOR
    fixed = spec.get("fixed_capacity_correlation")
    if fixed is not None:
        if not 0.0 <= float(fixed) <= 1.0:
            raise ValueError("fixed_capacity_correlation must be in [0, 1]")
        r = jnp.asarray(float(fixed))
    else:
        target = float(spec["capacity_correlation_target"])
        if not 0.0 < target < 1.0:
            raise ValueError("capacity_correlation_target must be in (0, 1)")
        scale = float(spec["capacity_correlation_logit_scale"])
        if scale <= 0.0:
            raise ValueError("capacity_correlation_logit_scale must be positive")
        r = jnn.sigmoid(numpyro.sample(
            "capacity_correlation_logit",
            dist.Normal(math.log(target / (1.0 - target)), scale * prior_scale)))
    r = numpyro.deterministic("capacity_demography_correlation", r)
    with numpyro.plate("env_features", M_features, dim=-2):
        shared = numpyro.sample("manifold_factor", dist.Normal(0.0, 1.0))
        # At r=1 the old single-field model is recovered with identical sites.
        # Do not leave an unused capacity factor in the optimizer vector.
        capacity = (numpyro.sample("capacity_factor", dist.Normal(0.0, 1.0))
                    if fixed is None or float(fixed) < 1.0 else jnp.zeros_like(shared))
    # survival_breeding (2026-11-08): same sites, but the second direction carries Fmax AND K (breeding season)
    # while Sa / Sj keep the first (survival). capacity_correlation_logit is then the survival-breeding correlation.
    _lf = survival_breeding_loadings if _MANIFOLD_FORM == "survival_breeding" else capacity_demography_loadings
    loadings = numpyro.deterministic("manifold_loadings", _lf(r))
    numpyro.deterministic("manifold_communality", jnp.ones(4))
    weights = numpyro.deterministic(
        "w_env", capacity_demography_coefficients(shared, capacity, w_scale, r, loadings_fn=_lf))
    return weights, loadings @ loadings.T


_FIELD_CORR = dict(_MANIFOLD_PRIOR.get("field_corr") or {})
_FEC_FREE = dict(_MANIFOLD_PRIOR.get("fec_free") or {})   # code_fdec1121 DIAGNOSTIC
# 11-14 (user): free_fields = "all" -> all four fields [Sa, Fmax, K, Sj] read s + d_j (d (M, 4)); H = Z.s is then the common
# (mean) score that no field equals exactly, and the floor prior acts on every field's correlation with H.
_FC_ALL = str(_FIELD_CORR.get("free_fields", "")) == "all"
_FC_NAMES = ("sa", "r", "k", "sj") if _FC_ALL else ("sa", "k")


def _field_corr_w_env(M_features, w_scale, prior_scale):
    """manifold_prior.form = field_corr (2026-11-13, user-approved). One common habitat score H = Z.s (s = manifold_factor,
    N(0, 1) per feature) drives juvenile survival and fecundity EXACTLY. Adult survival and K read their own coefficients
    b_j = s + d_j (d = field_corr_deviation (M, 2) = [d_Sa, d_K], N(0, deviation_sd) per feature), each at its own amplitude.
    The prior that couples them is NOT on the coefficients: it acts on the field-scale correlation of each predictor with H
    (build_model_2d, data['field_corr_Sigma']), which the factor norms cannot escape (the capacity_demography r could be
    met by shrinking the shared factor and inflating the private one: r .97 realised .73).
    Returns (w_env, coefficient-scale correlation matrix for reporting, (s, d))."""
    dev_sd = float(_FIELD_CORR.get("deviation_sd", 1.0))
    _CEN = bool(_FIELD_CORR.get("centred", False))   # patch_cen1127
    if _CEN and not (_FC_ALL and not _FIELD_CORR.get("k_on_demography", False) and not _FIELD_CORR.get("sa_on_h", False)):
        raise ValueError("field_corr.centred needs free_fields=all without k_on_demography / sa_on_h")
    with numpyro.plate("env_features", M_features, dim=-2):
        shared = numpyro.sample("manifold_factor", dist.Normal(0.0, 1.0))                     # (M, 1)
        with numpyro.plate("field_corr_fields", 4 if _FC_ALL else 2, dim=-1):
            _dsf = _FIELD_CORR.get("deviation_sd_fields")   # code_pws1122
            _dscale = (jnp.asarray([float(v) for v in _dsf]) if (_dsf is not None and _FC_ALL) else dev_sd)
            if _CEN:   # patch_cen1127: centred coordinates b = w (s + d) sampled directly
                coef = numpyro.sample("field_corr_coef", dist.Normal(w_scale[None, :] * shared, w_scale[None, :] * _dscale * prior_scale))
                dev = numpyro.deterministic("field_corr_deviation", coef / w_scale[None, :] - shared)
            else:
                dev = numpyro.sample("field_corr_deviation", dist.Normal(0.0, _dscale * prior_scale))  # (M, 2): Sa, K
    if _FC_ALL and _FIELD_CORR.get("k_on_demography", False):
        # 11-15 (diagnostic): K has no map of its own -- its deviation is the MEAN of the three demographic deviations
        # [Sa, Fmax, Sj], so a regional K anomaly must appear in the demographic rates too (the shared-K lever, but
        # keeping the demographic rates' freedom). The sampled K column is ignored (stays at its prior under MAP).
        dev = jnp.asarray(dev).at[:, 2].set((dev[:, 0] + dev[:, 1] + dev[:, 3]) / 3.0)
    if _FIELD_CORR.get("sa_on_h", False):
        # 11-14: K-only variant -- adult survival reads H exactly (as juvenile survival + fecundity); only K deviates.
        dev = dev * jnp.array([0.0, 1.0])[None, :]
    w_env = numpyro.deterministic("w_env", coef if _CEN else field_corr_coefficients(shared, dev, w_scale))   # patch_cen1127
    unit = w_env / w_scale[None, :]
    G = unit.T @ unit
    nrm = jnp.sqrt(jnp.diag(G))
    numpyro.deterministic("manifold_communality", jnp.ones(4))
    return w_env, G / (nrm[:, None] * nrm[None, :]), (shared[:, 0], dev)


def sample_priors(prior_scale=1.0, M_features=None, time=None,
                  N_sev_basis=None, N_lag_basis=None):
    """Sample every model parameter and return them in a dict.

    Covers the correlated 4-manifold habitat weights (adult survival, reproduction,
    capacity, juvenile survival, via a rank-2 angular prior with deliberately ordered
    correlations -- two tightly-coupled pairs, weaker coupling across them), the
    continental time trend on K, the structured
    mycoplasmal-conjunctivitis effect on K, dispersal/demography rate parameters,
    and the Allee term. ``prior_scale`` multiplies scale parameters for
    continuation fitting; ``M_features``, ``time``, and the two disease basis
    sizes set the dimensions.
    """
    priors = {}
    
    # --- 1. CORRELATED 4-MANIFOLD HABITAT WEIGHTS ---
    # [survival_adult, reproduction, capacity, survival_juv]
    # H_s = Z.beta_s drives Sa, H_sj = Z.beta_sj drives Sj and Q, H_r drives Fmax,
    # H_k drives K.
    # K previously reused beta_r outright -- an implicit correlation of exactly 1.0 --
    # so K's spatial pattern could differ from Fmax's only via the disease term. That
    # forced every real disagreement between "where reproduction is good" and "where
    # birds are abundant" to be spelled "disease", and the disease term duly
    # saturated. Giving K its own weights makes that disagreement a covariate
    # statement, still prior-coupled to the others.
    #
    # Two properties the construction must have, and does: the implied covariance is
    # positive-definite for ANY parameter values, so there is no Cholesky guard whose
    # clipping would corrupt gradients (LKJCholesky is not usable here -- its
    # concentration > 1 concentrates near the IDENTITY correlation, i.e. near zero
    # correlation, the opposite of the prior belief); and the factors are drawn IID
    # ACROSS FEATURES, which is what preserves the uncentered-Ružička GP contract. See
    # validate_environment_kernel_contract.
    _m = _MANIFOLD_PRIOR
    # RANK-2 ANGULAR solve. Column order is
    #     [survival_adult, reproduction, capacity, survival_juv]
    # -- survival_juv is APPENDED, not inserted at 1. Eight viz/analysis modules index w_env
    # positionally (w_env[:,1] == "reproduction", w_env[:,2] == "capacity"); inserting would have
    # relabelled both with no error raised anywhere.
    #
    # Two groups {survival_adult, survival_juv} and {reproduction, capacity} sit at +/- phi/2.
    # With r_j the communality and th_j the angle, Corr(j,k) = r_j*r_k*cos(th_j - th_k), so
    #   within a group (th_j == th_k):  Corr = r_j*r_k          -> r = sqrt(rho_within)
    #   across groups:                  Corr = r^2*cos(phi)     -> cos(phi) = rho_cross/rho_within
    # A single angle_scale then makes within-pair correlation LESS prior-uncertain than
    # cross-group automatically, because cos is flat at zero separation -- which is exactly the
    # requested structure ("tight within pair, weaker but informative across") from one knob.
    _rho_within = 0.5 * (float(_m["target_corr_survival_adult_juv"])
                         + float(_m["target_corr_repro_capacity"]))
    _rho_cross = float(_m["target_corr_cross_group"])
    _r_med = math.sqrt(_rho_within)
    _phi = math.acos(min(max(_rho_cross / _rho_within, -1.0), 1.0))
    _logit_r = math.log(_r_med / (1.0 - _r_med))
    _th_med = jnp.array([-_phi / 2, _phi / 2, _phi / 2, -_phi / 2])  # Sa, F, K, Sj

    if _MANIFOLD_FORM == "rank2":
        # Communality per field, logit-normal so r stays in (0,1) and no correlation can leave
        # [-1,1] and the idiosyncratic weight sqrt(1-r^2) stays real.
        r_load = numpyro.deterministic(
            "manifold_communality",
            jnn.sigmoid(numpyro.sample(
                "manifold_communality_raw",
                dist.Normal(_logit_r, float(_m["communality_logit_scale"]) * prior_scale)
                .expand([4]))),
        )
        th_load = numpyro.sample(
            "manifold_angle",
            dist.Normal(_th_med, float(_m["angle_scale"]) * prior_scale))
        # (4, 2) factor loadings. Emitted under the historical `manifold_loadings` name, now a
        # matrix rather than a vector -- map_diagnostics writes it to JSON as a flat list.
        L_load = numpyro.deterministic(
            "manifold_loadings",
            jnp.stack([r_load * jnp.cos(th_load), r_load * jnp.sin(th_load)], axis=-1))

    # GP AMPLITUDE, one per manifold, and now the SOLE amplitude: the per-rate slopes
    # are fixed at 1 (see the gamma block below), because w_scale and gamma multiplied
    # the same field and only their product entered the likelihood -- three exactly
    # flat ridge directions, harmless-ish under MAP but ruinous for HMC step-size
    # adaptation. Per-field locs/scales are calibrated to reproduce the amplitude prior
    # that the gamma*w_scale product used to imply, matched on the 5th/95th percentiles
    # (see the _amplitude_comment in config). They differ by field on purpose.
    #
    # softplus(Normal), NOT lognormal: lognormal's tails are ~2x heavier at the 99.9th
    # percentile here, and those tails are what destabilize this model under HMC.
    _AH = dict(_POP_SPEC.get("amplitude_hier") or {})   # patch_amp1125 (a)
    if _AH.get("enabled"):
        _ah_mu = numpyro.sample("amp_hier_mu", dist.Normal(0.0, float(_AH.get("mu_sd", 1.0)) * prior_scale))
        _ah_lt = numpyro.sample("amp_hier_log_tau", dist.Normal(0.0, float(_AH.get("log_tau_sd", 0.5)) * prior_scale))
        _ah_loc = jnp.asarray(_m["amplitude_loc"], dtype=float) + _ah_mu
        _ah_sc = jnp.asarray(_m["amplitude_scale"], dtype=float) * prior_scale * jnp.exp(_ah_lt)
    else:
        _ah_loc = jnp.asarray(_m["amplitude_loc"], dtype=float)
        _ah_sc = jnp.asarray(_m["amplitude_scale"], dtype=float) * prior_scale
    w_scale = numpyro.deterministic(
        "w_scale",
        jnn.softplus(numpyro.sample("w_scale_raw", dist.Normal(_ah_loc, _ah_sc))),
    )
    # Now truthful for ALL FOUR fields: every per-rate slope is fixed at 1 (gamma_j included --
    # see the gamma block), so this IS the amplitude of each latent field.
    numpyro.deterministic("environment_kernel_variance", w_scale ** 2)

    # dim=-2 so the feature plate takes the ROW axis and leaves the rightmost axis for the
    # manifolds; the factors come out (M, 2) and the idiosyncratic draws (M, 4).
    #
    # IID ACROSS FEATURES is the load-bearing property, unchanged from the rank-1 version: with
    # f1, f2 and eps all iid over features, beta_j[m] is iid over m with variance w_scale_j^2
    # exactly (r^2 + (1-r^2) = 1), so H_j = Z.beta_j is still a GP with kernel
    # w_scale_j^2 * Z(x).Z(x') and validate_environment_kernel_contract's isotropic-feature
    # requirement still holds. A full covariance over FEATURES would have broken it; adding a
    # second FACTOR does not.
    # The rightmost axis is plated too (factors / manifolds): numpyro warned "Missing a
    # plate statement for batch dimension -1" on every run when it was a bare .expand().
    # Same shapes, same log density.
    if _MANIFOLD_FORM == "rank2":
        with numpyro.plate("env_features", M_features, dim=-2):
            with numpyro.plate("manifold_factors", 2, dim=-1):
                f_shared = numpyro.sample("manifold_factor", dist.Normal(0.0, 1.0))
            with numpyro.plate("manifolds", 4, dim=-1):
                eps_idio = numpyro.sample("manifold_idio", dist.Normal(0.0, 1.0))
        w_env = numpyro.deterministic(
            "w_env",
            w_scale[None, :] * (f_shared @ L_load.T
                                + jnp.sqrt(1.0 - (L_load ** 2).sum(-1))[None, :] * eps_idio),
        )
        corr = L_load @ L_load.T
    elif _MANIFOLD_FORM in ("capacity_demography", "survival_breeding"):
        w_env, corr = _capacity_demography_w_env(M_features, w_scale, prior_scale)
        if _FEC_FREE.get("enabled"):   # code_fdec1121: fecundity's own level direction
            with numpyro.plate("env_features_ff", M_features, dim=-2):
                _ffd = numpyro.sample("fec_free_dev", dist.Normal(0.0, float(_FEC_FREE.get("deviation_sd", 1.0)) * prior_scale))
            w_env = numpyro.deterministic("w_env_fecfree", w_env.at[:, 1].add(w_scale[1] * _ffd[:, 0]))
    elif _MANIFOLD_FORM == "field_corr":
        w_env, corr, (_fc_s, _fc_d) = _field_corr_w_env(M_features, w_scale, prior_scale)
    else:
        w_env, corr = _exchangeable_w_env(M_features, w_scale, prior_scale)

    # Report the implied correlations (and a 4x4 Cholesky under the historical L_corr name) so
    # diagnostics can read what the fit concluded about how tightly the manifolds move together.
    corr = corr + jnp.diag(1.0 - jnp.diag(corr))
    # Reporting only. With fixed_coupling = 1 every pair correlates exactly 1, the matrix is
    # singular and the bare Cholesky is NaN -- harmless to the fit, but it is the first NaN
    # JAX_DEBUG_NANS reports, which hid run_22's real failure. A 1e-6 jitter is invisible
    # in the reported values.
    numpyro.deterministic("L_corr", jnp.linalg.cholesky(corr + 1e-6 * jnp.eye(4)))
    numpyro.deterministic("rho", corr[0, 1])  # survival-reproduction, the old `rho`
    numpyro.deterministic("env_corr_repro_capacity", corr[1, 2])
    numpyro.deterministic("env_corr_survival_capacity", corr[0, 2])
    # The new one: adult vs juvenile survival, the pair this rank-2 extension exists to couple.
    numpyro.deterministic("env_corr_survival_adult_juv", corr[0, 3])

    if SPLIT_READOUT and _READOUT.get("within_shared"):
        # readout.within_shared (agent_levers round 3, 2026-11-07): ONE temporal habitat direction for every field.
        # Level (z_ref . beta_j) keeps each field's own direction (capacity_demography: K may depart from the
        # demographic direction in SPACE); the within-cell deviation (z_t - z_ref) of EVERY field reads the shared
        # direction u (the demographic field's unit direction by default, or K's with within_shared = "capacity"),
        # at that field's own amplitude w_scale_j. No new sites. At fixed_capacity_correlation 1 (or exchangeable with
        # fixed_coupling 1) it reproduces the unsplit model exactly.
        _ref_col = 2 if str(_READOUT.get("within_shared")) == "capacity" else 0
        u_sh = w_env[:, _ref_col] / jnp.maximum(w_scale[_ref_col], 1e-12)
        if _MANIFOLD_FORM == "field_corr":
            # field_corr: column 0 is adult survival (s + d_Sa), no longer the demographic direction; "demographic" means
            # the common habitat score's direction s, "capacity" K's own direction s + d_K.
            u_sh = _fc_s + _fc_d[:, 2 if _FC_ALL else 1] if str(_READOUT.get("within_shared")) == "capacity" else _fc_s
        # patch_scr1125: readout.within_amp_fixed pins the change-over-time amplitudes (spatial relief without temporal relief)
        _waf = _READOUT.get("within_amp_fixed")
        _wsw = jnp.asarray([float(v) for v in _waf], dtype=float) if _waf is not None else w_scale
        if _waf is None and _READOUT.get("within_amp_free"):   # patch_amp1125 (b): change amplitudes as their own sites
            _wsw = jnn.softplus(numpyro.sample("w_scale_within_raw", dist.Normal(
                jnp.asarray(_m["amplitude_loc"], dtype=float), jnp.asarray(_m["amplitude_scale"], dtype=float) * prior_scale)))
        w_env_w = numpyro.deterministic("w_env_within", _wsw[None, :] * u_sh[:, None])
        numpyro.deterministic("w_scale_within", _wsw)
        priors['beta_s_w'], priors['beta_r_w'] = w_env_w[:, 0], w_env_w[:, 1]
        priors['beta_k_w'], priors['beta_sj_w'] = w_env_w[:, 2], w_env_w[:, 3]
    elif SPLIT_READOUT and _MANIFOLD_FORM == "field_corr" and _READOUT.get("within_field_corr"):
        # readout.within_field_corr (11-14, user): each field's within-cell (change-over-time) direction is s + e_j,
        # e ~ N(0, deviation_sd) per feature, at the field's own amplitude w_scale_j. At e = 0 this is exactly
        # within_shared = demographic. The field_corr floor then acts on each field's [level, within] coefficients jointly
        # against H = (s, s), i.e. on the field-scale correlation of the whole local predictor with Z_t . s.
        if not _FC_ALL:
            raise NotImplementedError("readout.within_field_corr needs manifold_prior.field_corr.free_fields = all")
        _dsd_w = float(_FIELD_CORR.get("deviation_sd", 1.0))
        with numpyro.plate("env_features_within", M_features, dim=-2):
            with numpyro.plate("field_corr_fields_within", 4, dim=-1):
                _fc_e = numpyro.sample("field_corr_deviation_within", dist.Normal(0.0, _dsd_w * prior_scale))
        if _FIELD_CORR.get("k_on_demography", False):
            _fc_e = jnp.asarray(_fc_e).at[:, 2].set((_fc_e[:, 0] + _fc_e[:, 1] + _fc_e[:, 3]) / 3.0)
        w_env_w = numpyro.deterministic("w_env_within", w_scale[None, :] * (_fc_s[:, None] + _fc_e))
        numpyro.deterministic("w_scale_within", w_scale)
        priors['beta_s_w'], priors['beta_r_w'] = w_env_w[:, 0], w_env_w[:, 1]
        priors['beta_k_w'], priors['beta_sj_w'] = w_env_w[:, 2], w_env_w[:, 3]
    elif SPLIT_READOUT:
        # Within-cell deviation block: an independent exchangeable draw (same coupling rho) with its
        # OWN amplitudes, same prior as the level block -- the data decide how much the deviation counts.
        if _MANIFOLD_FORM != "exchangeable":
            raise NotImplementedError("readout.split is wired for manifold_prior.form = exchangeable")
        if _READOUT.get("within_tied"):
            # TIED deviation readout (E080g): beta_dev = c * beta_level, c = within_ratio_fixed -- a scaled-down
            # space-for-time substitution. A cell's change in DESK features over time acts on habitat exactly as the
            # same feature difference does across space, at strength c; nothing about the temporal relationship is fitted.
            if _READOUT.get("within_ratio_fixed") is None:
                raise ValueError("readout.within_tied needs readout.within_ratio_fixed (the scaling c)")
            w_env_w = numpyro.deterministic("w_env_within", float(_READOUT["within_ratio_fixed"]) * w_env)
            numpyro.deterministic("w_scale_within", w_scale * float(_READOUT["within_ratio_fixed"]))
            priors['beta_s_w'], priors['beta_r_w'] = w_env_w[:, 0], w_env_w[:, 1]
            priors['beta_k_w'], priors['beta_sj_w'] = w_env_w[:, 2], w_env_w[:, 3]
        else:
            _wr = _READOUT.get("within_ratio_prior")
            if _READOUT.get("within_ratio_fixed") is not None:
                # Deviation amplitude FIXED at ratio x level (E080): 0 = STATIC habitat (each cell keeps its long-run DESK
                # level; no temporal habitat change through the readout); .14 = DESK's own measured between/within split.
                w_scale_w = numpyro.deterministic(
                    "w_scale_within", w_scale * float(_READOUT["within_ratio_fixed"]) * jnp.ones(4))
            elif _wr:
                # Deviation amplitude = level amplitude x ratio, ratio ~ LogNormal centred on DESK's measured
                # between/within split (E059e: kernel variances ~50x apart -> sd ratio ~ sqrt(1/50) ~ .14). DESK's change is
                # poorly aimed, so the deviation block should count for much less than the level unless the data insist.
                ratio = numpyro.deterministic("within_ratio", jnp.exp(numpyro.sample(
                    "within_ratio_log", dist.Normal(float(_wr.get("loc_log", math.log(0.14))),
                                                    float(_wr.get("scale_log", 0.7)) * prior_scale).expand([4]))))
                w_scale_w = numpyro.deterministic("w_scale_within", w_scale * ratio)
            else:
                w_scale_w = numpyro.deterministic("w_scale_within", jnn.softplus(numpyro.sample(
                    "w_scale_within_raw",
                    dist.Normal(jnp.asarray(_m["amplitude_loc"], dtype=float),
                                jnp.asarray(_m["amplitude_scale"], dtype=float) * prior_scale))))
            rho_w = corr[0, 1]                 # the level block's coupling rho (exchangeable: every off-diagonal)
            with numpyro.plate("env_features_within", M_features, dim=-2):
                f_w = numpyro.sample("manifold_factor_within", dist.Normal(0.0, 1.0))
                with numpyro.plate("manifolds_within", 4, dim=-1):
                    e_w = numpyro.sample("manifold_idio_within", dist.Normal(0.0, 1.0))
            u_w = jnp.sqrt(rho_w) * f_w + jnp.sqrt(1.0 - rho_w) * e_w           # unit-scale own directions
            _wc = _READOUT.get("within_corr")
            if _wc:
                # CORRELATED deviation readout (E080h): the temporal coefficients lean on the spatial ones,
                # u_dev = r u_level + sqrt(1 - r^2) u_own, r ~ Beta(a, b) per field (r = 1 tied, r = 0 independent).
                r_w = numpyro.sample("within_level_corr", dist.Beta(float(_wc.get("a", 8.0)),
                                                                     float(_wc.get("b", 2.0))).expand([4]))
                u_level = w_env / jnp.maximum(w_scale[None, :], 1e-12)
                u_w = r_w[None, :] * u_level + jnp.sqrt(1.0 - r_w[None, :] ** 2) * u_w
            w_env_w = numpyro.deterministic("w_env_within", w_scale_w[None, :] * u_w)
            priors['beta_s_w'], priors['beta_r_w'] = w_env_w[:, 0], w_env_w[:, 1]
            priors['beta_k_w'], priors['beta_sj_w'] = w_env_w[:, 2], w_env_w[:, 3]
    priors['beta_s'] = w_env[:, 0]   # Adult survival suitability weights
    priors['beta_r'] = w_env[:, 1]   # Reproductive suitability weights
    priors['beta_k'] = w_env[:, 2]   # Carrying-capacity weights
    priors['beta_sj'] = w_env[:, 3]  # Juvenile survival -- its OWN manifold (drives Sj and Q)
    if _FEC_FREE.get("enabled"):
        _uf = (u_sh,) if (SPLIT_READOUT and _READOUT.get("within_shared")) else ()
        priors['_fec_free_c'] = (jnp.concatenate((w_env[:, 1] / w_scale[1],) + _uf),
                                 jnp.concatenate((w_env[:, 0] / w_scale[0],) + _uf))
    if _MANIFOLD_FORM == "field_corr":
        if SPLIT_READOUT and not (_READOUT.get("within_shared") or _READOUT.get("within_field_corr")):
            raise NotImplementedError("field_corr under readout.split needs readout.within_shared or within_field_corr")
        # unit-amplitude coefficients of the LOCAL predictors over the field_corr_Sigma features ([level, within] under
        # readout.split, plain Z otherwise), for the field-scale correlation prior in build_model_2d. H = fecundity's.
        _u = (u_sh,) if (SPLIT_READOUT and _READOUT.get("within_shared")) else ()
        if SPLIT_READOUT and not _READOUT.get("within_shared"):   # within_field_corr: [level_j, within_j] vs H = (s, s)
            priors['_field_corr_c'] = tuple(jnp.concatenate((_fc_s + _fc_d[:, j], _fc_s + _fc_e[:, j])) for j in range(4)) + (
                jnp.concatenate((_fc_s, _fc_s)),)
        else:
          priors['_field_corr_c'] = tuple(jnp.concatenate((b,) + _u) for b in tuple(_fc_s + _fc_d[:, j] for j in range(_fc_d.shape[1])) + (_fc_s,))

    # --- 1a. CONTINENTAL TIME TREND ON K: A SAFETY VALVE, NOT A MECHANISM ---
    # This is not a modeled process and is not meant to carry signal. It exists only
    # because the model otherwise has NO temporal degree of freedom for capacity
    # besides the disease term, so "modern K below 1970s K" could only be expressed
    # as disease -- and the disease term saturated at 93% severity trying. The prior
    # is therefore very strongly concentrated on ZERO: the default budget keeps the
    # implied K multiplier within ~2% of 1.0 at the median and ~7% at the 95th
    # percentile.
    #
    # A fitted trend that escapes that range is a FAILURE SIGNAL: it means a real
    # temporal signal is not being explained by any mechanism in the model. The
    # correct response is to find the missing mechanism, NOT to loosen this budget.
    # scripts/viz/map_diagnostics.py reports k_trend.max_prior_sd_multiple so this
    # can be read off directly.
    #
    # Spatially UNIFORM by construction, with only a few time-centered cosines, so it
    # cannot compete with the disease term's spatial pattern or manufacture
    # year-to-year wiggle.
    k_trend_budget = float(_K_TREND["budget"]) * prior_scale
    n_k_trend = int(_K_TREND["n_basis"])
    if ("capacity" in _DRIFT_ON_FIELDS and _DRIFT.get("form") == "intercept") or _K_TREND.get("enabled", True) is False:
        # covariate_drift owns K's temporal intercept; never both (two names for one direction).
        # k_trend.enabled = false (E080 static habitat): no continental K trend at all.
        priors['w_k_trend'] = numpyro.deterministic("w_k_trend", jnp.zeros(n_k_trend))
    else:
        priors['w_k_trend'] = numpyro.sample(
            "w_k_trend",
            dist.Normal(0.0, k_trend_budget / jnp.sqrt(n_k_trend)).expand([n_k_trend]),
        )

    # --- 1b. MYCOPLASMAL-CONJUNCTIVITIS EFFECT ON K ---
    # K = K_base * (1 - severity(x) * gate(x,t) * (1 - recovery(t - arrival))).
    # See age_fields.py's module docstring for the formulation and for why the
    # previous generic spatiotemporal field annihilated eastern K. Every parameter
    # below states a claim about the epizootic that someone could dispute; that is
    # the point of the structure. All scales carry prior_scale for continuation.
    _p = _DISEASE_PRIOR

    # SEVERITY: logit of the MODIFIER on density-dependent severity, not of the removed
    # fraction itself -- severity = severity_ceiling * sigmoid(mu + ...) * hill(K_base).
    # mu_loc = logit(0.8) = 1.386 puts the prior median modifier at 0.8, i.e. a median
    # severity of 0.8 * 0.5 = 40% in the densest populations; mu_scale=0.5 gives a 90% CI
    # on the modifier of ~[0.62, 0.91] -> severity [31%, 46%]. See the config's
    # disease_prior._mu_comment for why that brackets the documented eastern decline from
    # slightly below, leaving the ceiling a strict bound rather than the expected value.
    priors['disease_mu_sev'] = numpyro.sample(
        "disease_mu_sev",
        dist.Normal(float(_p["mu_loc"]), float(_p["mu_scale"]) * prior_scale),
    )
    # EPIDEMIC-ATTENUATION: cells reached later in the epidemic's own history
    # (decades after disease_start_year=1993, NOT decades after that cell's own
    # local arrival -- see model_inputs' disease_onset_decades) were plausibly hit
    # less hard, because the documented pattern for mycoplasmal conjunctivitis is
    # pathogen/host co-evolution making it progressively milder since 1993 -- a
    # calendar-time trend, not a claim about any cell's own population genetics
    # (that is disease_b_native below). One coefficient per decade -- cheaper and
    # far more interpretable than asking the spatial field to rediscover a pattern
    # that is essentially the epidemic's own age.
    priors['disease_b_late'] = (0.0 if NO_BLATE else numpyro.sample(   # patch_noblate: no site, no prior when removed
        "disease_b_late",
        dist.Normal(float(_p["late_arrival_loc"]),
                    float(_p["late_arrival_scale"]) * prior_scale),
    ))
    # NATIVE-LINEAGE resistance: the west coast population is genetically diverse
    # (the ancestral range), unlike the east's single-founder 1940 introduction, and
    # was documented to collapse far less under the epizootic. This is a DISTINCT
    # claim from b_late above -- population origin, not arrival timing -- carried by
    # its own coefficient on native_shape (the same core/margin map used to seed 1902
    # abundance: 1 in the native core, margin_fraction_of_core at the fringe, 0
    # elsewhere). SIGN-CONSTRAINED via -softplus(raw) <= 0: native lineage may only
    # SUPPRESS severity, never amplify it -- the documented asymmetry is one-
    # directional (west spared, not "east extra hit"), and constraining the sign is
    # what turns "the west did less badly" from a pattern the fit might or might not
    # find into a structural, falsifiable claim (see age_fields.py's module
    # docstring). raw_loc=0 puts the prior median suppression at softplus(0)=0.69
    # logit units in the native core, comparable in scale to the modifier's other
    # terms; raw_scale=0.7 lets the fit push that from near 0 to a strong effect.
    priors['disease_b_native'] = (jnp.zeros(()) if _os_sk.environ.get('HOUFIN_NO_BNATIVE', '0') == '1' else numpyro.deterministic(   # patch_nobnat
        "disease_b_native",
        -jnn.softplus(numpyro.sample(
            "disease_b_native_raw",
            dist.Normal(float(_p["native_resistance_raw_loc"]),
                        float(_p["native_resistance_raw_scale"]) * prior_scale)))))
    # Regional severity deviation. Land-centered basis (see
    # model_inputs.generate_spatial_basis), so these can only redistribute around
    # disease_mu_sev, never shift its level -- which is what keeps the continental
    # severity reportable and stops it trading against alpha_k.
    sev_scale = float(_p["sev_field_budget"]) * prior_scale / jnp.sqrt(N_sev_basis)
    priors['disease_w_sev'] = (jnp.zeros((int(N_sev_basis),)) if NO_WSEV else   # patch_pars2 HOUFIN_NO_WSEV: no site, term 0
                               numpyro.sample("disease_w_sev", dist.Normal(0.0, sev_scale).expand([N_sev_basis])))

    # ONSET TIMING SLACK. The arrival surface is a smoothed reconstruction from the
    # documented spread history, coarse both continentally (its kernel smoother
    # shrinks the 1994 mid-Atlantic and 2006 California extremes inward) and
    # regionally. Fitting the slack keeps that imprecision from being absorbed as
    # wrong severity instead.
    priors['disease_lag0'] = numpyro.sample(
        "disease_lag0", dist.Normal(0.0, float(_p["lag0_scale"]) * prior_scale))
    lag_scale = float(_p["lag_field_budget"]) * prior_scale / jnp.sqrt(N_lag_basis)
    priors['disease_w_lag'] = numpyro.sample(
        "disease_w_lag", dist.Normal(0.0, lag_scale).expand([N_lag_basis])
    )
    # DENSITY DEPENDENCE of severity: the Hill threshold and steepness, both fitted,
    # so the shape is learned. k_half is a DENSITY, hence declared in route counts and
    # converted through the gauge like every other absolute-scale quantity.
    priors['disease_k_half'] = numpyro.deterministic(
        "disease_k_half",
        counts_to_relative(jnp.exp(numpyro.sample(
            "disease_log_k_half_counts",
            dist.Normal(jnp.log(float(_p["k_half_median_route_counts"])),
                        float(_p["k_half_log_sd"]) * prior_scale)))),
    )
    numpyro.deterministic("disease_k_half_route_counts",
                          priors['disease_k_half'] * _POP_SCALAR)
    # Steepness. n ~ 1 is smooth saturation (mass-action-ish); n ~ 3 a sharp
    # invasion threshold. BOUNDED, and the bound is DERIVED rather than guessed:
    # K = K_base*(1 - ceiling*hill(K_base)) must be monotone in K_base or two
    # habitat qualities map to one realized capacity. At the worst point
    # (K_base = k_half) the slope is 1 - ceiling*(1/2 + n/4), giving n < 4/ceiling - 2
    # (= 6.0 at ceiling 0.5). That closed form is slightly OPTIMISTIC because the
    # true worst point sits a little below k_half -- numerically n=5.9 already goes
    # non-monotone (slope -0.009) at ceiling 0.5 -- so an 0.85 margin is applied.
    # Enforcing this structurally means the ceiling and the steepness cannot drift
    # into an unidentifiable combination: raising the ceiling automatically tightens
    # the allowed steepness, which a LogNormal prior would happily ignore.
    # (disease_prior.target = survival: the same monotonicity argument applies to survivors
    # S*N*(1 - m(N)) in N, with the mortality ceiling in place of the severity ceiling.)
    if _CEIL_PRIOR:   # disease_prior.ceiling_prior {"median", "logit_scale"} (FINAL ROUND 2026-11-06): learnable ceiling
        _ceil = numpyro.deterministic("disease_ceiling", jnn.sigmoid(numpyro.sample("disease_ceiling_logit", dist.Normal(
            math.log(float(_CEIL_PRIOR["median"]) / (1.0 - float(_CEIL_PRIOR["median"]))),
            float(_CEIL_PRIOR.get("logit_scale", 0.5)) * prior_scale))))
    else:
        _ceil = _DISEASE_CEILING
    priors['disease_ceiling'] = _ceil
    _n_max = 0.85 * (4.0 / _ceil - 2.0)
    _n_min = 0.5
    _n_med = float(_p["hill_n_median"])
    _n_max_static = 0.85 * (4.0 / (float(_CEIL_PRIOR["median"]) if _CEIL_PRIOR else _DISEASE_CEILING) - 2.0)
    _n_raw_loc = math.log((_n_med - _n_min) / (_n_max_static - _n_med))   # prior location fixed; bounds follow the ceiling
    priors['disease_hill_n'] = numpyro.deterministic(
        "disease_hill_n",
        _n_min + (_n_max - _n_min) * jnn.sigmoid(numpyro.sample(
            "disease_hill_n_raw",
            dist.Normal(_n_raw_loc, float(_p["hill_n_log_sd"]) * 2.0 * prior_scale))),
    )

    priors['disease_tau'] = numpyro.deterministic(
        "disease_tau",
        # Onset sharpness. Floored because a vanishing tau makes the gate a step
        # function, whose gradient w.r.t. the lag terms vanishes everywhere the
        # front is not exactly at t. Also absorbs per-cell timing scatter that the
        # smooth regional lag field cannot resolve, by widening the front.
        (jnn.softplus(numpyro.sample("disease_tau_raw",
                                    dist.Normal(0.5, 0.5 * prior_scale))) + 0.25
         if DISEASE_ONSET_SPEC == {"form": "sigmoid"}
         else jnp.asarray(DISEASE_ONSET_SPEC.get("tau_years", 1.0))),
    )

    # RECOVERY: slowly increasing resilience after local arrival (exposure, not
    # necessarily evolution). The hit relaxes from its peak toward
    # severity*(1-rec) with an e-folding time tau_rec. rec's prior median is ~38%
    # recovered, spanning 0 to ~90%, so "no recovery at all" stays cheap.
    priors['disease_rec'] = numpyro.deterministic(
        "disease_rec",
        jnn.sigmoid(numpyro.sample(
            "disease_rec_raw",
            dist.Normal(float(_p["recovery_logit_loc"]),
                        float(_p["recovery_logit_scale"]) * prior_scale))),
    )
    # recovery.form "delayed" (default "exponential"): host adaptation after a learned delay (disease_onset.py,
    # resolve_recovery_spec); tau_rec is then unused (kept so the exponential default is unchanged site-for-site).
    if _DISEASE_RECOVERY_SPEC["form"] == "delayed":
        priors['disease_delay_rec'] = numpyro.deterministic(
            "disease_delay_rec",
            jnp.exp(numpyro.sample(
                "disease_log_delay_rec",
                dist.Normal(jnp.log(_DISEASE_RECOVERY_SPEC["delay_median_years"]),
                            _DISEASE_RECOVERY_SPEC["delay_log_scale"] * prior_scale))))
    priors['disease_tau_rec'] = numpyro.deterministic(
        "disease_tau_rec",
        # LogNormal keeps the timescale positive and multiplicatively symmetric:
        # "about 12 years, plausibly 5 to 30" rather than an additive window that
        # could stray nonpositive.
        jnp.exp(numpyro.sample(
            "disease_log_tau_rec",
            dist.Normal(jnp.log(float(_p["recovery_tau_median_years"])),
                        float(_p["recovery_tau_log_scale"]) * prior_scale))),
    )
    # patch_recprior (12-04, default OFF; HOUFIN_REC_PRIOR=1): literature-informed prior on the SHARE OF THE INITIAL
    # disease-mortality amplitude recovered k years after local arrival, r(k) through the model's own
    # recovery_fraction (exponential: rec * (1 - exp(-k / tau_rec))). rec and tau_rec trade freely, so constraining
    # them separately is dodged; the horizon shares are what the literature speaks to (Bonneaud 2011 resistance by ~12 yr;
    # Henschen 2023 tolerance by 20-25 yr; Hochachka 2021 lower prevalence / severity, no return to pre-disease levels).
    # Normal(mu_k, sd_k) on r(k) at TWO horizons (one-to-one with (rec, tau_rec); a third would double-count);
    # existing rec / tau_rec priors kept. Prior on derived quantities, no Jacobian: the MAP objective omits Jacobians;
    # for SMC the density in (rec, tau) is these Normal terms x the existing priors. Magnitudes are judgement anchored
    # on Bonneaud 2011's 33% load reduction, discounted for Hawley 2013's rising virulence. Env: HOUFIN_REC_PRIOR_K /
    # _MU / _SD (comma lists; defaults 10,20 / .14,.25 / .04,.05).
    if REC_PRIOR:
        from src.model.disease_onset import recovery_fraction as _rf_rp
        _rk = _rf_rp(jnp.asarray(REC_PRIOR_K), priors['disease_rec'], priors['disease_tau_rec'],
                     _DISEASE_RECOVERY_SPEC, priors.get('disease_delay_rec'))
        numpyro.factor("rec_share_prior",
                       -0.5 * jnp.sum(((_rk - jnp.asarray(REC_PRIOR_MU)) / jnp.asarray(REC_PRIOR_SD)) ** 2))

    # --- 2. DEMOGRAPHIC INTERCEPTS (Alphas) ---
    # Adult survival baseline > Juvenile survival baseline
    # Adult survival at typical habitat (logit). Default N(0.5, 0.5) (median ~0.62);
    # population_model.adult_survival_prior {"loc", "scale"} overrides (E037: with the fecundity
    # prior firmed, the loose Sa prior absorbed the growth demand -- Sa drifted to ~0.84).
    _ap = dict(_POP_SPEC.get("adult_survival_prior", {}))
    priors['alpha_a'] = numpyro.sample("alpha_a", dist.Normal(
        float(_ap.get("loc", 0.5)), float(_ap.get("scale", 0.5)) * prior_scale))
    if JUVENILE_RATIO:
        # alpha_j is the LOGIT OF THE JUVENILE/ADULT SURVIVAL RATIO at typical habitat:
        # Sj = Sa * sigmoid(alpha_j + gamma_j*H), so Sj < Sa everywhere by construction.
        priors['alpha_j'] = numpyro.sample("alpha_j", dist.Normal(
            float(_JUV.get("ratio_logit_loc", 0.0)), float(_JUV.get("ratio_logit_scale", 0.5)) * prior_scale))
    else:
        priors['alpha_j'] = numpyro.sample("alpha_j", dist.Normal(-0.5, 0.5 * prior_scale)) # ~40%
    # Fecundity at typical habitat, softplus scale. Default N(2.0, 0.5) (median F ~2.1);
    # population_model.fecundity_prior {"loc", "scale"} overrides (E027: the data are flat along the
    # fecundity/survival ridge at lambda0 ~1.6, so this prior is what sets the split).
    _fp = dict(_POP_SPEC.get("fecundity_prior", {}))
    priors['alpha_f'] = numpyro.sample("alpha_f", dist.Normal(
        float(_fp.get("loc", 2.0)), float(_fp.get("scale", 0.5)) * prior_scale))  # Fecundity
    # CAPACITY LEVEL, declared in expected BBS route counts (see counts_to_relative).
    # SOFTPLUS link: K_counts = softplus(alpha_k + gamma_k*H_k + trend). alpha_k_loc is
    # solved by _softplus_loc_for_median so the POST-TRANSFORMATION prior MEDIAN of the
    # capacity level equals the measured 2.6183 route counts. The median, not the mean:
    # a mean target landed the realized median 8.6% high (config _link_comment).
    #
    # Reminder of what this prior replaced and why it matters: alpha_k used to be
    # stated in relative DENSITY units, where it asserted a capacity of ~205 route
    # counts (~97% of the highest counts ever recorded) against a data-implied ~2, so
    # it sat 7 prior SDs from the fit and every term able to lower K -- disease
    # severity, the H_k deviation, the continental trend -- was recruited as a level
    # reducer and saturated. Route counts, not density units, is the load-bearing part.
    priors['alpha_k'] = numpyro.sample(
        "alpha_k", dist.Normal(_ALPHA_K_LOC,
                               float(_CAPACITY_LEVEL["alpha_k_scale"]) * prior_scale))
    # Capacity at H_k = 0: the analogue of the exp form's separable level, kept under
    # the same names so the diagnostics and response curves read unchanged. Under
    # softplus it is not separable from the covariate term, so this is "capacity where
    # the covariates are neutral" rather than a multiplicative level.
    # k_level: capacity where the habitat field is neutral -- under the crowding form, at
    # the reference R0 (where the prior median puts it at the measured target).
    priors['k_level'] = numpyro.deterministic(
        "k_level",
        jnp.exp(priors['alpha_k']) * (float(_CROWDING["reference_R0"]) - 1.0)
        if _K_FORM == "crowding" else k_link(priors['alpha_k']))
    numpyro.deterministic("k_level_route_counts", priors['k_level'] * _POP_SCALAR)
    
    # --- 3. DEMOGRAPHIC SENSITIVITIES (Gammas) ---
    # Positive by construction: better habitat = higher survival/fecundity.
    #
    # These are now DIMENSIONLESS and fixed at 1, because the amplitude they used to
    # carry lives in w_scale (see the amplitude block above). gamma_j * w_scale and
    # gamma_f * w_scale etc. only ever entered the likelihood as products, so keeping
    # both left three exactly flat ridge directions -- tolerable under MAP, ruinous for
    # HMC step-size adaptation.
    priors['gamma_a'] = 1.0
    # gamma_j is now fixed at 1 as well, and gamma_j_diff is GONE as a free parameter.
    #
    # It survived as long as it did because Sa/Sj/Q shared ONE manifold: with a single beta_s,
    # the juvenile/adult sensitivity CONTRAST was identified even though the overall scale was
    # not. Now that Sj has its own beta_sj carrying w_scale[3], the product
    # gamma_j * w_scale[3] multiplies one unit-variance latent and is exactly the flat ridge
    # described above -- the same pathology that fixed the other three at 1.
    #
    # "Juveniles are MORE environment-sensitive than adults" (rule 5) is preserved, moved to the
    # place where it IS identified: amplitude_loc[3] is calibrated so w_scale[3] reproduces
    # w_scale[0] * E[1 + HalfNormal(0.5)], i.e. the amplitude the old product implied.
    priors['gamma_j'] = 1.0

    # Fmax and K are each the SOLE user of their manifold, so gamma * w_scale was an
    # exactly flat ridge. Fixed at 1; the amplitude is w_scale[1] and w_scale[2].
    priors['gamma_f'] = 1.0
    priors['gamma_k'] = 1.0

    # The slopes are reported two ways. The friendly names are for new code; the *_raw
    # names are emitted as DETERMINISTIC constants equal to softplus^-1(1) = log(e-1), and
    # gamma_j_diff as 0.0, so a reader that computes softplus(gamma_f_raw) or
    # gamma_a + gamma_j_diff still gets exactly 1.0.
    #
    # DO NOT DELETE THESE. The live consumer is vis/age_model_math._gamma_slope, reached
    # through the hardcoded fold-in list in scripts/viz/map_diagnostics.py:251-253 --
    # auto_delta_params_to_latents returns SAMPLED sites only, so a deterministic that is
    # not in that list vanishes from the latents dict. Removing these broke diagnostics
    # twice in production (KeyError after figure 04, before metrics.json), which is why
    # tests/test_kernel_contract.py and tests/test_map_diagnostics.py now pin them.
    _SOFTPLUS_INV_ONE = math.log(math.e - 1.0)
    for _name in ("gamma_a_raw", "gamma_f_raw", "gamma_k_raw"):
        numpyro.deterministic(_name, jnp.asarray(_SOFTPLUS_INV_ONE))
    numpyro.deterministic("gamma_j_diff", jnp.asarray(0.0))
    for _name, _val in (("gamma_a", priors['gamma_a']), ("gamma_j", priors['gamma_j']),
                        ("gamma_f", priors['gamma_f']), ("gamma_k", priors['gamma_k'])):
        numpyro.deterministic(_name, jnp.asarray(_val, dtype=float))
    
    # n50 is on the BBS ROUTE-COUNT scale and needs no conversion: allee_gamma*N reduces
    # to ln2*C/n50, a function of the observed count alone, so pop_scalar cannot change
    # what this prior asserts.
    #
    # Intent: a route that consistently yields one bird is a colonized cell, and that bird
    # stands for a local community rather than a lone individual, so mate-finding should
    # not be limiting there. At loc -2.0 (median n50 0.127 counts) the retained fecundity
    # is 42% at 0.1 counts, 94% at 0.5, and 99.6% at one bird -- the brake acts only on
    # genuinely sparse cells. See the _allee_comment in config for the two things this
    # controls downstream (the Allee-dead area in figure 07, and barrier-crossing cost).
    n50_raw = numpyro.sample(
        "n50_raw", dist.Normal(float(_ALLEE_PRIOR["n50_raw_loc"]),
                               float(_ALLEE_PRIOR["n50_raw_scale"]) * prior_scale))
    n50 = jnn.softplus(n50_raw)
    # 12-20 (user: allow more Allee clustering, prior centred lower; default OFF -> fixed allee_prior.aggregation_k):
    # learn the mate-finding aggregation shape k (register B9; k = 3 unsourced) as log k ~ Normal(log loc, sd).
    # Smaller k = more clumped birds = broader, shallower mate-finding transition (age_forward.allee_mated_fraction).
    if _ALLEE_K_LEARN:
        _lk = numpyro.sample("allee_log_k", dist.Normal(math.log(_ALLEE_K_LOC), _ALLEE_K_SD * prior_scale))
        _kk = jnp.exp(_lk)
        _af_allee.ALLEE_AGG_K = _kk          # read by every allee_mated_fraction call in this trace
        globals()['ALLEE_AGG_K'] = _kk       # and by callers that read age_priors.ALLEE_AGG_K (laplace_fit establishment cost)
        numpyro.deterministic("allee_k", _kk)

    # Derive the searching efficiency on the RAW count scale
    # gamma_raw = ln(2) / N50
    priors['gamma_raw'] = jnp.log(2.0) / (n50 + 1e-6)

    if DROP_DEAD and VEIT_DEPARTURE:   # patch_pars2: unread under Veit departure (p is overwritten) -> constants, no site
        priors['dispersal_logit_intercept'] = jnp.asarray(2.0); priors['dispersal_logit_slope'] = jnp.asarray(4.0)
    else:
        priors['dispersal_logit_intercept'] = numpyro.sample("dispersal_logit_intercept", dist.Normal(2.0, 1.0 * prior_scale))
        priors['dispersal_logit_slope'] = numpyro.sample("dispersal_logit_slope", dist.Normal(4.0, 1.0 * prior_scale))
    # Breeding dispersal is far rarer than natal dispersal in passerines; the default loc -2
    # puts adult departure at ~1/7 the juvenile odds, with a loose scale.
    if DEPART_BY_AGE:
        priors['dispersal_logit_adult_offset'] = numpyro.sample(
            "dispersal_logit_adult_offset",
            dist.Normal(float(_DEPART.get("adult_offset_loc", -2.0)),
                        float(_DEPART.get("adult_offset_scale", 1.5)) * prior_scale))
    else:
        priors['dispersal_logit_adult_offset'] = 0.0
    # Above-capacity departure pulse. Its logit gain per unit of N/K above 1 is ~beta_hi;
    # loose half-normal (scale 4 -> a cell at 2K could send most of its birds).
    # Within-cell urbanisation tilts (per sd of log built-up intensity). Free sign: the data say
    # whether towns hold more capacity / higher fecundity than the countryside.
    if SUBCELL:
        priors['subcell_beta_k'] = numpyro.sample(
            "subcell_beta_k", dist.Normal(0.0, float(_SUBCELL.get("beta_k_scale", 1.0)) * prior_scale))
        priors['subcell_delta_f'] = numpyro.sample(
            "subcell_delta_f", dist.Normal(0.0, float(_SUBCELL.get("delta_f_scale", 0.5)) * prior_scale))
        beta_mod_scale = float((_SUBCELL.get("capacity_moderator") or {}).get("coefficient_scale", 0.0))
        priors['subcell_beta_k_mod'] = (numpyro.sample(
            "subcell_beta_k_mod", dist.Normal(0.0, beta_mod_scale * prior_scale))
            if beta_mod_scale > 0 else 0.0)
        # Town SURVIVAL tilt (feeders act mainly on overwinter survival); optional linear drift in time.
        sigma_scale = float(_SUBCELL.get("sigma_s_scale", 0.0))
        sigma_mod_scale = float((_SUBCELL.get("survival_moderator") or {}).get("coefficient_scale", 0.0))
        if sigma_scale > 0 or sigma_mod_scale > 0:
            s0 = (numpyro.sample("subcell_sigma_s", dist.Normal(0.0, sigma_scale * prior_scale))
                  if sigma_scale > 0 else 0.0)
            s1 = (numpyro.sample("subcell_sigma_s_drift", dist.Normal(
                0.0, float(_SUBCELL["sigma_s_drift_scale"]) * prior_scale))
                if float(_SUBCELL.get("sigma_s_drift_scale", 0.0)) > 0 else 0.0)
            priors['subcell_sigma_s'] = (s0, s1)          # -> per-year tilt in build_model_2d
            priors['subcell_sigma_s_mod'] = (numpyro.sample(
                "subcell_sigma_s_mod", dist.Normal(0.0, sigma_mod_scale * prior_scale))
                if sigma_mod_scale > 0 else 0.0)
        else:
            priors['subcell_sigma_s'] = None
            priors['subcell_sigma_s_mod'] = 0.0
    else:
        priors['subcell_beta_k'] = priors['subcell_delta_f'] = 0.0
        priors['subcell_beta_k_mod'] = 0.0
        priors['subcell_sigma_s'] = None
        priors['subcell_sigma_s_mod'] = 0.0
    # Settlement selectivity: how strongly birds follow empty-cell fitness when settling
    # (E014: perfect fitness sorting was too strong; K-only ignores vital rates entirely).
    priors['settlement_tau'] = (numpyro.sample(
        "settlement_tau", dist.HalfNormal(float(_SETTLE.get("tau_scale", 2.0)) * prior_scale))
        if SETTLE_WEIGHT in ("capacity_fitness", "capacity_r0", "lampot", "capacity_dd", "r0pow") else 0.0)
    priors['dispersal_crowding_beta'] = (numpyro.sample(
        "dispersal_crowding_beta",
        dist.HalfNormal(float(_DEPART.get("crowding_scale", 4.0)) * prior_scale))
        if CROWDING_ARM else None)
    
    # Temporal Annual Noise (Maintained for dispersal probability fluctuations)
    # At sd 0.001 on the logit this moves dispersal by ~0.025%: the probe of run_18 found its
    # 124 directions exactly at prior curvature (1e6) and L-BFGS moved it ~3e-5. It only
    # added sampling dimensions, so it can be switched off (dispersal_random_enabled).
    if _DISPERSAL_RANDOM:
        priors['dispersal_random'] = numpyro.sample(
            "dispersal_random", dist.Normal(0., 0.001 * prior_scale), sample_shape=(time,))
    else:
        priors['dispersal_random'] = jnp.zeros(time)
    
    return priors


def build_model_2d(data, prior_scale=1.0):
    """The NumPyro model: priors -> demographic fields -> forward sim -> NB2 likelihood.

    ``data`` bundles the model-ready arrays (grid dims, land indices, the gathered
    Z / dispersal-feature memmaps, spatiotemporal basis, BBS observations and
    their per-observation quality tier, and scaling constants). Samples priors,
    projects Z to per-cell/per-year survival, fecundity, and carrying-capacity
    fields, runs the age-structured forward simulation from the invasion year,
    and scores BBS counts with a negative-binomial (NB2) likelihood. Its concentration
    is down-weighted for lower-quality (unscreened Mexico) observations, but only when
    more than one quality tier is actually present -- with US/Canada alone the term is
    identically off. ``prior_scale`` controls tight-to-nominal prior continuation.
    """
    _A1X.clear()   # A1 (12-08): fresh record of the four leaving-prior quantities each model call
    validate_environment_kernel_contract(data)
    Nx, Ny = data['Nx'], data['Ny']
    time = data['time']
    land_rows, land_cols = data['land_rows'], data['land_cols']
    M = data['Z_gathered'].shape[-1]
    
    # 1. Sample Parameters
    _sample = (numpyro.handlers.condition(sample_priors, data={k: jnp.asarray(v) for k, v in PINNED.items()})
               if PINNED else sample_priors)
    priors = _sample(prior_scale, M, time,
                     N_sev_basis=data['N_sev_basis'],
                     N_lag_basis=data['N_lag_basis'])

    # Native-lineage shape: the SAME dimensionless core/margin map used to seed 1902
    # abundance (see age_priors' initpop comment and bbs.generate_core_margin_init),
    # reused here as the covariate for disease_b_native. Computed once, before the
    # disease dict, and reused again below for the initpop seed so the two uses can
    # never drift onto different arrays.
    native_shape = data['initpop_latent'][land_rows, land_cols]

    # Bundle the disease term's data and parameters. Grouping them keeps
    # project_and_scatter_age_structured's signature from growing another eight
    # positional arguments, and lets the field helpers in age_fields.py be called
    # directly by diagnostics with the same structure.
    disease = {
        "sev_basis": data['disease_sev_basis'],
        "lag_basis": data['disease_lag_basis'],
        "onset": data['disease_onset'],
        "onset_decades": data['disease_onset_decades'],
        "native_shape": (jnp.asarray(native_departure_weight_grid(np.asarray(data['initpop_latent']))[land_rows, land_cols])
                         if _os_sk.environ.get('HOUFIN_DIS_NATW', '0') == '1' else native_shape),   # patch_disnatw
        "mu_sev": priors['disease_mu_sev'],
        "b_late": priors['disease_b_late'],
        "b_native": priors['disease_b_native'],
        "w_sev": priors['disease_w_sev'],
        "lag0": priors['disease_lag0'],
        "w_lag": priors['disease_w_lag'],
        "tau": priors['disease_tau'],
        "ceiling": priors.get('disease_ceiling', _DISEASE_CEILING),
        "k_half": priors['disease_k_half'],
        "hill_n": priors['disease_hill_n'],
        "rec": priors['disease_rec'],
        "tau_rec": priors['disease_tau_rec'],
        **({"delay_rec": priors['disease_delay_rec']} if 'disease_delay_rec' in priors else {}),
    }

    # The 1940 release(s), as a fraction of a FIXED, EMPIRICALLY OBSERVED, K-
    # INDEPENDENT reference (global_q50_route_counts) -- deliberately NOT k_level or
    # local K_base, either of which ties a historical release event's size to a
    # fitted, moving quantity and (as a fraction of the CONTINENTAL level) badly
    # diluted the founder at the actual release site, which sits at ~90-95th
    # percentile local capacity. See config's _invasion_pulse_comment.
    #
    # One coefficient per (candidate site, year): data['inv_locations'] is
    # (n_sites, 2), so log_inv_pulse_fraction is (n_sites, inv_window) -- the fit can
    # allocate mass across sites and across years rather than assuming both. The
    # shared prior's SD shrinks as sqrt(n_sites*inv_window) grows (same pattern as
    # disease_prior's sev_field_budget/sqrt(N_sev_basis)), so adding candidate sites
    # cannot inflate the term's total flexibility -- see config's
    # _invasion_budget_comment.
    _q50_density = float(_INVASION_PULSE["global_q50_route_counts"]) / _POP_SCALAR
    if _INVASION_PULSE.get("form", "grid") == "single":
        # form = single (user, 2026-10-16): the record describes ONE release event, so 9 sites x
        # 10 years = 90 coefficients was an order of magnitude too many. One parameter, the
        # TOTAL founder number (in fractions of the q50 reference; 1 unit ~ 40 birds by a rough
        # route-sampling conversion), released at the n_sites nearest candidate cells (nearest-
        # first from Jones Beach; default 1) in equal shares over the first n_years years of the
        # window (default 1 = 1940). The Allee exemption then covers only those cells.
        _k = int(_INVASION_PULSE.get("n_sites", 1))
        _ny = int(_INVASION_PULSE.get("n_years", 1))
        inv_locs = data['inv_locations'][:_k]
        # Sampled here, outside sample_priors(), so the pinned_sites condition does not reach it:
        # pin explicitly (GRID54 step 8b found the pin silently ignored).
        if "log_inv_total" in PINNED:
            log_total = numpyro.deterministic("log_inv_total", jnp.asarray(PINNED["log_inv_total"]))
        else:
            log_total = numpyro.sample(
                "log_inv_total",
                dist.Normal(jnp.log(float(_INVASION_PULSE.get("total_median", 1.0))),
                            float(_INVASION_PULSE.get("total_log_sd", 1.0)) * prior_scale))
        shape = jnp.zeros((_k, data['inv_window'])).at[:, :_ny].set(1.0 / (_k * _ny))
        inv_pop = numpyro.deterministic("inv_pop_relative", _q50_density * jnp.exp(log_total) * shape)
    else:
        inv_locs = data['inv_locations']
        _n_inv_sites = inv_locs.shape[0]
        _inv_log_sd = (float(_INVASION_PULSE["log_budget"])
                      / jnp.sqrt(_n_inv_sites * data['inv_window'])) * prior_scale
        inv_pop = numpyro.deterministic("inv_pop_relative", _q50_density * jnp.exp(
            numpyro.sample("log_inv_pulse_fraction",
                           dist.Normal(jnp.log(float(_INVASION_PULSE["median_fraction_of_global_q50"])),
                                       _inv_log_sd),
                           sample_shape=(_n_inv_sites, data['inv_window']))))

    # Convert to the relative [0, 1] scale by multiplying by pop_scalar
    # Since N_relative = N_raw / pop_scalar, 
    # then gamma_relative = gamma_raw * pop_scalar
    # RELATIVE form (allee_prior.form = relative): n50 is a FRACTION OF LOCAL CAPACITY, so
    # gamma = ln2/n50 multiplies N/K, is dimensionless, and needs no gauge conversion. Then
    # whether a cell can hold a population depends only on its growth rate and this one
    # global gamma -- never on K -- so capacity cannot carve out absence ("Allee-dead"
    # cells, 20-40% of suitable habitat in run_19..21). Less mechanistic than absolute
    # density (mates are found by density), tested for fit and biological plausibility.
    allee_gamma_scaled = priors['gamma_raw'] * (1.0 if ALLEE_RELATIVE else data['pop_scalar'])
    priors['allee_gamma'] = numpyro.deterministic("allee_gamma", allee_gamma_scaled)

    # Habitat centring: intercepts become "the rate at typical occupied habitat", so a prior
    # on alpha_k is a prior on K's level where birds live. Without it the uncentered
    # Ruzicka features' near-constant leading direction gives every field a second, nearly
    # free intercept, which is how run_19's K level drifted to 0.03 route counts (anchor
    # 2.6) while alpha_k sat 5.6 prior sds out. Offsets reported for the visualizations.
    z_center = None
    if _HABITAT_CENTERING == "occupied":
        z_center = data["habitat_center_occupied"]
        numpyro.deterministic("habitat_center_offsets", jnp.stack([
            jnp.dot(z_center, priors['beta_s']), jnp.dot(z_center, priors['beta_r']),
            jnp.dot(z_center, priors['beta_k']), jnp.dot(z_center, priors['beta_sj'])]))

    st_in = None
    if ST_CORRECTION:
        nb, nt = data['st_S'].shape[-1], data['st_g'].shape[0]
        st_w = numpyro.sample("st_correction_w", dist.Normal(
            0.0, float(_ST.get("scale", 0.1)) * prior_scale).expand([nb, nt]))
        Gw = numpyro.deterministic("st_correction_gw", (st_w @ data['st_g']).T)          # (time, nb)
        st_in = (data['st_S'], data['st_S_disp'], Gw)
    state_anchor = None
    if STATE_ANCHOR:
        _alpha = numpyro.sample("state_anchor_alpha", dist.Beta(float(_ANCHOR.get("alpha_a", 2.0)),
                                                                 float(_ANCHOR.get("alpha_b", 2.0))))
        state_anchor = (int(data['anchor_t']), data['anchor_A'], data['anchor_s'], _alpha)
    state_warp = None
    if STATE_WARP:
        _wu = numpyro.sample("state_warp_u", dist.Normal(0.0, 1.0).expand(
            [2, data['warp_active'].shape[0], data['warp_S'].shape[-1]])) * data['warp_active'][None, :, None]
        _d = float(_WARP.get("sigma_cells", 2.0)) * (_wu @ data['warp_S'].T)                # (2, time, N_land)
        numpyro.deterministic("state_warp_rms_cells", jnp.sqrt(jnp.mean(jnp.sum(_d ** 2, 0), axis=1)))
        state_warp = (_d[0], _d[1])
    process_noise = None
    if PROCESS_NOISE:
        u_raw = numpyro.sample("process_noise_u", dist.Normal(0.0, 1.0).expand(
            [data['pn_active'].shape[0], data['pn_S'].shape[-1]]))                          # (time, nb)
        u_act = u_raw * data['pn_active'][:, None]
        if "pn_P" in data:      # detrend_degree: no sustained regional trend in eps (stage 2: that is lambda(t)'s job)
            u_act = data['pn_P'] @ u_act
        process_noise = (float(_PN.get("sigma", 0.05)) * u_act) @ data['pn_S'].T
        numpyro.deterministic("process_noise_rms_t", jnp.sqrt(jnp.mean(process_noise ** 2, axis=1)))
    field_drift = None
    covariate_drift_in = None
    if DRIFT_ON:
        # Prior sd per weight = budget/sqrt(n_basis) on the LINK scale (logit for survival, softplus
        # argument for fecundity and capacity), as k_trend. Weak by construction: the default 0.2
        # moves a survival logit ~0.2 (a few % of survival) over the window.
        nb = data['drift_basis'].shape[0]
        sd = float(_DRIFT.get("budget", 0.2)) / jnp.sqrt(nb) * prior_scale
        if _DRIFT["form"] == "intercept":
            w_on = numpyro.sample("covariate_drift_w", dist.Normal(0.0, sd).expand([len(_DRIFT_GROUPS), nb]))
            W = jnp.zeros((4, nb), dtype=w_on.dtype)
            for i, grp in enumerate(_DRIFT_GROUPS):
                for f in grp:
                    W = W.at[DRIFT_FIELDS.index(f)].set(w_on[i])
            field_drift = numpyro.deterministic("covariate_drift", (W @ data['drift_basis']).T)   # (time, 4)
        else:
            # P2: weights per (covariate, field group, basis fn), per sd of the covariate. prior "normal"
            # (sd = budget/sqrt(nb)) or "cauchy" (scale = cauchy_scale): heavy-tailed, strongly peaked at 0, so
            # weak effects shrink to ~0 while strong signals escape -- a MAP/L-BFGS-friendly stand-in for a
            # horseshoe (whose hierarchical funnel collapses under point optimisation).
            C = data['drift_x'].shape[-1]
            shape = [C, len(_DRIFT_GROUPS), nb]
            if _DRIFT.get("prior", "normal") == "cauchy":
                w_on = numpyro.sample("covariate_drift_w", dist.Cauchy(
                    0.0, float(_DRIFT.get("cauchy_scale", 0.02)) * prior_scale).expand(shape))
            else:
                w_on = numpyro.sample("covariate_drift_w", dist.Normal(0.0, sd).expand(shape))
            W = jnp.zeros((C, 4, nb), dtype=w_on.dtype)
            for i, grp in enumerate(_DRIFT_GROUPS):
                for f in grp:
                    W = W.at[:, DRIFT_FIELDS.index(f)].set(w_on[:, i])
            G = numpyro.deterministic("covariate_drift", jnp.einsum("cfb,bt->tcf", W, data['drift_basis']))
            covariate_drift_in = (data['drift_x'], G)                                # G (time, C, 4)

    # 1. Compute Biological Fields (2D Manifold -> Demographic Rates)
    # Notice we now pass beta_s and beta_r instead of a single beta_h
    compounding_in = None
    if PATH_COMPOUNDING:
        if "path_compounding_lambda" in PINNED:
            _lam_c = numpyro.deterministic("path_compounding_lambda", jnp.asarray(PINNED["path_compounding_lambda"]))
        else:
            _lam_c = numpyro.sample("path_compounding_lambda",
                                    dist.HalfNormal(float(_COMP.get("lambda_scale", 0.25)) * prior_scale))
        compounding_in = (_lam_c, data['kernel_mean_km'] / float(_COMP.get("length_km", 100.0)),
                          data['Z_disp_seg_gathered'], str(_COMP.get("reference", "endpoint")),
                          data.get('Z_disp_seg_ref') if SPLIT_READOUT else None, str(_COMP.get("terms", "coupled")))
    calendar_in = None
    if CALENDAR:   # code_diag F10: shared calendar multiplier on Fmax (see _CAL above)
        _nk = len(CAL_KNOTS)
        if "calendar_increments" in PINNED:
            _inc = numpyro.deterministic("calendar_increments", jnp.asarray(PINNED["calendar_increments"]))
        else:
            _inc = numpyro.sample("calendar_increments",
                                  dist.Normal(0.0, float(_CAL.get("rw_sd", 0.5)) * prior_scale).expand([_nk - 1]))
        _gk = jnp.concatenate([jnp.cumsum(_inc[::-1])[::-1], jnp.zeros((1,), dtype=_inc.dtype)])   # g_k = sum_{j>=k} inc_j; g_last = 0
        numpyro.deterministic("calendar_g_knots", _gk)
        calendar_in = numpyro.deterministic(
            "calendar_g", jnp.interp(jnp.asarray(data['years']).astype(_gk.dtype), jnp.asarray(CAL_KNOTS, dtype=_gk.dtype), _gk))
    journey_in = None
    if PATH_FINE and (JOURNEY or BAND_WEIGHTS or _DIRCH.get("enabled") or _LK.get("family") != "continental"
                      or str(_LK.get("zdisp_mode", "nodes")) != "pathkernel"):
        raise NotImplementedError("refitfix PATH_FINE: continental learned kernel + pathkernel only (no journey / band weights / "
                                  "directional choice: they assume the 4 x n_bands piece layout)")
    if JOURNEY:
        _Kk = data['juvenile_fft_kernel_stack'].shape[0]
        _nbj = _Kk // 4
        if _JOURNEY.get("decouple", False):
            _j_off = numpyro.sample("journey_alpha_offset", dist.Normal(0.0, float(_JOURNEY.get("offset_scale", 1.0)) * prior_scale))
            _j_lr = numpyro.sample("journey_log_slope_ratio", dist.Normal(0.0, float(_JOURNEY.get("log_ratio_scale", 0.5)) * prior_scale))
        else:
            _j_off, _j_lr = jnp.asarray(0.0), jnp.asarray(0.0)
        if _JOURNEY.get("band_cost", False):
            _c_band = numpyro.sample("journey_band_cost", dist.HalfNormal(float(_JOURNEY.get("cost_scale", 1.0)) * prior_scale).expand([_nbj]))
        else:
            _c_band = jnp.zeros((_nbj,))
        if _JOURNEY.get("distance_hazard", False):
            _dbar = jnp.asarray([float(x) for x in _JOURNEY["band_mean_km"]])
            if _dbar.shape[0] != _nbj:
                raise ValueError(f"journey.band_mean_km has {_dbar.shape[0]} bands, kernel stack has {_nbj}")
            if "journey_distance_hazard" in PINNED:
                _h = numpyro.deterministic("journey_distance_hazard", jnp.asarray(PINNED["journey_distance_hazard"]))
            else:
                _h = numpyro.sample("journey_distance_hazard", dist.HalfNormal(float(_JOURNEY.get("hazard_scale", 0.05)) * prior_scale))
            _c_band = _c_band + _h * _dbar / 100.0
        numpyro.deterministic("journey_band_survival", jnp.exp(-_c_band))
        _cost_k = _c_band[jnp.arange(_Kk) % _nbj]
        if _JOURNEY.get("water_hazard", False):
            _W = data['journey_water_W']                                       # (N_land, K), built in data_loading
            if "journey_water_hazard" in PINNED:
                _hw = numpyro.deterministic("journey_water_hazard", jnp.asarray(PINNED["journey_water_hazard"]))
            else:
                _hw = numpyro.sample("journey_water_hazard", dist.HalfNormal(float(_JOURNEY.get("water_scale", 1.0)) * prior_scale))
            _cost_k = _cost_k[None, :] + _hw * _W                              # (N_land, K)
        journey_in = (_j_off, _j_lr, _cost_k)
    _zd_in, _zd_ref = None, None
    _lk_cont = (_learned_kernels_continental(data, prior_scale)
                if _LK.get("enabled") and _LK.get('family') == 'continental' else None)   # learnk: sampled before the fields
    _pathop = None
    if _lk_cont is not None and str(_LK.get("zdisp_mode", "nodes")) == "pathkernel":
        _pathop = _lk_pathop(data, _lk_cont)
    elif _lk_cont is not None and _LK.get("zdisp_nodes"):
        _zd_in, _zd_ref = _lk_zdisp(data, _lk_cont['juv_logb'])
    _pathop_n = None
    if _lk_cont is not None and 'juv_real_n' in _lk_cont:   # patch_natk: path kernels of the native pieces
        if _pathop is None or _PCPK.get("enabled") or HABITAT_SHRINK or TREND_ROUTING or K_DISC:
            raise NotImplementedError("patch_natk needs zdisp_mode pathkernel, no pcpk / habitat shrink / trend routing / k_discrepancy")
        _pathop_n = _lk_pathop(data, dict(juv_real=_lk_cont['juv_real_n'], ad_pieces_real=_lk_cont['ad_pieces_real_n']), '_n')
    _pcpk_in = None   # patch_pcpk1125
    if _PCPK.get("enabled"):
        if _pathop is None or 'jseg0' not in _pathop:
            raise NotImplementedError("path_compounding_pk needs learned_kernel.zdisp_mode pathkernel")
        _lam_pk = (numpyro.deterministic("pcpk_lambda", jnp.asarray(PINNED["pcpk_lambda"])) if "pcpk_lambda" in PINNED
                   else numpyro.sample("pcpk_lambda", dist.HalfNormal(float(_PCPK.get("lambda_scale", 0.25)) * prior_scale)))
        _pcpk_in = (_lam_pk, _pathop['seg_len'], _pathop['jseg_n'])
    _herr_in = None
    if __import__('os').environ.get('HOUFIN_HERR') == '1':   # patch_herr 12-18
        _hb = np.load(__import__('os').environ['HOUFIN_HERR_BASIS'])
        _hk = int(__import__('os').environ.get('HOUFIN_HERR_K', _hb['V'].shape[1])); _hsc = float(__import__('os').environ.get('HOUFIN_HERR_SCALE', '1'))
        _hPhi, _hV = jnp.asarray(_hb['Phi']), jnp.asarray(_hb['V'][:, :_hk])
        _ha = numpyro.sample('herr_a_raw', dist.Normal(0.0, 1.0).expand([_hPhi.shape[1], _hk]).to_event(2)) * (_hsc * jnp.asarray(_hb['sd_static'][:_hk]))
        _hg = numpyro.sample('herr_g_raw', dist.Normal(0.0, 1.0).expand([_hPhi.shape[1], _hk]).to_event(2)) * (_hsc * jnp.asarray(_hb['sd_drift'][:_hk]))
        _herr_in = (_hPhi @ (_ha @ _hV.T), _hPhi @ (_hg @ _hV.T), jnp.asarray(_hb['tau']), float(_hb['tau_ref']))
        numpyro.deterministic('herr_static_rms', jnp.sqrt(jnp.mean(jnp.sum(_herr_in[0] ** 2, -1))))
        numpyro.deterministic('herr_drift_rms', jnp.sqrt(jnp.mean(jnp.sum(_herr_in[1] ** 2, -1))))
    def _pas(_po):
      return project_and_scatter_age_structured(
        time, Ny, Nx, land_rows, land_cols,
        data['Z_gathered'], (_zd_in if _zd_in is not None else data['Z_disp_gathered']),
        data['disease_timestep'], disease,
        priors['beta_s'], priors['beta_r'], priors['beta_k'], priors['beta_sj'],
        data['k_trend_basis'], priors['w_k_trend'],
        priors['alpha_a'], priors['gamma_a'],
        priors['alpha_j'], priors['gamma_j'],
        priors['alpha_f'], priors['gamma_f'],
        priors['alpha_k'], priors['gamma_k'],
        k_link=k_link,
        capacity=crowding_capacity if _K_FORM == "crowding" else None,
        z_center=z_center,
        juvenile_ratio=JUVENILE_RATIO,
        disease_target=DISEASE_TARGET,
        z_shrink=(numpyro.sample("habitat_change_eta", dist.Beta(
            float(_HABCHG.get("eta_a", 2.0)), float(_HABCHG.get("eta_b", 2.0))))
            if HABITAT_SHRINK else None),
        Z_mean=data.get("Z_mean"), Z_disp_mean=data.get("Z_disp_mean"),
        field_drift=field_drift,
        covariate_drift=covariate_drift_in,
        st_correction=st_in,
        split_readout=((data['Z_ref'], (_zd_ref if _zd_in is not None else data['Z_disp_ref']),
                        (priors['beta_s_w'], priors['beta_r_w'], priors['beta_k_w'], priors['beta_sj_w']))
                       if SPLIT_READOUT else None),
        journey=journey_in,
        compounding=compounding_in,
        fmax_calendar=calendar_in,
        k_discrepancy=((data['trend_region'], _kdisc_D(data)) if K_DISC else None),
        trend_routing=((data['trend_zdev'], data['trend_region'], _trend_eta(data))
                       if TREND_ROUTING else None),
        path_op=_po,
        compounding_pk=_pcpk_in,
        herr=_herr_in,
        floor_k=((float(__import__('os').environ['HOUFIN_FLOOR_N50']) * jnp.log(2.0) / priors['allee_gamma'])   # patch_floor1214: floor = m x n50 (internal units)
                 if __import__('os').environ.get('HOUFIN_FLOOR_N50') else None),
      )
    _fo = _pas(_pathop)
    Q_flat_n = Qa_flat_n = None
    if _pathop_n is not None:   # patch_natk: journey survival of the native pieces (fields identical, only Q / Qa used)
        _fo_n = _pas(_pathop_n)
        Q_flat_n, Qa_flat_n = _fo_n[4], _fo_n[6]
    Sa_flat, Sj_flat, Fmax_flat, K_flat, Q_flat, Kbase_flat = _fo[:6]
    Qa_flat = _fo[6] if ADULT_JOURNEY else None   # code_mv adult journey factor (time, N_land, K)
    # manifold_prior.coupling_priors (2026-11-08, user: strong prior on survival-K coupling, both "similar environmental
    # responses and similar final correlation"). The r parameter does not bind -- the realised Sa-K coefficient cosine
    # stayed ~.5 at r = .95 because the factor norms are free -- so these act on REALISED quantities, Fisher-z normal:
    #   coef: cosine of the Sa and K coefficient vectors;  map: land-cell correlation of their reference habitat
    #   predictors (Z_ref centred) . beta.  {"coef": {"mean": .9, "sd": .1}, "map": {...}}; either may be omitted.
    # Penalties on derived quantities: fine for MAP; under HMC the effective prior is their product with the factor priors.
    # "pairs" (optional): which field pairs, as [i, j] over [Sa, Fmax, K, Sj] or "all" (the 6 pairs); default [[0, 2]]
    # (Sa-K). The Sa-K pair keeps its original site names (coupling_*_s_k / coupling_*_prior) so readouts are unchanged.
    _cp = _MANIFOLD_PRIOR.get("coupling_priors")
    if _MANIFOLD_FORM == "field_corr":
        # field_corr REPLACES the coefficient-cosine / map coupling priors (both ignored under this form): a FLOOR on atanh(rho_j) (one_sided, default) or
        # Normal(atanh(target), sd) for rho_j = the field-scale correlation of adult survival's and K's local predictors with
        # the common habitat score H (fecundity's predictor), over all land cell-years, era-weighted (data['field_corr_Sigma']).
        _cp = None
        if 'field_corr_Sigma' not in data:
            raise ValueError("manifold_prior.form field_corr needs data['field_corr_Sigma'] (data_loading)")
        _Sig = jnp.asarray(data['field_corr_Sigma'])
        _c_all = priors['_field_corr_c']; _c_h = _c_all[-1]
        _fct, _fcs = float(_FIELD_CORR.get("target", 0.95)), float(_FIELD_CORR.get("sd", 0.1))
        _PW = dict(_FIELD_CORR.get("pairwise") or {})
        if _PW:   # code_fdec1121 pairwise floors (diagnostic)
            assert _FC_ALL, "pairwise needs free_fields all"
            _pwt = dict(_PW.get("targets") or {}); _pws = float(_PW.get("sd", _fcs))
            for _i in range(4):
                for _j in range(_i + 1, 4):
                    _pn = f"{_FC_NAMES[_i]}-{_FC_NAMES[_j]}"
                    _rr = numpyro.deterministic(f"field_corr_pair_{_pn}", field_scale_correlation(_Sig, _c_all[_i], _c_all[_j]))
                    _zp = (jnp.arctanh(jnp.clip(_rr, -1.0 + 1e-12, 1.0 - 1e-12)) - math.atanh(float(_pwt.get(_pn, _PW.get("default_target", 0.95))))) / _pws
                    _zp = jnp.minimum(_zp, 0.0)
                    numpyro.deterministic(f"field_corr_paircost_{_pn}", 0.5 * _zp ** 2)
                    numpyro.factor(f"field_corr_pairprior_{_pn}", -0.5 * _zp ** 2)
        for _nm, _c in zip(_FC_NAMES, _c_all[:-1]):
            _rho = numpyro.deterministic(f"field_corr_rho_{_nm}", field_scale_correlation(_Sig, _c, _c_h))
            _HF = dict(_PW.get("h_floor") or {}) if _PW else {}
            if _PW and not _HF:
                continue
            _zz = jnp.arctanh(jnp.clip(_rho, -1.0 + 1e-12, 1.0 - 1e-12))
            if _HF:   # code_pwh1122
                _dz = (_zz - math.atanh(float(dict(_HF.get("targets") or {}).get(_nm, _HF.get("default_target", _fct))))) / float(_HF.get("sd", _fcs))
            else:
                _dz = (_zz - math.atanh(_fct)) / _fcs
            if _FIELD_CORR.get("one_sided", True):
                # FLOOR (coordinator correction 11-13): zero cost at rho >= target; the two-sided form penalised rho -> 1
                # without bound (exactly shared adult survival cost 693 nats at rho .99997). C1 at the hinge.
                _dz = jnp.minimum(_dz, 0.0)
            _lp = -0.5 * _dz ** 2
            numpyro.deterministic(f"field_corr_cost_{_nm}", -_lp)
            if _FIELD_CORR.get("prior_enabled", True):
                numpyro.factor(f"field_corr_prior_{_nm}", _lp)
    if _FEC_FREE.get("enabled"):   # code_fdec1121 floor prior on corr(fecundity predictor, adult-survival predictor)
        _Sgf = jnp.asarray(data['field_corr_Sigma']); _cf, _cfh = priors['_fec_free_c']
        _rf = numpyro.deterministic("fec_free_rho", field_scale_correlation(_Sgf, _cf, _cfh))
        _dzf = (jnp.arctanh(jnp.clip(_rf, -1.0 + 1e-12, 1.0 - 1e-12)) - math.atanh(float(_FEC_FREE.get("target", 0.95)))) / float(_FEC_FREE.get("sd", 0.1))
        if _FEC_FREE.get("one_sided", True):
            _dzf = jnp.minimum(_dzf, 0.0)
        numpyro.deterministic("fec_free_cost", 0.5 * _dzf ** 2)
        numpyro.factor("fec_free_prior", -0.5 * _dzf ** 2)
    if _cp:
        _B = [priors['beta_s'], priors['beta_r'], priors['beta_k'], priors['beta_sj']]
        _pairs = _cp.get("pairs", [[0, 2]])
        if _pairs == "all":
            _pairs = [[i, j] for i in range(4) for j in range(i + 1, 4)]
        _FN = "srkj"   # Sa, Fmax (r), K, Sj

        def _zpen(c, spec):
            # "one_sided": penalise only correlations BELOW the target (a floor on coupling; 1 is free). The two-sided
            # Fisher-z normal penalises c -> 1 without bound, i.e. it would force identical fields apart to ~mean.
            z = jnp.arctanh(jnp.clip(c, -0.999999, 0.999999))
            d = (z - math.atanh(float(spec["mean"]))) / float(spec["sd"])
            if spec.get("one_sided"):
                d = jnp.minimum(d, 0.0)
            return -0.5 * d ** 2
        if "map" in _cp:
            if 'Z_ref' not in data:
                raise ValueError("coupling_priors.map needs data['Z_ref'] (readout.split)")
            _Zc = data['Z_ref'] - jnp.mean(data['Z_ref'], axis=0)
        for _i, _j in _pairs:
            _sfx = "s_k" if (_i, _j) == (0, 2) else f"{_FN[_i]}_{_FN[_j]}"
            _psfx = "" if (_i, _j) == (0, 2) else f"_{_sfx}"
            _bi, _bj = _B[_i], _B[_j]
            if "coef" in _cp:
                _cos = _bi @ _bj / jnp.sqrt((_bi @ _bi) * (_bj @ _bj) + 1e-12)
                numpyro.deterministic(f"coupling_coef_cos_{_sfx}", _cos)
                numpyro.factor(f"coupling_coef_prior{_psfx}", _zpen(_cos, _cp["coef"]))
            if "map" in _cp:
                _hi, _hj = _Zc @ _bi, _Zc @ _bj
                _mc = _hi @ _hj / jnp.sqrt((_hi @ _hi) * (_hj @ _hj) + 1e-12)
                numpyro.deterministic(f"coupling_map_corr_{_sfx}", _mc)
                numpyro.factor(f"coupling_map_prior{_psfx}", _zpen(_mc, _cp["map"]))
    if BAND_WEIGHTS:
        _nb = data['juvenile_fft_kernel_stack'].shape[0] // 4
        band_logw = numpyro.sample("dispersal_band_logw", dist.Normal(
            0.0, float(_KERNEL_SPEC.get("band_logw_scale", 1.0)) * prior_scale).expand([_nb - 1]))
        if _KERNEL_SPEC.get("time_knots"):
            _B = jnp.asarray(data['band_time_B'], band_logw.dtype)   # built in data_loading (traced under refine)
            _dlt = numpyro.sample("dispersal_band_logw_time", dist.Normal(
                0.0, float(_KERNEL_SPEC.get("time_scale", 0.5)) * prior_scale).expand([_B.shape[1], _nb - 1]))
            _logw_t = numpyro.deterministic("dispersal_band_logw_t", band_logw[None, :] + _B @ _dlt)   # (time, nb-1)
            juv_w = jax.vmap(lambda lw: juvenile_band_weights(data['juvenile_fft_kernel_stack'], lw))(_logw_t)
            _mass = jnp.real(data['juvenile_fft_kernel_stack'][:, 0, 0])[None] * juv_w
            numpyro.deterministic("dispersal_band_mass_t", _mass.reshape(-1, 4, _nb).sum(1))
        else:
            juv_w = juvenile_band_weights(data['juvenile_fft_kernel_stack'], band_logw)
            _mass = jnp.real(data['juvenile_fft_kernel_stack'][:, 0, 0]) * juv_w
            numpyro.deterministic("dispersal_band_mass", _mass.reshape(4, _nb).sum(0))
    else:
        juv_w = None
    if DISEASE_TARGET == "survival":
        _tt = jnp.arange(time, dtype=Sa_flat.dtype)[:, None]
        disease_m_amp = numpyro.deterministic("disease_mortality_amp", jnp.where(
            _tt >= data['disease_timestep'],
            disease_mortality_amplitude(disease, _tt), 0.0))
    else:
        disease_m_amp = None

    gk_in = None
    if GROWTH_KERNEL:
        # population_model.growth_kernel: learned local rates. Coefficient fields per (year, land cell): eta (low-density
        # linear predictor), A (density-response coefficients, habitat-modulated) and, with the relative axis, k (the
        # habitat density scale). The recorded Sa_flat / Fmax_flat become the LOW-DENSITY (N -> 0) learned s0, rho0
        # (Sj_flat stays the mechanistic juvenile survival the dynamics still use), so Sa + Sj * Fmax is the potential
        # growth readers already compute.
        if VEIT_REPRO or SUBCELL or LINEAGE or OCCUPANCY or not YEARLING:
            raise NotImplementedError("growth_kernel: standard reproduction with yearling_breeding only")
        _gk_coefs = _gkm.sample_growth_kernel(_GK_SPEC, M, prior_scale)
        gk_in = _gkm.coefficient_fields(data['Z_gathered'], _gk_coefs, _GK_SPEC, z_center=z_center,
                                        Z_ref=data.get('Z_ref'))
        for _nm, _v in zip(("growth_eta_s", "growth_A_s", "growth_eta_r", "growth_A_r", "growth_k"), gk_in[:5]):
            if _v is not None:
                numpyro.deterministic(_nm, _v)
        _gk_s0, _gk_rho0 = _gkm.low_density_rates(gk_in)
        numpyro.deterministic("growth_lambda0", _gk_s0 + Sj_flat * _gk_rho0)

    _FO = dict(_POP_SPEC.get("field_override") or {})
    if _FO.get("enabled"):
        # code_mv DIAGNOSTIC replay (necessary vs convenient lambda change): replace Sa / Sj / Fmax where mask is set by the
        # values stored in the file (another fit's fields, same array shapes); everything else stays at this fit's values.
        _fz = np.load(_FO["file"]); _fm = jnp.asarray(_fz["mask"])
        _mk = lambda k: jnp.asarray(_fz[f"mask_{k}"]) if f"mask_{k}" in _fz.files else _fm   # optional per-field masks
        Sa_flat = jnp.where(_mk("Sa"), jnp.asarray(_fz["Sa"], Sa_flat.dtype), Sa_flat)
        Sj_flat = jnp.where(_mk("Sj"), jnp.asarray(_fz["Sj"], Sj_flat.dtype), Sj_flat)
        Fmax_flat = jnp.where(_mk("Fmax"), jnp.asarray(_fz["Fmax"], Fmax_flat.dtype), Fmax_flat)
    _LB = dict(_POP_SPEC.get("lambda_bend") or {})   # patch_bend1125
    if _LB.get("enabled"):
        if GROWTH_KERNEL:
            raise NotImplementedError("lambda_bend is not combined with growth_kernel")
        _kap = (numpyro.deterministic("lambda_bend_kappa", jnp.asarray(PINNED["lambda_bend_kappa"])) if "lambda_bend_kappa" in PINNED
                else numpyro.sample("lambda_bend_kappa", dist.Normal(0.0, float(_LB.get("scale", 0.3)) * prior_scale)))
        _lam_b = jnp.maximum(Sa_flat + Sj_flat * Fmax_flat, 1e-9)
        _sh = jnp.logaddexp(0.0, -10.0 * jnp.log(_lam_b)) / 10.0
        _sj_c = jnp.clip(Sj_flat, 1e-9, 1.0 - 1e-9)
        Sj_flat = jax.nn.sigmoid(jnp.log(_sj_c) - jnp.log1p(-_sj_c) + _kap * _sh)
    # Save fields for viz
    numpyro.deterministic("Sa_flat", _gk_s0 if GROWTH_KERNEL else Sa_flat)
    numpyro.deterministic("Sj_flat", Sj_flat)
    numpyro.deterministic("Fmax_flat", _gk_rho0 if GROWTH_KERNEL else Fmax_flat)
    numpyro.deterministic("K_flat", K_flat)
    numpyro.deterministic("K_base_flat", Kbase_flat)

    # NATIVE-RANGE SEED, as a fraction of LOCAL capacity in the first model year.
    # data['initpop_latent'] is a dimensionless SHAPE (core=1, margin=
    # initpop_seed.margin_fraction_of_core) marking WHERE the 1902 native range was --
    # the contrast is assumed, not measured, because an observed abundance ratio
    # double-counts the habitat gradient K_base already carries; the amplitude comes
    # from K_base itself, so the seed automatically tracks whatever capacity the
    # covariates imply for those cells.
    #
    # Why not an absolute value, and why not a fraction of the CONTINENTAL level:
    # both were tried today and both were wrong, in opposite directions, for the same
    # reason -- they compared the seed to the wrong K. An absolute 9.5 route counts is
    # ~33% of local capacity in the native core (observed 28.6 counts) and perfectly
    # sensible for a native range at equilibrium, but at INITIALIZATION AutoDelta sets
    # beta_k near its prior median so H_k ~ 0 and every cell has K = k_level = 2.1
    # counts: the seed is then 4.5x capacity, the density brake slams on, and step 0
    # of the fit scores badly. Rescaling to 10% of the CONTINENTAL level fixed step 0
    # but left the native core starting at <1% of its own local capacity. A fraction
    # of LOCAL K is correct at both ends: at step 0 local K = k_level so the seed is a
    # modest fraction of it, and at the optimum it scales with the fitted capacity of
    # those specific cells.
    #
    # The fraction is 1.0: a native range at equilibrium since long before 1902 starts
    # AT its capacity, not below it. Since dispersal_target_capacity_fraction is 0.8,
    # that puts the seed at N/K - 0.8 = +0.2 on the emigration logit, i.e. the native
    # range is a NET EXPORTER from year one. Deliberate: the thing to be explained is
    # that an exporting western population still did not cross the Great Plains for
    # eighty years, so the barrier has to be paid for by the pre-invasion pseudo-zeros
    # (bbs.py) and the covariates, not by a native range too weak to push.
    # Reuse native_shape (computed above, before the disease dict) rather than
    # re-slicing initpop_latent -- one array, two uses, so they cannot drift apart.
    _seed_flat = (native_shape * Kbase_flat[0]
                  * float(_INITPOP_SEED["core_fraction_of_local_capacity"]))
    initpop_seeded = numpyro.deterministic(
        "initpop_seeded",
        jnp.zeros((Ny, Nx)).at[land_rows, land_cols].set(_seed_flat))
    # Per-cell peak severity at MODERN capacity -- the model's falsifiable claim
    # about the epizootic. Density-dependent, so it must be evaluated against the
    # undepressed K_base (using the depressed K would be circular), and at a
    # specific year since K_base drifts with the continental trend.
    numpyro.deterministic("disease_severity_map",
                          disease_severity(disease, Kbase_flat[-1]))
    if PATH_FINE:   # refitfix 2: a zero-distance disperser is charged home survival exactly, as a stayer (both ages)
        if Qa_flat is None or GROWTH_KERNEL:
            raise NotImplementedError("refitfix PATH_FINE needs adult_journey and no growth_kernel")
        Q_flat = Q_flat.at[..., 0].set(Sj_flat)
        Qa_flat = Qa_flat.at[..., 0].set(Sa_flat)
        if Q_flat_n is not None:
            Q_flat_n = Q_flat_n.at[..., 0].set(Sj_flat)
            Qa_flat_n = Qa_flat_n.at[..., 0].set(Sa_flat)
    numpyro.deterministic("Q_flat", Q_flat)
    if Q_flat_n is not None:   # patch_natk: read by natal_lik and the BBL chain
        numpyro.deterministic("Q_flat_n", Q_flat_n)
        numpyro.deterministic("Qa_flat_n", Qa_flat_n)
    if Qa_flat is not None:   # code_mv adult journey: the banding terms (natal_lik, m-array) read the movers' survival here
        numpyro.deterministic("Qa_flat", Qa_flat)
    _res_in = None
    if ADULT_RES:   # resident share of recruits; the forward carries the classes, the banding terms mix over the latent type
        if Qa_flat is None or GROWTH_KERNEL or _os_sk.environ.get('HOUFIN_SETTLE_PERPIECE', '0') != '1':
            raise NotImplementedError("adult residents need adult_journey, no growth_kernel and SETTLE_PERPIECE")
        if _os_sk.environ.get('HOUFIN_ADULT_RES_RHOPIN', '') != '':
            _res_in = numpyro.deterministic('adult_res_rho', jnp.asarray(float(_os_sk.environ['HOUFIN_ADULT_RES_RHOPIN']), jnp.float64))
        elif 'adult_res_rho' in PINNED:
            _res_in = numpyro.deterministic('adult_res_rho', jnp.asarray(PINNED['adult_res_rho']))
        else:
            _res_in = numpyro.sample('adult_res_rho', dist.Beta(*ADULT_RES_BETA))

    # --- POC IDENTIFIABILITY CONSTRAINT: SITE-LEVEL EQUILIBRIUM AT K ---
    
    # The forward census order is survival, then reproduction by surviving
    # adults. Its local linearized matrix is [[Sa, Sj], [F*Sa, 0]].
    # Thus fecundity at lambda=1 is (1-Sa)/(Sa*Sj).
    if DD_SURVIVAL and not GROWTH_KERNEL:
        if VEIT_REPRO or SUBCELL:
            raise NotImplementedError("adult_survival_dd: standard / yearling reproduction only (not veit / subcell)")
        _dd_theta = numpyro.sample("dd_survival_share", dist.Beta(float(_DDS.get("theta_a", 1.0)), float(_DDS.get("theta_b", 1.0))))
        c_flat, F_at_K, lambda_K, rho_K, c_s_flat = equilibrium_age_quantities(
            Sa_flat, Sj_flat, Fmax_flat, K_flat, priors["allee_gamma"], dd_theta=_dd_theta)
        numpyro.deterministic("survival_dd_c", c_s_flat)
    else:
        c_flat, F_at_K, lambda_K, rho_K = equilibrium_age_quantities(
            Sa_flat, Sj_flat, Fmax_flat, K_flat, priors["allee_gamma"]
        )
        c_s_flat = None

    # Weak belief about the distribution of LOCAL age structure. Average over
    # cell-years first, then apply a fixed effective-sample power; never let grid
    # resolution manufacture millions of independent prior observations.
    age_cfg = data.get("age_structure_prior") or {}
    if not GROWTH_KERNEL and not NO_AGEPRIOR:   # growth_kernel: rho_K describes the (now unused) mechanistic rates; patch_pars2
        numpyro.factor(
            "local_age_structure_regularizer",
            age_structure_log_prior(
                rho_K,
                alpha=age_cfg.get("alpha", 1.01),
                beta=age_cfg.get("beta", 1.01),
                effective_sites=age_cfg.get("effective_sites", 100.0),
            ),
        )

    subcell_beta_k_t = priors['subcell_beta_k']
    subcell_sigma_s_t = None
    if SUBCELL:
        subcell_beta_k_t = jnp.broadcast_to(
            priors['subcell_beta_k'], (time, data['land_rows'].shape[0]))
        if "subcell_capacity_moderator" in data:
            subcell_beta_k_t = (subcell_beta_k_t + priors['subcell_beta_k_mod'] *
                                data["subcell_capacity_moderator"])
        subcell_beta_k_t = numpyro.deterministic("subcell_beta_k_t", subcell_beta_k_t)
        if priors['subcell_sigma_s'] is not None:
            sigma_base_t = (priors['subcell_sigma_s'][0] + priors['subcell_sigma_s'][1] *
                            (data["subcell_drift_g"] if "subcell_drift_g" in data else jnp.zeros(time)))
            subcell_sigma_s_t = jnp.broadcast_to(
                sigma_base_t[:, None], (time, data['land_rows'].shape[0]))
            if "subcell_survival_moderator" in data:
                subcell_sigma_s_t = (subcell_sigma_s_t + priors['subcell_sigma_s_mod'] *
                                     data["subcell_survival_moderator"])
            subcell_sigma_s_t = numpyro.deterministic("subcell_sigma_s_t", subcell_sigma_s_t)

    departure_scale = None
    if NATIVE_DEPARTURE and not NATIVE_LEAVE:
        # native_departure.pinned (2026-11-08, user): hold r at a fixed value (the BBL-calibrated prior centre) instead of
        # sampling it -- sampled here, outside sample_priors(), so pinned_sites would not reach it (cf. log_inv_total).
        if _NATDEP.get("pinned") is not None:
            r_nat = numpyro.deterministic("native_departure_r", jnp.asarray(float(_NATDEP["pinned"])))
        elif _NATDEP.get("exp_rate") is not None:
            # learnk 11-12 (user): prior AT nu = 0 (western birds no more sedentary than eastern ones) with a LINEAR cost
            # exp_rate nats per unit nu. Uniform(0, 1) site + factor; the factor also cancels the logit Jacobian that the
            # Laplace / MAP objective adds (-log nu(1 - nu)), so the MAP objective's nu prior is exactly exp_rate * nu.
            r_nat = numpyro.sample("native_departure_r", dist.Uniform(0.0, 1.0))
            _rc = jnp.clip(r_nat, 1e-12, 1.0 - 1e-12)
            numpyro.factor("native_departure_exp_prior", -float(_NATDEP["exp_rate"]) * r_nat
                           + (jnp.log(_rc) + jnp.log1p(-_rc) if _NATDEP.get("cancel_jacobian", True) else 0.0))
        else:
            r_nat = numpyro.sample("native_departure_r", dist.Beta(float(_NATDEP.get("beta_a", 1.5)),
                                                                   float(_NATDEP.get("beta_b", 1.5))))
        w_nat = jnp.asarray(native_departure_weight_grid(data['initpop_latent'])[land_rows, land_cols])   # code_nleave 11-20
        departure_scale = 1.0 - r_nat * w_nat
    s_j_in = None
    if DEPC_SJ_FREE:
        s_j_in = numpyro.deterministic("juv_departure_mult", jnp.exp(numpyro.sample(
            "juv_departure_logmult", dist.HalfNormal(float(_DEPC.get("prior_sd", 2.0))))))
    elif _DEPC.get("juvenile") == "sA":
        numpyro.deterministic("juv_departure_mult", jnp.asarray(float(_DEPC.get("s_j", 1.0))))
    _NA = dict(_POP_SPEC.get("natal_away") or {})
    if _NA.get("enabled"):
        # code_mv: movement-record reporting of re-encounters AWAY from the banding cell relative to the banding cell itself,
        # log k = lo + (hi - lo) q, q ~ Beta(a, b) (default [-3, 3], Beta(2, 2): MAP-effective mode at 0 = the old reporting)
        for _ak in ("juv", "ad"):
            _lo, _hi = float(_NA.get("lo", -3.0)), float(_NA.get("hi", 3.0)); _bb = _NA.get("beta", [2.0, 2.0])
            _q = numpyro.sample(f"natal_away_q_{_ak}", dist.Beta(float(_bb[0]), float(_bb[1])))
            numpyro.deterministic(f"natal_away_logk_{_ak}", _lo + (_hi - _lo) * _q)
    if ENCOUNTER_TYPE:
        # code_mv 2026-11-13 (user-approved): mixed encounter types in the movement records (joint live-recapture / dead-recovery
        # practice). ONE home-detection log ratio for LIVE recaptures by banding / scientific operations, shared by both ages:
        # delta = log(detection at the banding cell / elsewhere) >= 0, half-normal prior; public reports get no home/away term.
        # Replaces natal_away (per-age away ratio) and the records-only adult stay factor (laplace_fit_diag drops it).
        if _NA.get("enabled"):
            raise ValueError("population_model.encounter_type replaces natal_away: disable natal_away")
        if _LEFF.get("enabled"):   # patch_leff1127: effort-driven live reporting replaces delta
            numpyro.sample("live_effort_log_half", dist.Normal(float(np.log(float(_LEFF.get("half_median", 12.0)))), float(_LEFF.get("half_sd_log", 1.0))))
            numpyro.sample("live_effort_logit_floor", dist.Normal(float(_LEFF.get("floor_logit_mu", -2.944)), float(_LEFF.get("floor_logit_sd", 1.0))))
        elif str(_ENC.get("prior", "halfnormal")) == "lognormal":   # patch_dlogn1127
            numpyro.sample("natal_live_home_delta", dist.LogNormal(float(np.log(float(_ENC["median"]))), float(_ENC["sd_log"])))
        else:
            numpyro.sample("natal_live_home_delta", dist.HalfNormal(float(_ENC.get("delta_sd", 2.0))))
    _RH = dict(_POP_SPEC.get("report_hyde") or {})
    if _RH.get("enabled"):
        # code_mv: reporting slope on log1p human density at the recovery site (m-array 'bbl', movement records 'natal')
        if RH_ONE:   # patch_pars2: ONE slope for BBL dead recoveries and natal public reports (rh_q_bbl's prior)
            _v = _RH.get("bbl", 0.0)
            if not (isinstance(_v, dict) and _v.get("beta") is not None):
                raise ValueError("HOUFIN_RH_ONE needs report_hyde.bbl with a beta prior")
            _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
            _q = numpyro.sample("rh_q_report", dist.Beta(float(_v["beta"][0]), float(_v["beta"][1])))
            numpyro.deterministic("report_hyde_beta_bbl", _lo + (_hi - _lo) * _q)
            numpyro.deterministic("report_hyde_beta_natal", _lo + (_hi - _lo) * _q)
        for _nm in (() if RH_ONE else ("bbl", "natal")):
            _v = _RH.get(_nm, 0.0)
            if isinstance(_v, dict) and _v.get("beta") is not None:
                _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
                _q = numpyro.sample(f"rh_q_{_nm}", dist.Beta(float(_v["beta"][0]), float(_v["beta"][1])))
                numpyro.deterministic(f"report_hyde_beta_{_nm}", _lo + (_hi - _lo) * _q)
            else:
                numpyro.deterministic(f"report_hyde_beta_{_nm}", jnp.asarray(float(_v["init"] if isinstance(_v, dict) else _v)))
    sort_in = None
    _SRT = dict(_POP_SPEC.get("spatial_sorting") or {})
    if _SRT.get("enabled"):   # patch_sort1125
        if _lk_cont is None:
            raise NotImplementedError("spatial_sorting needs the continental learned kernels")
        _st = jnp.asarray(_lk_cont['juv_real'], jnp.float64); _Ly, _Lx = _st.shape[-2:]
        _iy, _ix = np.arange(_Ly), np.arange(_Lx)
        _dkm = jnp.asarray(54.0 * np.sqrt(np.where(_iy < _Ly // 2, _iy, _iy - _Ly)[:, None] ** 2 + np.where(_ix < _Lx // 2, _ix, _ix - _Lx)[None, :] ** 2))
        _mk = jnp.sum(_st, axis=(1, 2)); _mk = _mk / jnp.sum(_mk)
        _Lk = jnp.sum(_st * _dkm[None], axis=(1, 2)) / jnp.maximum(jnp.sum(_st, axis=(1, 2)), 1e-300)
        _lL = jnp.log(jnp.maximum(_Lk, 1.0)); _mu = jnp.sum(_mk * _lL); _sd = jnp.sqrt(jnp.sum(_mk * (_lL - _mu) ** 2)) + 1e-9
        _uk = numpyro.deterministic("sort_u", (_lL - _mu) / _sd); numpyro.deterministic("sort_m", _mk)
        _ss = (numpyro.deterministic("sort_s", jnp.asarray(PINNED["sort_s"])) if "sort_s" in PINNED
               else numpyro.sample("sort_s", dist.Normal(0.0, float(_SRT.get("s_scale", 0.3)) * prior_scale)))
        sort_in = (_ss, _uk, _mk)
    adv_in = None
    if _ADV.get("enabled"):   # patch_adv1125
        _al = (numpyro.deterministic("adv_a_logit", jnp.asarray(PINNED["adv_a_logit"])) if "adv_a_logit" in PINNED
               else numpyro.sample("adv_a_logit", dist.Normal(float(_ADV.get("a_logit_loc", -3.0)), float(_ADV.get("a_logit_sd", 1.0)) * prior_scale)))
        _ak = (numpyro.deterministic("adv_kappa", jnp.asarray(PINNED["adv_kappa"])) if "adv_kappa" in PINNED
               else numpyro.sample("adv_kappa", dist.HalfNormal(float(_ADV.get("kappa_scale", 2.0)) * prior_scale)))
        adv_in = (numpyro.deterministic("adv_a", jax.nn.sigmoid(_al)), _ak)
    habk_in = None
    if _HABK.get("enabled"):   # patch_habk1125
        if ATTRACTION:
            raise NotImplementedError("habitat_kernel is not combined with settlement_attraction")
        _hb = (numpyro.deterministic("habk_beta", jnp.asarray(PINNED["habk_beta"])) if "habk_beta" in PINNED
               else numpyro.sample("habk_beta", dist.Normal(float(_HABK.get("beta_loc", 0.0)), float(_HABK.get("beta_sd", 0.5)) * prior_scale)))
        habk_in = (_hb, float(_HABK.get("scale_km", 0.0) or 0.0))
    settle_in = None
    if SETTLE_MORT:   # patch_settle1125
        settle_in = (numpyro.deterministic("settle_mort_m", jnp.asarray(PINNED["settle_mort_m"])) if "settle_mort_m" in PINNED
                     else numpyro.sample("settle_mort_m", dist.HalfNormal(float(_SMO.get("m_scale", 0.5)) * prior_scale)))
    from src.model import age_forward as _afm
    if _afm.DEPF_ON:
        # code_mv departure forms: each parameter pinned (float) or learned on a bounded scale, value = lo + (hi - lo) q,
        # q ~ Beta(a, b) (the fit adds the logit Jacobian, so the MAP prior on q is Beta(a + 1, b + 1)).
        _vec = []
        for _ak, _f, _d in (('juv', _afm.DEPF_JUV, _afm._DEPF_JD), ('ad', _afm.DEPF_AD, _afm._DEPF_AD)):
            _sl = _afm.DEPF_SLOTS[_f]
            _elseL = (NATIVE_LEAVE and _NLV.get("else_param") == "leave" and _NLV.get(f"else_{_ak}") is not None)
            if _elseL and _f not in ('const', 'negdd', 'colage', 'logis'):   # patch_ddlogis
                raise NotImplementedError(f"native_leave.else_param = leave supports const / negdd, not {_f}")
            _i0 = len(_vec)
            for _i in range(2):
                if _i >= len(_sl):
                    _vec.append(jnp.asarray(0.0)); continue
                _v = _d.get(_sl[_i])
                if _elseL and _i == 0:   # code_nleave 11-20: level derived from the sampled outside leaving (after slot 1)
                    _vec.append(None); continue
                if isinstance(_v, dict) and _v.get('beta') is not None:
                    _lo, _hi = float(_v.get('lo', 0.0)), float(_v.get('hi', 1.0))
                    _q = numpyro.sample(f"depf_q_{_ak}_{_sl[_i]}", dist.Beta(float(_v['beta'][0]), float(_v['beta'][1])))
                    _val = _lo + (_hi - _lo) * _q
                else:
                    _val = jnp.asarray(float(_v['init'] if isinstance(_v, dict) else _v))
                _vec.append(numpyro.deterministic(f"depf_{_ak}_{_sl[_i]}", _val))
            if _elseL:
                if _lk_cont is None or f'own_{_ak}' not in _lk_cont:
                    raise NotImplementedError("else_param = leave needs the continental learned kernels")
                _ea, _eb = [float(v) for v in _NLV[f"else_{_ak}"]]
                _Lo = numpyro.sample(f"else_leave_{_ak}", dist.InverseGamma(_ea, _eb))
                _A1X[('out', _ak)] = (_Lo, _ea, _eb, False)
                if POP_LEAVE_PRIOR and _ak == 'ad' and PSI_ANNUAL:   # B1: (1 - Rbar) after the forward
                    _A1X[('out', _ak)] = (_Lo, _ea, _eb, True)
                elif POP_LEAVE_PRIOR and _ak == 'ad':   # patch_popleave 12-04: the prior is on ALL adults, L_pop = (1 - psi) L_mobile;
                    # density IG(L_pop; a, b) as a factor on (L_mobile, psi) beside psi's Beta(14, 6); no Jacobian (prior on a derived quantity)
                    _Lp = numpyro.deterministic('else_leave_pop_ad', (1.0 - _res_in) * _Lo)
                    numpyro.factor('else_leave_pop_ad_prior', dist.InverseGamma(_ea, _eb).log_prob(jnp.maximum(_Lp, 1e-9))
                                   - dist.InverseGamma(_ea, _eb).log_prob(_Lo))
                    _A1X[('out', _ak)] = (_Lp, _ea, _eb, False)
                _c = _Lo / jnp.maximum(1.0 - _lk_cont[f'own_{_ak}'], 1e-6)
                if _f == 'negdd':
                    _c = _c * jnp.exp(_vec[_i0 + 1])
                _vec[_i0] = numpyro.deterministic(f"depf_{_ak}_{_sl[0]}", jnp.clip(_c, 1e-6, 1.0 - 1e-6))
        s_j_in = numpyro.deterministic("depf_vec", jnp.stack([jnp.asarray(x, jnp.float64) for x in _vec]))
        # code_prior 11-18 (user: PRIORS ON CELL-LEAVING, not on departure): population_model.leave_prior {"enabled",
        # "juv": [mean, sd], "ad": [mean, sd], "gap": [mean, sd]} on the introduced-range probability that a bird leaves its
        # 54-km cell = departure (form at x = 1) x (1 - own-cell share of the learned unit-mass master kernel):
        # logit(leave_juv) ~ N(logit juv_mean, sd), logit(leave_ad) ~ N(logit ad_mean, sd), logit(leave_juv) - logit(leave_ad)
        # ~ N(gap_mean, gap_sd). Records (natal_records_..._nativeadult): juveniles .36, adults .16 -> gap 1.06. Off = current.
        if NATIVE_LEAVE:   # code_nleave 11-20: native-core cell-leaving priors; nu derived per age (see patch_nleave.py)
            if not NATIVE_DEPARTURE or _lk_cont is None or 'own_juv' not in _lk_cont:
                raise NotImplementedError("native_leave needs native_departure.enabled and the continental learned kernels")
            _one = jnp.ones(())
            _pc = (_afm.depf_p(_afm.DEPF_JUV, _one * _afm.depf_xref(_afm.DEPF_JUV), s_j_in[0], s_j_in[1], jnp.zeros(()) if _afm.DEPF_JUV == 'colage' else None),
                   _afm.depf_p(_afm.DEPF_AD, _one * _afm.depf_xref(_afm.DEPF_AD), s_j_in[2], s_j_in[3]))   # patch_colage1125b; patch_ddlogis: p at x0
            _w = jnp.asarray(native_departure_weight_grid(data['initpop_latent'])[land_rows, land_cols])   # code_nleave 11-20
            _sc = []
            for _ak, _p, _own in (('juv', _pc[0], _lk_cont['own_juv']), ('ad', _pc[1], _lk_cont['own_ad'])):
                _al, _be = [float(v) for v in _NLV[_ak]]
                _L = numpyro.sample(f"native_leave_{_ak}", dist.InverseGamma(_al, _be))
                _A1X[('nat', _ak)] = (_L, _al, _be, False)
                if POP_LEAVE_PRIOR and _ak == 'ad' and PSI_ANNUAL:   # B1: (1 - Rbar) after the forward
                    _A1X[('nat', _ak)] = (_L, _al, _be, True)
                elif POP_LEAVE_PRIOR and _ak == 'ad':   # patch_popleave 12-04: the prior is on ALL adults, L_pop = (1 - psi) L_mobile;
                    # density IG(L_pop; a, b) as a factor on (L_mobile, psi) beside psi's Beta(14, 6); no Jacobian (prior on a derived quantity)
                    _Lp = numpyro.deterministic('native_leave_pop_ad', (1.0 - _res_in) * _L)
                    numpyro.factor('native_leave_pop_ad_prior', dist.InverseGamma(_al, _be).log_prob(jnp.maximum(_Lp, 1e-9))
                                   - dist.InverseGamma(_al, _be).log_prob(_L))
                    _A1X[('nat', _ak)] = (_Lp, _al, _be, False)
                _d = numpyro.deterministic(f"native_depart_{_ak}", jnp.clip(_L / jnp.maximum(1.0 - _lk_cont.get(f'own_{_ak}_n', _own), 1e-6), 1e-6, 1.0 - 1e-6))
                _nu = numpyro.deterministic(f"native_nu_{_ak}", 1.0 - _d / jnp.maximum(_p, 1e-9))
                _sc.append(1.0 - _nu * _w)
                _Le = numpyro.deterministic(f"native_else_leave_{_ak}", _p * (1.0 - _own))
                if _NLV.get(f"else_{_ak}") is not None and _NLV.get("else_param") != "leave":   # code_nleave 11-20 (user): IG factor path
                    _ea, _eb = [float(v) for v in _NLV[f"else_{_ak}"]]
                    numpyro.factor(f"native_else_leave_prior_{_ak}", dist.InverseGamma(_ea, _eb).log_prob(jnp.maximum(_Le, 1e-9)))
            departure_scale = (_sc[0], _sc[1])
        _LVP = dict(_POP_SPEC.get("leave_prior") or {})
        if _LVP.get("enabled"):
            if _lk_cont is None or 'own_juv' not in _lk_cont:
                raise NotImplementedError("leave_prior needs the continental learned kernels")
            _one = jnp.ones(())
            _dj = _afm.depf_p(_afm.DEPF_JUV, _one, s_j_in[0], s_j_in[1], jnp.zeros(()) if _afm.DEPF_JUV == 'colage' else None)   # patch_colage1125b
            _da = _afm.depf_p(_afm.DEPF_AD, _one, s_j_in[2], s_j_in[3])
            _lj = numpyro.deterministic("leave_juv", _dj * (1.0 - _lk_cont['own_juv']))
            _la = numpyro.deterministic("leave_ad", _da * (1.0 - _lk_cont['own_ad']))
            _lg = lambda q: jnp.log(jnp.clip(q, 1e-9, 1 - 1e-9)) - jnp.log1p(-jnp.clip(q, 1e-9, 1 - 1e-9))
            _jm, _jsd = [float(v) for v in _LVP.get("juv", [0.36, 0.6])]
            _am, _asd = [float(v) for v in _LVP.get("ad", [0.16, 0.6])]
            _gm, _gsd = [float(v) for v in _LVP.get("gap", [1.06, 0.5])]
            _zj = (_lg(_lj) - _lg(jnp.asarray(_jm))) / _jsd
            _za = (_lg(_la) - _lg(jnp.asarray(_am))) / _asd
            _zg = (_lg(_lj) - _lg(_la) - _gm) / _gsd
            numpyro.deterministic("leave_prior_z", jnp.stack([_zj, _za, _zg]))
            numpyro.factor("leave_prior", -0.5 * (_zj ** 2 + _za ** 2 + _zg ** 2))
    if DEPARTURE_GLOBAL:
        g_dep = numpyro.sample("departure_global_g", dist.Beta(float(_DEPG.get("beta_a", 4.0)), float(_DEPG.get("beta_b", 4.0))))
        if isinstance(departure_scale, tuple):
            raise NotImplementedError("departure_global with native_leave")
        departure_scale = (departure_scale if departure_scale is not None else jnp.ones_like(native_shape)) * g_dep
    attraction_in = None
    if ATTRACTION:
        if "settlement_attraction_a" in PINNED:
            a_attr = numpyro.deterministic("settlement_attraction_a", jnp.asarray(PINNED["settlement_attraction_a"]))
        else:
            a_attr = numpyro.sample("settlement_attraction_a",
                                    dist.HalfNormal(float(_ATTR.get("a_scale", 0.25)) * prior_scale))
        eps_attr = float(_ATTR.get("eps", 0.1))
        attraction_in = (a_attr, eps_attr, bool(_ATTR.get("adults", True)))
        # readout: attractiveness of a front cell (N/K = .01, .05) relative to a full one, and mate-finding success there
        # under the fitted Allee (relative form): the two clumping assumptions read together (plan, E079 note)
        _xf = jnp.asarray([0.01, 0.05])
        numpyro.deterministic("attraction_front_weight", jnp.exp(a_attr * (jnp.log(eps_attr + _xf) - jnp.log(eps_attr + 1.0))))
        numpyro.deterministic("attraction_front_mate_success", _af_allee.allee_mated_fraction(
            priors['allee_gamma'] * (_xf if ALLEE_RELATIVE else _xf * jnp.mean(Kbase_flat))))
    directional_in = None
    if DIRECTIONAL_CHOICE:
        if "directional_choice_kappa" in PINNED:
            kappa = numpyro.deterministic("directional_choice_kappa", jnp.asarray(PINNED["directional_choice_kappa"]))
        else:
            kappa = numpyro.sample("directional_choice_kappa",
                                   dist.HalfNormal(float(_DIRCH.get("kappa_scale", 0.3)) * prior_scale))
        if str(_LK.get("zdisp_mode", "nodes")) == "pathkernel":
            raise NotImplementedError("directional_choice reads stored Z_disp; not combined with zdisp_mode pathkernel")
        _Zd = data['Z_disp_gathered']
        _bj = (priors['gamma_j'] * priors['beta_sj']).astype(_Zd.dtype)
        _ba = (priors['gamma_a'] * priors['beta_s']).astype(_Zd.dtype)

        def _ahead(t):     # per-year slices, as project_and_scatter reads Z_disp (time, N_land, K)
            zt = jnp.take(_Zd, t, axis=0)
            return jnp.dot(zt, _bj) + (jnp.dot(zt, _ba) if JUVENILE_RATIO else 0.0)
        _sig = jax.lax.map(_ahead, jnp.arange(time)).astype(Fmax_flat.dtype)
        _mass = jnp.real(data['juvenile_fft_kernel_stack'][:, 0, 0]).astype(Fmax_flat.dtype)
        directional_in = _af_allee.directional_choice_weights(_sig, _mass, kappa)
        numpyro.deterministic("directional_choice_mean_abs_dev", jnp.mean(jnp.abs(directional_in - 1.0)))
    _F_sim = Fmax_flat * jnp.exp(process_noise) if (process_noise is not None and PN_TARGET == "fecundity") else Fmax_flat
    _pn_groups = None
    if process_noise is not None and str(_PN.get("conserve", "none")) != "none":
        _pn_groups = (data['pn_groups'], int(data['pn_n_groups']))

    # population_model.kernel_ramp (ROBUST lever A, default off): eastern-origin juveniles move from the base kernel to
    # the alternate stack on a logistic in calendar year, s(t) = share_max * sigmoid((year - mid) / width); mid learned
    # (Normal(mid_year_loc, mid_year_scale)). Evidence: BBL eastern summer->winter displacement 1960s -> 1980s.
    _KR = dict(_POP_SPEC.get("kernel_ramp") or {})
    kernel_ramp_in = None
    # population_model.region_kernels (regk 2026-11-11, default off): western / eastern BBL-fitted kernels, origin mask
    # regk_mW (Ny, Nx); juvenile stack = regk_n_west western pieces + eastern pieces; adult_fft_kernel = western adult,
    # adult_fft_kernel_E = eastern adult (inputs from regk_build.py; data_loading checks the input carries them).
    _RGK = dict(_POP_SPEC.get("region_kernels") or {})
    region_in = None
    _kern = dict(ad=data['adult_fft_kernel'], juv=data['juvenile_fft_kernel_stack'], ade=data['adult_edge_correction'],
                 juve=data['juvenile_edge_correction_stack'], adE=data.get('adult_fft_kernel_E'), adeE=data.get('adult_edge_correction_E'))
    if _LK.get("enabled"):   # population_model.learned_kernel (nucal 2026-11-12, diagnostic): kernel scales / shapes as parameters
        _kern.update({k: v for k, v in _lk_cont.items() if k != 'juv_logb'} if _lk_cont is not None
                     else _learned_kernels(data, prior_scale))
    if _RGK.get("enabled"):
        region_in = (data['regk_mW'], int(data['regk_n_west']), _kern['adE'], _kern['adeE'])
    natk_in = None
    if Q_flat_n is not None:   # patch_natk: (iota grid, native juvenile stack, edges, adult kernel, edge, Q, Qa)
        natk_in = (jnp.asarray(native_departure_weight_grid(data['initpop_latent'])), _kern['juv_n'], _kern['juve_n'],
                   _kern['ad_n'], _kern['ade_n'], Q_flat_n, Qa_flat_n)
    colon_clock_in = None
    urban_mating_in = None
    if URBAN_MATING:   # population_model.urban_mating (FINAL ROUND 2026-11-06): birds concentrate in built-up slices
        urban_mating_in = (data['um_u'], data['um_a'],
                           numpyro.sample("urban_mating_b", dist.HalfNormal(float(_URBAN.get("b_scale", 1.0)) * prior_scale)))
    if COLON_CLOCK:   # population_model.colonization_clock (FINAL ROUND 2026-11-06; plan card A5)
        colon_clock_in = (numpyro.sample("colon_clock_d0", dist.Beta(float(_COLON.get("d0_a", 1.0)), float(_COLON.get("d0_b", 1.0)))),
                          numpyro.sample("colon_clock_tau", dist.LogNormal(jnp.log(float(_COLON.get("tau_median_years", 5.0))),
                                                                          float(_COLON.get("tau_log_scale", 0.5)))),
                          float(_COLON.get("theta", 0.5)), float(_COLON.get("width", 0.05)))
    if _KR.get("enabled"):
        _mid = numpyro.sample("kernel_ramp_mid", dist.Normal(float(_KR.get("mid_year_loc", 1975.)),
                                                             float(_KR.get("mid_year_scale", 10.)) * prior_scale))
        _yrs = jnp.asarray(data['years']).astype(_mid.dtype)
        _s_t = float(_KR.get("share_max", 1.0)) * jnn.sigmoid((_yrs - _mid) / float(_KR.get("width_years", 5.0)))
        numpyro.deterministic("kernel_ramp_share", _s_t)
        kernel_ramp_in = (data['alt_juvenile_fft_kernel_stack'], data['alt_juvenile_edge_correction_stack'],
                          _s_t[:, None, None] * data['ramp_mask'][None])
    lineage_delta = (numpyro.sample("lineage_delta", dist.Normal(float(_LIN.get("loc", 0.0)), float(_LIN.get("sd", 0.3))))
                     if LINEAGE else None)
    if LINEAGE and _LIN.get("fade_tau"):
        # lineage.fade_tau (years, FIXED): the introduced-lineage offset fades with lineage age -- founder-bottleneck /
        # inbreeding recovery: delta(t) = delta0 exp(-max(t - t_release, 0) / tau). Diagnostic form (round 2, 2026-11-07).
        _tl = jnp.arange(time, dtype=jnp.float64)
        lineage_delta = lineage_delta * jnp.exp(-jnp.maximum(_tl - jnp.asarray(data['inv_timestep'], jnp.float64), 0.0) / float(_LIN["fade_tau"]))

    _INIT_SHARE = [None]     # adult share of the start state: None (50/50) for the spin-up / no spin-up, else set below
    _INIT_RES = [None]       # patch_rescarry: resident share of the start adults from the spin-up, else the stationary formula

    def _run_forward(_pn_arg, _F_arg, _warp_arg=state_warp, _anchor_arg=state_anchor, _nest_arg=False, _ov=None):
      _o = _ov or {}
      return forward_sim_age_structured(
        _o.get('Sa', Sa_flat), _o.get('Sj', Sj_flat), _o.get('F', _F_arg), _o.get('K', K_flat), _o.get('c', c_flat), _o.get('Q', Q_flat),
        land_rows, land_cols,
        data['land_mask'],
        _kern['ad'], _kern['juv'],
        _kern['ade'], _kern['juve'],
        _o.get('init', initpop_seeded), _o.get('drand', priors['dispersal_random']), inv_pop,
        _o.get('time', time), inv_locs, _o.get('inv_t', data['inv_timestep']),
        priors['dispersal_logit_intercept'], priors['dispersal_logit_slope'],
        priors['allee_gamma'],
        target_fraction=data["dispersal_target_fraction"],
        allee_exempt_years=_RELEASE_ALLEE_EXEMPT_YEARS,
        allee_relative=ALLEE_RELATIVE,
        settle_block=SETTLE_BLOCK,
        settle_weight=SETTLE_WEIGHT,
        settle_dispersers_only=SETTLE_DISPERSERS,
        veit_departure=VEIT_DEPARTURE,
        yearling_breeding=YEARLING and not VEIT_REPRO, veit_reproduction=VEIT_REPRO,
        settle_tau=priors['settlement_tau'],
        strata_u=data["strata_u"] if SUBCELL else None,
        strata_a=data["strata_a"] if SUBCELL else None,
        subcell_beta_k=subcell_beta_k_t, subcell_delta_f=priors['subcell_delta_f'],
        subcell_sigma_s=subcell_sigma_s_t,
        subcell_survival_affects_allocation=SUBCELL_SURVIVAL_AFFECTS_ALLOCATION,
        dispersal_adult_offset=priors['dispersal_logit_adult_offset'],
        crowding_beta=priors['dispersal_crowding_beta'], crowding_kappa=CROWDING_KAPPA,
        disease_m_amp=_o.get('dis', disease_m_amp), disease_k_half=priors['disease_k_half'],
        disease_hill_n=priors['disease_hill_n'],
        juvenile_kernel_weights=_o.get('juv_w', juv_w),
        occupancy_b=(data['pop_scalar'] * OCC_BIRDS_PER_COUNT) if OCCUPANCY else None,
        process_noise=_pn_arg if PN_TARGET in ("abundance", "low_density") else None,
        departure_scale=departure_scale,
        process_noise_low_density=(float(_PN.get("low_density_h", 0.05)) if PN_TARGET == "low_density" else None),
        process_noise_groups=_pn_groups,
        state_warp=_warp_arg,
        state_anchor=_anchor_arg,
        attraction=attraction_in,
        directional_weights=directional_in,
        nest_cells=((data['nest_rows'], data['nest_cols']) if (NEST_LIKELIHOOD and _nest_arg) else None),
        kernel_ramp=_o.get('ramp', kernel_ramp_in),
        **({} if region_in is None else {'region_kernels': region_in}),
        **({} if s_j_in is None else {'juvenile_departure_mult': s_j_in}),
        **({} if settle_in is None else {'settle_mort': settle_in, 'settle_mode': str(_SMO.get("z", "lam"))}),
        **({} if adv_in is None else {'advect': adv_in}),
        **({} if habk_in is None else {'habk': habk_in}),   # patch_habk1125
        **({} if sort_in is None else {'sort_in': sort_in}),
        **({} if Qa_flat is None else {'adult_journey_Q': _o.get('Qa', Qa_flat)}),
        **({} if _res_in is None else {'adult_resident': _res_in}),
        **({} if natk_in is None else {'native_kernels': _o.get('natk', natk_in)}),
        colonization_clock=colon_clock_in,
        urban_mating=urban_mating_in,
        survival_dd_c=_o.get('cs', c_s_flat),
        lineage_delta=lineage_delta,
        init_adult_share=(None if _ov is not None else _INIT_SHARE[0]),
        **({} if (_ov is not None or _INIT_RES[0] is None) else {'init_res_share': _INIT_RES[0]}),
        **({} if QUASI_EXT_C is None else {'quasi_extinction': QUASI_EXT_C}),
        **({} if gk_in is None else {'growth_kernel': _o.get('gk', gk_in)}),
      )
    if SPINUP:
        if process_noise is not None or STATE_WARP or STATE_ANCHOR or SUBCELL:
            raise NotImplementedError("spinup: not combined with process noise / state warp / anchor / subcell")
        _S = int(_SPIN.get("years", 40)); _hy = int(_SPIN.get("habitat_years", 5))
        _tile = lambda X: None if X is None else jnp.broadcast_to(jnp.asarray(X)[:_hy].mean(0), (_S,) + jnp.asarray(X).shape[1:])
        _ov = dict(Sa=_tile(Sa_flat), Sj=_tile(Sj_flat), F=_tile(_F_sim), K=_tile(K_flat), c=_tile(c_flat), Q=_tile(Q_flat), Qa=_tile(Qa_flat),
                   cs=_tile(c_s_flat), drand=jnp.zeros((_S,) + jnp.asarray(priors['dispersal_random']).shape[1:]),
                   dis=(None if disease_m_amp is None else jnp.zeros((_S,) + disease_m_amp.shape[1:])),
                   juv_w=(juv_w if (juv_w is None or jnp.asarray(juv_w).ndim == 1) else _tile(juv_w)),
                   ramp=(None if kernel_ramp_in is None else (kernel_ramp_in[0], kernel_ramp_in[1], _tile(kernel_ramp_in[2]))),
                   time=_S, inv_t=_S + 1000)
        if natk_in is not None:   # patch_natk: native journey survival tiled like Q / Qa
            _ov['natk'] = natk_in[:5] + (_tile(natk_in[5]), _tile(natk_in[6]))
        if gk_in is not None:   # growth_kernel: the learned coefficient fields at the first habitat years' mean
            _ov['gk'] = tuple(_tile(X) for X in gk_in[:5]) + gk_in[5:]
        if float(_SPIN.get("start_scale", 1.0)) != 1.0:   # DIAGNOSTIC (Allee bistability): spin from a scaled seed
            _ov['init'] = initpop_seeded * float(_SPIN["start_scale"])
        _spin = _run_forward(None, _F_sim, None, None, _ov=_ov)
        _sp_end, _sa_end = _spin[0][-1], _spin[1][-1]
        if _SPIN.get("contain"):
            # spinup.contain (2026-11-10 overnight, frozen-management stall; default OFF): birds the spin-up carried OUTSIDE
            # the native seed support (initpop_latent > 0: the native hull) are removed at 1902, so the 40 constant-rate
            # spin-up years cannot pre-seed the Plains / East (G17 Mexico launching point). Inside the hull nothing changes.
            _cm = (data['initpop_latent'] > 0).astype(_sp_end.dtype)
            _sp_end, _sa_end = _sp_end * _cm, _sa_end * _cm
        initpop_seeded = numpyro.deterministic("initpop_spun", _sp_end)     # (Ny, Nx): 1902 starts from the spun-up state
        # 2026-11-10 (audit A3-3): keep the spun-up AGE SPLIT too (it was re-split 50/50, +44% birds in 1902)
        _ok_sp = initpop_seeded > 1e-30
        _INIT_SHARE[0] = numpyro.deterministic("initpop_spun_adult_share", jnp.where(
            _ok_sp, jnp.clip(_sa_end / jnp.where(_ok_sp, initpop_seeded, 1.0), 0.0, 1.0), 0.5))
        if SPINUP_RES_CARRY:   # patch_rescarry (Z7): keep the spun-up resident pool too (it was reset to the closed-cell formula)
            if _res_in is None or LINEAGE or gk_in is not None:
                raise NotImplementedError('HOUFIN_SPINUP_RES_CARRY needs HOUFIN_ADULT_RES and no lineage / growth-kernel outputs')
            _INIT_RES[0] = numpyro.deterministic('initpop_spun_res_share', jnp.clip(_spin[3][-1], 0.0, 1.0))
    _sim = _run_forward(process_noise, _F_sim, _nest_arg=True)
    densities, Na_grid, Nj_grid = _sim[:3]
    if LEAVE_REAL or (PSI_ANNUAL and POP_LEAVE_PRIOR):   # A1 exact (12-08, patch_a1.py) / B1 resident share (patch_b1.py)
        if natk_in is None or len(_A1X) != 4:
            raise NotImplementedError('HOUFIN_LEAVE_REAL needs the native kernels and all four leaving priors (native_leave, else_param leave)')
        from src.model import age_forward as _afl
        _land = jnp.asarray(data['land_mask']).astype(jnp.float64); _rw = int(_afl.SETTLE_WINDOW_R)
        _doset = bool(int(SETTLE_BLOCK or 0)) and _rw > 0 and not _afl.SETTLE_FORCE_OFF   # same rule as the forward (age_forward l.1051)
        _refp = _os_sk.environ.get('HOUFIN_LEAVE_REF')   # frozen reference (patch_ref.py): weights, K, Sa from a reference fit
        if not _refp:
            raise ValueError('HOUFIN_LEAVE_REAL / HOUFIN_PSI_ANNUAL need HOUFIN_LEAVE_REF (frozen reference npz)')
        _ref = np.load(_refp)
        if not (np.all(np.asarray(_ref['years']) >= 2010) and np.all(np.asarray(_ref['years']) <= 2025)):
            raise ValueError('reference years must be 2010-2025')
        _Kt = jnp.asarray(_ref['K'], jnp.float64); _Wt = jnp.asarray(_ref['W'], jnp.float64); _Sat = jnp.asarray(_ref['Sa'], jnp.float64)
        _sel = np.arange(_Kt.shape[0])
        _io = jnp.asarray(native_departure_weight_grid(data['initpop_latent']))
        _sets = {'nat': (_io >= 1. - 1e-9) * _land, 'out': (_io <= 1e-9) * _land}

        def _krl(kf):
            return jnp.fft.ifft2(jnp.asarray(kf).astype(jnp.complex128), axes=(-2, -1)).real

        def _shiftg(G, dy, dx):
            H, W = G.shape[-2:]
            pp = jnp.pad(G, [(0, 0)] * (G.ndim - 2) + [(_rw, _rw), (_rw, _rw)])
            return pp[..., _rw + dy:_rw + dy + H, _rw + dx:_rw + dx + W]

        def _own(kr, edge, Kg, settle, w=None, eps=1e-6):   # = contribution_budget_pnk.pp_self_weights with Qk = 1
            Ly, Lx = kr.shape[-2:]
            if settle:
                S = _afl._box_sum(Kg, _rw); ok = S > 1e-12
                g = jnp.where(ok, _land / jnp.where(ok, S, 1.), 0.)
                acc = 0.
                for dy in range(-_rw, _rw + 1):
                    for dx in range(-_rw, _rw + 1):
                        acc = acc + kr[:, dy % Ly, dx % Lx][:, None, None] * _shiftg(g, dy, dx)[None]
                sw = Kg[None] * acc + kr[:, 0, 0][:, None, None] * (_land * (1. - ok))[None]
            else:
                sw = kr[:, 0, 0][:, None, None] * _land[None]
            if w is not None:
                sw = sw * jnp.asarray(w).reshape((-1, 1, 1))
            e = edge if edge.ndim == 3 else edge[None]
            return jnp.sum(sw / (e + eps), axis=0)

        _jw = juv_w if (juv_w is None or jnp.ndim(juv_w) == 1) else None
        if juv_w is not None and jnp.ndim(juv_w) > 1:
            raise NotImplementedError('HOUFIN_LEAVE_REAL: time-varying juvenile kernel weights')
        _KK = {'out': dict(juv=(_krl(_kern['juv']), _kern['juve'], _jw),
                           ad=(_krl(_afl.adult_journey_pieces_fft(_kern['juv'], _kern['ad'])), _kern['ade'], None)),
               'nat': dict(juv=(_krl(_kern['juv_n']), _kern['juve_n'], _jw),
                           ad=(_krl(_afl.adult_journey_pieces_fft(_kern['juv_n'], _kern['ad_n'])), _kern['ade_n'], None))}
        _a1 = []; _XR = {}
        for (_rg, _ak), (_X0, _ia, _ib, _needR) in sorted(_A1X.items()):
            _X = _X0
            if _needR:   # B1: population leaving = (1 - Rbar) x mobile leaving; Rbar = breeder-weighted year-end resident share
                _ws = _Wt * _sets[_rg][None]
                _Sab = jnp.sum(_ws * _Sat) / jnp.maximum(jnp.sum(_ws), 1e-300)          # reference breeder-weighted adult survival
                _Rbar = numpyro.deterministic(f'resident_share_{_rg}', 1.0 - (1.0 - _res_in) * (1.0 - _Sab) / (1.0 - _Sab * (1.0 - _res_in)))
                _X = numpyro.deterministic(f'leave_pop_{_rg}_ad', (1.0 - _Rbar) * _X0)
            if not LEAVE_REAL:
                _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X0, 1e-9)))
                continue
            _kr_, _ed, _ww = _KK[_rg][_ak]
            _ou = _own(_kr_, _ed, None, False, _ww)
            _num = 0.; _den = 0.
            for _i in range(len(_sel)):
                _os_ = _own(_kr_, _ed, _Kt[_i], _doset, _ww) if _doset else _ou
                _wi = _Wt[_i] * _sets[_rg]
                _num = _num + jnp.sum(_wi * (1. - _os_)); _den = _den + jnp.sum(_wi * (1. - _ou))
            _r = numpyro.deterministic(f'leave_real_ratio_{_rg}_{_ak}', _num / jnp.maximum(_den, 1e-300))
            _Xr = numpyro.deterministic(f'leave_real_{_rg}_{_ak}', _r * _X)
            _XR[(_rg, _ak)] = (_Xr, _X0, _ia, _ib)
            if LEAVE_RATIO and _rg == 'nat':   # patch_lratio: replaced below
                continue
            _a1.append(dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_Xr, 1e-9)) - dist.InverseGamma(_ia, _ib).log_prob(jnp.maximum(_X0, 1e-9)))
        if LEAVE_RATIO:   # patch_lratio 12-10: log(native / introduced realized leaving) ~ N(log med, sd); cancels the native site's IG
            for _ak in ('juv', 'ad'):
                _Xn, _X0n, _na, _nb = _XR[('nat', _ak)]
                _lq = numpyro.deterministic(f'leave_real_logratio_{_ak}', jnp.log(jnp.maximum(_Xn, 1e-12)) - jnp.log(jnp.maximum(_XR[('out', _ak)][0], 1e-12)))
                _a1.append(dist.Normal(jnp.log(LEAVE_RATIO_MU), LEAVE_RATIO_SD).log_prob(_lq) - dist.InverseGamma(_na, _nb).log_prob(jnp.maximum(_X0n, 1e-9)))
        numpyro.factor('leave_real_prior', jnp.sum(jnp.stack(_a1)))
        if DISP_ORDER:   # patch_dorder 12-10
            _Hk, _Wk = _KK['out']['juv'][0].shape[-2:]
            _iy = np.arange(_Hk); _iy = np.where(_iy > _Hk // 2, _iy - _Hk, _iy)
            _ix = np.arange(_Wk); _ix = np.where(_ix > _Wk // 2, _ix - _Wk, _ix)
            _dk = np.hypot(_iy[:, None], _ix[None, :]); _dist = jnp.asarray(54.0 * _dk); _mv = jnp.asarray((_dk > 0).astype(np.float64))
            def _mmov(kr, w):
                K = kr * jnp.asarray(w).reshape((-1, 1, 1)) if w is not None else kr
                K = jnp.sum(K, axis=0) if K.ndim == 3 else K
                return jnp.sum(K * _dist) / jnp.maximum(jnp.sum(K * _mv), 1e-300)
            _do = []
            for _rg in ('nat', 'out'):
                _D = {}
                for _ak in ('juv', 'ad'):
                    _kr_, _ed, _ww = _KK[_rg][_ak]
                    numpyro.deterministic(f'disp_mover_km_{_rg}_{_ak}', _mmov(_kr_, _ww))
                    _D[_ak] = numpyro.deterministic(f'disp_real_km_{_rg}_{_ak}', _XR[(_rg, _ak)][0] * _mmov(_kr_, _ww))
                _lq = numpyro.deterministic(f'disp_real_logratio_{_rg}', jnp.log(jnp.maximum(_D['juv'], 1e-12)) - jnp.log(jnp.maximum(_D['ad'], 1e-12)))
                _do.append(dist.Normal(jnp.log(DISP_ORDER_R0), DISP_ORDER_SD).log_prob(_lq))
            numpyro.factor('disp_order_prior', jnp.sum(jnp.stack(_do)))
    from src.model import age_forward as _afdc
    if _afdc.DISEASE_COHERENT:   # patch_discoh: the forward's own yearly disease mortality (T, Ny, Nx), read by the BBL chain
        if LINEAGE or gk_in is not None:
            raise NotImplementedError('HOUFIN_DISEASE_COHERENT: not with lineage / growth-kernel outputs')
        numpyro.deterministic('disease_m_grid', _sim[4 if ADULT_RES else 3])
    if ADULT_RES:   # resident share of the year-end adult state (T, Ny, Nx), read by natal_lik and the BBL chain
        numpyro.deterministic('res_frac_grid', _sim[3])
    if LINEAGE:
        numpyro.deterministic("lineage_intro_total", _sim[3])     # (time, Ny, Nx) introduced-lineage density
    if gk_in is not None:   # realised learned rates (pre-disease) on the land cells: BBL reads growth_s_real
        numpyro.deterministic("growth_s_real", _sim[3])
        numpyro.deterministic("growth_rho_real", _sim[4])
    _skel_spec = _WARP if STATE_WARP else _ANCHOR
    if (STATE_WARP or STATE_ANCHOR) and _skel_spec.get("skeleton_tau"):
        _skel = _run_forward(None, Fmax_flat, None, None)[0]
        _n0 = float(_skel_spec.get("skeleton_n0", 1e-3))
        _full_l, _skel_l = densities[:, land_rows, land_cols], _skel[:, land_rows, land_cols]
        _d = jnp.log(_full_l + _n0) - jnp.log(_skel_l + _n0)
        _w = (_full_l / (_full_l + _n0)) * data['skel_penalty_years'][:, None]
        numpyro.deterministic("skeleton_logdiff_rms", jnp.sqrt(jnp.sum(_w * _d ** 2) / jnp.maximum(jnp.sum(_w), 1e-12)))
        numpyro.factor("skeleton_consistency", -0.5 * jnp.sum(_w * (_d / float(_skel_spec["skeleton_tau"])) ** 2))
    if process_noise is not None and _PN.get("skeleton_tau"):
        _skel = _run_forward(None, Fmax_flat, None, None)[0]                             # (time, Ny, Nx), no correction
        _n0 = float(_PN.get("skeleton_n0", 1e-3))
        _full_l, _skel_l = densities[:, land_rows, land_cols], _skel[:, land_rows, land_cols]
        _d = jnp.log(_full_l + _n0) - jnp.log(_skel_l + _n0)
        _w = (_full_l / (_full_l + _n0)) * data['pn_penalty_years'][:, None]
        numpyro.deterministic("skeleton_logdiff_rms", jnp.sqrt(jnp.sum(_w * _d ** 2) / jnp.maximum(jnp.sum(_w), 1e-12)))
        numpyro.factor("skeleton_consistency", -0.5 * jnp.sum(_w * (_d / float(_PN["skeleton_tau"])) ** 2))
    if OCCUPANCY:
        # psi per cell and year (post-step): occupied-conditional density is simulated_density / psi.
        numpyro.deterministic("occupancy_grid", _sim[3])

    if NEST_LIKELIHOOD:
        # population_model.nest_likelihood: the realised fecundity at each attempt's cell and year
        _F_i = numpyro.deterministic("nest_F_real", _sim[-1][data['nest_t'], data['nest_ci']])
        _br = dict(_NEST.get("broods") or {})
        _bv = jnp.asarray([float(x) for x in _br.get("values", [2.5, 2.5, 2.5])])
        if str(_br.get("form", "pinned")) == "lognormal":
            _B = jnp.exp(_nest_site("nest_broods_log", dist.Normal(
                jnp.log(_bv), float(_br.get("log_sd", 0.3)) * prior_scale).to_event(1)))
        else:
            _B = _bv
        numpyro.deterministic("nest_broods", _B)
        _p = data['nest_X'].shape[-1]
        if _p:
            if _NEST_MEAN_DEAD:   # patch_pars2 HOUFIN_DROP_DEAD: only the columns that reach the count term are sites
                _lv = [i for i in range(_p) if i not in _NEST_MEAN_DEAD]
                _dml = _nest_site("nest_mean_delta_live", dist.Normal(0.0, float(_NEST.get("mean_scale", 0.1)) * prior_scale)
                                  .expand([len(_lv)]).to_event(1))
                _dm = jnp.zeros((_p,), jnp.result_type(_dml)).at[jnp.asarray(_lv)].set(_dml)
            else:
                _dm = _nest_site("nest_mean_delta", dist.Normal(0.0, float(_NEST.get("mean_scale", 0.1)) * prior_scale)
                                 .expand([_p]).to_event(1))
            _ds = _nest_site("nest_surv_delta", dist.Normal(0.0, float(_NEST.get("surv_scale", 0.5)) * prior_scale)
                             .expand([_p]).to_event(1))
        else:
            _dm = _ds = jnp.zeros((0,), _F_i.dtype)
        _as = _nest_site("nest_dsr_logit", dist.Normal(float(_NEST.get("dsr_logit_loc", 3.5)),
                                                        float(_NEST.get("dsr_logit_scale", 1.0)) * prior_scale))
        _lc = _nest_site("nest_log_conc", dist.Normal(float(_NEST.get("log_conc_loc", 2.3)),
                                                       float(_NEST.get("log_conc_scale", 1.0)) * prior_scale))
        _lle, _llc, _m, _pi, _ = nest_log_likelihood(
            _F_i, _B[data['nest_region']], data['nest_X'], _dm, _as, _ds, _lc, data['nest_outcome'],
            data['nest_fledged'], data['nest_e_pre'], data['nest_d_last'], data['nest_w_exp'], data['nest_w_cnt'],
            cycle_days=float(_NEST.get("cycle_days", 32.0)), sharpness=float(_NEST.get("floor_sharpness", 10.0)))
        numpyro.deterministic("nest_mean_fledged", _m)
        numpyro.deterministic("nest_cycle_success", _pi)
        numpyro.deterministic("nest_loglik_exposure", jnp.sum(_lle))
        numpyro.deterministic("nest_loglik_count", jnp.sum(_llc))
        numpyro.factor("nest_loglik", jnp.sum(_lle) + jnp.sum(_llc))

    numpyro.deterministic("simulated_density", densities)
    # Realized age-class pools (adults/juveniles separately, full grid, all
    # years) -- for the post-hoc "realized age structure" diagnostic. Not on
    # the likelihood path; DCE'd away during actual MAP/SVI optimization (see
    # forward_sim_age_structured's docstring), only materialized when
    # requested via Predictive(return_sites=[...]).
    numpyro.deterministic("Na_grid", Na_grid)
    numpyro.deterministic("Nj_grid", Nj_grid)

    # 4. Likelihood
    t_idx, rows, cols = data["obs_time_indices"], data["obs_rows"], data["obs_cols"]
    
    # densities output should be the sum of adult + juvenile (N_total)
    if OBS_BREEDING:
        # observation.fledgling_weight_fixed (2026-11-08, user): fix the fledgling weight (0 = a June BBS count measures the
        # breeders only); the free Beta weight sat at its boundary (3.7e-4) and was a flat direction for HMC.
        if _OBS_SPEC.get("fledgling_weight_fixed") is not None:
            phi = numpyro.deterministic("obs_fledgling_weight", jnp.asarray(float(_OBS_SPEC["fledgling_weight_fixed"])))
        else:
            phi = numpyro.sample("obs_fledgling_weight", dist.Beta(
                float(_OBS_SPEC.get("fledgling_weight_a", 1.0)), float(_OBS_SPEC.get("fledgling_weight_b", 4.0))))
        # 2026-11-10 (audit A3-1, user "fix all"): the June count reads the BREEDERS of year t, A_t = Na_grid[t] (the
        # winter survivors after that year's movement and epizootic mortality; all of them breed under yearling breeding).
        # Before: densities[t - 1], last summer's post-breeding total (incl. its fledglings, before winter survival,
        # dispersal and disease) -- A_t / N_(t-1) has median ~.22 and fell from ~.30 to ~.20 after 1993.
        breeders = Na_grid[t_idx, rows, cols]
        densities_obs = _sk_floor((breeders + phi * Nj_grid[t_idx, rows, cols]) * data["pop_scalar"], 1e-6)
    else:
        densities_obs = _sk_floor(densities[t_idx, rows, cols] * data["pop_scalar"], 1e-6)
    # observation.route_effects: PERSISTENT per-route multipliers on expected counts (a route
    # through a town with finches stays high every year) -- patchiness as a fixed route offset
    # learned from repeated years, instead of extra per-observation noise (kappa), so each
    # observation keeps its information about the cell mean. Pseudo-zeros (route -1) get none.
    if _OBS_SPEC.get("route_effects"):
        # Most PINNED sites are sampled by sample_priors(), which is conditioned above.
        # This likelihood-level site lives outside that handler, so condition it here as
        # well.  E059/E064 route arms exposed the omission: their resolved configs said
        # obs_route_sd=0.7 was fixed, but AutoDelta/L-BFGS were actually free to fit it.
        # Record a deterministic at the fixed value so Predictive diagnostics can still
        # request the named quantity without adding an optimizable coordinate.
        if "obs_route_sd" in PINNED:
            _sr = numpyro.deterministic("obs_route_sd", jnp.asarray(PINNED["obs_route_sd"]))
        else:
            _sr = numpyro.sample("obs_route_sd", dist.HalfNormal(
                float(_OBS_SPEC.get("route_sd_scale", 0.5)) * prior_scale))
        _zr = numpyro.sample("obs_route_raw", dist.Normal(0.0, 1.0).expand([int(data["n_routes"])]))
        _ri = data["obs_route"]
        route_fx = jnp.where(_ri >= 0, _sr * _zr[jnp.maximum(_ri, 0)], 0.0)
        densities_obs = densities_obs * jnp.exp(route_fx)
    # observation.observer_effect (default off): observer x route effect + first-year effect.
    _obs_fx = observer_effect_spec()
    if _obs_fx["enabled"]:
        numpyro.deterministic("expected_obs_before_observer", densities_obs)
        densities_obs = densities_obs * jnp.exp(observer_log_offset(data, _obs_fx))
    if OBS_REGION_EFFECTS:
        _u = numpyro.sample("obs_region_u", dist.Normal(0.0, 1.0).expand(
            [data['ore_active'].shape[0], data['ore_S'].shape[-1]])) * data['ore_active'][:, None]
        if "ore_P" in data:
            _u = data['ore_P'] @ _u
        _eff = numpyro.deterministic("obs_region_effect", float(_ORE.get("sigma", 0.2)) * (_u @ data['ore_S'].T))
        densities_obs = densities_obs * jnp.exp(_eff[t_idx, data['obs_land_idx']])
    if YEAR_EFFECTS:
        _sd = numpyro.sample("obs_year_sd",
                             dist.HalfNormal(float(_YEAR_FX.get("sd_scale", 0.3)) * prior_scale))
        _raw = numpyro.sample("obs_year_raw", dist.Normal(0.0, 1.0).expand([time]))
        _w = jnp.bincount(t_idx, length=time).astype(_raw.dtype)
        _raw_c = _raw - jnp.sum(_w * _raw) / jnp.sum(_w)          # centred over OBSERVED years
        year_fx = numpyro.deterministic("obs_year_effect", _sd * _raw_c)
        densities_obs = densities_obs * jnp.exp(year_fx[t_idx])
    
    numpyro.deterministic("expected_obs", densities_obs)
    # NB2 overdispersion: var = mean + mean^2 / concentration, so a LOWER
    # concentration = more overdispersion = a weaker likelihood constraint.
    concentration = numpyro.sample("concentration", dist.Exponential(1.0))

    # Observation-quality down-weighting. obs_quality is a per-observation tier
    # (0 = standard US/Canada + pseudo-zeros; 1 = Mexico unprocessed, which has
    # no RunType/RPID screening). Mexico obs get concentration * q_mult with
    # q_mult in (0,1), i.e. more overdispersion, so unprocessed data informs the
    # fit but is never treated as more reliable than screened data. The bound
    # (0,1) is the principled constraint; the data set the magnitude. This is a
    # no-op when only tier-0 observations are present (q_mult ** 0 == 1).
    obs_quality = data.get("obs_quality")
    # Whether the site EXISTS must be a plain Python bool. data_loading records the tier
    # count as an int; the numpy fallback works on any concrete array. Never jnp here:
    # under jit (NUTS, the posterior probe, VI's scan) jnp.max of even constant data is
    # an abstract tracer and int() of it raises (TACC job 3480304).
    n_tiers = data.get("n_obs_quality_tiers")
    if n_tiers is None and obs_quality is not None:
        n_tiers = int(np.unique(np.asarray(obs_quality)).size)
    if obs_quality is not None and n_tiers > 1:
        q_mult = numpyro.sample("quality_conc_mult", dist.Beta(2.0, 2.0))
        conc_obs = concentration * jnp.power(q_mult, obs_quality)
    else:
        conc_obs = concentration
    # observation.conc_density_power: NB2 concentration falls at low expected count,
    # phi(mu) = phi0 * mu^kappa, kappa ~ HalfNormal(scale) >= 0 (0 = one global phi). Sparse
    # populations are PATCHY (mostly zero routes, locally dense at a few); with one global phi
    # the cheapest fit is thin, widespread presence (plains: predicted P(0) .85 vs observed .93).
    if _OBS_SPEC.get("conc_density_power"):
        kappa = numpyro.sample("obs_conc_kappa", dist.HalfNormal(
            float(_OBS_SPEC.get("conc_density_power_scale", 0.5)) * prior_scale))
        # 2026-11-10 (audit A5-1): SMOOTH floor (mu^4 + 1e-3^4)^(1/4) instead of max(mu, 1e-3): the hard max made the Laplace
        # curvature term (and so the objective) jump when a row crossed mu = 1e-3 (10% of training rows sit below it)
        conc_obs = conc_obs * jnp.power(smooth_mu_floor(densities_obs), kappa)

    # Held-out scoring (observation_mask holdouts, E070) needs the per-observation concentration.
    numpyro.deterministic("obs_concentration", jnp.broadcast_to(conc_obs, densities_obs.shape))
    # population_model.observation_mask (diagnostic): data_loading sets obs_weight 0 on the
    # dropped observations; they stay in expected_obs, so their fit can still be read.
    # observation_weighting (diagnostic): positive weights SCALE each observation's log-likelihood.
    if ROUTE_OCCUPANCY:
        log_m = numpyro.sample("route_occupancy_log_m", dist.Normal(
            jnp.log(float(_ROUTE_OCC.get("m_loc", 0.3))), float(_ROUTE_OCC.get("m_scale", 1.0)) * prior_scale))
        gate, mu_occ, gate_logits = route_occupancy_parts(densities_obs, jnp.exp(log_m))
        numpyro.deterministic("obs_zero_gate", gate)
        obs_dist = dist.ZeroInflatedNegativeBinomial2(mean=mu_occ, concentration=conc_obs, gate_logits=gate_logits)
    else:
        obs_dist = dist.NegativeBinomial2(mean=densities_obs, concentration=conc_obs)
    obs_weight = data.get("obs_weight")
    if obs_weight is None:
        numpyro.sample("obs", obs_dist, obs=data["observed_results"])
    else:
        with numpyro.handlers.mask(mask=obs_weight > 0.0), \
                numpyro.handlers.scale(scale=jnp.where(obs_weight > 0.0, obs_weight, 1.0)):
            numpyro.sample("obs", obs_dist, obs=data["observed_results"])

    # Source-specific winter count likelihood. Seasonal operator has no demographic feedback.
    _cbc = dict(_POP_SPEC.get("cbc_likelihood") or {})
    if _cbc.get("enabled"):
        from src.model.cbc_joint import cbc_observe
        cbc_observe(data, Na_grid, Nj_grid, data["pop_scalar"], _cbc)
