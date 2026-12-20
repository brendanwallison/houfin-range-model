"""Two-direction habitat coefficients with an explicitly shared demographic field.

Columns retain the model contract [Sa, Fmax, K, Sj]. Correlation here is a
coefficient-prior correlation, not the realized correlation of nonlinear rates.
"""
import jax.numpy as jnp


def capacity_demography_loadings(correlation):
    """Unit-variance loadings; Sa/Fmax/Sj coincide, K has correlation r with them."""
    r = jnp.asarray(correlation)
    demographic = jnp.stack([jnp.ones_like(r), jnp.zeros_like(r)])
    capacity = jnp.stack([r, jnp.sqrt(jnp.maximum(1.0 - r * r, 0.0))])
    return jnp.stack([demographic, demographic, capacity, demographic])


def survival_breeding_loadings(correlation):
    """Unit-variance loadings; Sa/Sj share the survival direction, Fmax/K share the breeding direction,
    which has correlation r with survival (user question 2026-11-08: if anything departs, K should move with
    fecundity -- both are breeding-season quantities; K is nest-site capacity in the Veit-Lewis readout)."""
    r = jnp.asarray(correlation)
    survival = jnp.stack([jnp.ones_like(r), jnp.zeros_like(r)])
    breeding = jnp.stack([r, jnp.sqrt(jnp.maximum(1.0 - r * r, 0.0))])
    return jnp.stack([survival, breeding, breeding, survival])


def capacity_demography_coefficients(shared, capacity, amplitudes, correlation, loadings_fn=None):
    """Compose iid feature draws without normalizing or rotating exported Z."""
    factors = jnp.concatenate([shared, capacity], axis=-1)
    return (factors @ (loadings_fn or capacity_demography_loadings)(correlation).T) * amplitudes


# ---------------------------------------------------------------------------------------------------------------------
# manifold_prior.form = "field_corr" (2026-11-13, user-approved): one common habitat score H = Z.s drives juvenile survival
# and fecundity exactly; adult survival and K read b_j = s + d_j, and the prior acts on the FIELD-SCALE correlation of
# each of their predictors with H, measured with a fixed era-weighted covariance of the features the forward reads.
# ---------------------------------------------------------------------------------------------------------------------
FIELD_CORR_ERAS = ((1902, 1950), (1951, 1965), (1966, 1993), (1994, 2009), (2010, 2025))


def field_corr_coefficients(shared, deviation, amplitudes):
    """[Sa, Fmax, K, Sj] coefficient columns: Fmax / Sj = s exactly, Sa = s + d_Sa, K = s + d_K (deviation (M, 2) =
    [d_Sa, d_K]), each times its own amplitude."""
    s = shared[:, 0]
    if deviation.shape[1] == 4:   # free_fields = all (11-14): every field = s + d_j, columns [Sa, Fmax, K, Sj]
        unit = s[:, None] + deviation
    else:
        unit = jnp.stack([s + deviation[:, 0], s, s + deviation[:, 1], s], axis=-1)
    return unit * amplitudes[None, :]


def era_weighted_feature_covariance(Z, years, Z_ref=None, eras=FIELD_CORR_ERAS):
    """Covariance of the habitat features the LOCAL predictors read, over all land cell-years, each era carrying equal total
    weight (years outside every era get weight 0). Z: (T, N_land, M) as the forward reads it (after rank truncation).
    With Z_ref (readout.split) the feature vector is [Z_ref, Z_t - Z_ref] (2M): the level and within-cell blocks have their
    own coefficients, so a predictor is X.[b_level, b_within]. numpy, float64, computed once at load."""
    import numpy as np
    years = np.asarray(years).astype(int)
    T, N, M = Z.shape
    w_year = np.zeros(T)
    for y0, y1 in eras:
        inn = (years >= int(y0)) & (years <= int(y1))
        if not inn.any():
            raise ValueError(f"field_corr era {y0}-{y1} has no model years")
        w_year[inn] = 1.0 / (len(eras) * inn.sum())
    D = M if Z_ref is None else 2 * M
    s1 = np.zeros(D); s2 = np.zeros((D, D))
    R = None if Z_ref is None else np.asarray(Z_ref, np.float64)
    for t in range(T):
        if w_year[t] == 0.0:
            continue
        zt = np.asarray(Z[t], np.float64)
        X = zt if R is None else np.concatenate([R, zt - R], axis=1)
        wc = w_year[t] / N
        s1 += wc * X.sum(axis=0); s2 += wc * (X.T @ X)
    mu = s1 / w_year.sum()
    return s2 / w_year.sum() - np.outer(mu, mu), w_year


def field_scale_correlation(Sigma, c, c_H):
    """Correlation over the weighted cell-years of the predictors X.c and X.c_H (Sigma = Cov X). Intercepts and amplitudes
    drop out. c = c_H gives exactly num / (sqrt(q)^2) -- equal to 1 up to one rounding."""
    q_c = c @ Sigma @ c
    q_H = c_H @ Sigma @ c_H
    return (c @ Sigma @ c_H) / (jnp.sqrt(q_c) * jnp.sqrt(q_H))
