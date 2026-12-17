# Audit: learned dispersal kernels (2026-11-13)

Independent read of the learned-kernel code in the code_mv snapshot (scratchpad `code_mv/`), the table/overlay builders (`learnk/`), the config `LOCALRUN/key_JcAc_away_L1_adj/ov.json`, the node inputs (`inputs_shape/{J110_,J200_,}established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1`) and the ten LEARNK ladder fits. Checks were numpy only, on one core (scripts: scratchpad `aud_kern.py`, `aud_zd.py`, `aud_fits.py`). No code was edited.

## Verdict

The numerical approximation is sound. The kernel at an arbitrary (mean, shape) is an interpolated exact kernel, not a mixture of node kernels, and the error is negligible. The fitted adult distance is not a data estimate, though. In every L1 ladder fit the adult mean sits against the prior's 200 km upper edge (q = 0.93 to 0.97, so 188 to 195 km). Most of those fits ran a forward model in which juvenile movers paid path-habitat journey survival and adult movers did not. The adult movement records, which are the only term that resists, enter through a stay nuisance and away-reporting terms that absorb most of their information. The current config turns adult journey survival on in the forward, but the record likelihood still treats adult movers as if they paid no journey cost.

## 1. How a kernel at arbitrary (mean, shape) is built

**Fine, established.**
- The master kernel is a bicubic Catmull-Rom interpolation of the log master over a table of exact cell-integrated V&L masters: 14 shapes from 0.25 to 1.4, including 0.468 and 0.859 exactly, times 49 log-spaced scales from 0.05 to 1000 km (`age_priors.py:379-399`; table built by `learnk/lk_table_cont.py` from the same `vl_master` used to build the node inputs in `build_vl.py`). It is not a mixture of kernels at different scales.
- The interpolated kernel was compared with the exact kernel, recomputed with 31x31 sub-cell integration on the 133x223 frame. On the shapes used by L1 (0.468, 0.859) the L1 distance (sum of absolute differences) is 5e-6 to 7e-5 for juvenile means of 50 to 400 km and adult means of 30 to 200 km. The discrete mean and the mass beyond 483 km agree to 0.1 km and 1e-4. At shapes between table nodes (L2), the L1 distance is 1e-3 to 3e-3 and the mean error is under 1 km.
- Juvenile pieces are the master times 12 scale-independent wedge x band memberships, each with its own recomputed edge correction (`age_priors.py:448-458`). This is the same construction as the stored stacks (`build_vl.wedges`).
- The forward model, the natal/record likelihood (`natal_lik.py:261-268, 301-306`) and the m-array movement field (`laplace_fit_diag.py:1121-1123`) all read the same traced kernels (`lk_juv_real`/`lk_juv_edge`, `lk_ad_real`/`lk_ad_edge`). The kernel is the same everywhere it is used.
- Z_disp, the path features that set journey survival, is a different matter. It is interpolated as features, not as kernels: a quadratic Lagrange interpolation in log b_J through nodes at 110, 200 and 330 km (`age_priors.py:469-490`). All three nodes use V&L-faithful kernels at a = 0.468 with the same fixed band splits (155 and 483 km); this was checked in `KERNEL_DISCRETISATION.json`. Z_disp barely depends on scale. Between J330 and J110 the per-(cell, piece) feature vectors differ by a median of 0.013 in band 0 and 0.049 in band 2, against an across-cell spread of 0.53 and 0.42. J200's departure from straight-line interpolation between J110 and J330 is 0.0007 to 0.0018 (median). The interpolation error is therefore about 0.1 to 0.4% of the habitat signal. The interpolation is exact at the nodes and smooth between them.

**Risk, established:** Z_disp extrapolates below 110 km. At a juvenile mean of 50 km (the prior's lower edge) the Lagrange weights are (3.99, -4.99, 2.00), so feature differences are amplified about 5x. Because the differences are small, this is still about 10% of the across-cell spread. No fit has gone there; juvenile means come out at 137 to 155 km.

**Risk, likely small:** in L2, Z_disp ignores the juvenile shape, because every node has a = 0.468.

## 2. Parameterisation, bounds and priors

The mean parameterisation is correct. The code sets dbar = lo + (hi - lo) q and b = dbar Γ(1/a)/Γ(2/a) (`age_priors.py:426-436`). That is the mean of the radial distance density exp(-(r/b)^a), which corresponds to the area density exp(-(r/b)^a)/r. The base kernels come out at 200.4 km (juvenile) and 98.3 km (adult). The discrete grid means are 3 to 4 km higher (own-cell and cell integration). At 400 km the frame truncates the mean to 388 km. The table covers every b the priors allow (juvenile b 6.2 to 49.9 km, adult b 23.5 to 156 km), so there is no table extrapolation in b.

**Error (inference), established:** the adult mean is stopped by the prior bound, not by the data.

| Fit | lk_q_ad | Adult mean |
|---|---|---|
| L1 ladder, all 8 fits | 0.93 to 0.973 | 188 to 195 km |
| L2 fits | 0.91 to 0.94 | 184 to 190 km |

- The Beta(3.41, 4.59) prior plus the logit Jacobian costs about 10.7 nats at q = 0.97 relative to its mode. The data pay that cost, so the unconstrained optimum is above 200 km and the reported value is wherever the prior wall balances the data slope.
- At the mode (ladder c), the fitted adult kernel moves more than the fitted juvenile kernel:

| Kernel | Mean | Own cell | Mass > 483 km |
|---|---|---|---|
| Adult | 198 km | 13% | 9.5% |
| Juvenile | 149 km | 26% | 6.8% |

- The adult BBL records show 77% of adults in their own cell.

**Error (artefact), established:** in both L2 fits the juvenile shape sits at the table clip. lk_shape_z_juv = -2.17 corresponds to a = 0.251, the clip at the table minimum of 0.25 (`age_priors.py:415`). `jnp.clip` passes zero data gradient there, so that shape is also a boundary value, not an estimate.

## 3. How the adult and juvenile kernels enter

**Error in the ladder fits, established in code; that it drove the adult bound is likely.** Every ladder fit has `adult_journey: None`. In those fits:
- Juvenile movers survive with Q, the juvenile survival evaluated on path-averaged habitat (`age_fields.py:401-402`; arrivals replace Sj in `age_forward.py:944`).
- Adult movers survive at the destination's Sa, with no path term.

Long moves across poor habitat therefore cost juveniles survival but cost adults nothing, so the adult kernel was the cheap lever for spread.

The pull on the adult kernel comes from the count data. Against the fixed-kernel fits, the counts (marginal observations) improve by about 200 nats, while the adult records lose about 9 nats (adult natal log-likelihood of -343 for FIX_J110 against about -352 for the L1 fits). A second mechanism is likely as well: with Veit departure, up to every adult leaves at K, so the adult kernel smooths the whole breeding population every year. The count likelihood may reward that smoothing whether or not it reflects real movement.

**Current config (`adult_journey` on).** The forward model is consistent: adult arrivals are the adult kernel split over the juvenile memberships, times Qa_k divided by Sa at the destination (`age_forward.py:477-483, 754-761`). The record likelihood does not match it, which is a risk (established in code):
- Adult records multiply destinations by Sa at the destination through `_sdest` with y0 = 0 (`natal_lik.py:270-277, 318`), not by Qa (path).
- The m-array movement field is similar: surviving adults carry the Sa of the cells they move to (`laplace_fit_diag.py:1112-1149`).

Neither term charges an adult for the path it travels, as the forward now does.

**Risk, likely:** the own-cell share of adult records is weakly identified.
- `adult_stay_logit` multiplies adult departure in the record term only (`natal_lik.py:300`), and the per-age `natal_away_logk_ad` scales away-versus-own reporting (`natal_lik.py:236-237`). Both shift the own versus away ratio, so the 77% own-cell fact is absorbed by nuisances and does not discipline either the forward adult departure or the adult kernel's own-cell mass.
- That leaves a ridge between adult departure and adult distance.
- In addition, the shared reporting decay gamma trades off against kernel scale.

The adult Qa uses juvenile-scale Z_disp. Given the weak scale dependence shown in section 1, this is fine (likely).

## 4. Units and conversions

**Fine, established.**
- The base pairs are (a, b in km): juvenile (0.468, 24.937 km), mean 200.4 km; adult (0.859, 76.893 km), mean 98.3 km.
- The table b grid, `r_km` and CELL = 54 are all in km. The node b values (13.715, 24.937, 41.056 km) give means of 110, 200 and 330 km.
- `data_loading.py:486-509` and `juv_logb` both use log(b in km).
- "mdd" in `dispersal_spec` is the continuous V&L mean. The realised discrete means are 113.8, 202.7 and 331 km.
- `lk_mean_km` reports the continuous mean, which is a label 3 to 4 km below the discrete mean.

## What this does to the fitted distances

- **Adult:** the about 195 km value is an artefact of the prior bound. It was produced under a survival asymmetry that favoured long adult moves and with records that cannot pin the adult own-cell share. Do not read it as evidence that breeding dispersal exceeds natal dispersal.
- **Juvenile:** the 137 to 155 km estimates are interior and numerically clean. They are conditional on the adult kernel carrying the spread, so they are likely biased short.

The current run (adult journey on, natal records in) is at iteration 30, and lk_q_ad is still at its starting value of 0.404 (99 km). It is too early to tell whether removing the asymmetry removes the drift to the bound.

Suggested diagnostics:
- Profile the objective at fixed adult means of 100, 150, 200, 300 and 400 km, to find the true data optimum.
- Add Qa (path survival) to adult destinations in the record and m-array terms, so they match the forward.
- Drop one of `adult_stay_logit` or `natal_away_logk_ad`.
