# Synthesis for locking the final model (12-19, rows 955–1136)

Written for the author, to decide the final model. It reads the round from the corrected model (12-14) to the habitat-error arms (12-19) as one set of experiments. Each run is treated as evidence about the model, the data and the posterior, not as an accept/reject case. Ledger rows are given as R###. Labels: **established** (measured directly), **likely** (mechanism supported but not tested in isolation), **unknown**.

Two conventions recur below:
- Withheld deltas are arm minus base. Negative means better.
- **Correction 12-21 (ledger 1190):** the live priors act on REALIZED leaving (HOUFIN_LEAVE_REAL=1): introduced juvenile IG(10, 2.475), introduced adult IG(10, .99); native through the native/introduced ratio, log ~ N(log .67, .5). The rest of this bullet, and percentiles quoted below for native L, are superseded. Original text: native juvenile leaving is the landing-cell parameter L, which is what the prior acts on (register A1). Realized leaving is 1.13–1.57× L (register B12). The live prior is IG(10, 1.65): MAP peak .15, 5–95% .105–.304.

---

## 1. What the data can and cannot see

**1a. Route counts constrain abundance, not how it is produced (established, R985).** BBS counts fix how many birds a place holds. Local growth and immigration both produce that abundance, so withheld counts barely separate a sink fed by immigrants from a self-sustaining population. Consequences across the round:
- The corrected model's large shift in Plains sinks moved withheld by only −12 (SE 20).
- Disease onset of 2 vs 3 years tied exactly on withheld (+0.0, SE 1.5; R1118).
- Allee strength, founder number and the mixture end year were all equivalent on withheld (R1010, R1011, R1049, R1052).

So the source–sink designations are set by the prior, the movement records, early CBC, specimens and NestWatch, not by withheld BBS. Model choices about mechanism are only weakly arbitrated by withheld scores.

**1b. Withheld BBS does detect two things strongly: local habitat error and route-level memory (established).**
- The only large withheld movements in the round come from the habitat-error field: −1,168 to −1,472, with unseen routes −950 to −1,137, about 3 SE, better in every era and region (R1122, R1130, R1131).
- The other large movements come from route SD. SD .1 was +1,132 worse (R1088). SD .5 was −181 better on unseen routes, while seen routes got worse; the seen-route loss is offset memory, a nuisance (R1089).

Everything else tested lies within about ±60, mostly within 1–2 SE.

**1c. Native juvenile movement is the softest coordinate in the model (established, R990, R1094).** At the corrected optimum, every data term's slope on native juvenile leaving is under 20, against about 270 for introduced juvenile leaving. The natal records are few (native juveniles: n = 54, away share .130). So any added flexibility that gains 100–200 BBS units can move native juvenile leaving freely. Observed values of the parameter across arms:

| Arm (plain) | native juv L | What else was flexible |
|---|---|---|
| exp capacity link (FINKX) | .044 | capacity tail |
| habitat error, scale .25 (HERRS25) | .057 | habitat correction |
| all exp links (FINEXP) | .063 | rates |
| equal field amplitudes (AMP5L / FINAMP) | ~.075 / ~.093 realized | vital-rate fields |
| habitat error, scale 1, free (HERR05) | .096 | habitat correction |
| habitat error, scale .5 (HERRS50) | .148 | habitat correction |
| corrected model, route SD 1 (KAJR5) | .171 | — |
| FIN, route SD 1 | .213 | — |
| leader family, route SD .5 (FINDW05 / FINDWNS05) | .349 | route offsets tightened |

The prior peak .15 sits in the middle of this range.

**The leader's .349 is above the prior's 95th percentile and is not where the movement records sit (likely).** Tightening route SD to .5 forced the process to carry route-level structure. It raised native juvenile leaving, and every independent data set paid: natal juveniles +10.7, NestWatch +8.5, BBL +4.1 vs FIN (R1079). Like-for-like record comparisons already showed the corrected model over-predicting the native juvenile away share (.288 predicted vs .130 observed, R1019), and the leader sits higher still. The natal-juvenile term itself improves when native movement falls: HERR05 −13.8 vs HERRPIN05 −9.2.

---

## 2. What the habitat-error experiments say about the habitat field (DESK Z)

**2a. Z has real, spatially smooth error that the population model is sensitive to (established for the gain, likely for the reading).** The correction is a smooth field: 791 basis functions at 135 km, along the 12 leading seed-error directions of DESK. It is small in raw covariate space: 5–9% of Z's across-cell spread, and well inside its prior (coefficients ~0.25 SD).

Yet it buys three things:
- the round's only large withheld gain;
- improvements in every independent data set, not just BBS:

| vs FINDW05 | early CBC | specimens | NestWatch | natal juv. | BBL |
|---|---|---|---|---|---|
| HERRPIN05 | −49.5 | −29.9 | −17.7 | −9.2 | −7.6 |
| HERR05 | −33.8 | −27.6 | −15.2 | −13.8 | −1.5 |

  The one exception is natal adults, +7.9 in HERRPIN05.
- This is the opposite of the overfit signature:
  - The vital-rate amplitude arms (AMP5L, FINAMP) gained in-sample but lost on withheld (+188 to +244), with NestWatch and BBL worse.
  - The exp links (FINFKX, FINEXP) did the same, with rates going implausible (fecundity 37–1,130).

**Reading:** smooth local habitat error is the largest remaining misspecification. It is larger than anything in demography, disease, departure law or links. Independent data that measure different processes (founder-phase CBC, museum specimens, nest success) agree with the direction of the correction.

**2b. The correction is small in Z but large in vital rates, because the links are steep (established, R1133).** Its effect, as a share of each field's across-cell spread:

| | adult survival | juvenile survival | fecundity | log capacity |
|---|---|---|---|---|
| scale 1, leaving pinned (HERRPIN05) | 39% | 63% | 35% | 47% |
| scale 1, leaving free (HERR05) | 19% | 36% | 30% | 32% |

| scale .5 (HERRS50) | 11% | 21% | 17% | 18% (median capacity change ×1.14) |
| scale .25 (HERRS25) | 9% | 18% | 10% | 10% |

At scale .5 the correction is moderate in both habitat scores (6–11%) and vital rates (11–21%; correlation with the uncorrected fields ≥ .98). You judged scale 1 absurd and .5 appropriate (12-19). Juvenile survival is the most corrected rate at every scale.

**2c. The error field and native movement are substitutes (established for the trade, likely for the mechanism).** Both explain why neighbouring cells differ in abundance: movement by spreading birds from rich to poor cells, the field by shifting the cells' quality in place. Holding leaving high (HERRPIN05) forces a larger habitat correction (juvenile survival 63% vs 36%). Letting leaving fall (HERR05) needs less correction.

At HERRPIN05's optimum the slope on native juvenile leaving is +108.6 (prior +18, data ~+91), so the free model wants less movement than .349. The prior pulls it toward .15; the data pull it lower still, toward the records' level.

**2d. The surface has several basins (established).** Five fits of the same structure, scored on directly comparable objectives (each starts from identical values at 228,853.3, or from a measured offset):

| Fit | Scale | Native juv. L | Objective | Notes |
|---|---|---|---|---|
| HERR05 | 1 | .096 | 226,472 | |
| HERRPIN05 | 1 | .349, pinned | 226,179 | better, with one fewer free coordinate |
| HERRS50 | .5 | .148 | 227,279 | |
| HERRS25 | .25 | .057 | — | collapsed further despite the strongest prior |
| HERRREL05 | 1 | .334 (free, from .349) | 226,174 | stalled at a discontinuity (row 1134) |
| HERRS50REL | .5 | .188 (from .349) | 227,835 | +556 vs HERRS50; correction twice as large |

HERR05's low-movement end point is worse than a high-movement point the free model can reach, so the optimizer stalls in different basins depending on its path.

**Caveat (row 1134, established): none of these fits converged.** Every habitat-error fit stopped on L-BFGS's relative-reduction test with gradient norms of 160–600 (the leader without the field: ~1). HERRREL05 stopped at a point where the objective jumps by thousands for a 10⁻⁵ step in the habitat readout, which is a discontinuity. Scale .5 from the high-movement start (HERRS50REL) ended +556 worse than HERRS50, keeping a correction twice as large. So part of what looks like multiple basins may be stall points on a rough surface. Locating and smoothing the roughness comes before any VI or SMC-HMC on this model. **A stronger prior does not monotonically protect movement**: scale .25 collapsed more than .5. That ordering is not explained (unknown). One possibility: less habitat freedom makes the optimizer reach for movement earlier.

**2e. The habitat-error field changes the source–sink picture where it matters (established numbers).**
- Recent Plains, comparing HERRPIN05 / HERR05 / HERRS50 with FINDW05:
  - land share similar: 42–48% vs 45%;
  - occupied share similar or slightly up: 51–55% vs 51%;
  - breeder share 21–26% vs 24.5%.
- Bridge era (1966–93), occupied-cell sinks in the Plains:
  - rise to 60–71% vs 53%;
  - early Plains become a net source in HERR05 (C 1.04 / 1.03 for 1902–50 / 1951–65, vs .97 / .99).

Because the field changes the early-era Plains source–sink balance, it touches the manuscript's barrier-and-bridge argument directly.

---

## 3. Component by component: what is settled and what is still a choice

| Component | Evidence (rows) | Status / lock-in |
|---|---|---|
| Five implementation fixes + aligned distance prior (corrected model) | R955–997; withheld −12 (20) | **Locked** (fix known errors). Removed a coastal-stranding artefact the old early-eastern fit relied on (R997). |
| Exact log-domain kernel table | R1043–1045 | **Locked.** NSH_F and some old VI comparisons contaminated; JR intervals clean. |
| Allee n50 + 1951 founders slightly free (BOTH) | R1018, R1042, R1051 | **Locked** (your 12-17 decision). Withheld equivalent. n50 and founders correlate +.99, a ridge a dense mass absorbs. |
| Native kernel shape (NSHF) | R1054, R1059 | **Locked.** Withheld −13.6 (SE 8.2), on unseen routes. Flag: shape z 2.1–4.9 on N(0,1)×0.1 in every fit, so the SD .1 prior binds; likely native-kernel misspecification (tension). |
| Departure cap, age-structure regularizer, dead slots removed | R1040, R1052 | **Locked** (inert, your decision). |
| Route SD .5 | R1065, R1079–1091 | **Locked** (your decision). Unseen routes −181; fills thin Plains margins. Cost: process carries route structure, native movement rises above the prior, independent data pay (§1c). SD .1 far worse (+1,132). |
| Native-range map for disease, no regional severity field | R1105–1114 | **Locked** (leader, field-free). The field fits training-route detail that doesn't transfer (−3.0, SE 3.8). Native/introduced severity difference is real (FINNB, R1098). |
| Native-lineage term as the field's prior centre (FINNP05) | R1100, R1122 | Moot under field-free. Neutral (−0.8, SE 9.6). |
| 2-yr onset (ON2) | R1113, R1118, R1125 | **Your choice; data neutral.** In-sample −1, withheld 0. Only the literature distinguishes them (year-1 .81 vs H&D .83 with ON2). |
| Ceiling .25 + looser recovery (CAP) | R1115, R1122, R1126 | Neutral to slightly against. In-sample −22 on both bases, but FINCAP05 withheld +5.5 (10.8), unseen +14 (10.1). CAPNS05 twin pending. Recovery slows when loosened. Years 3–5 too slow in every fit (likely: compensation + slow recovery). |
| Temporal native→introduced mixture | R1042, R1049, R1052 | Not adopted. Early CBC / natal gain −10 in-sample, withheld −1.7. Data can't see it. |
| Vital-rate amplitude .5 / equal targets | R1048–1077 | **Rejected** (overfit, tension). |
| exp links (capacity / fecundity / all) | R1083–1104 | **Rejected** (no withheld gain, or implausible rates). FINEXP's 2021–25 East gain (−178) remains unexplained signal, overlapping the disease years 3–5 issue. |
| Fitness-dependent departure | R1099–1127 | **Rejected.** In-sample +80, withheld +42. Also collapsed native juvenile movement (second case). |
| Per-route urbanization | R1095 | Not worth a term (R² .03–.09). |
| Habitat-error field | R1096–1133 | **Open: the main decision.** See §5. |

---

## 4. The posterior: where the geometry is hard

For VI and SMC-HMC, the experiments map the ridges directly.

1. **Native juvenile movement vs any local-abundance flexibility (established).** This is the dominant ridge. Without the error field it is a gentle slope held by the prior (native movement weakly determined, §1c). With the error field it becomes curved and multi-basin (§2d). A Gaussian at one optimum will not cover it. This is the case you flagged for VI/SMC.
2. **Allee n50 vs founders, correlation +.99 (established, R1018).** Nearly linear; a dense mass absorbs it.
3. **Disease severity level vs recovery (likely, R1115).** Loosening the ceiling moved severity off saturation and slowed recovery. Expect a correlated pair.
4. **Route offsets vs process (established).** Fixed by the route-SD .5 choice. If SD were sampled it would be a strong ridge (SD .1 to 1 changes withheld by over 1,000).
5. **Native kernel shape at its prior wall (likely).** The z values of 2–5 SD mean the posterior for shape is prior-limited on one side. Intervals for native kernel quantities are prior-driven.
6. **Allee knife edges at range edges (established, rows 1135–1136).** This is the deepest finding of the night.
   - HERRREL05's "discontinuity" is one cell at the northeast edge of the western native range. From 1902 to about 1916 it sits on the Allee threshold, which is an unstable equilibrium.
   - A 10⁻⁵ change in habitat decides whether the West breaks out of its range edge: 791 cells differ by 1992, and the objective by 2,190.
   - Every habitat-error end point lies within ~10⁻⁴ of such switches. The leader is smooth up to 10⁻³.
   - Mechanism (likely): the error field gives the optimizer per-cell control of edge habitat, and it uses that control to park edge cells at the threshold, where escape timing is tunable.
   - The switch is a dynamical bifurcation, not a kink, so smoothing functions cannot remove it.
   - Consequences: gradient fits stall among knife edges, and HMC and gradient-based VI cannot run on this surface as it stands. The barrier logic of the paper rests on exactly these edge dynamics.

**Practical consequences for the error-field model:**
- About 19,400 coordinates. The current setup builds a dense finite-difference Hessian, and the SMC calibration scales the same way; both are infeasible at that size. Plan: exact Hessian on the 415 core coordinates; Lanczos (finite-difference Hessian-vector products, a few hundred) for the data-informed error directions; the prior's own scale for the rest.
- The drift part is 1–4% of Z's within-cell change. Dropping it halves the error coordinates (your call; it changes the model statement).
- Mode coverage: start VI seeds from the distinct optima (low-movement HERRS50, high-movement HERRS50REL / HERRREL05, collapsed HERR05), and compare ELBOs and where leaving and the correction land.

---

## 5. Toward the final model

**Leader as it stands (FINDWNS05).** The corrected model, plus:
- BOTH and the native shape;
- route SD .5;
- the native-range disease map, no regional field;
- 3-yr onset and ceiling .22.

Its strengths: every component is either a fix or is supported on unseen routes. Its weaknesses, both established:
- native juvenile movement sits above the prior's 95th percentile, held there by the tight route SD;
- the independent data sets pay for SD .5 (§1c).

Its VI is running (mean-field at about halfway).

**Leader + habitat-error field at scale .5 (candidate).** This is the only structural change in the round with large out-of-sample support (−1,168, SE 326) that the independent data agree with (§2a). At scale .5:
- the correction is moderate in habitat scores (6–11%);
- HERRS50 ends with native juvenile leaving at the prior's peak (.148).

What still has to be shown before locking it:
1. **HERRS50REL (done, rows 1134–1136):** scale .5 from the high-movement side settled at native juvenile leaving .188, inside the prior. So the movement collapse is avoided at scale .5 from both sides.
   - It kept a correction twice HERRS50's, which is HERRPIN05's size in scale-1 units.
   - In-sample it is 555 worse: data −1,227 (BBS −1,183, CBC −26, BBL −7, specimens −5, natal juv −4; natal adult +4), prior +1,778.
   - Withheld it is 305 better (SE 64), unseen routes 185 better.
   - So the data, in and out of sample, want more correction than the scale-.5 prior allows. That reopens the scale question on evidence: the larger correction transfers. Your magnitude concern (vital rates 35–63% at scale 1) still stands against it.
   - Possible readings: the habitat field's errors really are that large; or the field also absorbs other spatially smooth misfit at about 135 km.
2. **Knife edges first (§4.6):** no form of the error field can be fitted reliably, or sampled, until the edge sensitivity is handled. Candidate fixes (structural, your decision; each must keep the barrier):
   - escape under demographic stochasticity (expected density over chance mate-finding, so the escape probability is smooth);
   - randomized smoothing of the objective;
   - an error field kept off range-edge cells, or on a coarser basis;
   - sampling with tempered SMC without gradients.
3. **Vital-rate magnitude at .5 (done):** 11–21% of across-cell spread, against 35–63% at scale 1 with leaving pinned (§2b). Moderate, as intended.
4. **Adult kernels:** every error-field fit shrinks the native adult kernel (31–33 km vs 59) and changes introduced adult kernels. Not yet understood (unknown). Read against the adult leaving prior (peak .06).
5. **The bridge-era Plains:** with the field, 1966–93 Plains sinks rise and early Plains become a source in HERR05. That changes a headline claim, and withheld BBS cannot arbitrate it (§1a). The movement records, early CBC and specimens, which improved with the field, are the relevant evidence. Their per-region split is the next diagnostic.

**Decisions only you can make** (data neutral or near-neutral):
- 2-yr vs 3-yr onset; ceiling .22 vs .25;
- whether to keep the drift part of the error field;
- whether the native-shape prior SD .1 should be widened, given it binds in every fit;
- whether scale .5 is the fixed scale or should be learned under a prior.

The last one risks the ridge (§4) unless the scale's prior is strong.

---

## 6. What the round says about the method

- **In-sample gains of 20–200 from added flexibility were almost always route-level fitting** that did not transfer (AMP5L, FINAMP, FINFKX, FINKX, CAP, the regional field). The pattern to trust is unseen-route gain together with independent-data agreement.
- **The native juvenile leaving value is a symptom, not a target.** Where it lands reports what else in the model is absorbing local abundance. Read it against the prior's percentiles, never against another fit's value.
- **Pins are diagnostics only** (your 12-19 ruling). HERRPIN05's role was to show that HERR05's collapse was a basin, not the data's preference.
- **Twin vs full fits differ by ~4–5 points in the recent Plains breeder-sink share** (R1113). Report that share with this range in any form of the final model.
