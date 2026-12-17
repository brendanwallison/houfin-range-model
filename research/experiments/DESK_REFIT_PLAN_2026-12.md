# DESK refit plan (written 2026-11-30, for the next refit)

Status: PLAN ONLY. Nothing here has been run. Written from the records after the user's 11-30 decisions (TEST_LEDGER_2026-11-25.md row 205): a refit is likely, "it is most important to get DESK right", the fixed-parameter ramp replay is not a real sensitivity analysis, settlement survival is a bug to fix at the refit, and modern observations in dense regions might be weakly attenuated.

Abbreviations used below:
- **S** = `SANDBOX_INVASION_SHAPE_2026-11.md`, cited by line.
- **L** = `TEST_LEDGER_2026-11-25.md`, cited by row.
- **R** = `E:\Datasets\houfin\grid54\sandbox\DESK_FINAL_ENS2\DESK_ENS2_RESULTS.md`, cited by row.
- **RC** = `E:\...\sandbox\FINALFIG\ramp_test\RAMP_AND_CODE_CHECKS.md`.
- **F54** = `FIELD54_FIELD_2026-10-30.md`.
- **C** = `research/CONSIDERATIONS.md`.

Every claim carries a tag: [established], [likely] or [unknown] (memory houfin-explain-the-why).

Considerations that govern the plan:
- M6: regional change can be habitat.
- M14: report by prevalence tier.
- M23: judge transfer on withheld places.
- M26: a uniform trend is a clock.
- M29 and M30: early CBC effort and completeness.
- G11: season.
- G12: extrapolate through structure.
- P1: give the why.
- P3: pre-register.
- The no-immobility rule (C, 11-20).

---

## 0. The final DESK in one paragraph (what is being refit)

"ens2" is the plain mean of two DESK seeds of the recipe `nib_nicom` (S 15974; R header).

Each seed has these settings:
- **Treatment B.** All 21 management channels have their continental land-mean change removed per year (`states_v2_declockmgmt21`; S 13781).
- **Inputs kept.** HYDE population and buildings stay in, by user decision 11-13 (S 13679).
- **Early supervision.** Specimen presence from common species (`nicom`).
- **Species.** The invader-free 635-species teacher (S 13679, 13656).
- **Calibration field.** The joint whole-span field `zjoint.py --ws 1e-4 --lam_e 1e-2 --wc 0 --ridge r --anneal 500` (S 16701-16702), at the "annealed end point" (S 12991).

The finch reads the calibrated `Z_gathered` of the ens2 input. Training checks:
- Both seeds were trained on all places: `holdout_frac 0`, `n_val_cells 0` (R row 3a).
- The learned EMA half-life is 10.9 years in both seeds (R row 6a).

The calibration field is fitted AFTER DESK, with DESK's output held fixed [established, S 12442 design]. Its form is Z(s,t) = Dbar + u + A d(t) + R(s,t), with R = S Cr T L:
- S: 128 RBF centres, 200 km wide.
- T: 10-year cubic B-spline time functions.
- Rank 16.

Consequence: changing the calibration field needs only a CPU field refit, Stage F, an input rebuild and a finch refit. It does not need a new DESK training. The user's worry ("a DESK trained with a different calibration field could learn something different") applies in full to the FINCH: a refit of the finch with a different field is the real sensitivity analysis. DESK training itself never sees the field. Making DESK see the field would need a new end-to-end design that is not on record (decision D3).

---

## 1. What has been done, and what it showed

### 1.1 Calibration-field designs

| design | what it is | result | record |
|---|---|---|---|
| Production field_d (e4) | Fitted to BBS 1966-2025 only. Before 1966 R is a penalty-only continuation with a 1940s "hump". | Hump: early abs(R) ~.095-.12 in the 1930s, 1.7x its 1972 size [established]. Holding R flat at 1966, or tapering it to 0, leaves the finch essentially unchanged on arm A. The data mildly prefer the hump removed (-8 / -22 nats) [established]. | S 12447; S 13599 (1) |
| Frozen early extension ("ea") | All post-1962 coefficients fixed. Only the six pre-1962 time functions are refit, to specimens and early CBC, with an amplitude ridge toward the no-data continuation. | Early CBC carries real, transferable WINTER information: evaluation circles improve .04-.11 per list in 1902-39 [established]. No coupling carries it into summer Z: the cross-season test failed, with specimens +.15 to +9.8 [established]. Specimens anchor summer directly (held-out -.03 to -.09). About 70 % of the early signal is continent-wide; with per-species offsets the specimen gain falls -.053 -> -.015 [established]. Data-led amplitudes are implausible (1902 abs(dZ) .6-.8). Under the cap, only the specimens anchor the field. | S 11989-12045, 12180 (1)-(5) |
| Joint whole-span field (user design change 11-11 ~21:30: "one field fitted to all the evidence at once") | All of u, A, Cr and L refit. BBS 1966-2025 plus ws x specimen list NLL 1902-65, plus a ridge lam_e x sum(Cr[:, :6] L)^2 toward ZERO (factorization-invariant after the first grid). | Specimen weights above ~1e-4 wreck BBS (MSE x2 at 1e-2) and early CBC (+.1 to +.5 per list) [established]. At ws 1e-4 with lam_e 1e-2: held-out specimens -.109 per list, CBC neutral, BBS MSE +1.2 %. BBS-era Z still moves .046 per cell (guard failed; refit noise floor .019) [established]. Mechanism [likely]: early specimens can move only the static parts u and A, which also move modern Z. | S 12442, 12578-12585, 12666-12675, 13600 (2) |
| Same field, finch side | Arm A + cutoff, seeds 1-2, J200 / J330 | Lowers early ETF habitat by .12-.25 and leaves the Plains almost unchanged. D shallows by .1-.2, the rise grows to x1.37-1.51, objective -10 to -66 [established for these fits]. Same direction on the no-management, fertiliser and sedentary DESKs (S 13818-13820, 13550). Fit gain is in BBS-era ETF / GP routes. Early CBC counts get worse. | S 12958-12966, 13601-13609 |
| Optimiser end point | Last iterate vs annealed | D -.296 vs -.235 on one field. "Single-field results at the D = -.30 margin are not decisive" [established]. | S 13610 (5) |
| Joint field on the final DESK (ens2) | Same settings | The field is ~0 / flat before ~1935, then RAMPS over 1940-75 by ~.33 in abs(Z) (about half the modern spatial spread), equally in every Level I region [established, timing and uniformity]. The ramp supplies 59 % of the 1902-50 -> 1966-93 potential-growth rise (R .200 of .338 on all land) [established]. Mechanism: the zero-target ridge on the six pre-1962 time functions [likely, strongly; code-level reading]. | S 16767-16775; S 16744-16750; R row 5c |
| RFLAT finch refit | R held at its 1966-70 mean before 1966; finch refit | In-sample +42.5 / +46.9 nats (route counts +33.5, early CBC +19.5, nest +6.7, out-of-range +4.7, specimens -4.5). Withheld -11.7 (SE 7.6) [established, interim]. The early data, which withheld rows cannot test, decide the question. | S 16777-16793, 17049; L row 15 |
| Fixed-parameter replay at the MAP | flat9425 / flat1975 / rflat66 | From 1966 on: robust (median potential growth moves <= .04) [established]. 1940-65 median potential growth rises: East .82 -> .92-.95, Plains .76 -> .86, West 1.02 -> 1.12. No-release East goes from 58 % to 89-96 % of fitted [established, readout only]. Not a cost and not a refit (memory no-slice-costs). | RC §1; L row 203 |
| Calibration discards specimen detail? | Raw vs calibrated, along f | No [established]: within-region correlation .87-.99. The specimen detail that exists is mostly orthogonal to the finch direction f (.5-1.3 % of energy, against 1.6 % for a random direction) [established]. | S 12205-12240 |
| Expressiveness across 30 fields | Turnover and residuals | All fields agree to .005 SD where BBS supervises and diverge (.07 SD, range .27) only in the backcast [established]. Joint fields add mostly a UNIFORM early shift: continental part .26-.43, against .12 in production [established]. | S 13681-13720 |

Downstream effects on the final DESK, all from the ramp [likely for each]:
- Hudson Plain self-similarity .99 -> .91 (R 2b).
- The calibrated Nebraska narrative of ED10a reverses (R 6c).
- The continental share of the century change roughly doubles (R 4a).

### 1.2 Supervision sources and weights (DESK training)

| test | result | record |
|---|---|---|
| Specimen presence replacing early CBC (twins withhold field54_eval places) | Held-out early CBC lists, residents: 1940-52 +.062 / +.069 (2 seeds); 1953-65 +.035 / +.049; seed noise <= .007 [established]. Breeding-change k is within seed noise. Sedentary attenuation (k ~1.5) is not fixed. | S 11687-11690 |
| Bernoulli (CBC + specimen) term | Lower change correlation in both seeds; rejected | S 11688 |
| Combined CBC + specimen presence | Does not beat specimens alone. Worse on early lists (-.027 / -.007) [established] | S 12007-12021 |
| Arm A twin (management kept + specimens), 2 seeds | Early-list gain +.10-.11, replicates [established] | S 12153 (11-11 ~13:45) |
| Sedentary / common / common-sedentary restrictions | Sedentary-only fit gain does NOT replicate (seed 1 -85, seed 2 +21.5; seeds differ 150-160) [established]. No transferable early-data gain. | S 13818 area (11-13 ~11:45); S 12259-12300 |
| Specimen weight in the field | Only ~1e-4 is tolerable (see 1.1) | S 13600 |
| Era-specific specimen offsets | PROPOSED 11-13 as the open supervision decision. The 8 treatment DESKs were HELD for it (S 13786). They were later launched with the single 1902-65 offset when the GPU freed (S 15315-15320). No record of a user decision; "era-offset specimen diagnostic not run" (S 13830) | **open** |

### 1.3 Management treatments, seeds and recipes

| test | result | record |
|---|---|---|
| Clock audit; crop-weighted fertiliser | Per-crop-area rates act as clocks (M26). Crop-weighting costs no change skill at withheld places (twin: all .481 vs .471, sedentary common .565 vs .554; one seed) [established] | S 13549, 13644-13680 |
| Treatments A (clock fixed, census irrigation) vs B (all 21 de-clocked) x sedentary / common x 2 seeds | Withheld (alpha 15): no-management fields lose in the East / Northwest (two blocks, 4004 and 7021) and GAIN in the Plains. B common is the best no-management recipe (+120 / +62 vs management seed 1). Every difference is within ~1.3 SE [established for these fits; mechanism unknown] | S 15662-15677 |
| Seed spread | Two trainings of one recipe differ by up to ~315 in-sample and ~210 masked; 50-90 on withheld rows. Recipe choice needs >= 3 seeds per arm [established] | S 15615-15634, 15671 |
| Four free fields (PWS) on no-management fields | Withheld-neutral against coupled (mean -26 over 4); nest -44 to -70; overfits on the management field (+307) [established] | S 15890-15910, 15958-15969 |
| Ensemble | Plain mean of B-common seeds 1-2. Axis agreement: level R2 .80, temporal .66-.67. Aligned vs plain means differed <= .015 in an earlier comparison [established]. Averaging interpolates and does not beat the better seed on twins (S 11692) | S 15974-15976 |
| User preference | No-management four fields (memory prefer-nomgmt-four-fields). "Open items: no third B-common DESK seed." | memory; S 15972 |
| Treatment B keeps LUH3 irrigation place-specific | The Lubbock / 9.4 patch persists on ens2 (18 cells, median .60) [likely: the M31 artefact] | R row 2e |

### 1.4 Species package (the question to re-explain, L row 205 (c))

- **10-29 rule.** Memory `houfin-reference-community-all` says production Z uses "ALL species EXCEPT House Finch, all locations, all years -- no holdouts, no evaluation masks, sealed species included." That rule was about holdouts and masks: sealed and evaluation species go back in for production.
- **11-13 user decision.** At the 11-13 [PLAN], via the coordinator, the user decided to REMOVE invaders from the reference community (S 13644-13645).
  - Rule: introduced to, or self-colonised onto, the continent from outside, and spreading through the study area in 1902-2025. Species shifting range within North America are kept.
  - The user added four species (Lesser Black-backed Gull, Glossy Ibis, Spot-breasted Oriole, Muscovy Duck) and KEPT House Sparrow and Rock Pigeon (S 13656-13661).
  - Result: 665 -> 635 species; 3.6 % of BBS log1p mass (S 13679).
- **Why [likely, from the plan's framing "removal of obvious clocks + removal of obvious invaders"].** An invader's spread is the species' own front, not habitat change. A community-similarity representation reads it as habitat: the static decoder decodes Collared-Dove and Starling as habitat (S 13088). In the Plains the unanchored sedentary turnover excess is likely synanthrope gains, including Collared-Dove (S 13077). The 11-13 decision is later and more specific, so it supersedes the 10-29 note on this point [established from dates].
- **The memory note is stale** and should be amended: "all species except House Finch AND the 30 invaders (S 13656)".
- **One loose end.** The Starling is gone from the teacher, but its BBS readout is still fitted on Z in the feeder-group analysis (R row 4b).

### 1.5 Withheld-place skill: never computed for the final recipe

The paper's skill numbers all come from other DESKs [established]:

| quantity | value | source DESK | record |
|---|---|---|---|
| Regional change correlation at withheld places | .51 / .65 | v1-recipe October field twin | F54 l.143-150 |
| Arm A twin EMA (a proxy below field level) | sedentary common .55, all .47 | management kept, 1966-85 -> 1996-2025 | S 13060 |
| Specimen-vs-CBC gain | +.062 / +.069 | arm-A-era twins | — |
| Kernel fidelity | .91 / .988 | E086m | R rows 3a-3c |

The final recipe has no twin: neither seed withheld places (R 3a).

Questions this leaves open (each answered by an experiment in §3):
- Q1: the final recipe's regional change skill at withheld places.
- Q2: its specimen-vs-CBC gain.
- Q3: which calibration-field prior the early data support once the finch is refit.
- Q4: how many DESK seeds the ensemble needs.
- Q5: whether era-specific specimen offsets remove the continental early shift.
- Q6: whether dense-region attenuation changes anything.

---

## 2. The calibration-field problem

### 2.1 Why the ridge produces the ramp

1. R's time functions are 10-year cubic B-splines. The six whose support ends by 1962 carry the early field (S 12008, 12442).
2. The early-block ridge lam_e x sum((Cr[:, :6] L)^2) (S 12585) pulls exactly those six toward ZERO. It does not pull toward a continuation of the modern field. That was a deliberate choice: "toward 0 = no early field correction"; the morning design's no-data continuation "is not defined in a from-scratch fit" (S 12442).
3. The modern R is not zero, because the BBS terms set it. Once the early block is ~0, the overlapping B-splines across the 1962 join interpolate from ~0 up to the modern value. That gives a flat field before ~1935 and a ramp over 1940-75 (S 16767-16775) [likely; the shape is established, the code reading is direct].
4. Specimens at ws 1e-4 barely move the early block (R 5c) [established]. Larger weights fail the BBS and early-CBC guards (S 12578-12585) [established].
5. Because u (a static per-cell offset) absorbs the modern level, "R = 0 early" means "the early field = the modern static offset minus the modern R". That is a modelling choice of anchor, not "no change". The neutral prior when data are absent is persistence (no change), not reversion to zero [likely; this is the central argument of this section].

### 2.2 Candidate fixes, with evidence

| # | fix | evidence for | evidence against / risks | status |
|---|---|---|---|---|
| F1 | **Persistence (random-walk) prior on the time functions.** Replace the early level ridge with a difference penalty lam_d x sum_k ((Cr[:, k+1] - Cr[:, k]) L)^2 over all knots, so that with no data R stays at its first data-identified value. "Flat before the anchor" is the limit of large lam_d. | RFLAT (R flat before 1966) is withheld-neutral (-11.7, SE 7.6) [established]. On arm A, flat or tapered R was harmless, with -8 / -22 nats preferred (S 13599 (1)). Matches the anchor-before-clock principle: no data, no invented change. | On ens2 the in-sample data prefer the ramp by ~45 nats (route counts +33.5, early CBC +19.5) [established]. That can be read two ways: real early change, or the finch compensating elsewhere (S 16793) [unknown which]. Also a prior choice; it removes the ramp's early-East poverty, which moves the swing (L 203). | not built; small change to zjoint.py |
| F2 | **Weaker zero ridge plus amplitude cap.** lam_e 1e-3 / 1e-4 | Larger specimen gains (-.137 / -.154 per list) (S 12666) | Fails the pre-registered 1902 abs(R) cap of .15 (.29 / .36) [established]. Still targets zero, so the ramp stays. | tested on arm A only |
| F3 | **Stronger early anchoring by data** (larger ws, or early CBC through a coupling) | Specimens and CBC carry real early information (S 12013) | Larger ws wrecks BBS and CBC; CBC fails the cross-season test (S 12013, 12578) [established]. Most specimen detail is orthogonal to f (S 12205) [established]. | rejected by records |
| F4 | **Era-specific species offsets** on the specimen (and CBC) term, so that a continent-wide composition shift (collecting fashion, M29 / M30) cannot drive a uniform early Z shift (M26) | About 70 % of the early signal is continent-wide; offsets cut it and remove the CBC conflict (S 12013 (iv)) [established]. This was the open 11-13 supervision decision (S 13786). | Offsets can also absorb real continental change (M30 corollary) [likely]. Specimen gain falls to -.015 per list. | the decision was never taken |
| F5 | **Time-basis choice.** Knots before 1962 tied to data density; or a separate early basis | Shapes the ramp's location | Does not address what the field shrinks toward; cosmetic on its own [likely] | not tested |
| F6 | **Symmetric level prior.** The same ridge on every time function (mean-zero R over the whole span), with no special early block | Removes the asymmetry that creates the ramp [likely] | Pulls the modern field too; BBS then refits u and A; adds modern-Z movement (the .046 problem) [likely] | not tested |
| F7 | **Fix u and A at the BBS-only refit and fit only R** (the "ea" frozen design) | Stops early data moving modern Z (S 12675) | Rejected by the user 11-11 in favour of one joint field (S 12442) | do not revive without the user |

**Recommendation.** Make F1 the primary variant, with F4 as a crossed factor (2 x 2: zero vs persistence, single vs era offsets). F2 serves only as a bridge to the current field.

Every arm gets the full guard set from S 12442:
- held-out 1940-52 specimen lists;
- held-out CBC lists and the evaluation circles;
- BBS MSE (< 2 %);
- modern Z movement against the ws0 refit noise floor (.019);
- the 1902 abs(R) cap;
- the continental share of early change (S 13718 method).

Then refit the finch, in-sample plus a withheld twin. The early finch terms (specimens, CBC counts, absences, native viability) decide; withheld rows cannot (S 17049).

---

## 3. Proposed retraining experiments, in priority order

Yardsticks, the same for every arm (memory desk-change-skill-yardstick, sedentary-primary, report-prevalence-tiers, kernel-robustness):
- (a) DESK regional change correlation at withheld places: 162-km blocks, 1966-86 -> 2005-25, `z_assim_evaluate` unchanged. Sedentary common first, then sedentary and all, with tiers. Field level, not DESK EMA.
- (b) Finch fit: in-sample by term, plus withheld rows (`heldout_blocks_rows.py`, core / margin split, L row 14).
- (c) Seed agreement: level and temporal identity R2 (S 11692, 15974).
- (d) Held-out 1940-52 specimen / early-CBC lists for the field.
- (e) Early finch-term sum.
- (f) Readouts on the scorecard with no thresholds (memory judging-swing): 1940-65 regional potential growth, deficit, rise, no-release share.

Compute (from past runs):
- DESK, 500 epochs: 7.8-8 s/epoch on a TACC A100 (~65-70 min, fits the 2-h gpu-a100-dev cap), or 4.7 s/epoch on the local 3090 (S 11542, 11728). The **local GPU is released to the user** (memory run-planned-work), so all DESK training goes to TACC.
- Production field e4: ~5 min TACC CPU. Twin field: ~4 min. Twin scoring e3: ~19 min (F54 l.218, 137).
- zjoint: CPU; runtime not in the records I read [unknown].
- Stage F plus J200 vlFA input: ~1 h CPU [likely].
- Finch fit on an A100: ~20-70 min from a nearby converged state (S 15373, 16866). The masked twin doubles it. The withheld score is local CPU.

| P | experiment | what changes | what it tests | cost |
|---|---|---|---|---|
| 0 | **Bookkeeping (CPU, no fits).** (i) Confirm the species set (D1). (ii) Table of BBS cell-years and routes by CEC Level II x era, plus withheld-block membership (needed for §4). (iii) Read the nib run logs: is `desk.balance` (4x4 extent tiles x decade, n^-.5, cap 5) on? The repo default is on (`config/esk_desk_config.json` l.200); not checked on the run [unknown]. (iv) Does an invader-free twin root (masked field54_eval places, obs_noinv) exist? No record of one [unknown]. (v) Port zjoint to twin mode (training rows only, `--summer interp` analogue). | — | prerequisites | < 1 day CPU |
| 1 | **Calibration-field 2 x 2 on the existing ens2 seeds (no DESK retrain).** {zero ridge (current), persistence F1} x {single offset, era offsets F4}, both seeds, then plain mean, Stage F, input. Finch refit from RO1_LEFF (final structure, after the §5 bug fixes, or before them as a separate factor, D6), in-sample plus a masked twin. | field prior | Q3, Q5: early-term sum, withheld, early-era readouts; F1 against RFLAT as a cross-check | 8 zjoint (CPU) + 4 inputs + 8 finch fits (~4-8 A100-h) |
| 2 | **Withheld-place twins of the final recipe** (nib nicom, invader-free, treatment B). Seeds 1-2 (3 if P4 runs). Twin field = the winner of P1's design, plus the current field for continuity. Scored with z_assim_evaluate. | none to the recipe | Q1: the .51 / .65 yardstick finally on the shipped recipe, at field level and EMA level | 2-3 A100 DESK runs (~1.2 h each) + twin fields + scoring (~1 h CPU) |
| 3 | **Supervision twins of the final recipe:** specimen (= P2) vs early-CBC presence, 2 seeds each, scored on held-out early CBC lists (score54) and sedentary breeding change k | supervision | Q2: whether the ~10 % sentence survives on this recipe | +2 A100 DESK runs |
| 4 | **Seed sensitivity.** nib nicom production seeds 3 and 4 (TACC), fields at P1's choice. Finch fits on each single seed plus ens2 / ens4. Report the between-seed SD of: the early-term sum, withheld score, 1940-65 East / Plains potential growth, deficit, no-release share; plus level / temporal identity R2. Rule (pre-register): the shipped field is the mean of all trained seeds; recipe comparisons need >= 3 seeds (S 15634) | seed | Q4, and whether ens2's ramp-era numbers are inside seed spread | 2 A100 DESK runs + 4-6 finch fits |
| 5 | **Attenuation test** (§4), finch side first | likelihood weights | Q6 | 4-6 finch fits |
| 6 | **DESK-side options, only if P1-P5 point to them:** (a) era offsets inside DESK's own specimen term (DESK retrain, not just the field); (b) Level-II rebalance of DESK's training loss; (c) a third clock treatment for High Plains irrigation (census, as treatment A) on the B recipe, since the Lubbock patch persists (R 2e) | DESK loss / inputs | whether the change reaches the finch (trace raw -> calibrated -> f -> terms; memory trace-signal) | 2 seeds each, plus a twin |

Each experiment is pre-registered in S before it runs, with its prediction (P3). If P1 picks a field other than the current one, P2-P4 use it. P2 and P4 can start in parallel with P1, because twin and seed DESK training does not depend on the field.

---

## 4. Attenuating modern observations in dense regions

### 4.1 Motivation in the records

- **Where flexibility goes.** Extra flexibility goes first to BBS route-level contrasts. Four free fields: -506 in-sample but +303 withheld; hierarchical amplitude buys only route levels (S 15639-15660) [established].
- **What decides comparisons.** Withheld recipe comparisons hinge on two blocks (4004, 7021) (S 15671) [established].
- **The leaving rates.** Native juvenile leaving sits at .058 against a prior mode of .20, and native adult at .262 against .10 (L row 202). The survey side resists movement: alpha 100 vs 19 costs +40 withheld (S 15655).
- **Whether attenuation would move native leaving toward the priors is [unknown].** The native range is western and the densest BBS is eastern, so the link is indirect. Before building anything, localise the leaving cost by Level II with `row_ll_compare` at a pushed leaving value (memory tension-is-signal).

### 4.2 Options

| option | how | interaction: DESK calibration field | interaction: finch likelihood | no-covariate rule (memory no-covariate-partition) | literature (verify before citing in the paper) |
|---|---|---|---|---|---|
| A. Power / tempered likelihood on a subset | Multiply the log-likelihood of modern BBS rows in region r by eta_r < 1 (the same eta for every dense region, or eta tied to density). This is the generalized-Bayes posterior; the SMC target becomes the tempered posterior | Weights the BBS coordinate MSE by cell-year; R's 200-km RBFs then follow dense-region quirks less | Weights route-count rows; the route-effect prior is not weighted | No conflict: a data-weighting choice, not habitat structure | Bissiri, Holmes & Walker 2016 JRSSB 78:1103; Holmes & Walker 2017 Biometrika 104:497 (choosing eta); Grünwald & van Ommen 2017 Bayesian Analysis 12:1069 (SafeBayes: eta chosen by sequential predictive loss); Wu & Martin 2023 Bayesian Analysis (comparison of eta rules) |
| B. Coarsened posterior (c-posterior) | Condition on the data lying within a discrepancy alpha of the model. Its tractable approximation is a power eta = alpha / (alpha + n) on the whole likelihood. Applied per region it reduces to A, with eta tied to n_r | same as A | same as A; alpha calibrated by a fit-vs-complexity elbow | No conflict | Miller & Dunson 2019 JASA 114:1113 |
| C. Region-capped effective sample size | w_r = min(1, n_cap / n_r) per region x era (or n_r^-p, as DESK's own `stratum_weights`), so no region contributes more than a set effective number of rows | DESK training ALREADY has this machinery (`desk_training.py` l.2936-2992: tiles x decade, n^-.5, cap 5; extent tiles, not ecoregions). Level II strata would be a config change [likely] | New row weights in the BBS terms | Mild: the strata are ecoregions, but they weight data and do not structure habitat. Density-defined strata (equal-area hexes) avoid ecoregion identity altogether | BBS composite trends weight strata by area, not by route count (Sauer & Link 2011 Auk 128:87); sampling-bias weighting and spatial thinning in SDMs (Fourcade et al. 2014 PLoS ONE 9:e97122; Boria et al. 2014 Ecol. Model. 275:73) |
| D. Observation-side discrepancy term | A smooth region x year random effect on the BBS mean (Level II x 5-yr B-spline), tight prior (memory strong-priors: sd ~.05-.1 log-count), modern era only | Could also enter the field as a regional-year offset; it would compete with R directly (R is a space x time field), so not recommended there | Absorbs idiosyncratic regional trends. But a free term on what BBS measures erases it (memory nuisance-terms-check) and can eat the dynamics signal (memory regional-trend-not-dynamics, M6) | **Gray zone:** ecoregion-defined structure in the final model. The user allowed ecoregions for diagnostics only. Needs D5 | Kennedy & O'Hagan 2001 JRSSB 63:425; Brynjarsdóttir & O'Hagan 2014 Inverse Problems 30:114007 (a discrepancy needs a tight, informed prior or parameters go unidentified); BBS stratum-year effects (Link & Sauer 2002 Ecology 83:2832) |
| E. Cut / modular inference | Let the dense modern BBS inform habitat but not the movement parameters (cut feedback) | — | Stops BBS route detail from steering movement; not a weight | Structural; needs user | Plummer 2015 Stat. Comput. 25:37; Jacob et al. 2017 (arXiv 1708.08719) |

**Pros and cons.**
- **A, B and C** are simple, keep the model whole and are reversible.
  - They need eta (or n_cap) chosen by a stated rule.
  - The posterior becomes generalized Bayes: interval width depends on eta, so the Methods must say so.
  - They reduce information everywhere in dense regions, not only the idiosyncratic part.
- **D** targets exactly the idiosyncratic part, but it is the most dangerous term for erasing signal, and it touches the no-covariate rule.
- **E** is principled for "the trees should not set movement", but it is the hardest to implement in the Laplace / SMC machinery.

**Recommendation.** C, with density-defined weights. The weight is computed from survey effort (routes or cell-years per region x era) through a capped n^-p. The strata are Level II for interpretability, and an equal-area hex version serves as a check.

Order of application:
1. The finch BBS likelihood first.
2. The calibration field's BBS term second.
3. DESK's training loss last, and only if the first two show an effect.

Choose p or n_cap by a pre-registered rule: Holmes & Walker's information-matching, or a SafeBayes-style sequential predictive score on withheld blocks. A post-hoc search over the score is not acceptable.

Keep D as a diagnostic only, unless the user decides otherwise (D5).

### 4.3 Small test design

1. **Diagnostic (CPU).** Per-row likelihood decomposition at the final MAP by Level II x era. Show where the route-count terms concentrate, and how much of the leaving-prior cost (refit at a pushed native juvenile leaving) sits in dense regions.
2. **Finch fits (A100, in-sample + masked twin).** Arms:
   - base;
   - C with p = .5, cap 5 (DESK's own setting);
   - C with p = 1 (hard ESS cap);
   - A with one global eta on dense regions, chosen by the Holmes-Walker rule.
3. **Readouts.**
   - Withheld total, split into dense vs sparse regions and core vs margin.
   - Leaving rates against their priors, in prior SDs (memory spread-misspecification).
   - Kernel means.
   - Early-term sum and 1940-65 regional growth.
   - Prediction [mine]: leaving moves less than .5 prior SD [unknown].
4. **If an arm improves withheld sparse-region rows without hurting dense ones:** apply the same weights to the calibration field's BBS term (P1 rerun), then consider the DESK loss.

---

## 5. Bundle into the same refit

1. **Settlement-survival bug** (`BUG_SETTLEMENT_SURVIVAL_2026-11-30.md`) [established in code].
   - Intended model: one convention for both ages. Journey survival is charged for the whole trip to the SETTLED cell, then the settled cell's age-specific survival and (1 - disease) apply. Settlement allocates arrivals before any mortality.
   - The user must confirm the exact form before implementing (bug file; D6).
   - Size at the MAP: adults < 2 %; juveniles +3-4 % in 2010-25 and +13-20 % in 1966-93; take-off unchanged (RC §2(i)).
2. **Settlement in the banding likelihoods** (`natal_lik`, `bbl_cost`).
   - Settlement moves ~87 % of dispersers one cell. Mean displacement: juveniles 101 -> 125 km, adults 74 -> 95 km. The tail is unchanged (RC §2(ii)) [established].
   - Add the 3x3 K-weighted settlement to the predicted displacement distribution in both terms.
   - The fitted short-range kernel shapes will move [likely]; by how much is [unknown].
3. **Testing.**
   - Identity check: settlement off reproduces the old objective exactly.
   - FD gradient check.
   - Withheld twin.
   - Test with the leading candidate (memory spread-misspecification, 11-25 note), not alone.
4. **Ordering.** Apply (1)-(2) to every P1 / P5 finch fit, or run P1 once without them as the bridge to the current MAP (D6).
5. **Stale memory.** The species-set note (§1.4); it should be amended.

---

## 6. Decisions needed from the user

- **D1. Species set.** Keep the invader-free 635 (the 11-13 decision, S 13644 / 13656), and amend the stale 10-29 memory note? Keep or drop the Starling readout in the feeder analysis?
- **D2. Calibration-field prior.** Persistence (F1) as the new primary, against the current zero-target ridge? And take the held 11-13 decision on era-specific specimen offsets (F4): test them as a factor (recommended)?
- **D3. Field stays post-hoc?** DESK never sees the field, so field variants need only finch refits (cheap). Is an end-to-end DESK + field design wanted (new build, unknown cost)?
- **D4. TACC GPU budget.** ~6-9 A100 DESK runs (twins, supervision twins, seeds 3-4), ~1.2 h each, plus ~20 finch fits. The local GPU stays the user's.
- **D5. Attenuation.**
  - Which terms: finch BBS only, or also the field and DESK loss?
  - Which unit: Level II vs density-defined hexes.
  - Is an observation-side Level II x year discrepancy term (option D) admissible in the final model, or diagnostics only (the no-covariate rule)?
- **D6. Settlement bug.** Confirm the intended form. Apply the bug fixes in every refit arm, or keep one bridge arm without them?
- **D7. Seeds.** Ship the mean of all trained seeds (3-4) rather than ens2?

## User decisions (2026-11-30, late evening)
- D2: YES - persistence prior as the new primary for the calibration field's early years; test era-specific specimen offsets as a factor.
- D3: NO joint DESK + field design ("the flexible field will overfit as well as destroy interpretability"). Field stays post-hoc.
- D4: GPU budget OK for DESK trainings + ~20 point-estimate (MAP/Laplace) finch fits; NOT 20 SMC runs (one SMC for the final model).
- D5: NO discrepancy terms. Attenuation by data weighting only; unit (Level II ecoregion vs survey-density cells) - Claude recommends density cells/hexes with Level II as a check (pending user confirmation).
- D6: apply the settlement-survival fix (and settlement in the banding likelihoods) consistently in every arm; no unfixed bridge arm.
- D7: ship the mean of 3-4 seeds.
- D1: pending (Starling in the feeder-group analysis; user asked what that analysis is).
- Intended survival rule: pending (option 1 travel-only factor x settled-cell survival, or option 2 journey survival to the settled cell replaces annual survival for movers).

## Population-model refit candidates: disperser survival (user 2026-11-30)
Recorded design: Q = annual survival read along the path (20 points), REPLACING annual survival for movers; distance hazards were
tested and rejected (ladder step 21; DISPERSAL_SYNTHESIS_2026-10-31). Destination weighting was never tested (user 11-30).
- Baseline: endpoint consistency fix (BUG_SETTLEMENT_SURVIVAL_2026-11-30.md; option (a) path to landing or (b) path to settled cell
  for both ages - user to choose).
- M1 mixture: S_mover = w * S(settled) + (1 - w) * Q(path) [prefer logit-scale mixing, as Q], w ~ Beta(10,10) (informed, centred .5).
- M2 distance-weighted: w(d) = w0 / (1 + d / d0), d = trip distance (kernel piece distance); w0 prior as M1, d0 ~ tight lognormal
  near the juvenile kernel mean.
- Outcome (user 2026-12-07): set aside for the final model - the mixture weight is not identifiable and its estimate is biased (planted .85 -> .63, absorbed by fecundity); the distance-faded M2 remains a plausible candidate (withheld -12.2, SE 6.7). SANDBOX 12-03 MIXTURES; ledger 366-369, 622.
- Guards (pre-register, as for the J1 hazard): null (w returns to its prior) and planted recovery (simulated data with a known w);
  watch absorption by fecundity / founders, which defeated the distance hazard. Score: withheld totals, Plains source-sink,
  front timing; MAP fits first (budget D4), SMC only for the final choice.

## Giving the banding data more weight (user 2026-12-01; after at least one SMC fit)
Plan A stays observation thinning. Alternatives discussed:
- REJECTED: correcting BBS information for autocorrelation (user: the population/movement model already models spatiotemporal
  autocorrelation; any residual correction would be ad hoc).
- REJECTED: cut / modular inference (user: the population model can reasonably inform movement; the worry is that it overwhelms it).
- REJECTED: sequential banding-only prior (valid only if the joint fit drops the banding likelihood -> same posterior approximated;
  widening it weakens the banding data).
- CANDIDATE: power weight w > 1 on the banding likelihoods (natal movement records, adult m-array), reported as a stated
  sensitivity, not a correction (no principled w).
- FIRST: per-term information diagnostic at the MAP - curvature each likelihood term contributes to each movement parameter
  (juvenile/adult leaving native/outside, kernel means/shapes): outnumbered-but-agreeing (weight helps, likely toward priors) vs
  conflicting (weight moves misfit elsewhere -> localise per houfin-tension-is-signal).

## VI vs SMC-HMC posterior comparison (user 2026-12-01; after the W3 SMC posterior is complete)
Records: no VI method has been run on this model (grep ADVI/variational/pathfinder/flow, 12-01).
Goal: does a robust set of VI methods reproduce the SMC-HMC posterior (432 sampled coordinates, final model, same target)?
Methods (same target code, same coordinates/whitening as SMC; >= 3 seeds each; equal gradient-evaluation budgets reported):
- Laplace at the re-optimised mode (already computed; baseline).
- Mean-field Gaussian ADVI; full-rank Gaussian ADVI; low-rank + diagonal Gaussian.
- Multi-path Pathfinder (Zhang et al. 2022), with and without PSIS resampling.
- Normalizing flow (e.g. RealNVP / IAF / neural spline; flowjax or numpyro), reverse-KL; plus a mass-covering variant if
  feasible (e.g. alpha- or chi-divergence, or forward-KL fine-tuning on SMC draws as an upper-bound reference only).
Fairness: identical target and parameterisation; optimizer/step-size tuning budget fixed in advance and the same for all; report
ELBO traces and convergence; seeds; wall time and gradient evaluations.
Comparison to SMC (W3_R1, and W3_R2B if complete; SMC replicate disagreement = the noise floor):
- marginal medians / 90% intervals of all coordinates and of named quantities (four leaving rates, kernel means/shapes, field
  amplitudes, founders-related, observation parameters);
- derived quantities that carry the paper: regional potential growth by era, sink shares (habitat and contribution), no-release
  shares, isolation shares (via the finalfig draw path, ~40 s/draw local CPU);
- distribution distances: sliced Wasserstein and MMD vs SMC, relative to the replicate-vs-replicate distance;
- PSIS k-hat of each VI approximation against the target (reliability of importance-reweighting);
- calibration of tails: coverage of SMC draws by VI intervals.
Compute: VI fits need gradients of the full target -> TACC GPU (one slot each, a few hours); comparisons on local CPU.

## Kernel resolution vs settlement (12-02)
Grid 54 km; settlement hop <= 1 cell (54/76 km); adult kernel mean ~78 km (~1.4 cells), juvenile ~124 km; path-survival pieces 4 directions x
3 bands (edges 155.4 / 482.7 km), own cell split equally among directions. For adults the hop is the same scale as the trip (settlement
moves ~87 % of dispersers; adult mean displacement 74 -> 95 km; INFODIAG round 2/settlement checks), so: (1) option (b) + settlement in
the banding likelihoods are needed together so the scored, simulated and path-survival movement match; (2) candidate (below those):
finer first distance band(s) for path survival (cf. 11-17 O4 41-piece structure used only in the habitat-choice oracle screen) - test
only with (1) in place; resolution below ~1 cell is moot while settlement blurs by 1 cell.

## Path survival must follow distance: zero-distance piece + finer radial bins (user 12-02; structural fix, with the endpoint fix)
Established from the 11-16 pathkernel construction: path survival Q_k is a PIECE-level average (20 shrunk copies of the whole piece);
own-cell kernel mass is split equally among the four short-band (0-155 km, ~3 cells) direction pieces. So a disperser whose draw is
distance zero is charged the short band's average path into its home cell (habitat up to ~3 cells away), while a non-disperser in
the same cell pays pure home survival; one-cell movers are charged the band's typical path. User had asked for more radial splits on
11-16 (memory houfin-zdisp-follows-kernels); the 3-band shortcut persisted.
Fix: (1) zero-distance mass = its own piece with home-cell survival (identical to stayers); (2) finer radial bins near the origin
(e.g. 1-cell, 2-cell, ... bands per direction, or per-distance path averages) so path survival tracks actual distance; then
option (b) (path to the settled cell) on top. Size at the fit: LEAVECHECK (Q_k(home) vs S(home)); interaction with the +7,404
option-(b) change: SETTLECOST decomposition.
- Option (b) implementation note (SETTLECOST 12-02): mask arrivals to land BEFORE per-piece settlement (off-land arrival mass is huge
  for some pieces through the edge-correction boost; currently killed by Q = 0 off land). Corrected size at the fit: objective +33.7,
  breeders -0.6..-1.9 %; cost +10 % time, no extra memory.

## User decisions 2026-12-02 ~19:40 CST
- D1: drop the Starling from the feeder-group analysis and recompute (Claude's recommendation accepted).
- D5: attenuation unit = survey-density cells, Level II ecoregions as a check (accepted).
- Order: (1) P0 bookkeeping, then DESK trainings on TACC (they do not depend on model code); (2) population-model fixes built and
  identity-tested locally in parallel; (3) finch fits once both are ready, every arm with all fixes (D6).
- W3_R2B paused at its stage boundary (the model it samples is being changed); no helper added. W3_R1 is the posterior of record.
- Use all available TACC resources for the refit work.

## User directive 2026-12-02 ~19:50 CST: run all variations, iterate; under-movement hypothesis
- Run ALL planned variations (disperser-survival mixtures M1/M2, attenuation (density cells, L2 check), banding power weight,
  VI comparison, DESK P1-P6), and iterate on each as results demand.
- Hypothesis to test throughout (user): under-movement inflates habitat quality in historic sinks such as the Great Plains. Clamping
  movement is an easier way to explain why the western population failed to invade long ago than a genuinely poor Plains habitat.
  Readouts for every arm: Plains potential growth by era, sink counts/shares (state the denominator), the four leaving rates vs
  priors, kernel distances, and the habitat field amplitude. Look for the trade-off: does more movement co-occur with lower Plains
  habitat quality, and which data terms pay?
- Habitat field amplitude: the field is dragged beyond its N(0,1) prior. A learned hierarchical amplitude made the posterior intractable.
  Examine whether a rational, pre-justifiable reason exists to pin the scale above 1 (from the field's construction or units, or from
  evidence independent of the scored data; memory houfin-prior-from-likelihood-data), and test the pinned value.
- Then: other very small, targeted, surgical model tweaks with a stated rationale, explored ONLY AFTER all the changes already
  discussed (bug fixes, the five corrections, banding settlement, the variations above) are in.

## P0 bookkeeping results (2026-12-02 ~20:00 CST; DESK refit agent)
Evidence files: `E:\Datasets\houfin\grid54\sandbox\DESK_REFIT_1202\P0\` (P0_effort_by_L2_era.csv, P0_effort_summary.json); scripts in
scratchpad `refit1202/` (mirrored on TACC `research/takeover_claude/refit1202/`). Ledger rows 301-309.

**(i) Species set.** The shipped seeds are the invader-free 635-species package [established: both seed configs point at
`field54_prod_noinv` and `specimens_v2_noinv/restricted/..._com.npz`; `obs_noinv/NOINV.json` 665 -> 635, 30 removed, 3.6 % of BBS log1p
mass]. The memory note `houfin-reference-community-all` is NOT stale: it already carries the 11-30 amendment ("Superseded in part ...
635-species invader-free package"); §1.4's "the memory note is stale" is out of date. No memory change made. The D1 recompute (feeder
group without the Starling readout) is not part of this pass.

**(ii) Survey effort by CEC Level II x era** (eras = the finch withheld scorer's 1966-93 / 1994-2020 / 2021-25; full table in the CSV).
- DESK supervision: 87,524 BBS 54-km cell-years. Finch: 123,191 BBS route-year rows 1966+ (19,127 route-observer series).
- Concentration [established]: five Level II regions hold 52 % of finch route-years: 8.3 Southeastern USA Plains 19,448; 8.1 Mixed Wood
  Plains 13,028; 6.2 Western Cordillera 11,283; 8.4 Ozark/Ouachita-Appalachian 10,856; 9.4 South Central Semiarid Prairies 8,958.
  By Level I: ETF 54,602 (44 %), Great Plains 23,993, Northern Forests 16,251, NW Mountains 11,283, N. American Deserts 11,444.
- Density per land cell (route-years / land cells): 60-63 in 8.1-8.4, 8.2 and 5.3; 20-30 in the Plains (9.2-9.4) and Cold Deserts;
  2-11 in 5.1, 10.2, 9.6, 12.1. Route-years per occupied cell: median 39.5, p10 8, p90 93, p99 187. This is the survey-density unit
  D5 asks for; the attenuation weights can be built from it directly.
- Withheld places: (a) finch withheld rows = 31 pinned 216-km blocks (all years) + all 2021-25 rows = 26,728 rows (14,524 block rows
  before 2021); share by region 9-29 % (Warm Deserts and Texas-Louisiana Coastal Plain have no pre-2021 withheld block rows).
  (b) DESK twin withheld places = 351 held-out + 379 buffer cells (730 cells, 25,945 of the 87,524 cell-years). Their share is uneven:
  5.3 Atlantic Highlands 76 % of cell-years, 8.2 Central USA Plains 57 %, 8.1 46 %, but 9.3 9 %, 8.4 12 %, 8.5 13 % [established].
  Consequence for P2 [likely]: the twin's regional change skill is weighted toward the Northeast / Midwest blocks; report per Level I.

**(iii) `desk.balance` in the shipped nib nicom runs: ON** [established]. Both seed configs: `balance {enabled true, n_min_quantile .25,
spatial_bins 4, cap 5, power .5}`; both training logs: "rebalance ON (n^-0.5, n_min=185, cap=5): earliest-quartile (<= 1986) share of
pool rows 0.253 -> effective 0.294; weight range 0.72-2.77 over 105 strata" (4 x 4 extent tiles x decade). So DESK already down-weights
dense tile-decades by n^-.5 (max/median stratum size 4x); any further attenuation acts on top of this.

**(iv) Invader-free twin root.** None existed [established: no field54_eval_noinv on TACC or E:]. Built 12-02 on TACC (job 3634201,
9.5 min): the field54_eval protocol (held-out + buffer cells removed, sealed species excluded) on `obs_noinv` eval parts
(`refit1202/trim_obs_eval.py`, same 30 species removed: 369 -> 354 species, 3.9 % of eval BBS log1p mass) -> `runs/field54_eval_noinv`
(18,198 summer training cell-years 1996-2025 + the interp pre-1996 training-place rows; winter 72,238 training lists). Twin early
supervision: specimen presence on the twin readout, dev/sealed dropped, held-out/buffer rows dropped (93 species, 4,339 lists; v1 twin
96 / 4,346), restricted to common species (32 species, 3,772 lists); twin early-CBC presence restricted to common species (95 species,
10,709 lists). Restrictions reuse the production classes (prevalence tier from the 665-species production BBS points), so the species
split is the production one species by species.

**(v) zjoint in twin mode: not yet ported.** Needed only for the joint-field version of the P2 twin score. The v1-comparable yardstick
(.51 / .65, FIELD54 e3 `field_d_interp`) uses the BBS-only twin field (`z_assim.py fit` + `z_assim_evaluate`), which needs no port.

**Other findings while preparing.**
- Recipe identity on TACC [established]: the TACC-prepared seed-3 root differs from shipped seed 1 only in `desk.seed` (every config leaf
  after path mapping; every FROZEN_SOURCE code hash identical). The five twin roots differ from the 11-10 twins only in states, the
  aux_presence block and seed (code hashes identical).
- Joint-field provenance gap (S 16696, 16701) resolved [established]: `ASSIM_DONE.json` `source_sha256` is the hash of
  `z_assim_early.py` (export() hashes its own file), and it matches the local copy (276261a1); `zjoint.py` is not hashed. The local
  zjoint.py (dated 11-13) predates the 11-20 run and is the code that ran [likely]. The TACC refit of the zero-ridge arm is compared with
  the shipped field as a direct check.
- `cells_meta.npz` (zjoint's Level I lookup for the diagnostic amplitude tables) had been deleted from the scratchpad; zjoint2.py reads
  Level I from `grid54/regions/cec_level1_54km.tif` instead (diagnostics only).

### Added readout 2026-12-02 ~23:55 (from the W3_R1 posterior mechanism checks, ledger row above)
Every refit arm also reports the post-1994 BBS regional trajectory bias (model minus observed regional log mean by CEC Level I x era; W3_R1: ETF 2010-25 ~+10%, Northern Forests +9%/+16%, Marine West Coast +14%, all routes +5.5%; none in 1966-93), so we see whether the DESK changes, the population-model fixes or the variations remove the late eastern over-prediction.

### User clarification 2026-12-03 ~08:20: the under-movement hypothesis is general
User: the early-Plains non-invasion "is just a particular case where I believe the model is prone to cheat. Even if there was no
history at all, under-estimating movement in the observed era would likewise lead to less immigrants in marginal or source patches,
which the model would compensate with upwards bias in vital rates."
Readout for every arm (replaces the Plains-by-era headline): all regions x all eras against an explicit baseline and a scale; the
core quantity is potential growth and its vital-rate parts in MARGINAL / SINK cells (classified by immigrant share, Runge C and
occupancy margin, denominators stated), set against the immigration those cells receive. Test: across arms and in the pinned
refits, does more movement lower the fitted vital rates of immigrant-dependent cells, everywhere and in every era?

## User directive 2026-12-03 ~10:00: find what makes modern potential-growth sink shares too low
User: "Keep working autonomously to identify factors that are potentially causing modern potential growth sink portions to be
under-estimated." Habitat sink = potential growth Sa + Sj*Fmax < 1 (disease-free, crowding-free). Candidates from 12-03 evidence:
(1) movement held low (pinned-leaving refits raise sink shares; established direction); (2) disease form absorbing the modern decline
(potential growth excludes disease; incl. disease the modern Plains breeder share is ~15-16 % vs ~11 %); (3) crowding / Allee routes
(13-38 % of Plains effective sinks have potential growth >= 1); (4) K-weighted settlement starving poor cells of immigrants;
(5) within-cell averaging / DESK resolution; (6) data terms holding vital rates up (NestWatch fecundity, BBS route effects, specimens);
(7) field amplitude (ampx5, U/UZ/UE/UZE running). Method: attribution first (which terms/parameters hold modern Plains / marginal-cell
vital rates up; localised), then short refits on the indicated levers; readout = modern sink shares by region (breeder- and cell-
weighted, disease-free and disease-inclusive), effective-sink decomposition, fit cost, withheld where a lever is a candidate.

### User decision 2026-12-03 ~11:50 (disease form)
After the disease screen (ceiling .22 is the only tweak that moves the toll; one amplitude cannot match both H&D's early speed and
plateau; Hill factor near saturation under the 11-14 k_half pin), user: "Whatever you think is best is fine to try." Approved for
testing: relaxing the k_half / Hill-n pin (density feedback), ceiling .22 + relaxed pin, and a recovery form that cannot trade
recovery size against time. Testing only; adoption still needs identity + refit + withheld evidence.

### User decision 2026-12-03 ~12:50: disease mortality ceiling .22 becomes the base
The survival-mode epizootic prior was miscalibrated (set for the old capacity target; its median implied a ~90 % decline vs the
documented ~60 %, Hochachka & Dhondt 2000; Altizer et al. 2004 p. 3 "only 40% of numbers expected"). Corrected: mortality_ceiling
.8 -> .22 (max implied decline ~60 %). Result (DISEASE_REPORT.md): eastern toll .21 -> .15, dense-ETF depression .31 -> .40 (in the
documented .37-.49), ETF habitat-sink breeder share 2.9 -> 3.7 %, +69 in-sample, withheld +8.6 +/- 30.8 (neutral). User: "That's
fine." -> every new candidate / full fit from now on uses ceiling .22 (base = the converged ceil22 full fit, control twin = ceil22_HO).
Screen arms already queued from rfship stay as they are (same-base comparisons).

### User decision 2026-12-03 ~13:40: resident/mobile adults become the default
User: "That sounds good. We can always change our minds, but I don't mind if it becomes a default." Base for new candidates = ceiling
.22 + HOUFIN_ADULT_RES (persistent resident/mobile adult types; tree code_refit1202scrres; rho ~ Beta(14, 6), fitted ~.43). Control =
the res ceil22 full fit (res_C22F) and its twin (res_C22F_HO). Evidence: RESIDENT_REPORT.md (adult banding records +9.2, equal fit,
withheld -0.6 +/- 9.9 on the ceil22 base, rho identified by null + planted guards). Reversible.

### User decision 2026-12-03 ~17:40: leading candidate switches to the persistence-prior calibration field
User: "Switch to persistence for the leading candidate." (D2, 11-30, persistence as primary.) Context: on the two-seed DESK the
persistence prior was worse than the zero prior (+18.5 in-sample, +55 withheld, z 3.8); four-seed comparison not yet read out.
Leading candidate = resident/mobile adults + epizootic ceiling .22 + logistic crowding departure (learned slopes, wide bound) +
departure cap, on the persistence field: ens2_rfpers (full + twin) and ens4_rfpers (full). Single-seed persistence inputs (seeds
1-2) to be built for the seed-sensitivity check.

## User decision 2026-12-03 ~20:10: zero-prior field for the leading candidate

- **Decision:** the user accepted the zero-prior field for the crowding-departure candidate, reversing the ~17:40 switch to persistence.
- **Evidence (two-seed field, capped candidate):** persistence cost 16.3 in-sample and 57.6 withheld (SE 22.4). It left modern sinks and movement unchanged, and it deepened the early Plains-minus-East deficit (-.245 to -.312).
- **Persistence single-seed fits finished in-sample:**

| field | objective | gradient norm |
|---|---|---|
| four-seed mean | 206,861.7 | 260 |
| seed 1 | 207,005.1 | 34 |
| seed 2 | 206,951.5 | 5,663 (not converged) |

- **Leading candidate:** resident + ceiling .22 + logistic crowding departure (wide bound) + departure cap, on the shipped zero-prior two-seed field (ens2).
- **Queued (a_00005, ahead of VI):**
  - capped candidate on the zero-prior seed 1, seed 2 and four-seed fields (Cs1/Cs2/Ce4), initialised from the uncapped P4 seed MAPs;
  - logit-native departure on the zero-prior field, full fit + twin (LGz_F/HO).
- **Persistence logit fits (LG_F/HO) and the twin-basin test** were already running and are kept as comparisons.

## User decision 2026-12-03 ~23:20: smoother departure form is the leading candidate

- **Decision:** the user accepted the smoother departure form as the leading model. It is reversible.
- **Leading candidate:**
  - zero-prior field (shipped ens2);
  - resident model and the .22 disease ceiling;
  - learned logistic crowding departure (wide bound), with the native-range effect on the logit scale (HOUFIN_DEP_LOGIT=1, with HOUFIN_DEP_CAP=1 kept);
  - code tree code_refit1202scrresddlg; fit LGz_F, twin LGz_HO.
- **Evidence:**
  - Withheld: -6.5 (SE 21.2) against the best capped twin, and -50.6 (SE 30.8) against resC22F.
  - The capped form's in-sample advantage (~31-34) does not appear on withheld data on either field.
  - Saturated western cell-years fall from 9,385 to 85.
  - Sink extent is unchanged.
- **Seed check running:** LGzs1, LGzs2 and LGze4, all initialised from the LGz_F MAP.

## User decision 2026-12-04: informed recovery prior

- **Decision (user):** "There should be an informed prior on there being recovery"; "Yes, go ahead". Build a literature-informed prior that House Finches partly recovered from the mycoplasmal epizootic, and test it as a full fit + withheld twin of the leading model (LGz_F / LGz_HO).
- **Why the prior is on horizon shares:** the leading model fits recovery near zero (rec .037, tau 24 yr; DISEASE_REPORT sections 2-3b). Firmer rec / tau priors were dodged because the two trade freely (recfirm: tau 61 yr; recfirmtau: rec .15, tau 19 yr, 12 % by 2025; tau3: rec .04). So the prior constrains r(k), the share of the initial disease-mortality amplitude removed k years after local arrival, computed through the model's own `recovery_fraction`.
- **Targets:** r(10) = .14 +- .04 and r(20) = .25 +- .05, as Normal terms. Two horizons map one-to-one onto (rec, tau_rec); a third would double-count. r(5) is a readout check against Altizer 2004, where prevalence showed no monotonic decline to 2001, so r(5) should come out small.
  - Magnitudes are JUDGEMENT, anchored on Bonneaud et al. 2011 and discounted for Hawley et al. 2013. Bonneaud: 33 % lower conjunctival load after 12 yr of exposure, i.e. resistance. Hawley: potential virulence rose on both coasts.
  - Supporting sources: Henschen et al. 2023 (tolerance within 20-25 yr) and Hochachka et al. 2021 (prevalence and severity fell after emergence; abundance "stable or slowly declining", "no sign of returning to their pre-disease levels").
  - Abundance (c) and prevalence (b) mix recovery with density easing (the Hill term), so they only bound r(k).
  - Status: direction likely; size unknown.
- **Existing priors kept:** rec_raw N(-.5, 1) and log tau_rec N(ln 12, .5). With them kept, the arm differs from LGz_F by one term.
- **Jacobian:** this is a prior on derived quantities, with no Jacobian. That is fine for the MAP objective, which omits Jacobians. For a later SMC, the density in (rec, tau) is the product of the two Normal terms and the existing priors.
- **Delay term:** recovery.form is "exponential" in the leading model, so delay_rec is absent and plays no part.
- **Code:** code_refit1202scrresddlg_recp = code_refit1202scrresddlg + patch_recprior (age_priors.py only; factor `rec_share_prior`).
  - Default OFF; turned on with HOUFIN_REC_PRIOR=1.
  - Settings: HOUFIN_REC_PRIOR_K / _MU / _SD (defaults 10,20 / .14,.25 / .04,.05).
  - TACC mirror md5-identical to the local tree.
- **Identity test (local CPU 14-25, LGz_F MAP):** flag off must equal the original tree; flag on must differ by exactly the analytic term and gradient; all gradients finite. Script: scratchpad screen/idtest_recp.sh.
- **Fits (gpuq a_00005, behind the a_00004 VI tasks):** 04_SCR_REC_F / 04_SCR_REC_HO. Each is the LGz task with the _recp tree and HOUFIN_REC_PRIOR=1, initialised from the LGz_F / LGz_HO MAPs.
- **Readout against LGz_F / LGz_HO:**
  - objective by term, and withheld (heldout_1115 block scorer + block bootstrap);
  - rec / tau and r(5/10/20/2025);
  - eastern and Plains disease-mortality paths, and the modern depression against Hochachka & Dhondt;
  - eastern and Plains disease-free potential growth;
  - sink extent on the three denominators, with W3_R1 beside it;
  - BBS cost by region and era.
- **Pre-registered expectations:**
  - Prediction (likely): the fit pays part of the prior and moves rec / tau toward the targets, because earlier arms showed the data cost of recovery is modest (+3 to +11).
  - Then: the eastern toll falls by ~10-25 % by 2010-25, so lower disease-free potential growth or more habitat sinks in the East must carry the 1997-2010 second decline. Alternatively, the toll at arrival rises to compensate (the "hd" pattern).
  - Falsifier: r(20) < .10 at the MAP, i.e. the data override the prior.
- **Result (12-04 17:15; ledger rows 469-471, 485):**
  - **Full fit:** converged at 1,061 iterations. rec .127, tau 28 yr; r(10) .038, r(20) .064, r(5) .021, r(2025, East) .085.
  - **Falsifier met:** the data override most of the prior.
  - **Cost:** in-sample +13.6 (data +5.4). Withheld +32.1 (SE 12.3), spread over the East, the western mountains, the deserts and the Plains in 1994-2025.
  - **What moves:** the eastern toll falls only ~6 % by 2025 (.153 -> .144). Eastern habitat potential growth takes up the slack (2010-25 1.247 -> 1.231). Sink extent is unchanged.
  - **Reading:** an informed recovery prior of this strength buys little recovery and costs withheld prediction. Production decision left to the user.

## User decision 2026-12-04 ~19:00: adult leaving prior on the whole adult population (bug fix)
User: "Yes, that is an obvious bug. Fix it." The adult leaving priors (native IG(15, 1.6), mode .10; outside IG(15, 2.4), mode .15)
were written for ALL adults at the reference density (x0 = .5). Since resident/mobile adults became the default (12-03 ~13:40) the
sampled native_leave_ad / else_leave_ad set the leaving of MOBILE adults only, so the priors were stricter than intended (evidence:
SANDBOX 12-04 ~17:55-18:25; ledger 483, 484, 489).
- **Fix:** each adult IG density is evaluated at L_pop = (1 - psi) L_mobile, psi = adult_res_rho (resident share of recruits, Beta(14, 6)).
  Juvenile priors unchanged (no type). psi chosen over the occupied-cell resident share because it keeps the prior a function of
  parameters only; the realised share is at or above psi (movers pay journey mortality), so psi is the conservative choice.
- **Sampler density:** IG(L_pop; a, b) x Beta(psi; 14, 6) as a factor on (L_mobile, psi), no change-of-variables Jacobian (a prior on
  a derived quantity; the MAP objective has none anyway). Implemented as the unchanged IG sample site plus a factor
  log IG(L_pop) - log IG(L_mobile) (`native_leave_pop_ad_prior`, `else_leave_pop_ad_prior`; deterministics `*_leave_pop_ad`).
- **Code:** code_refit1202scrresddlg_popprior = code_refit1202scrresddlg + patch_popleave (age_priors.py only). Default OFF;
  HOUFIN_POP_LEAVE_PRIOR=1 (requires HOUFIN_ADULT_RES=1). TACC mirror md5-identical (857 files).
- **Identity (local CPU 20-25, LGz_F MAP):** scratchpad screen/idtest_pop.sh + idtest_pop_check.py.
- **Fits (gpuq a_00004, before the a_00006 old-posterior VI):** 04_SCR_POP_F / 04_SCR_POP_HO = the LGz tasks with the _popprior tree
  and the flag, initialised from the LGz_F / LGz_HO MAPs.
- **Readout against LGz_F / LGz_HO and TIE_F:** objective by term; withheld (block bootstrap); mobile and population leaving by age
  and native/outside with psi; realised departure (natdep); movement-record fit by group (natgrp); sinks on three denominators
  with W3_R1 beside them. Under "fix known errors" the corrected form is expected to become the base once the user confirms.
- **Result (12-04 ~20:15; ledger 491, 492, 495):** in-sample -8.85 (BBS -6.1, prior -2.7); psi .438 -> .475; mobile adult leaving native
  .356 -> .404, outside .234 -> .323 (population .212 / .170 against modes .10 / .15); records and sinks unchanged. Withheld +26.4
  (SE 11.8), spread over the East, western mountains, deserts and Plains after 1994, mostly unseen routes; cause unknown. The
  corrected form is the expected base under "fix known errors"; awaiting the user's confirmation given the withheld result.
