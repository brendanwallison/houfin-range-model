# Considerations: what success means and how to read results

## Added 2026-11-09: kernel length, growth level and founders

- **G15 Read potential-lambda LEVELS on the default kernel (J200); a short kernel forces high growth.** Front speed scales with sqrt(growth x dispersal spread), so a kernel that is too short (J110, likely an under-estimate) must be offset by faster low-density growth to match the observed spread: J110 exponent-1 fits put eastern potential lambda at 1.11 already in 1910 and 1.58 by 2010. That is the expected compensation, not a structural defect. The same logic predicts lower levels on J330 (likely an over-estimate). Judge plausibility of lambda levels on J200; report J110 / J330 levels as kernel sensitivity. (User, November 9: "This is expected, since 110 is probably an under-estimate, so it has to make up for it with rapid breeding.")

- **G16 Founders are pinned by plausibility, and the 1951 start is justified by founder sensitivity.** (User, November 9.) The 1951 founder number is a historical constant shared by all kernels, never a fit-preferred value outside the plausible band (J110's preferred ~3,600 land-corrected birds is short-kernel compensation, like its high lambda; G15). Working pin: log_inv_total -1.7228 = ~650 birds in the release cells (PIF 40 M bridge, land-corrected; Elliott & Arbib's ~280 known birds in 1951 is an undercount, band 280-560 doubled for that). The free J200 fit lands at ~670 birds; J330 is best at this pin; J110 slightly better than at ~320. Two reasons for starting in 1951 rather than 1940: (1) the 1940 release size was never recorded (dealers' cage birds), whereas 1951 has a census anchor; (2) the model is very sensitive to founder number (J200: objective moves up to ~80, trough D by .05, ETF rise x1.40 -> x1.27 across founder settings), so an anchored starting population matters. Bird numbers depend on the bridge: PIF (species detection distance ~125 m) is right; the older route-sampling convention used the 400 m protocol radius (10x too much area) and the typical-route scale (2.04x).

- **G17 Mexico is a launching point; its occupancy trades against an empty early East.** (User, November 10.) A well-occupied native Mexico seeds premature northward and eastward spread through the pre-1902 spin-up and the early decades (stall diagnosis 11-10: a ~+.10 rise in Mexican-highland lambda leaked birds into 1,037 eastern cells by 1902). Fits therefore tend to under-value early Mexico (82-87 of 126 specimen detections before the 11-10 fixes; 97.7 in FINAL2 after the spin-up age-split fix removed an inflated 1902 state) [likely]. Treat Mexican under-prediction as a tension with the invasion record, not a Mexican data problem, until tested. Communicate model sensitivities explicitly: a supplementary "sensitivities and failure modes" section (Mexico-East leak; colony take-off cliff at the Allee edge; habitat-model training-draw sensitivity; kernel fragility, J330 most) and a Discussion paragraph on the launching-point structure.
  - Tested 2026-11-10 (Mexico profile, FINAL3 objective): the launching-point trade is NOT supported at the final model. Up-weighting Mexican specimens x8 costs +32.5, paid by US specimens (+30) and western BBS (+17); the extra Mexican birds come out of California / Deserts / NW Forested Mountains, while the early East and Plains do not change (no occupied cell east of 95 W before 1951; Mexican lambda +.09). Releasing the weight returns to the FINAL3 mode within .12. Present Mexican under-prediction as a Mexico-vs-US specimen-ratio tension (one detection scale per era) with a within-West trade-off [likely]. The stall-era leak likely stopped firing with the spin-up age-split fix [likely]. Direct leak test (specimen scale held fixed) not run.

## Added 2026-11-08: absolute calibration of the Allee scale and K

- **G14 Relate n50 and K to the literature only through the absolute (PIF) bridge.** Veit & Lewis 1996 (p. 263) work in birds/km2: K* ~3.8, and mate-finding r = .05 / .15 / .25 is a sensitivity grid. They chose .15 by fitting the spread rate, so n50 = r/2 = .025 / .075 / .125, which is .0197 K* at the chosen value. The pre-11-08 records moved this into our units by a *K ratio*: .0197 x our median K (3.0 route counts) gave E055's pin of .059 route counts. That borrows V&L's K*/n50 shape, not their absolute density. It is not a literature bound; for example, ".02 route counts" was our conversion of their weakest tested r. The absolute bridge (`research/exp/invasion_sandbox/abs_calib.py`) calibrates the model's 2010-19 US + Canada total to Partners in Flight (~40 M House Finches; 20 M low): 1 mean-route count = .735 [.367] birds/km2. Internally, q = 41.7 mean-route counts per internal unit (pop_scalar 20 x Jensen factor e^{sigma^2/2} 2.06). On that scale (40 M [20 M]):
  - median occupied K = 2.4 [1.2] birds/km2, against V&L's 3.8;
  - the 2026-11-06 pin (n50_raw -2.1 = .1155 median-route counts = .00578 internal) = .177 [.089] birds/km2, at or above V&L's *strongest* (its half-point, .819 n50, is .145 [.072]);
  - n50 x.5 = .089 [.044] and x.33 = .058 [.029], which bracket V&L's *chosen* .075 (their half-points are .072 [.036] and .048 [.024]);
  - the current HMC candidate (LA1) runs n50 x.2 (n50_raw -3.7562 = .0231 median-route counts = .00116 internal) = .035 [.018] birds/km2 (half-point .029 [.015]);
  - K floor (.0462 internal) = 1.42 [.71] birds/km2, ~.6 x the median occupied K; the candidate's floor (.0231039 internal) = .71 [.35] birds/km2, ~.3 x.
  - Model fact (2026-11-08): the bridge (q = 41.7, .735 birds/km2 per mean-route count) and the median occupied K (2.4) were measured on LC3 (n50 pin -2.1, floor .0462, held-out-masked), not on the current candidate. q = 41.7 is the measured quantity; the "20 x 2.06" decomposition is rounded (abs_calib.py also carries the median N_{t-1}/N_t ratio, about 1.012), and the candidate's route sigma (1.196) gives a Jensen factor of about 2.04. Rerun abs_calib.py on the candidate before publishing birds/km2 numbers.
  - Model fact (corrected 2026-11-08 from the executed specification, docs/model_spec/MODEL_SPEC.md §3.5 on the route-variance branch): n50 is not the half-point. The executed Allee factor is the clumped per-capita form 1 - (1 + ln2·C/(3·n50))^-4, which is ½ at C = .819 n50, not at n50 (1 - 2^(-C/n50) is the unclumped form, not run). Compare V&L's r/2 with the model's half-point. The bridge itself (1 mean-route count = .735 [.367] birds/km2; 41.7 mean-route counts per internal unit) is unchanged.

  Uncertainty: PIF totals carry roughly x2 error from detection distance, and V&L's numbers come from a 1-D fit. Rerun abs_calib.py after any change to pop_scalar, route sigma or the readout. (User, November 8: "you are winging it… there are literature estimates for # of house finches"; SANDBOX_INVASION_SHAPE "ABSOLUTE BRIDGE".)
- **M32 1-D → 2-D moves the Allee value in a known direction but not by a known amount.** In 2-D a small expanding front pays a curvature cost (front speed ~ c - 1/R), and a founding patch must exceed a critical radius (Lewis & Kareiva 1993). A 2-D model therefore needs a *weaker* Allee effect than a 1-D fit to reproduce the same spread history. This is a principled reason to read V&L's value as an upper reference for our 2-D model, not just added uncertainty. The size of the correction depends on the kernel, the patch geometry and K, so there is no closed-form factor; the only principled estimate is a 2-D fit with the real kernel, which our fits are. Do not apply an ad hoc "2-D factor" to the pin. (User asked, November 8.)
- **P7 The stronger-Allee pin (user decision 2026-11-06) rested on a K-ratio premise.** The decision text reads "-2.1 (.122 route counts), just above V&L's upper bracket (.098), so indistinguishable from their range". Under the PIF bridge the same pin is .177 [.089] birds/km2 (half-point .145 [.072]), at or above V&L's strongest .125. The decision stands until the user revisits it; record the PIF framing beside any result that uses the pin. The K floor is absolute (`capacity_floor_internal`; `capacity_floor_n50_multiple` is a label only) and does not follow n50 changes. Model fact (2026-11-08): the current HMC candidate (LA1) runs n50 = 0.2 x this pin (n50_raw -3.7562) with floor .0231039 internal, which is 20 x n50 in common units (n50 is in route counts, the floor in internal units; the label key reads 8 or 20 depending on the overlay and is not read by code).

## Added 2026-11-03: House Finch mechanism synthesis

- **G13 Historical lambda inflation has a specific meaning.** It is excessive change in potential growth through time. High modern growth potential is a separate concern; neither substitutes for the other. Compare fixed cells and equal weights across eras and model versions, with East, Great Plains and West explicit. Report geographic masks, including whether "East" means the Northeast or all land east of the Plains. (User clarification, November 3.)
- **P6 Explain joint compensations before prioritizing a mechanism.** Even when reducing temporal lambda inflation is the objective, do not rank experiments by that metric alone. Use changes in establishment, K/Allee failure, survival, reproduction, source-sink processes, immigration, movement, correction use and predictive transfer to infer what a mechanism supplies and where its cost goes. An unsuccessful configuration can supply evidence for a useful component combination. Mark the inference and its competing explanation, then specify a test that separates them. (User, November 3; MECHANISM_SYNTHESIS_20261103.md.)

A living list of the interpretive points raised in this project, mostly by the user in conversation, each with its
source. There is rarely one objective answer: these are the considerations to hold in balance. **Every
pre-registration lists the items it must respect and how; every interpretation checks itself against them**
(PROTOCOL.md). When the user raises a new point, add it here the same day, with its source.

Items are numbered so records can cite them (e.g. "considerations: G3, M1, M6").

## G. What success means for the downstream model

- **G1 An honest backcast, not minimal or maximal movement.** Accurate where the information allows, with the
  uncertainty carried into the readout. Neither "move less" nor "move more" is a goal in itself.
  (user, 2026-10-09, after the over/under-movement discussion; DIGEST)
- **G2 Over- vs under-movement (the user's three points, 2026-10-09).**
  1. Over-estimated similarity (e.g. a past place looking more like somewhere else than it was) may be more
     harmful than under-estimated similarity, so excess movement might look like the safer error;
  2. but excess movement in the WRONG direction moves a place toward some other place or time, creating exactly
     that over-similarity (found: DESK's backcasts lean toward climate-analog places, E017);
  3. keep "how much it moves" separate from "how much it moves given how right its direction is"; responses lag;
     spatial turnover may reflect an equilibrium that temporal change has not reached, so extrapolating time from
     space is always fraught.
  Consequence: report direction (correlation), magnitude for its accuracy (calibration), and where the movement
  points (analog pull) separately.
- **G3 Division of labour in the age model.** Habitat (H = z.beta) should carry habitat; the population part
  (vital rates, dispersal, disease) carries a species' own dynamics. A habitat representation that does NOT
  track species-specific change is desirable: otherwise an invasion front could be fitted as "habitat improved"
  (hypothesis D3). (user + discussion, 2026-10-10; E030, E031)
- **G4 But too little habitat change is a bias too.** Shrinking habitat change beyond what its accuracy justifies
  pushes real habitat change (farmland spread or abandonment) into the dynamics -- the mirror-image confound.
  The right amount of shrinkage is measurable (scale change by its calibration slope). (discussion, 2026-10-10)
- **G5 Shrinkage fixes magnitude, not direction.** An error pointing the wrong way (toward climate analogs) gets
  smaller when shrunk but still points the wrong way. (discussion, 2026-10-10)
- **G6 What production actually ships.** The age model consumes RAW instantaneous z, first 24 of 64 dims, 1902-2025.
  The production checkpoint is the state at EPOCH 200 of a 500-epoch schedule (config/overlays/production.json:
  stop_at_epoch 200; no validation set) -- not epoch 490. In the training logs its direction of change is already near
  the late plateau at epoch 200, while its movement is between the selected epochs (65-162) and epoch 490 (E025).
  In 1902-1939 the only data are pre-invasion pseudo-zeros. (downstream_contract.md; production.json; E025)
- **G7 Understanding before score.** The short-term goal is experiments that improve understanding, not "improving
  DESK". Interventions run as tests of a mechanism. Do not jump to mitigation (recalibrate, hold habitat at its
  modern state) or to the age-model sensitivity fit before the exploration has earned it. (user, 2026-10-08/09)
- **G8 Production has 50-60 years of history; validation spans are shorter.** Span and reach are confounded in
  the tempho runs; test them separately. (user, 2026-10-09; E023/E024/E029)
- **G9 No special years.** eBird is no longer a metric; 2025 is not special and may be withheld like any year.
  (user, 2026-10-09)
- **G10 Rank.** 24 dims were chosen because DESK seemed to capture nothing meaningful beyond ~24 (maybe ~12);
  going to 64 is possible if DESK captures something there. (user, 2026-10-09; E020: it adds little)

## M. How to read a metric

- **M1 Squared-error skill against "no change" = (var predicted / var true) x (2k - 1)**, k = the slope of truth on
  prediction. A prediction beats no change only if k > 1/2, whatever its correlation; the best any rescaling can do
  is corr^2. Always report correlation (information), k (scaling) and skill separately: "worse than no change" can
  be pure over-scaling. (E030)
- **M2 Noise-free estimation.** Cross-half (ABBA) covariances remove survey noise within an epoch; they do NOT
  remove observer effects, which both halves share. (E004-E013; A10, A14)
- **M3 Observers.** ~30% of measured "true change" is observer turnover (E021); where observers changed, ~55-60% of
  the fading of local deviations is the change of observer (E028/E028b, three eras). A change of observer moves
  every species on a route together, inflating any "shared change" measure. Check observer-continuous cells.
- **M4 Centred vs uncentred.** Centred (place-specific: each species' mean change across places removed) and
  uncentred (as the suite scores: includes the species' continent-wide trend) answer different questions;
  continent-wide trends are shared with a species' associates (E031) and invisible to centred scores.
- **M5 The suite asks habitat to predict a species' WHOLE change.** The age model does not ask that of habitat
  (G3); ~90% of a species' 40-year change is not shared even with its closest associates (E031). Low "information"
  in that score is partly expected and is not by itself a habitat failure.
- **M6 Shared vs unique, not regional vs local.** Habitat change is often regional, so removing a species' regional
  trend removes habitat-driven change too; test habitat-likeness by sharing with the species that live alongside
  it, with observers held fixed. (user, 2026-10-10; E031)
- **M7 Define the scales.** "Change" is between multi-year averages; state the gap between window centres (8-46
  years across experiments). "Regional" = smooth over a few hundred km (300 km maps; 150 km in E028); "local" =
  one 27 km cell. (user, 2026-10-10; DIGEST "TERMS")
- **M8 Errors-in-variables.** Noisy features (e.g. a half-window oracle) times large spatial coefficients amplify
  noise into apparent failure; compare noise-free versions. (E011 skeptic, E030)
- **M9 Epoch selection.** Selection is on a spatial score and noisy (an argmin of a series that swings 10-30%);
  a selected epoch can be early (65, 74) with immature temporal behaviour. Compare models at matched training
  state (epoch 490) as well as at the selected epoch. (E025, E029b)
- **M10 Seeds and pooling.** Seed spread is ~0.02-0.03 in backcast correlation. Pool windows with one shared
  bootstrap for paired comparisons; one window or one seed is not a test. (E024 skeptic)
- **M11 Placebos.** Every claimed temporal-signal gain needs a placebo without the claimed content (position x
  year; static environment x linear year; random directions). Several apparent gains were spatial interpolation or
  a trend. (E011, E016, E027c)
- **M12 Survey composition.** Year means over surveyed rows track which places were surveyed (very few in
  1966-67); use full-grid or fixed-set averages for trajectories. (E027c skeptic)
- **M13 Forking paths.** Count contrasts; a "+-0.02 band" on a point estimate is not an equivalence test -- report
  the CI bound of what is excluded; fix the span/window/state of a decision rule in advance. (E027c skeptic)
- **M14 Prevalence.** Rare species carry almost no change information and dominate medians over species; report
  by prevalence tier. (E030)
- **M15 Great Plains separately.** DESK is weakest there and the pseudo-zeros bite there. (plan)
- **M16 Broken baselines.** The covariate GP's fit is broken (A13); the spacetime_sum GP is a degenerate damped-
  persistence fit (A5b) -- quote neither as a habitat benchmark.

## P. Process

- **P1 Every finding carries its WHY**, marked established / likely / unknown, with the cheapest test for an
  unknown. (user, 2026-10-10)
- **P2 Plain English for the user**; define terms on first use. (user, 2026-10-10)
- **P3 Pre-register before results**; if a rule turns out ambiguous, say so rather than choosing post hoc.
- **P4 A skeptic round before acting on a surprising result**; several of this project's readings were overturned
  that way (DIGEST "OVERTURNED").

## Added 2026-10-10 (afternoon)
- **M17 Readouts that learn within-place change can learn a species' own trend.** Over the trained years anything
  that drifts with time in a place (DESK z, or position x year) lets a readout learn each species' regional trend and
  extrapolate it. That predicts the score well, so always compare with a position x time placebo. (E033b)
  CORRECTED (user, 2026-10-11): the placebo measures PREDICTABILITY, not CAUSE. A regional trend may be regional
  habitat change (M6) as much as a species' own dynamics; matching the placebo does not make a signal "the
  population model's job". Calling a trend dynamics needs evidence that it is not habitat-driven:
  - unshared with co-occurring species (M6, E031);
  - unaligned with regional covariate change;
  - or present where no habitat changed.
  At the COMMUNITY level (ESK coordinates), change is shared across co-occurring species by construction, so a
  regional community trend is, if anything, habitat-like (or observer-driven, M3/M18).
- **M18 Observer turnover ADDS change a regional trend cannot predict** rather than creating the trend: the
  trend-predictable part is the same where observers stayed (E034b + skeptic). "Shared" or "regional" structure is not
  automatically an observer artifact -- check, don't assume; a drift common to all observers is still not excluded.
- **M19 Nulls must keep spatial structure.** Shuffling a spatially smooth field across cells gives a far too narrow
  null; use spatial shifts or random directions/rotations. (E035 skeptic: p95 0.006 -> ~0.10)
- **M20 Random-feature placebos need an adequate basis and several draws.** One draw of 24 features was the best of
  five; 96 features changed the size of the effect. (E033b skeptic)
- **M21 "Skill >= 0" is a low bar when information is near zero**: any shrink between 0 and twice the optimum gives it.
  Report the information (corr^2) next to any "stops the harm" claim. (E033 skeptic)
- **M22 Saturation.** DESK's z stops following covariate drift before ~1960 while covariates keep changing; a
  backcast's distance from today can plateau, so compare windows on the same part of the curve. (E035 skeptic)

## Added 2026-10-10 (evening)
- **M23 Leave-one-out is not transfer.** When a row's own place's other years stay in the conditioning set, a
  leave-one-out score measures interpolation within a place (every covariate-GP variant scored ~0.77 that way while
  scoring -0.16 to +0.34 on new places). Judge a predictor for unsurveyed places only on held-out places. (E037)
- **M24 A fitting sample decides what a model learns.** Blocks of neighbouring places sit at their own regional level
  (a continental-mean likelihood can then only absorb the offset with a flat, inflated kernel); whole places make the
  likelihood about year-to-year variation within places; a place's repeated years treated as independent make its
  lasting quirk look like signal. For a predictor of NEW places, fit on continental samples with a few years per place
  and model the place explicitly. (E037 v2b / v6 / v8 / v10)
- **M25 A family's name is not its content.** Before attributing to "land-use classes" or "moisture", check which
  channels dominate the change: LUH's 33 channels are 12 class fractions, 2 secondary-land states and 19 management
  channels, and the management trends dominate; 48 of 60 "moisture" channels depend on temperature. (E035d skeptic)
- **M26 A uniform trend is a clock.** Covariate change that is the same everywhere carries only time; a model can turn
  it into place-specific change through place-specific responses, which looks like "the covariates explain change".
  Swap-attributions must separate the uniform part from the spatial pattern, and smoothing (e.g. 300 km) keeps a
  uniform shift intact, so "regional beats local" can be built in. (E035d skeptic; E027c) BUT a near-uniform
  trend can also be a real driver that changed almost everywhere (fertilizer intensification): separate the two by
  WHERE the response sits -- a clock responds wherever the channel is defined, a driver where it acts (cropland).
- **M27 An analog direction inherits its channel mix.** Built from all 302 channels it is mostly climatic, so any
  covariate-only model's climate response aligns with it; compare families' "lean" against per-family directions,
  and rest error claims on a part's correlation with the truth, not only on its lean. (E035d skeptic)
- **P5 Interactive runs carry the jobs' thread caps** (OMP/MKL/OPENBLAS=6): an uncapped pytest beside four capped
  jobs pushed the load to 76 on 32 cores and slowed everything. Waiters watch jobs queued after they start.
- **M28 One yardstick for every arm.** A metric built from a model's own cached inputs (the analog direction from its
  F_cov) silently changes when the treatment changes the inputs (static channels): E038's static-temperature models
  were graded against a direction with no temperature change, which alone halves a lean. When a treatment alters
  inputs, build the metric from a fixed reference (the control's real covariates) and grade every arm on it; and
  measure at matched training states (selected AND late), with paired CIs. (E038 skeptic, 2026-10-11)

## Added 2026-10-13
- **G11 Season of the habitat representation.** House Finches are year-round residents; BBS (breeding season) was used
  for convenience, and winter communities may describe the habitat a resident experiences -- winter survival, feeders,
  the 1994+ eye-disease spread through feeders -- better than breeding communities. Test, never on House Finch data
  (contract): proxy residents (sedentary dev species, preferably feeder-associated and finch-like), comparing
  CBC-community vs BBS-community features for their abundance and change, scored in both seasons. Weigh against the
  age model being fitted to breeding-season observations: a representation can describe the habitat better and still
  match the observation season worse. (user, 2026-10-13)
- **M30 Completeness is relative to the site.** Some places are genuinely richer than others, so a sampling-
  completeness or effort covariate taken from the lists themselves (list length, benchmark species) must be measured
  against what THAT site records under good, modern sampling -- otherwise a rich site reads as a well-sampled one.
  Corollaries: sites with no good-era reference borrow a neighbour's (weaker; report the share); and the modern
  reference itself carries real turnover since the early era, which a completeness covariate can absorb as if it
  were incompleteness. (user, 2026-10-13; E065)

## Added 2026-10-12
- **M29 A deeper series inherits its curators' limits.** Audubon's own CBC trend products start in 1966-67, chosen
  for sample size and consistent methods; pre-1966 effort (party-hours) is unreliable. Pre-1966 CBC "truth" would
  bring effort and observer change larger than BBS's (M3), in a winter community ESK was not built on, and BBS-CBC
  calibration only covers the years we can already test. Judge any pre-1966 validation source by (i) whether its
  own curators trust that era, (ii) season and community match, (iii) whether it tests what the downstream uses in
  1902-1939 (absences beyond range edges). Candidates: Grinnell resurveys (site occupancy ~1900-1940 vs 2000s,
  California and Great Basin), Breeding Bird Census plots (1937+), historical range edges. (user, 2026-10-12)

## Added 2026-10-14 (uncertainty and reformulation thread)
- **G11 Excess dissimilarity is the safer error, but injected uncertainty must not take temporal learning away from
  DESK.** An additive generic temporal block fitted by marginal likelihood can explain away DESK's change. Uncertainty
  should sit on top of DESK's (or delta's) own change: errors-in-variables shaped by the representation (the user
  found option 2 appealing), sized by measured error, growing with reach and novelty. (user, 2026-10-14; E072 parked)
- **G12 Reformulate for extrapolation, not interpolation.** A persistent spatial field plus deviations driven only by
  covariate change, with no time or position-by-time input, extrapolates as far as the covariates do. Early-20th-
  century supervision will at best be weak (CBC), so the structure must carry the extrapolation. Understanding comes
  before performance. (user, 2026-10-14; E073)
- **M31 LUH3 irrigation over the High Plains is wrong in level AND trend.** The covariates' land-use stream is raw LUH3
  (no transform). Irrigated cropland (sum over crop types of crop fraction x irrigated fraction) in a box over the High
  Plains aquifer core (lat 32-43, lon -104 to -97; 1,031 cells) is 7.9 M acres in 1930, 11.0 M in 1949, 15.4 M in 1970,
  17.1 M in 1980 -- growth x1.6 from 1949 to 1980. USGS (aquifer footprint) reports 2.1 M (1949), 6.1 M (1959), 9.0 M
  (1969), 13.7 M (1980) -- x6.5, the Ogallala boom. The box is wider than the aquifer, but LUH3 puts several times too
  much irrigation there before the war and misses most of the post-war growth. Also: LUH3's irrigated fraction is
  IDENTICAL across the five crop types in every cell (one cell-level fraction copied). Likely cause (not verified): a
  historical national total allocated by a modern irrigation map. Consequence: DESK sees substantial High Plains
  irrigation in 1920-40 and little change after; the irrigation channels should not be trusted for the Great Plains
  backcast (E073's no_clock arm already excludes management). Candidate replacement: county irrigated acreage from the
  Census of Agriculture. (2026-10-15, user question; checked against USGS fact sheets, e.g. pubs.usgs.gov/fs/2007/3029)
  County-level confirmation (E080): Great Plains census vs LUH3 irrigated share, rank agreement -0.07 (1929) and 0.17
  (1939), trend 1929-82 x6.2 vs x2.1. LUH3 CROPLAND by contrast agrees well with the census TOTAL cropland (levels
  0.90-0.95, regional trends within a few percent, county change 0.5-0.7) -- the problem is irrigation, not cover.

- Source-sink reach beyond dispersal distance (user, 2026-11-17). Many ecologists hold that source-sink dynamics cannot
  structure a range beyond the species' mean dispersal distance; it is unclear whether that means the mean over dispersers
  or over all individuals (stayers at 0), so report both, for juveniles and adults, per posterior draw. Sinks must be
  OCCUPIED sinks: mated fraction >= .5 (density >= Allee n50) in at least half an era's years; eras can be changed or
  multiplied if uninformative. Run every sink definition (potential lambda, Runge C, C < .95, local lambda, true/pseudo).
  Per CEC Level I/II ecoregion: nearest occupied source to each occupied sink (max, breeder-weighted quantiles, share beyond
  1x/2x each yardstick). East (release) and west (native) lineages have different kernels' geometry and mix in the Plains,
  so distances should be split by lineage. Supply must be MULTI-GENERATIONAL: stepping-stone persistence through chains of
  sinks is the point, so a one-step "share of immigrants from sources" is insufficient; trace ancestry over generations.
- Geographic ancestry decomposition (user, 2026-11-17: "I love this idea"). With the fitted per-capita rates fixed the update is
  linear, so every cell's breeders can be attributed exactly to ancestor locations at any earlier year (expected neutral
  ancestry, no drift). Compute it for EVERY cell, then aggregate (ecoregions, transects) for communication; summarise as
  ancestry-weighted distance quantiles, share within 1x/2x the dispersal yardsticks, share in strong sources by lag, east/west.
  It is attribution, not dependence: the export-cut counterfactual remains the test of whether sources structure the range.
- No extremely immobile populations, in ANY model (user, 2026-11-20). Every model variant (learned, fixed, reference, regional)
  must keep a realistic floor on movement: even a particularly sedentary sub-population sends out a fair number of prospecting
  juveniles, so near-zero leaving (e.g. a western juvenile kernel with mean ~4 km and ~92% staying, the records-fallback built
  from only 4 movers) is biologically unrealistic and is not an admissible setting. It is also numerically harmful: with
  near-immobile kernels, isolated pockets colonise late and are still tiny and growing exponentially when surveyed, so their
  predicted counts become exponentially sensitive to the parameters. Observed case (2026-11-20 REF stall): lower Fraser
  Valley, BC (~49 N, 122 W), 1968-75, curvature ~8e9 along a random direction vs ~2e5 at mode B, which stalls L-BFGS.
  Numerical fragility tracks biological fragility (unrescued small populations). Consequences: (i) constrain sedentary
  kernels/departure from below (prior or floor) in every design; (ii) treat local extreme stiffness or route-effect
  hypersensitivity as a diagnostic of implausibly low movement; (iii) when comparing learned vs constrained dispersal, check
  that the optimiser was not steered away from low-movement regions by this stiffness rather than by the data.

## Added 2026-12-08: why each rate's private habitat term is time-invariant

- User's rationale (12-08, reconstructed from memory of the 11-22/23 design; the 11-22 sandbox entry records only the
  implementation, "LEVEL coefficients get a private deviation; within-cell readout stays shared"). Extra per-rate freedom is
  driven almost entirely by the dense modern evidence on fine-grained spatial structure. Applied to each year's community,
  it could contort the early decades, which are poorly supervised and which the model is meant to smooth. Past DESK
  experience supports the distrust: the first, more optimistic versions were trained on modern spatial structure alone
  (eBird, not BBS) and used space-for-time substitution, and they predicted BBS change over time very poorly. Letting the
  model raise its amplitude to overfit densely observed modern abundance structure therefore fits a smoothing model badly.
  Yet fine-grained spatial structure must be right, because the project's point is that it interacts with movement. The
  private term on the 1996-2025 mean community (Z_ref) is the practical compromise: spatial freedom without temporal freedom.
- Consequences to keep in view (Claude, 12-08): (i) each rate's modern spatial departure from the shared map is carried
  unchanged into 1902-1965; small for the demographic rates (prior sd .2), substantial for capacity (sd 1); (ii) the shared
  term still uses one amplitude per rate for differences in space and change over time alike, so dense modern spatial
  evidence can still raise the amplitude that scales the rate's history; the correlation floors and the strong prior limit
  this, but nothing rescales change separately; (iii) the per-rate prior sds are fixed hyperparameters (.2 demographic, 1
  capacity: "strong prior" rule of 11-19 and "= base K freedom"), not learned.
- Paper: Methods should state the time-invariance as a design choice with this reason; Results must not say space and time
  are measured on one scale (true of the shared term only) or that separate scales are learned.

## Added 2026-12-08: why capacity has a floor (K_min = 0.231 route counts)

User's rationale (12-08, Methods read-through). In a cell with enough viable habitat to be a source, the resources that set K do not fall smoothly to a vanishingly small fraction (other K-setting factors are unlikely to operate at extremely small K). If resources really were that scarce, the shortage would not act only on fecundity and departure, as K does in the model; it would lower survival too, and the cell would be a sink, which the model expresses through potential growth. Without a floor, the fit instead uses a quirk of the deterministic Allee term: it can shrink K toward the mate-finding density so a viable cell stays empty (Allee-dead), explaining absence without lambda < 1. This is the same mechanism as the standing concern that K collapse hides sinks. Within-cell heterogeneity (towns, riparian strips) was discussed as a reason but the user was unsure it is valid on its own; it is at most the same argument at finer scale. Recorded history: SANDBOX_INVASION_SHAPE 11-06 "Allee-dead creeping up"; the quarter floor fit equal or better on all kernels. The floor does not change potential growth, so habitat-sink maps are unaffected.

## Added 2026-12-08: residents and mobile adults are fixed types (mover-stayer)

The resident share psi sorts each young bird once, after its first winter; mobile adults stay mobile for life at a constant yearly departure probability (Methods eq. 6d). This is a mover-stayer mixture (Blumen et al. 1955; two-group fish diffusion, Skalski & Gilliam 2000; Fraser et al. 2001; Petrovskii & Morozov 2009 -- from memory, not yet in vault), mostly used over short spans. Over a bird's life, breeding dispersal falls with age and after breeding success, so lifelong mobility is the unrealistic part.
- Symptom to watch: at CAND2_F psi = 0.56 and mobile adults leave at L_out_A = 0.362/yr; population-level adult leaving ~0.16 vs small-passerine breeding dispersal ~0.03-0.05. The fit may only be able to make adults move by keeping a permanently restless class.
- Candidate structural lever (user decision, needs refit): let surviving mobile adults become residents each year with their own probability (separate from natal psi, strong prior). Resident share is bounded by mortality (same psi=.56 yearly, S_a~.6 -> ~0.76 steady state, not runaway). Side effects: residents ignore crowding but count in A/K, so crowded cells shed adults more slowly (more adjustment through fecundity); settlers at fronts become residents, possibly slowing spread.
- Discussed 12-08 during the Methods read-through; Methods states "stays mobile for life" so the assumption is visible.
- 12-08 decision (user): B1 is built as ONE psi applied every year to every mobile bird that survives a winter, with no separate adult settling probability. The psi prior is re-derived as a yearly settling rate from the same Wilson & Brown 2012 data. Why one term: no new parameter to identify against psi, breeding dispersal falls with age by construction, and residency stays bounded by mortality.

## Added 2026-12-08: leaving priors act on landing cells, the literature measures settled cells

The four leaving priors (IG(15, .), Methods eq. 30 / SI S48b) were converted from published recapture distances as the probability that a move from a point uniform in a 54-km square ENDS outside it -- i.e. where the bird was found (settled). In the model they act on L = departure x (1 - k(0)), the share of departers whose KERNEL LANDING cell differs from the origin, before the 3x3 settlement of eq. 9. Ledger 291 (LEAVECHECK, 12-02, established): settlement moves .83-.86 of own-cell landers out of the origin and returns .07-.12 of leavers, so realized leaving after settlement is 1.3-1.45x the landing-cell L (2010-25: juv native .079, outside .343; adult native .313, outside .146). Consequence: the priors are effectively ~30-45% looser (allow more realized leaving) than the literature values they encode. Not acted on as of 12-08. Options (user decision): (a) state the mismatch in SI S5/S10; (b) put the prior on realized leaving after settlement (state-dependent: depends on the K pattern around each cell, so it would need an evaluation set, e.g. breeder-weighted at the fit) -- refit; (c) rescale the prior modes by ~1/1.35 as an approximation. Found during the Methods read-through when checking "which is what band recoveries measure".

## Added 2026-12-09: true sinks, pseudo-sinks and contribution are distinct, and none is secondary (user)

- True sinks are habitat sinks: potential growth below 1, so they empty without immigrants (ledger 702). Report them first by OCCUPIED CELLS, because correlative SDMs model occupancy. Give all land cells and breeders beside that. In 2010–25 they are 39% of occupied cells and 6% of breeders.
- Pseudo-sinks (Watkinson & Sutherland 1995): viable habitat with Runge contribution below 1 that persists when closed. CORRECTED 12-09 (tail test T5): closed they settle NEAR their present density (N/N_closed breeder-weighted 1.04 GP and West, 1.38 ETF; N/K .62 GP). The earlier "about three times" read the import-cut (immigration stopped, emigration kept: falls to ~.36), which is a different experiment. Exchange both ways sets their density. They are 22% of occupied cells and 42% of breeders.
- Allee-dead band: viable by potential growth but unable to persist closed because of mate limitation. That is 23 occupied cells (0.4% of breeders), mostly on the Plains. CORRECTED 12-09 (user): this is probably NOT an ecological category. It is likely the fit exploiting the deterministic Allee term to make a class of weak, low-occupancy sinks without potential growth < 1, the same quirk the capacity floor targets (12-08 entry above). Do not present it as a finding or a category. Diagnostics requested: pile-up of potential growth inside the band, K at the floor, records held in band cells, decade series.
- The user, 12-09: contribution and pseudo-sinks "are a core part of the story of how demographic structure and movement process interact. They just should not be lazily conflated." Never pool true sinks and pseudo-sinks into "sinks". Never call contribution a better or fuller sink measure. Each class answers its own question:
  - habitat: can a place sustain itself;
  - contribution: who supplies whom;
  - pseudo-sinks: how immigration reshapes density in good habitat.
- Old v19 text to replace: Results line 71 ("many more sinks than habitat alone indicates") and Discussion line 95 ("82% of Plains breeders ... as a correlative model ... would suggest").
- 12-09 (user): three lenses of significance, kept distinct.
  - (1) BINARY occupancy / range-limit lens. A range is a binary simplification, and we don't produce one for the mixed modern Plains. Hypothesis to vet: occupied true sinks, and so range limits, are set by the long tail of the kernel coupling abundant core sources to weak distant sinks, not by mean dispersal distance. The user calls this a takeaway ecologists will understand, IF it survives vetting. Wonders whether a mid-century decade gives a cleaner range-limit-vs-niche case (Plains occupied before viable habitat connects), though suspects Plains improvement preceded occupancy. Test pre-registered with the results agent: tail cut, tail fold, mean-matched thin kernels, immigrant origins, decade series.
  - (2) Breeder-mass lens.
  - (3) Contribution / demographic-flow lens: pseudo-sinks held above their own level, sources exporting.
  - Potential growth is the cell-by-cell measure that is better than a range.
- 12-09 update (ledger 705/708): the capacity floor works as intended (user: "Great! The floor is working").
  - The floor sits at 12.2 true n50, mated fraction .9917, so the Allee-dead band is potential growth 1.000–1.008: 23 land cells, .2% of breeders.
  - No pile-up of cells in the band, and K is never at the floor in band cells.
  - The 30 viable cells that fail closed are bistable. Immigrants hold them below their Allee threshold at about 1–2 n50. They carry almost no data and are not band cells.
  - Corrected sink table (v3): true sinks are 43% of occupied cells (49% on the Plains) and 6% of breeders.
- 12-09 tail-vs-mean verdict (ledger 711-713, CAND2_F; same structure on the corrected base and A7). The user's core-plus-tail hypothesis is mostly NOT supported.
  - The mean distance carries most of the occupied true sinks. A same-mean Gaussian keeps 90% (GP 86%).
  - Relays and tail are about additive.
  - Weak sinks are fed by long moves, but from ordinary sources, pseudo-sinks and other sinks. Core sources supply 18%.
  - Overshoot does not scale with tail or leaving: the native edge overshoots more in native units.
  - The same-mean exponential is NOT a thin-tail test (~5% beyond 3 means vs 6.5% fitted). Quote the Gaussian only.
  - The pre-1951 Plains is the clean range-vs-niche case. Viable land rose 12% to 41% (1900s-60s) while occupancy stayed at 27-31%.
  - Manuscript rewritten to this (v19 change log 12-09).

## Added 2026-12-10: why the epizootic switches on over three years (user)

The disease mortality ramps in with a smoothstep over 3 years from the onset year (Methods eq. 14b, T((t - t_on)/3)). The literature suggests mortality reached most of its strength within about a year of arrival in the East (Nolan et al. 1998: 60% of Auburn finches affected within a year; Dhondt et al. 2006: Ohio/Illinois/Indiana sick-days 0.9% -> 28% Feb 1995 -> Feb 1996), and the 2.5-3 year abundance declines (Hochachka & Dhondt 2000; Dhondt et al. 2006) measure ramp plus population response, so they only cap the ramp. The user (12-10) judges 3 years reasonable anyway: (1) people notice and measure the disease with a lag, so the arrival map may run late; (2) the fitted onset offsets absorb part of any slowness; (3) a sharp ramp would break somewhere in the country where the arrival map is not precise enough, and (4) it would make the posterior extremely stiff. A 1-year ramp was then proposed as a refit test, but the records already cover it (I missed them; corrected 12-10): SANDBOX_INVASION_SHAPE_2026-11 ~4316 (11-05: compact 2-, 3- and 6-yr onsets and a matched sigmoid fit the same, 'sharpness, not timing, matters'), ~4353 (the sharp onset makes the fit 4-10x stiffer, established by Hessian-vector products), ~6366-6372 (under the 3-yr gate the first-year drop is already too abrupt against Hochachka & Dhondt's decline curve, model .57 vs .83; H&D imply a ~1-yr lag before the decline), and R88/R97 (sigmoid gate at a ~1.2-yr prior). The 1-year test was cancelled. So the abundance record argues against a sharper ramp, not for it.
