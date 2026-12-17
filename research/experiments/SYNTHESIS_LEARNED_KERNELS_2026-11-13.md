# Learned continental dispersal kernels: what the records say, and settings to test (synthesis, 2026-11-13)

Read-only synthesis of SANDBOX_INVASION_SHAPE_2026-11.md (entries cited as `[11-12 19:35]` etc.), CONSIDERATIONS.md, and the
movement-probe scorecards (scratchpad mv/summ_mv.py, run 2026-11-13 ~16:00 against Veit departure + away/own reporting ratio).
No fit was started; nothing here is adopted. Run folder names appear only in parentheses.

User directions this note works inside: one continental juvenile kernel and one adult kernel, both learned; nu (extra western
sedentariness) is the only regional dispersal term, Beta(1.5, 9) primary; departure rule = whatever fits better; no
juvenile > adult constraint or ratio prior (fallback diagnostic only); swing is a continuous dimension, not a pass/fail.
Considerations cited: G1 (honest backcast, neither more nor less movement), G13 (necessary vs convenient lambda change),
G15 (front speed ~ sqrt(growth x spread): kernel length trades against growth), G16 (founders pinned), P1 (every finding
carries its why), P3 (pre-register), P6 (explain joint compensations), M13 (forking paths).

An auditor is checking the code's kernel formulation separately. Section 5 lists which recommendations depend on it.

---

## 1. Answer in one sentence

Adult distances most likely run to the cap because the survey counts want more year-to-year redistribution of established
breeders than the model supplies, and the adult kernel is the cheapest place to put it: adult moves carried no journey
mortality until 11-13, about fifty informative adult records barely resist (and reporting nuisances absorb the stay/leave
share), and longer adult moves do not speed the invasion front the way longer juvenile moves would. The change most likely
to fix it is to make long adult moves cost survival in proportion to distance (the adult journey cost, with a distance-scaled
hazard if the current path-habitat form does not bring the adult mean off the bound), and to widen the adult bound so the
fit has to show an interior optimum instead of stopping at the bound.

---

## 2. What the evidence establishes, suggests, or leaves unknown

Tags: [established] = shown at converged or near-converged modes; [likely] = consistent across fits but the mechanism
is not isolated; [unknown] = untested.

### 2.1 Which data inform juvenile vs adult distance (identifiability)

- **Juvenile mean distance is identified, and the banding records and the joint fit agree.** [established]
  - Banding records alone, population state held at the fixed-kernel mode: juvenile mean 147 km, 90% profile ~134-164 km.
    The fixed 200 km kernel lies outside that interval [11-12 19:35].
  - At the learned-kernel mode the banding-only value is 150 km and the joint fit lands at 146 km [11-13 10:55].
  - Across every learned rung the juvenile mean stays at 114-159 km [11-13 11:45]. That is interior to its 50-400 km prior
    (prior position .21-.30) [11-13 09:10].
  - Why [likely]: about 200 May-Jul juvenile records, ~100 of them eastern movers with a median move of 14 km, pin the
    short end. Front speed then constrains departure x distance x growth jointly (G15). The juvenile mean therefore has
    two independent sources.
- **Juvenile kernel shape is not identified.** [established]
  - With shapes free, the juvenile shape goes to the table's lower clip: z = -2.17 gives a = .468 - .217 = .251 against
    the clip at .25 [11-13 09:10; whitening note 11-12 17:30].
  - At that shape the banding-only re-optimisation returns a meaningless 584 km [11-13 11:45].
  - This matches the 11-12 ~23:00 plan's expectation: the tail is confounded with long-move reporting.
- **Adult mean distance is NOT identified as a dispersal parameter. The two data sources conflict.** [established by the
  pre-registered three-source rule, 11-12 ~23:00 PLAN item 1]
  - Banding records alone choose ~103-107 km, with a 90% profile of ~80-120 km at the fixed-kernel mode [11-12 19:35;
    11-13 10:55].
  - The joint fit (190-198 km) and the abundance-only fit (no natal term: prior position .971) both press on the 200 km
    upper bound [11-13 09:10, 11:45].
  - Disjoint intervals with the abundance side at the bound count as "conflict → misspecification to localise, not
    adopt" under that rule.
  - Literature, for scale: BBL adult breeding dispersal has median 0 and mean 10 km (West) to 39 km (East); western
    q90 is 17 km [record 4911, 7982]. Veit & Lewis's adult kernel mean is ~98 km. Both are far below 200 km. BBL
    distances are a lower bracket, because recoveries concentrate near people.
- **Where the adult push comes from.** [established for the Veit-departure learned fit, nu .818, 11-13 10:55]
  - Total gain -72.9 against fixed kernels. BBS marginal -70.6, nests -12.3, specimens -6.7; CBC +3.4, adult survival
    +5.5.
  - The adult banding LL improves by 5.7 at 198 km, so the adult records do not object at the joint mode.
  - The unbounded region-kernel ladder shows the same direction:
    - four free scales: adults x2.3-3.2 (~230-310 km), juveniles x.11-.50 (final ladder 11-13 08:20);
    - shapes also free: adults x53-66 (11-13 00:05, 08:20).
  - Reading: there is no interior adult optimum in the plausible range. The adult kernel behaves as a free smoothing or
    mixing knob for the survey counts. [likely]
  - Where in space and time the BBS gain sits (ecoregion x era) has not been measured for any learned-kernel fit.
    [unknown]
- **Why adults rather than juveniles take it.** [likely; three supporting observations]
  - (a) Through 11-13 juvenile movers paid journey survival (Q/Sj ~.7-.9 [record 8184]) while adult movers took the
    destination's survival, so a long adult move cost nothing (code note, 11-13 12:00 item 4).
  - (b) Tying ages to one scale makes the juvenile records pay (two-region ladder: +15 nats natal). Freeing ages lets the
    fit lengthen adults and shorten juveniles at almost no natal cost [11-12 19:30; 11-12 14:55].
  - (c) Extra juvenile movement leaks birds into the early Plains/East and costs adult survival, CBC and nests (density-
    independent juvenile departure at the banding value .62: survival +52, CBC +80 [11-12 ~23:30]). Adult redistribution
    among established cells does not.

### 2.2 Adult departure rate vs adult distance

- **For juveniles, departure x kernel length is what the data pin down.** [established]
  - Learned constant juvenile departure is .56 / .27 / .15 on the 110 / 200 / 330 km kernels [11-13 04:20, 04:10].
  - Density-independent juvenile departure at the banding value wins strongly on the short kernel and loses on the long
    one [11-13 08:00, kernel table].
- **For adults the same trade is likely but untested with distance free.** [likely]
  - With the adult kernel fixed at ~98 km, learned constant adult departure moves with the rest of the structure:
    - .19-.28 on the 200 km juvenile kernel (.40 under the field graft);
    - .30 when juveniles get the 330 km kernel and leave less;
    - .12 on the v1 DESK
    (scorecard 11-13 ~16:00; [11-13 00:45]).
  - Literature site-leaving for adults is ~.10 (.05-.15). The learned values sit at or above its top.
  - Breeding-season-only movement records remove the adult-movement gain (-53 → -4). The extra adult leaving is largely
    non-breeding-season movement in the records [11-13 04:25, established]. The learned adult rate barely moves (.28 →
    .22).
- **Adult journey cost, fixed kernels** [established, 11-13 13:00; scorecard]:
  - Adult departure falls from .19 to .05, and the model's adult cell-leaving at the banding cells drops to .02-.04
    (BBL .23 / .04 / .25).
  - The adult movement LL is unchanged (-47.3 vs -46.2). Total +15.5 (BBS +35, CBC -19, survival -1). D -.372 vs -.353,
    rise x1.19 vs x1.23.
  - Reading [likely]: with distance fixed, the cost is paid by moving less often. With distance free, the same logic
    predicts fewer, longer adult moves, unless the cost grows with distance (section 3, setting 3).
  - The adult records do not referee the rate. The away/own reporting ratio (adult ~10x) and the stay nuisance absorb the
    leave share [11-13 03:30].
- **Pinning adult departure at .12 without a distance-scaled cost** is expected to push adult distance further up, by the
  product logic. [likely; the four key fits running since 11-13 ~16:00 test it]

### 2.3 nu vs kernel

- **The adult distance does not trade with nu.** [established, 11-13 11:45]
  - With learned kernels and Veit departure, the adult mean is 198 / 198 / 198 / 197 km at nu 0 / .4 / .818 / .98.
  - The juvenile mean drifts 140 → 159 km as nu rises.
- **nu's level is set mainly by the departure rule and the survey data, not by kernel freedom.** [established at these
  modes]
  - Free under Beta(1.5, 9):
    - Veit departure, fixed kernels: .954 [11-13 03:10];
    - Veit, learned kernels: .968 (stopped run, ratio penalty on; local, best params);
    - constant juvenile departure, fixed kernels: .877 [11-13 04:10];
    - constant both ages + away/own ratio (the leader structure), fixed kernels: .73 (scorecard).
  - nu profile on the leader structure: nu .1 / .5 / .818 give -313 / -372 / -388 against Veit + ratio.
    - Moving .818 → .1 costs BBS +55, nests +28, adult survival +11, CBC -10.
    - The adult movement records prefer the LOW nu by ~11 nats.
  - Banding records alone hold nu only weakly: ~12-13 nats per unit nu; 0 → .91 is worth 11 nats [11-12 21:00].
  - Reading [likely]: high nu is bought by the survey and nest data (the "relief valve" for an empty early Plains). The
    leader departure rule lowers it to ~.7 under the primary prior. Learned kernels + leader departure + free nu has not
    been run [unknown].
- **The fit gain from kernel freedom grows with nu freedom** (-73 pinned → -136 with nu free under a weak prior, iteration
  cap) [11-13 09:10]. The extra gain comes through nu and the juvenile kernel, not the adult (already at the bound).

### 2.4 Adult journey cost

- **Form** [established from the patch text, scratchpad mv/patch_mv_adultjourney.py]:
  - Adult movers survive with expit(alpha_a + gamma_a x path habitat + q_s) on the juvenile direction x distance pieces.
    This REPLACES the destination's adult survival.
  - Distance enters only through the habitat along the path; there is no per-km hazard.
  - The adult kernel is split over the pieces by the juvenile stack's memberships. Path features are the juvenile
    pieces', interpolated in the juvenile scale.
- **Effects**:
  - At fixed parameters: +43 nats [11-13 12:00].
  - Refit with fixed kernels: departure collapses to .05; total +15.5 [11-13 13:00].
  - Gradient checked against finite differences, 2e-6 to 8e-5 relative [11-13 12:30, established].
- **With learned distance**: two local fits are running (learned kernels + cost; learned kernels + adult departure pinned
  .12 + cost). At ~20-30 iterations both still have the adult mean at its start (~99 km). [unknown]

### 2.5 Prior bounds

- **The adult bound is binding.** [established]
  - Adult mean prior: 30-200 km, Beta mode at 98 km, kappa 8. Prior position .91-.97 in every rung [11-13 09:10].
  - A tighter prior (kappa 16) only moves it to 191 km [11-13 11:45].
  - The prior cost at position .97 is ~11 nats (Beta(3.41, 4.59) + logit Jacobian, vs its mode). The survey gain is
    ~70 nats. The bound's logit wall, not the prior, stops it.
  - Reading: a binding bound acts as a pin at an arbitrary value (200 km), which hides the pathology's size. Unbounded
    ladders suggest ~230-310 km with shapes fixed.
- **The juvenile bounds (50-400 km) do not bind.** [established]
- **The shape table range [.25, 1.4] binds for juveniles when shapes are free.** [established]
- **The old juvenile-over-adult ratio penalty** (on by default until 11-13 12:20) was too weak to matter:
  - ~1 nat at the observed 140/192 km ratio;
  - the U-shaped-juvenile learned fit with it on still put adults at 192 km (scorecard).

### 2.6 Starting values, stalls, memory

- **Runaways to high departure.** [established in 5 fits]
  - Constant departure started from the Veit mode: juvenile .71, +2,658, gradient 4.8e6 [11-13 12:40].
  - .3 multistart: .87 [11-13 01:10].
  - First 110 km kernel fit: .955 / .768 [11-13 04:20].
  - Leader + ratio on the 110 km kernel: .96 / .74, +2,044 (scorecard).
  - Leader + ratio on DESK seed 2: .72, gradient 9e5, +3,091 (scorecard).
  - The leader basin (juvenile ~.22-.27) is reached only from the high-departure V4 mode or from the leader mode itself.
  - Mechanism [likely]: from a start whose population state was fitted under another rule, the banding records' ~120-nat
    pull dominates the first steps and drives juvenile departure toward its banding-only value (.63) and beyond. That
    region has non-finite-gradient walls (V4 walls at gradients 1e10-1e12 on the v1 DESK [11-13 07:40]; cells pushed
    across the cutoff / Allee kink [likely]). L-BFGS then cannot return.
- **Stalls.**
  - Fixed causes [established, 11-12 20:45; 11-13 12:00]:
    - complex64 kernel FFTs and float32 interpolated path features made the objective noisy at ~.1 nat while the gradient
      was smooth;
    - an interpolation kink at the 200 km node where every fit started;
    - stale adult banding constants.
  - Remaining [established, 11-13 12:00]: autodiff and finite differences disagree by 5-20 units per direction at modes,
    likely the inner-solved blocks (route effects, CBC circle modes, frozen adult terms). Located modes therefore carry
    gradient 3-20. That is a floor, not a stall.
- **Memory.**
  - CPU pool: several learned fits per node died loading 3 x 1.6 GB float64 path-feature node arrays. Fixed by float32
    storage and at most 2 fits per node [11-12 19:50].
  - A100: learned-kernel fits die 8-15 min in with "Failed to allocate buffer for Literal" (~5.5 GB of constants captured
    at lowering) [11-13 13:45, 16:00]. Unfixed. Learned-kernel fits are CPU-only for now.
  - Cost: ~36-50 s per iteration on 8 local cores (cost doubles the adult convolutions), so ~1,000 iterations ≈ 10-14 h.

### 2.7 Shapes free vs fixed

- **Free shapes buy fit but amplify bound-seeking.** [established]
  - Free shapes with nu pinned: -122 vs -73 for means only.
  - The juvenile shape goes to the .25 clip (heavier tail, mean 114 km). The adult shape thins slightly (a ≈ .92) with
    the mean still at 193 km [11-13 09:10, 11:45].
  - In the region ladder, free shapes sent adults to x53-66 [11-13 08:20].
- **The tension is old.** Survey counts preferred a thinner juvenile tail at fixed mean while the banding records wanted
  more short moves [VERIFIED 11-07 ~18:45 entry, record 8399].
- Shapes are not learnable with the current data (11-12 ~23:00 PLAN: confounded with long-move reporting).

---

## 3. Recommended settings (all relative to the current leader)

The leader structure is constant juvenile + constant adult departure, the away/own reporting ratio, the movement-aware adult
survival term, human-density reporting, all data with presences and range absences, the May-Jul natal term, nu .818, the
J200-based input, founders pinned (G16).

1. **Start every learned-kernel fit from the leader's mode**, with the kernel log-multipliers at the base (0). Never start
   from the Veit mode, from a perturbed (.3) start, or from another kernel's or DESK seed's unrelated mode. For a new DESK
   seed or base, start from the seed-1 leader mode.
   - Why: five runaways from other starts (2.6). The leader basin is the only basin reached cleanly.
   - Optional guard [suggestion, untested]: hold departure at the leader values for the first ~50 iterations, then free
     them, so the banding pull cannot dominate the first steps.
2. **Keep the leader departure rule (constant, both ages, learned levels).**
   - Why: it is the better-fitting rule on independent data by ~380-400 nats across 110 / 200 / 330 km kernels (juvenile
     movement -76 to -100, adult -45 to -57, nests -13 to -27; CBC +35 to +65) [11-12 ~23:25; 11-13 04:10, 04:20], and the
     user's rule is "whatever fits better".
   - Keep juvenile c ~ Beta(2, 2) and adult c ~ Beta(2, 4). No literature prior on the adult rate in plan A: the evidence
     says lowering it alone lengthens distance (2.2). Test the literature value (.12) as a comparison, not a setting.
3. **Turn the adult journey cost ON**, and if it does not bring the adult mean off the bound, give journey survival a
   distance-scaled hazard shared by both ages.
   - Why: the free-adult-move asymmetry is the most direct structural cause in the records (2.1, 2.4). The literature
     puts disperser survival at ~.6-1.0 of residents, with transfer mortality poorly known [record 8184]. One shared
     hazard learned with a weak prior is "tightly constrained flexibility" (tension is signal), not a constraint on
     distances.
   - The current form has no per-km term (2.4). By the product logic it may only reduce adult departure [likely], which
     is what it did with fixed kernels (.19 → .05).
4. **Widen the adult mean bound to 30-600 km**, keeping the Beta mode at the Veit & Lewis adult mean (98 km) and kappa 8.
   Report any estimate within 5% of a bound as tension (pre-registered rule, 11-12 16:55).
   - Why: at 200 km the bound pins the answer (2.5). A believable kernel needs an interior optimum, and the user wants
     pathologies visible.
   - Mild extrapolation caveat: path features are interpolated only in the juvenile scale, which stays at 114-160 km,
     inside the checked 70-500 km range [11-12 18:05].
5. **Keep shapes fixed at Veit & Lewis (juvenile .468, adult .859) in plan A.** Free shapes are a diagnostic only.
   - Why: not identified, and they drive both kernels to table edges (2.7).
6. **nu: free under Beta(1.5, 9), started at .818.** Read nu beside the kernels.
   - Why: on the leader structure nu settles at .73 rather than .97 (2.3). Learned kernels do not change the adult
     distance with nu, so the two can be learned together without a degenerate trade [likely].
7. **Keep the movement records all-season** (user: all data) and report the breeding-season-only twin as a diagnostic.
   - Why: restricting seasons changes the adult departure gain, not the learned levels (2.2).
8. **Numerics.** Float64 kernels and path features (as fixed 11-13); the in-segment adult-constant refresh; CPU only, at
   most 2 learned fits per node, until the A100 constant-capture failure is fixed; three path-feature nodes locally, two
   on the pool.
   - Read a mode only when its gradient is below ~20 and a continuation moves it by < 1 nat (the autodiff vs
     finite-difference floor).
9. **Readouts for every fit** (pre-specify before results, P3 / M13):
   - learned juvenile and adult mean distance, adult and juvenile departure, nu, each with prior position;
   - the banding-only cut at the mode (three-source check);
   - the scorecard: swing D and ETF rise with ETF potential growth 1910 / 1950 / 1966 / 2010 (G13), then movement,
     survival, nest, CBC, specimen, absence, BBS deltas;
   - model vs BBL cell-leaving by age and region;
   - the **BBS accounting by CEC Level I ecoregion x era** against the fixed-kernel twin (the BBS split of the
     likelihood-accounting tool is usable; its CBC split is not, 11-13 04:00 note), which localises where the adult
     demand comes from.

A no-fit step that should come first: run the ecoregion x era BBS accounting on the existing Veit-departure learned-kernel
mode vs its fixed-kernel twin. If the ~70-nat gain sits in the established range's interior (sinks held up by immigrants),
the demand is a habitat / K representation problem that the adult kernel is hiding. If it sits on the 1966-93 eastern
front, it is a spread-speed problem (juvenile departure or kernel at fronts). That decides where flexibility belongs (P6).

---

## 4. Plan: six fits at most, in priority order

All fits start from the leader's settings and mode (section 3), with adult and juvenile mean distances learned, the adult
journey cost ON unless stated, nu pinned .818 unless stated, and shapes fixed.

Already running since 11-13 ~16:00 (not part of the six; read them first). All four have nu pinned .818 and the 200 km
adult cap:

| running fit | where | what it answers |
|---|---|---|
| learned kernels, no cost | TACC CPU pool | the leader's own adult/juvenile means |
| learned kernels + cost | local | does the cost bring adults off 200 km? |
| learned kernels + adult departure pinned .12 | TACC CPU pool | does a literature rate lengthen adults? (product prediction) |
| learned kernels + .12 + cost | local | the same, with the cost |

The new fits:

1. **Learned kernels + adult journey cost + adult bound 30-600 km.**
   - Tests whether the current cost creates an interior adult optimum once the bound no longer pins it.
   - Changes the decision:
     - adult mean interior, near the banding interval (~80-150 km), with the survival / CBC / BBS deltas stated → the cost
       is the structural lever; go to fit 3;
     - adult mean > ~300 km, or departure collapsing toward 0 → the path-habitat cost acts per move, not per km; go to
       fit 2.
2. **Learned kernels + distance-scaled journey survival (one per-km hazard shared by juveniles and adults, weak prior on
   the hazard) + adult bound 30-600 km.** Needs a code change and the auditor's sign-off on the journey term.
   - Tests whether making distance itself costly resolves the conflict between banding-only (~105 km) and abundance
     (≥ 200 km).
   - Changes the decision:
     - adults interior and the survey loss moderate → adopt as the kernel structure;
     - adults still run away while the hazard goes to 0 → the survey demand is not about dispersal. Localise it
       (ecoregion accounting) and look in the habitat / K representation, not the kernels.
3. **Best of fits 1-2 + nu free under Beta(1.5, 9).**
   - Tests the nu vs kernel trade on the leader departure rule (never run with learned kernels).
   - Changes the decision: nu near .7 with adults unchanged → learn both together. nu → .95+ while the juvenile kernel
     shortens or adults move → they trade, and nu needs the stronger prior rung (Beta(1, 25)) or a separate anchor.
4. **Fallback diagnostic: best of fits 1-2 with a hard adult ≤ juvenile mean.** User-permitted diagnostic, not plan A.
   - Tests what absorbs the adult demand when it is closed off: nu, departure levels, juvenile mean, or a specific
     ecoregion's BBS.
   - Changes the decision: if the cost lands in one place (e.g. ETF 1966-93 BBS, or nu jumping), that is where the next
     structural lever goes. If it is small (< ~20 nats) and spread out, the adult pathology is a weakly identified
     direction and the cost-structure fit can stand.
5. **Best setting + shapes free.**
   - Tests whether shape freedom re-creates bound-seeking (juvenile at the .25 clip) once the adult channel is costly.
   - Changes the decision: shapes stay interior → shapes may be learned. Back at the clips → shapes stay fixed and the
     tail is reported as unidentified.
6. **Best setting on DESK seed 2 (and the v1 base if capacity allows), started from the seed-1 best mode.**
   - Tests replication. The fixed-kernel leader ran away on seed 2 from its own start (2.6), and DESK seeds move fit by
     40-160 nats [11-13 11:30].
   - Changes the decision: learned means within ~15% of seed 1 → believable. Larger shifts → the kernels are absorbing
     DESK draw differences, and that is reported as such.

Swing (trough D, ETF rise) and the independent-data deltas are reported for every fit as continuous dimensions, never as
pass/fail.

---

## 5. Dependence on the formulation audit

| recommendation | what it depends on |
|---|---|
| Fits 1 and 2 (journey cost, adult form) | Whether the adult journey factor is correct as "replaces destination survival" (vs an extra factor). Whether splitting the adult kernel over the juvenile pieces by juvenile band memberships is valid: band reweighting cannot move mass inside the 0-155 km band (11-12 10:20 note), and path features follow the juvenile scale, not the adult distance. If the auditor finds the adult pieces' path survival misstated at long adult distances, fit 1's verdict is uninterpretable. |
| Fit 2 (distance hazard) | A new term. Build it only after the audit settles the journey term's normalisation (Q vs Sj / Sa). |
| Widened bound (setting 4) | That the learned kernel table (scales .05-1,000 km, bicubic log interpolation, recomputed edge correction) is accurate for an adult mean up to 600 km. Errors were checked to ≤ .003 L1 only near tested scales [11-12 18:05]. |
| Any distance read as "mean km" | The mean definition (the continuous Veit & Lewis 1-D distance mean bΓ(2/a)/Γ(1/a), mapped to a 2-D area density, [11-12 16:55]) and whether the faithful-form build uses the same mapping. The 11-07 audit found the original kernel's 1-D → 2-D form wrong [record 8399]. |
| nu readings | That nu scales departure for both ages, as specified (departure x (1 - nu w_nat)). |
| Banding-only cuts | That the natal term's stop-gradient on adult departure and the frozen adult constants match the fit's objective (gradient check 11-12 10:20; refresh 11-13 12:00). |

Not dependent on the audit: the runaway / start-value guidance, the numerics, the bound diagnosis (a binding logit bound
is arithmetic), the identifiability reading from the three-source evidence, and the no-fit ecoregion localisation.
