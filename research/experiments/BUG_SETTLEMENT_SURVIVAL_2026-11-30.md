# Bug: survival bookkeeping around the settlement step (found 2026-11-30)

Status: BUG CONFIRMED by reading src/model/age_forward.py (code_scr1127): juveniles lack the endpoint swap adults get; the user intended both ages to have it; NOT fixed in the current fits (RO1_LEFF MAP, SMC W3_R1 / W3_R2B). Fix at the next refit.
User 2026-11-30: "That is clearly a bug. That needs to be fixed, so document that internally well. We still want to complete the
draft manuscript and the current fits. Do the manuscript describing the version we intend, with an internal note that this model
describes the planned one. Don't pollute the draft manuscript itself with those caveats."

## What the code does (code_scr1127 / code_scr1128, overlay OV_SCR1125_IFDKW1[_LEFF])
Within a year, for this year's dispersers:
1. Journey survival Q is applied at the LANDING cell (the cell the kernel delivers the disperser to).
2. Settlement (centred 3x3 window, weights proportional to K) reallocates the post-journey-survival arrivals; the allocation depends
   on K only.
3. Disease mortality and annual survival are applied in the SETTLED cell, with age-inconsistent conventions:
   - juvenile movers: Q(landing) x (1 - disease(settled)); they never take either cell's juvenile survival;
   - adult movers: Q(landing) x Sa(settled) / Sa(landing) x (1 - disease(settled)).
Source: figure-agent code trace, sandbox FINALFIG\ramp_test\RAMP_AND_CODE_CHECKS.md section 2(i); spec delta
E:\Publications\Range Limits\Drafts\Methods candidates 2026-11-28\_SPEC_delta_2026-11-28.md (flag 'Q_a(landing) Sa(settled)/Sa(landing)').

## Why it is wrong (corrected 2026-11-30 late evening)
Journey survival Q is ALREADY on the annual-survival scale: it is the bird's annual survival averaged along its path (SI S27).
So the current code does NOT double count annual survival:
- adults: Q(landing) x Sa(settled)/Sa(landing) swaps the path's endpoint survival from the landing to the settled cell (one year counted once);
- juveniles: Q(landing) x (1 - disease(settled)) (one year counted once, endpoint not swapped).
The actual defects are:
1. the settlement hop (landing -> settled cell) is not part of the path Q averages over;
2. adults have their endpoint swapped to the settled cell, juveniles do not (age-inconsistent);
3. settlement allocates arrivals AFTER journey mortality, not before.
(An earlier version of this note, and of the Methods v5 / SI v1 text, proposed 'Q x settled-cell survival x disease', which WOULD
double count annual survival. Withdrawn.)

## Decision (user 2026-11-30, late): consistency fix only
"Yes, you can swap the endpoint. It really shouldn't matter in all but edge cases, but it is simpler to be consistent."
-> Keep the current construction; give juveniles the adults' treatment: every mover survives with Q along the path to the landing
cell x S_age(settled)/S_age(landing) x (1 - disease(settled)). The hop-outside-the-path approximation and the settlement order stay.
This is a consistency fix at the next refit, not a model change. (Claude first described this as a double-application bug and then
proposed a full-path rule; both overstated it.)

## Size at the current best fit (fixed-parameter replays; not refits)
- Making adults keep exactly their landing-cell journey survival: regional breeders change < 2 %.
- Applying the adult convention to juveniles: breeders +3-4 % (2010-25), +13-20 % (1966-93); some sparse cells far more.
- Eastern take-off year (1970) unchanged in both.

## Related (fix at the same refit; user: "not important, but ... fix this as well")
- The banding likelihoods (natal_lik natal movement records; bbl_cost adult m-array) do not include the settlement step.
  Settlement moves ~87 % of dispersers one cell: mean displacement juveniles 101 -> 125 km, adults 74 -> 95 km at 2010-25;
  the tail beyond 500 km is unchanged.

Ledger: TEST_LEDGER_2026-11-25.md rows 203, 205.

## Code reading (Claude, 2026-11-30, src/model/age_forward.py in code_scr1127 = dynamics of code_scr1128)
- Adults: l.547-553 `adult_arriving = sum_k(arr_k * Qa_k(landing)) / Sa(landing)`; settlement moves them (l.1021 window_settle);
  l.1082 `N_a_new = N_a_post * Sa_g` applies the settled cell's Sa to every adult -> net Qa(landing) x Sa(settled)/Sa(landing).
- Juveniles: l.372 `successful_settlers = potential_settlers * Q` (Q at landing); settlement moves them; l.1082 `+ juvenile_arriving`
  with no survival factor -> net Q(landing) only (disease from the settled cell, l.1062).
- Origin: both conventions predate settlement (comment l.548-549: movers survive 'with the piece's adult-type path factor Qa_k(dest)
  INSTEAD of the arrival cell's adult survival (applied later to every adult there)'). With no settlement, landing = settled and the
  two ages agree. Inserting window settlement between dispersal and survival (patch_ifdw1125, 11-25) turned the adults' divide-out /
  multiply-back into an endpoint swap and left juveniles without one. Every fit with settlement (IFDK*, W1CONT, RO1_LEFF, SMC W3_*)
  carries it.
- User 11-30: "That was not at all intended. They were both supposed to have the endpoint swap." Fix at the next refit: juveniles
  get Q(landing) x Sj(settled)/Sj(landing) (identity check: with settlement off the forward must be unchanged).

## Do not relitigate (records, 2026-10-30/31)
Q is by design annual survival read along the path (it REPLACES juvenile survival; DISPERSAL_EXPRESSIVENESS_PLAN_2026-10-30 l.18;
GRID54_LADDER_2026-10-29 l.507 'Q has no distance cost of its own'). A separate distance hazard was tested with guards and rejected:
ladder step 21 (GRID54_LADDER l.527-609: null passes, recovery FAILS, planted .03 -> .002 absorbed by fecundity/founders);
DISPERSAL_SYNTHESIS_2026-10-31 l.17, 31 (distance, water hazard, settlement attraction all failed recovery); real fits h ~ .001-.003
(PARSIMONIOUS_CANDIDATES_20261031 l.7; MORNING_UPDATE_20261101 l.21). On 11-30 Claude re-proposed a 'travel hazard' without
reading these; withdrawn. The refit fix is only the endpoint consistency the user decided (swap for both ages).

## Status of the intended form (11-30, latest): OPEN
The 'swap for both ages' decision was made before Claude explained that the swap rescales the whole path average by
Sa(settled)/Sa(landing) (an amplification). The user then questioned that; the form is NOT settled. Options under the recorded
design (Q = annual survival along the path, replacing annual survival): (a) path to landing for both (drop the adult swap);
(b) path to the settled cell for both (exact, costlier); (c) swap for both (amplifies). Claude recommends (a) or (b). Whether
weighting the destination more heavily (wintering) was ever tested: unknown - grep records before proposing.
