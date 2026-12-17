# House Finch vital rates: empirical evidence vs the two fitted models (2026-11-13)

Read-only check. Nothing was fitted and no code was edited. Two scripts did the light computing, each on 4 cores at most: scratchpad `vr/nest.py` and `vr/seber.py`.
Tags: [E] established, [L] likely, [U] unknown.

## Headline
The demographic evidence leans toward the current fit's higher growth, and it does so through adult survival. Banding
recoveries bound modern adult survival, including disease, at about .43 in the West, .49 in the Plains and .50 in the Eastern
forests. The manuscript model's disease-free adult survival sits at or below those values (West .39, Plains .40, East .50).
The current fit's sits at or just above them (.44 / .48 / .57) [L]. About half of the growth gap between the two models is adult survival.
The other half is first-year survival times fecundity. For that half the evidence is too weak to choose between the models: first-year
survival is barely measured, and nest data give realized output, not maximum output.

## What the model rates mean (code_mv src/model; [E] from code)
- **Time step and order.** One step is one year. Juveniles are born, disperse, then go through winter survival. All winter survivors breed, so yearlings breed too.
  Potential growth is lambda0 = Sa + Sj Fmax (age_forward.py l.884, 1395-1397).
- **Sa: adult survival, breeding season to breeding season.** It has no density dependence in the base model. Crowding acts only on births, and
  an adult-survival brake exists only as an option that is off by default. The epizootic acts as added mortality (1 - m) on Sa, on Sj and on
  arriving juveniles alike (l.925-938). The quoted Sa is therefore disease-free survival at any density.
- **Sj: survival from birth to the next breeding season.** This applies to juveniles that stay near their natal cell. Juveniles that
  disperse get journey survival Q in its place. "Birth" means fledging: the nest likelihood equates the model's births with fledged young (below).
- **Fmax: births per breeder (male or female) per season at low density, before crowding and mate finding.**
  Realized births are F_eff = Fmax / (1 + c (B/K)^p) x the Allee mated fraction, where B is the post-winter breeder census
  (l.1386-1393). The nest likelihood reads mean fledged per attempt as m = 2 F_real / B_attempts (age_priors.py l.584-590;
  B_attempts is pinned at 2.5 attempts per female per season). Fmax 4.3 therefore equals about 8.6 fledglings per female per
  season at low density, or 3.4 per attempt at 2.5 attempts.
- **Where crowding and disease act.** Crowding acts on births only. Allee mate finding acts on births only. Disease acts on all
  survival terms: Sa, Sj, and the arrivers.

## Literature (literature-search subagent; V = read in the primary source; S = secondary or summary only)
| rate | value | source, design, place and era |
|---|---|---|
| Adult survival | .72 (SE .10), adults; .70 all birds | Milby & Wright 1976 J. Field Ornithol. 47:119. Banding-recapture, Kern Co. CA, 1963-73. Small effective n (V, also via Veit & Lewis 1996) |
| Adult survival | .59 before West Nile, 2001-04; .47 after, 2005-08 | Pellegrini et al. 2011 Condor 113:233. CJS on adults, Stone Lakes NWR CA (V) |
| Adult survival | .48-.49 | DeSante et al. 2015, MAPS 1992-2006. Transient-adjusted CJS, mostly western. Recapture probability about .05, so emigration likely biases it low (V) |
| Adult survival, East / Mycoplasma | lower survival in infected birds; male-biased mortality in Alabama 1994-96 | Faustino et al. 2004 J. Anim. Ecol. 73:651 (Ithaca, multistate CR); Nolan, Hill & Stoehr 1998 Proc. R. Soc. B 265:961. Numbers not obtained (U). No eastern annual CJS value was found |
| First-year survival | .64 (SE .18, about 10 birds), birds banded as immatures | Milby & Wright 1976. **Only empirical value found.** It is measured from banding, not from fledging. Veit & Lewis assumed .75 survival over the first summer, so from fledging this is about .48 [L, arithmetic] |
| Clutch size | East 4.53, southern California 4.21, Northwest 4.35 | Wootton 1986 Wilson Bull. 98:459. Nest cards, pre-1985 (V) |
| Clutch size | Hawaii 4.2; Arizona 4.0; California 4.3-4.4; Kansas 4.4 | Hirai 1975 Western Birds 6:33 (V); Villasenor 1988 MS thesis (V) |
| Broods per season | usually 2, up to 3; Arizona mean 1.47 broods fledged; up to 5-6 attempts | Hirai 1975 (V). Birds of the World account by Badyaev, Belloni & Hill (S, paywalled) |
| Nest success | Kansas Mayfield 29% (apparent 46-73%); total nest failure East 19% vs West 27% | Villasenor 1988 (V); Wootton 1986 (V) |
| Fledglings per attempt | 1.91 per clutch, Michigan; 0.8-2.4 per nest across Hirai's sites | Hill 1993, via V&L (S); Hirai 1975 Table 2 (V) |
| Fledglings per pair per season | 1.8-2.9, Año Nuevo Island CA (39 pairs) | Hooge 1990, via V&L (S) |

## Our data
**Adult survival from bird-banding dead recoveries.** I fitted a Seber / Brownie model with constant S and constant reporting
rate per region x banding era. The input is the existing adult m-array (sandbox R83_bbl/bbl_adult_marray.npz, built by
bbl_prep.py): wild adults only, and east of 100W only birds banded in the breeding season. Recoveries are first dead encounters in years 1+ after banding,
right-truncated at 2024. Regions are CEC Level I ecoregions: Great Plains, Eastern Temperate Forests, and every other cell counted as West.
Intervals are 95% profile-likelihood intervals.

| banded | West | Plains | Eastern forests |
|---|---|---|---|
| 1960-93 | .515 [.465, .560] (190 recoveries) | .540 [.455, .620] (61) | .550 [.500, .605] (147) |
| 1994-2022 | .430 [.340, .520] (64) | .485 [.370, .600] (36) | .505 [.400, .615] (40) |

These values agree with the earlier longitude-band screen recorded in SANDBOX_INVASION_SHAPE l.3693-3700 and l.6789. Caveats:
- Post-1994 values include disease (Mycoplasma, plus West Nile in the West) and any density effects, so they are a lower bound on the model's disease-free Sa [L].
- Banded birds come from occupied, often feeder sites [L].
- The models are fitted to these recoveries, so agreement here is consistency, not independent validation [E] (records l.11768).

**Nest output from NestWatch, including historical cards** (nests_hofi_v6.npz, 4,635 attempts). Success is the 32-day
cycle success from a constant daily-survival exposure fit.

| 2000-2025 | clutch | fledged per attempt (recorded) | cycle success | fledged given success | realized per attempt |
|---|---|---|---|---|---|
| East | 4.36 | 2.82 (n 973) | .73 | 3.83 | 2.82 |
| Plains | 4.14 | 2.59 (n 63) | .73 | 3.54 | 2.58 |
| West | 4.19 | 2.72 (n 258) | .70 | 3.98 | 2.79 |

- **Before 2000** the cards give cycle success of only .34-.39 and almost no fledged counts.
- **Per breeder.** At 2-3 attempts per female, about 2.8 per attempt gives roughly 2.8-4.2 fledglings per breeder per season, central 3.5 at 2.5 attempts. The attempt count is not identifiable from these records [E].
- **These are realized values at realized density**, inside suburban, nest-box and building sites. Crowding has already reduced them, so they are a floor for Fmax only where birds are below capacity [L].

## Comparison
| rate | literature | our data | manuscript model | current fit |
|---|---|---|---|---|
| Adult survival, modern | .47-.59 West CJS; .72 West pre-1994 (small n) | .43 / .49 / .51, disease-inclusive | .39 / .40 / .50: at or below the banding floor | .44 / .48 / .57: at or above it |
| Adult survival, Plains early | none | .54 (banded 1960-93) | .32 (1902-50) | .38 |
| First-year survival | .64 annual from banding (about 10 birds); about .48 from fledging (assumed) | none | .13 / .13 / .19 | .15 / .17 / .20 |
| Fecundity per breeder | 0.9-1.45 per breeder (1.8-2.9 per pair); 2-4 implied by per-attempt values | 3.2-3.5 realized | 4.3 / 4.4 / 4.6 potential | 4.3 / 4.4 / 4.8 |

## Reading
- **Adult survival discriminates [L].** The model's Sa is disease-free and is not reduced by crowding. It should therefore be at least the
  disease-inclusive banding value. The manuscript model fails this in the West and Plains, and in the East it needs a near-zero disease toll.
  The current fit passes in every region. Sa accounts for about half of the growth difference between the models:
  - West: .05 of .13
  - Plains: .08 of .23
  - East: .07 of .14

  The rest comes from Sj x Fmax.
- **First-year survival [U].** Both models' Sj (.13-.20) is far below the only measured value and below the usual passerine range. A move upward,
  as the current fit makes, is in the right direction, but the evidence is one small study. This matches the earlier finding (SANDBOX
  l.11763) that no data term sees Sj and that only Sj x Fmax is identified.
- **Fecundity [U, does not discriminate].**
  - Both models carry nearly the same Fmax.
  - Both sit above realized nest output. That is expected for a low-density maximum, but nothing anchors the gap.
  - Published per-pair values (Hooge) are lower than our NestWatch-based values. Those birds were on an island, and the attempt count is uncertain.
- **Early Plains.** Both models' Sa for 1902-50 (.32 / .38) lies well below anything measured. The nearest measurement is banding on
  the occupied Plains in 1960-93 (.54). This sits in a different era and on different cells, so it is suggestive only [L].
- **Considerations P6** applies: a higher Sa trades against Sj x Fmax and against disease. The adult-survival evidence locates the
  growth level but does not explain why the fits differ.
