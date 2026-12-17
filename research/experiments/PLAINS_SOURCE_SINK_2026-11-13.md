# Great Plains source-sink diagnostics: manuscript model vs movement fits (2026-11-13)

Question: does the current learned-kernel fit (adult journey cost, nu learned) erase the Plains' role as a historic sink and
modern partial sink that the manuscript model shows?

Answer: no, but it changes what kind of sink the Plains is. The historic Plains stays a net importer (cut off from
immigration in 1903 it falls to 0.66 of fitted by 1950; the manuscript model gives 0.43) and the modern Plains stays a partial
sink (42% of breeders have C < 1; with immigration cut it settles at 0.91 of fitted against 0.79). What goes is the habitat
sink. Plains potential growth rises above 1 (2010-25 median 1.22 against 0.99), true habitat-sink breeders fall from 11% to
4% (1966-93: 30% to 14%), and the shortfall comes from a halved carrying capacity. Births lost to crowding nearly double, and
a fifth of 1966-93 Plains breeders sit in pseudo-sinks (potential growth >= 1, C < 1, held above K by immigration). The rise
in potential growth is not explained by transit mortality, which falls in the movement fits.

Fits: manuscript model (FINAL3_J200_mode, route-variance code, overlay OV_FINAL3); movement leader with fixed kernels
(MV/fits/JcAc_away_c2, code_mv); current fit with learned kernels, adult journey cost and nu learned
(MV/fits/FIX_A_adj_nuB_c2, code_mv). Plains = CEC Level I 9, Eastern forests = CEC 8. Sedentary-only stratification does
not apply: the population model has no residency classes.

## Method and validation

- The pipeline is unchanged except where noted below. Each fit's best_params is spliced into the template map checkpoint, the
  frozen forward is replayed with origin attribution (Runge breeder contribution C) and the isolation counterfactuals are
  run. Copies live in `scratchpad/plains/`: `contribution_budget_mv.py` starts from the quasi-extinction budget copy
  (`levers/contribution_budget_qe.py`, since both movement fits carry the quasi-extinction cutoff), and `rca_plains3.py`
  starts from `levers/rca_cec.py`. Changes for code_mv:
  (i) `juvenile_departure_mult`, `allee_gamma_dep` and `allee_relative_dep` are passed to the dispersal primitive (constant
  departure forms, learned c);
  (ii) adult journey survival is passed as the forward passes it, `adult_journey = (pieces_fft, Qa grid, base Sa grid)`;
  (iii) the adult self-return diagonal is Qa-weighted when the journey cost is on;
  (iv) region_kernels and growth_kernel are listed as unsupported, so a run that has them stops with an error;
  (v) `load_data` targets the default device, which is the GPU.
  Learned kernels and the learned nu reach the replay through the captured forward arguments.
- Every replay matches its fit's own forward to within 1e-14 (adult and juvenile parity, BIDE closure, origin-destination
  sums). The manuscript model reproduces the stored FINAL3 Plains values exactly: C 1.0206 / 0.9999 / 0.9955, habitat-sink
  shares 30.4 / 18.7 / 11.1%, isolation 0.781. The 1902-50 Plains median potential growth reproduces each fit's readout:
  0.7139 / 0.8993 / 0.8748.
- Run on the local RTX 3090, cores 0-3. Outputs are in `E:\Datasets\houfin\grid54\sandbox\PLAINS_SS\<fit>\` (levsum.txt,
  contribution_audit/READY.json, annual_budget.npz, transit.npz).

## Main table (Plains; Eastern forests in the second table)

Era columns: 1902-50 | 1966-93 | 1994-2009 | 2010-25. Columns 1-3 are the manuscript model / fixed-kernel movement leader /
current fit.

| Plains measure | manuscript | movement leader | current fit |
|---|---|---|---|
| potential growth Sa+Sj*Fmax, median | .71 / .88 / .93 / .99 | .90 / 1.07 / 1.16 / 1.23 | .87 / 1.05 / 1.14 / 1.22 |
| low-density C, median | .71 / .88 / .93 / .99 | .90 / 1.06 / 1.15 / 1.22 | .87 / 1.04 / 1.13 / 1.20 |
| realised C, breeder-weighted median | .99 / 1.05 / 1.02 / 1.02 | 1.00 / 1.01 / 1.02 / 1.01 | 1.00 / 1.01 / 1.02 / 1.02 |
| breeders with C < 1 | 53 / 31 / 38 / 38% | 50 / 35 / 41 / 42% | 50 / 39 / 42 / 42% |
| breeders in habitat sinks (true sink) | 47 / 30 / 19 / 11% | 17 / 11 / 5 / 3% | 18 / 14 / 6 / 4% |
| pseudo-sink (growth >= 1, C < 1, N > K) | 0 / 0 / 0 / 0% | 24 / 19 / 10 / 3% | 25 / 20 / 11 / 3% |
| partial sink below K (growth >= 1, C < 1, N <= K) | 6 / 1 / 19 / 27% | 9 / 6 / 26 / 35% | 7 / 6 / 26 / 35% |
| isolated/fitted at era end (cut at era start) | .43 / .49 / .70 / .78 | .70 / .58 / .86 / .88 | .66 / .54 / .84 / .87 |
| isolated equilibrium / fitted (era-end rates held 300 y) | - / 1.34 / - / .79 | - / 1.97 / - / .92 | - / 1.96 / - / .91 |
| transit deaths, share of birds per year | .09 / .14 / .18 / .16 | .08 / .09 / .10 / .10 | .10 / .11 / .12 / .12 |
| median K, occupied cells (model units; x37.2 = birds/km2) | .14 / .12 / .10 / .12 | .048 / .061 / .068 / .078 | .047 / .059 / .066 / .077 |
| breeders / K, median occupied | .11 / .17 / .30 / .29 | .64 / .42 / .39 / .35 | .60 / .40 / .38 / .35 |
| breeders in cell-years with N > K | 0 / 0 / 0.3 / 0% | 29 / 26 / 12 / 4% | 29 / 26 / 12 / 4% |

| Eastern forests | manuscript | movement leader | current fit |
|---|---|---|---|
| potential growth, median (1966-93 / 2010-25) | 1.33 / 1.37 | 1.49 / 1.52 | 1.47 / 1.51 |
| low-density C, median | 1.33 / 1.37 | 1.49 / 1.51 | 1.46 / 1.50 |
| realised C, weighted median; C < 1 | 1.20, 4% / 1.02, 37% | 1.18, 3% / 1.02, 36% | 1.19, 4% / 1.03, 35% |
| true / pseudo-sink breeders | 3 / 0% ; 3 / 1% | 1 / 0% ; 1 / 1% | 1 / 0% ; 2 / 1% |
| isolated equilibrium / fitted | 1.60 / .98 | 1.80 / .99 | 1.82 / .99 |
| transit deaths share | .23 / .17 | .13 / .13 | .15 / .15 |
| median K occupied; breeders/K | .54, .09 / .31, .27 | .50, .10 / .29, .30 | .51, .10 / .30, .29 |

Before 1950 the Eastern forests hold only a handful of occupied cells, near the release; those cells are not interpreted.

## Where the higher potential growth goes (per breeder per year, occupied Plains cells, 2010-25)

| | manuscript | movement leader | current fit |
|---|---|---|---|
| potential births (Fmax x breeders) | 4.70 | 5.06 | 5.02 |
| births lost to crowding (K brake) | 1.23 | 2.17 | 2.15 |
| births lost to Allee | .01 | .01 | .01 |
| baseline (low-density) deaths | 2.60 | 2.32 | 2.22 |
| disease deaths | .16 | .16 | .16 |
| transit deaths | .70 | .39 | .46 |
| net emigration (before transit loss) | -.07 | -.02 | -.02 |
| realised births | 3.47 | 2.88 | 2.86 |

The pattern is the same in 1966-93: crowding losses .62 against 1.61-1.63, transit deaths .68 against .34-.42, baseline
deaths 3.19 against 2.57-2.65. Established: the higher potential growth is absorbed by crowding against a K about 0.6x the
manuscript model's (median occupied Plains K 0.12 down to 0.06-0.08), and baseline and transit deaths both fall. Transit
mortality does not take up the extra growth; the hypothesis that mortality moved from local to in-transit is refuted for the
Plains. The adult survival density brake is off in all three fits.

## K guards

- Capacity floor: 0.01155 model units (20 x the Allee n50), which is 0.43 birds/km2, or about 0.37-0.39 x the median
  realised Plains breeder density in 2010-25 in every fit. K lies within 10% of the floor in 0% of occupied Plains cells
  under the manuscript model and 0.5-0.7% under the movement fits (0.05-0.07% of breeders), and in 0% of Eastern-forest
  cells. The floor does not bind.
- Capacity level prior (alpha_k, target 2.582 median route counts): z = +1.18 / +0.92 / +0.92, costing 0.70 / 0.43 / 0.42
  nats. Weak, and it does not resist the lower K.
- Reproduction-capacity correlation (target .85, logit scale .15): fitted .785 / .788 / .789, z = -2.9 / -2.8 / -2.8, costing
  4.3 / 4.0 / 3.8 nats. Moderately strained and nearly the same in all fits.
- Sa-K coupling priors (one-sided, floor .9, Fisher-z sd .1): the habitat-map correlation is .93 / .90 / .91 at zero cost.
  The coefficient cosine is .57 / .59 / .61 and costs 33.8 / 31.5 / 28.8 nats, the largest prior strain on K in every fit,
  slightly lower in the movement fits. Likely: what lets K fall in the movement fits is a weak level prior plus crowding that
  trades off against Fmax, not a released coupling. The coupling priors are the same in all three configs.

## Caveats

- Transit deaths are not like for like across structures. Juvenile journey survival Q replaces the mover's whole winter
  survival in all fits, so juvenile "transit deaths" include winter mortality. The adult journey factor Qa, current fit only,
  likewise replaces the adult mover's annual survival. The manuscript model's adult movers die at their destination at the
  local Sa and count as baseline deaths.
- Low-density C switches off disease, the adult survival density brake (off in all fits anyway), quasi-extinction, Allee
  mate-finding and Beverton-Holt crowding. It keeps departure at its low-density value (Veit about 0; constant forms c times
  the native scale), the kernels, Q and Qa. For the manuscript model it equals potential growth to 4 decimals; in the
  movement fits it is 0.005-0.015 lower.
- The equilibria hold the era's last-year rates, with process-noise innovations off in the extension, and run 300 years.
  The 2010-25 values settled to below 1e-6 over the last 50 years. The 1966-93 values exceed 1 because 1993 habitat is better
  than the era average and the Plains was not yet full; they settled to 0.00002 (manuscript) and 0.03-0.04 (movement fits)
  over the last 50 years.
- Pseudo-sink and N > K use start-of-year breeders against K (the breeder capacity), era means per cell. "Partial sink below
  K" is the remaining C < 1 class: emigration exceeds the surplus without crowding above K.
- 1902-50 Plains measures cover only occupied (western) cells.
