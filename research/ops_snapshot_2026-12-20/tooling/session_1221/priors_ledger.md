# Claim ledger: docs/PRIORS.md, docs/TEMPORAL.md, docs/DATA_SOURCES.md (uncommitted edits, worktree route-variance)

Line numbers are in the NEW files. Code paths: `src/...` = worktree `0f73b31`; `LF` = main-repo
`research/exp/invasion_sandbox/laplace_fit.py`; `meta` = `grid54/inputs_shape/J200_established1951_vlF_nativeMX/metadata.pkl`
(read in WSL); `trace` = `docs/model_spec/trace_sites_LA1.txt`; `ovl` = scratchpad `J200VWfl_ALL_local.json`;
`ovl_vl` = `J200VW_ALL_local.json`; `LA1/` = `grid54/sandbox/ROUTEMARG/LA1_ALLDATA_..._fromLC19/` (result.json, tacc_overlay.json, .log);
`S:` = main-repo `research/experiments/SANDBOX_INVASION_SHAPE_2026-11.md`.

| document | line | claim | verdict | evidence | correct statement (WRONG) / note |
|---|---|---|---|---|---|
| PRIORS | 29-30 | Candidate runs base + overlay `J200VW_ALL_local.json` | AMBIGUOUS | LA1/result.json `config` = TACC `ALL_J200VW_norout_dds_spin_natdepweak_kf4_pc3.json`; its local mirror `ovl_vl` differs only in `input_dir` and `capacity_floor_n50_multiple` (diff run). The `_vlF` overlay that the doc calls current is `J200VWfl_ALL_local.json` (TACC `ALL_J200VWfl`, S:10606-10609) | Name both: LA1 = `J200VW_ALL_local.json` (`_vl`); the `_vlF` candidate (L0F1, HMC slot A init) = `J200VWfl_ALL_local.json`. |
| PRIORS | 33-39 | Candidate summary (54 km, rank 64, J200 V&L, capacity_demography + one-sided Sa–K coupling, k_A 3 per-capita, n50_raw −3.7562, floor .0231039, disease on survival, Veit + native departure, 1951 release, 40-yr spin-up, Laplace route effects, all data) | CONFIRMED | ovl keys; trace; EXECUTED_CODE §3 | |
| PRIORS | 40-44 | `_vlF` restores land-share floor 1e-4; `_vl` differs at ~170 coastal cell-band pairs, max .31; LA1 numbers from `_vl` | CONFIRMED | `_vlF/KERNEL_DISCRETISATION.json` land_share_floor 1e-4; S:10584-10587 (J200 172 pairs / 164 cells, max .31) | |
| PRIORS | 43-44 | "The candidate is being refit on `_vlF`" | AMBIGUOUS | S:10606-10609: L0F1 (all-data `_vlF`) already landed, 201,573.1, same basin as LA1p; slot A repointed | Stale at time of verification: the `_vlF` refit L0F1 exists and is the HMC init. |
| PRIORS | 45-48 | Two pending user decisions (pseudo-zeros; FIELD54 v1 → v2) | CONFIRMED | S:10574-10575, 10580, 10593; DESK_PROVENANCE §d | |
| PRIORS | 56-58 | s = 20; C = sN = expected count of median observer×route at route effect 0 | CONFIRMED | `age_priors.py:2058-2061` (×pop_scalar), LF:640-655 (route effects N(0,1), mean 0, no route on pseudo-zeros); ovl pop_scalar 20 | |
| PRIORS | 60-63 | Likelihood invariant under (K, initpop, founders)→Λ·, γ→γ/Λ, s→s/Λ; K only via N/K; Allee via γN | CONFIRMED [L] | N/K in `age_forward.py:338,1171,1189`; γ = s·ln2/(n50+1e-6) `age_priors.py:1322,1506`; absences/CBC/specimens use sN (LF:404-407,713,754); k_h scales via `counts_to_relative` | Holds up to the fixed numeric floors (1e-6, 1e-12) and, as stated, not for K_min. |
| PRIORS | 65-69 | K_min internal, added with no gauge conversion | CONFIRMED | `age_fields.py:33,370` | |
| PRIORS | 74-76 | 54 km q95 17.3, gauge left at 20 | CONFIRMED | ovl `_grid54_comment` | |
| PRIORS | 83-86 | n50, capacity level, q50, k_h follow the RC rule | CONFIRMED | `age_priors.py:570-577` (target/s), `:1464` (q50/s), `:1126-1130` (k_h counts_to_relative), γ via n50 RC | |
| PRIORS | 95-100 | target 2.582 = 3.0×2.2537/2.6183; α_K ~ N(−1.98192, 1.0); K⁰ prior median exactly 2.582 at H_K = 0 | CONFIRMED | ovl; trace `alpha_k` loc −1.981923627 scale 1.0; softplus monotone | |
| PRIORS | 121-128 | K⁰ = softplus(α_K+H_K), K = K⁰+K_min; γ_K = 1; no trend; no disease on K | CONFIRMED | `age_fields.py:353-370` (disease_target survival → K_val = K_base); `age_priors.py:1283-1284`; trace `w_k_trend` [0,0,0] | |
| PRIORS | 169-170 | candidate scale 1.0; base 2.6183 / 0.8 | CONFIRMED | ovl; base config | |
| PRIORS | 180 | K_min = .0231039 internal = .462 RC | CONFIRMED | ovl `capacity_floor_internal` 0.02310390463595099 | |
| PRIORS | 182 | Seed uses K⁰ (no floor) | CONFIRMED | `age_priors.py:1776` (`Kbase_flat[0]`) | |
| PRIORS | 183 | LA1 min K⁰ ≈ 6e-11, min K .0231 | CONFIRMED | trace `K_base_flat` min 5.92e-11, `K_flat` min .0231039 | |
| PRIORS | 186-191 | K_min = 20 ñ50; floor = .0462078/2; n50 = .2×softplus(−2.1) | CONFIRMED | arithmetic: softplus(−2.1) = .115519; ×.2 = .0231039; softplus(−3.756179) = .0231039 | |
| PRIORS | 193-195 | `capacity_floor_n50_multiple` read by no code; 8 local / 20 TACC; objectives agree | CONFIRMED | grep src/ + invasion_sandbox (no hits); `ovl_vl` vs LA1/tacc_overlay.json diff: only input_dir and this key; EXECUTED_CODE §1 (2e-9) | |
| PRIORS | 197-199 | K_min = .71 [.35] birds/km², ~0.3 × median occupied K; .0462 = 1.42 [.71] | AMBIGUOUS | Arithmetic CONFIRMED (.0231039×41.7×.735 = .708). But the bridge (41.7, .735) and "median occupied K 2.4" were measured on LC3 (pin −2.1, floor .0462, σ≈1.20), S:10185-10189, not on LA1 | State that bridge and median K come from LC3. |
| PRIORS | 201-204 | Floor sensitivity .0462078 (40 ñ50), .0231039, .0115520 (10 ñ50) | CONFIRMED | arithmetic; run dirs LC26-28, LB1-3, LA4p, LA5 present in ROUTEMARG | |
| PRIORS | 210-216 | capacity_demography: β_a=β_f=β_j direction f; β_K = w_K(r_K f + √(1−r_K²) g) | CONFIRMED | `habitat_geometry.py:9-30`; `age_priors.py:772-809`; trace `manifold_loadings` [1,0,1,0,.787,.617,1,0] | |
| PRIORS | 222-223 | ξ_r ~ N(1.7346, .15); LA1 r_K .787 | CONFIRMED | trace `capacity_correlation_logit`, `capacity_demography_correlation` | |
| PRIORS | 224-225 | Var(β_ℓ) = w_ℓ² for every field | CONFIRMED | unit-norm loadings `habitat_geometry.py:12-14` | |
| PRIORS | 231-234 | rank2/exchangeable keys ignored by capacity_demography | CONFIRMED | `age_priors.py:772-809` reads only capacity_correlation_* / fixed_capacity_correlation; EXECUTED_CODE §4 | |
| PRIORS | 240-243 | "mean .9 and sd .1 on the atanh scale" | AMBIGUOUS | `age_priors.py:1674-1680`: d = (atanh χ − atanh .9)/.1 | The location is atanh(.9) = 1.472 on the atanh scale (i.e. .9 on the correlation scale); only the sd .1 is on the atanh scale. Formula on L243 is correct. |
| PRIORS | 245-248 | χ_coef .598 → −30.57; χ_map .939 → 0; χ_map = cosine of land maps (Z̄−⟨Z̄⟩)β | CONFIRMED | `age_priors.py:1684-1697`; `data_loading.py:479-485` (Z_ref = 1996–2025 mean); trace `coupling_coef_prior` −30.565, `coupling_map_prior` 0 | |
| PRIORS | 250-253 | No Jacobian; VWC sd .05 no consistent gain | CONFIRMED | `numpyro.factor` on derived quantities; SENSITIVITY_SET (S:10381-10433, quoted not re-measured) | |
| PRIORS | 254-255 | Four-free = exchangeable, pairs all; no four-free run at ×.2 | CONFIRMED | ROUTEMARG listing: free4 runs only at pin/×.5/×.33 (FR*, FRA*, LC7, LC14); none `*free4*n50x020` | Exact four-free overlay keys are not diffed anywhere (SENSITIVITY_SET says so). |
| PRIORS | 259-266 | readout {split, 1996–2025, rank 64, within_shared demographic}; H_ℓ = (Z̄−z_c)·β_ℓ + (Z_t−Z̄)·w_ℓ f | CONFIRMED | ovl; `age_fields.py:226-231,247-258`; `age_priors.py:950-962`; trace `w_scale_within` = `w_scale` | |
| PRIORS | 262 | "Both [level and deviation] are centred at z_c" | WRONG | `age_fields.py:250-251`: H = (Z_ref·β − z_c·β) + (z_t − Z_ref)·β_w | Only the level is centred at z_c; the deviation is centred at the cell's own Z̄(x). z_c = mean Z over distinct cell-years with a positive BBS count (`data_loading.py:21-41`). |
| PRIORS | 268-270 | a,f,j reduce to w_ℓ h; K level own direction, change via f | CONFIRMED | as above (bs_w = w_a f since β_a = w_a f) | |
| PRIORS | 271-272 | "Space-for-time holds exactly for Sa, F, Sj. For K it holds only in time." | AMBIGUOUS | K: spatial coefficient β_K, temporal coefficient w_K f | Clearer: space-for-time holds for Sa, F, Sj; it does not hold for K, whose temporal response uses the demographic direction f while its spatial level uses β_K. |
| PRIORS | 273-274 | No separate within amplitudes; within_ratio_*, within_corr, within_tied not read | CONFIRMED | `age_priors.py:950` branch taken first; trace | |
| PRIORS | 280-288 | amplitude prior; loc unchanged; candidate scale [1.0263,1.0263,1.0227,1.0263] vs base [.5628,1.0263,1.0227,.5628]; LA1 w (2.742,5.399,6.155,.222) | CONFIRMED | trace `w_scale_raw`, `w_scale`; base config :97-108 | |
| PRIORS | 290-296 | slopes fixed at 1; softplus(.4778) = .960 = .687×1.399 | CONFIRMED | `age_priors.py:1267-1284`; arithmetic | |
| PRIORS | 314-322 | Sj = Sa·expit(α_j+H_j), α_j ~ N(.405,.5); Q_k = expit(α_a+w_a h^d)·expit(α_j+w_j h^d) at arrival cell; adults no journey mortality | CONFIRMED | `age_fields.py:325-326,353-404`; Q applied after convolution `age_forward.py:229-232` + juvenile_dispersal_vectorized; adult path `age_forward.py:355-361` has no Q; trace `alpha_j` | |
| PRIORS | 341-358 | dispersal_random false; resolved switches list | CONFIRMED | ovl; EXECUTED_CODE §3 | |
| PRIORS | 364-373 | 𝒜(N) = 1 − (1+γN/3)^−4 on N′ before survival, multiplies F; γ = s ln2/(n50+1e-6) = 600.0; ñ50 .0011552 | CONFIRMED | `age_forward.py:1114-1117` (ALLEE_PER_CAPITA → exponent k+1), `:1171-1185`; `age_priors.py:361-363,1322,1506`; trace `allee_gamma` 600.00004 | |
| PRIORS | 374-375 | n50_raw_loc −3.4915 / scale .25 inert under the pin | CONFIRMED | trace `n50_raw` obs NOTCOORD, lp −0.0931 | |
| PRIORS | 377-379 | 𝒜 = ½ at C½ = .819 n50 (.01892 RC) | CONFIRMED | 3(2^{1/4}−1)/ln2 = .8189; ×.0231039 = .01892 | |
| PRIORS | 383-385 | Retention table .18/.32/.52/.80/.94/.993/.999/≈1 | CONFIRMED | recomputed from the formula at n50 = .0231039 | |
| PRIORS | 401-404 | Pins −2.1 → .1155 (.00578); E055 −2.797 → .059; ×.2 → .0231 (.00116) | CONFIRMED | softplus arithmetic | |
| PRIORS | 406-411 | Bridge: 1 mean-route count = .735 [.367] birds/km²; 1 internal = 41.7 mean-route counts | CONFIRMED (as records) | S:10185-10188 (LC3); `abs_calib.py:20-34` | Computed on LC3, not LA1. |
| PRIORS | 411 | 41.7 = "pop_scalar × Jensen factor e^{σ²/2} 2.06" | AMBIGUOUS | 20 × 2.06 = 41.2, not 41.7. `abs_calib.py:27`: q = median(expected_obs_before_observer / simulated_density)·e^{σ²/2}; the median ratio also carries N_{t−1}/N_t (and ρ_fl J) ≈ 1.012 | q = 20 × median ratio (≈1.012) × e^{σ²/2} (2.06, LC3 σ). |
| PRIORS | 412 | 1 median-route count ≈ 1.53 [.77] birds/km² | CONFIRMED | 41.7 × .735 / 20 = 1.532; ×.367/20 = .765 | |
| PRIORS | 413-416 | V&L r/2 is where their mate-finding factor is ½ (not re-checked) | CONFIRMED [L] | The code's own V&L reproduction form: P = B²/(r + 2B), mated share 2P/B = ½ at B = r/2 (`age_forward.py:1196-1203`) | Paper not re-read. |
| PRIORS | 418-423 | Bridge table (n50 and half-point in birds/km², relation to V&L) | CONFIRMED | recomputed (×1.5325 and ×.819) | |
| PRIORS | 424 | Median occupied K 2.4 [1.2] | AMBIGUOUS | S:10189 (LC3 fit) | Value is LC3's, not LA1's. |
| PRIORS | 431-432 | floor .71 [.35]; .0462 = 1.42 [.71] | CONFIRMED | arithmetic | |
| PRIORS | 442-451 | S_a^min = clip(1−S_jF,.05,1); c_s, S_a^K, c formulas; θ ~ Beta(1,1), LA1 1.19e-4 | CONFIRMED | `age_priors.py:697-708,1797-1803`; trace `dd_survival_share` | |
| PRIORS | 452-455 | F^eff = F/(1+cu²)𝒜(N′); S̃_a = S_a(1−m)/(1+c_s u²); J_t = A_t F^eff | CONFIRMED | `age_forward.py:744-751` (disease first), `:1171-1190`, `:1213-1216`; `density_regulation.py:9-16` | |
| PRIORS | 456-457 | Age-structure prior 100 × mean log Beta(1.01,1.01) on ω_K, same constants | CONFIRMED | `age_priors.py:619-629,1809-1819` | |
| PRIORS | 466-469 | Adult kernel area density exp(−(d/b_A)^.859), b_A from 2-D mean 100 km | CONFIRMED | `build_kernels.py:66-102`; `dispersal_spec.py:22-29` | |
| PRIORS | 471-479 | J200 V&L form, a .468, b 24.937; 1/d regularised below 54/62 km; 4×3 bands; own-cell .210, P(>155) .368, P(>483) .109 (63/26/11%), grid mean 202.7; 31 subsamples | CONFIRMED | `_vlF/KERNEL_DISCRETISATION.json`; `build_vl.py:95-112` (rmin = cell/(2S)); DESK_PROVENANCE §b rows 49-50 (repro.out [E]); ovl kernel_discretization | Mass figures are from the `_vl` build log, same kernel. |
| PRIORS | 480-483 | Q_k from land-conditioned Z^d (20 steps); linear FFT, zero pad, edge corrections, smooth floor, complex64 | CONFIRMED | ovl path_integration_steps 20, numerics; EXECUTED_CODE §3 | |
| PRIORS | 485-489 | metadata `dispersal_spec` records mdd 200 / shape .468 / realised MDD 202.22; guard passes | AMBIGUOUS | meta `dispersal_spec` = {mdd 200, shape .468, splits,...}; 202.22 is in meta `path_feature_meta.realized_discrete_mdd_km`, not in `dispersal_spec` | Content correct; the 202.22 sits in `path_feature_meta`. |
| PRIORS | 491-495 | J330/J110 b 41.056/13.715; J60A30 lower bound | CONFIRMED | SENSITIVITY_SET; DESK_PROVENANCE row 49 | |
| PRIORS | 501-511 | Veit p = clip(u⁰ − softplus(10(u⁰−1))/10, 1e-6, 1)·(1−ν w_nat), both ages; ν ~ Beta(1.5,1.5) = .989; logit sites inert at 2.0/4.0 | CONFIRMED | `age_forward.py:333-345`; `age_priors.py:1844-1849`; trace `native_departure_r`, `dispersal_logit_*` NOTCOORD; LF:269 | |
| PRIORS | 512-513 | Overlay `_final` says Beta(17,3); Beta(1.5,1.5) runs | CONFIRMED | ovl `_final`; trace Beta(1.5,1.5) | |
| PRIORS | 519-527 | One release 1951 (t 49) at (27,89); R = .6852/20 = .03426; no exemption; 4 candidate cells, first used | CONFIRMED | meta inv_timestep 49, inv_locations [[27,89],[27,88],[26,89],[28,88]]; `age_priors.py:1465-1485`; trace `inv_pop_relative` .03426; ovl release_allee_exemption_years 0 | |
| PRIORS | 528-539 | q50 0.6852 (54 km) vs base 0.7083 (27 km, n 3791); inert pulse keys | CONFIRMED | ovl; base config; `age_priors.py:1465-1485` | |
| PRIORS | 549-557 | m = Δ·hill(N′); Δ formula; acts on S̃_a, S_j and arrivers; not on fecundity | CONFIRMED | `age_fields.py:100-120`; `disease_onset.py:54-77`; `age_forward.py:744-751`; `age_priors.py:1716-1720` | |
| PRIORS | 560-568 | m_max .8; t ≥ 91; o* = o+δ₀+B·ω_lag; o_dec = (o−91)/10; 24-function land-centred basis shared by severity and lag; compact 3-yr gate; disease_tau unused; Hill on N′ | CONFIRMED | meta disease_timestep 91; meta `disease_onset_decades` = (onset−91)/10 exactly; meta `disease_sev_basis` == `disease_lag_basis` (24×4318, max diff 0, land mean ≤3e-8); trace `disease_tau` 1.0 | |
| PRIORS | 570 | 56 free disease parameters | CONFIRMED | trace: 1+1+1+24+1+24+1+1+1+1 | |
| PRIORS | 577-579 | `disease_severity_map` = m_max·expit(·)·hill(K⁰ in 2025), diagnostic | CONFIRMED | `age_priors.py:1781-1782` (`Kbase_flat[-1]`); ceiling .8 `age_priors.py:162` | |
| PRIORS | 589-598 | log k_hᶜ ~ N(log 8,.7), LA1 .0136 (.272 RC); n_h = .5+2.05·expit(N(−.04879,.8)); bound .85(4/.8−2) = 2.55; median 1.5; LA1 2.18 | CONFIRMED | `age_priors.py:1126-1166`; trace | |
| PRIORS | 607-615 | μ_sev ~ N(1.386,.5), median modifier .8, peak .64; LA1 −1.050, max Δ .431 | CONFIRMED | trace; `disease_mortality_amp` max .43094 | |
| PRIORS | 631-634 | b_late ~ N(−.15,.15), LA1 −.401 | CONFIRMED | trace | |
| PRIORS | 640-642, 677-678 | I₀ = 1 in core, margin_fraction (.5) at fringe, 0 elsewhere | WRONG (minor) | meta `initpop_latent`: 350 cells at 1, 935 at .5, 124 at other coarsened fractions (.125–.875), 6,095 zero; `native_hull_build.py:10-11` ("coarsened margins kept") | On the 54 km grid I₀ also takes coarsening fractions (.125–.875) in 124 cells. |
| PRIORS | 645-651 | b_nat = −softplus(raw), raw ~ N(0,.7); LA1 −.570 | CONFIRMED | `age_priors.py:1097-1102`; trace | |
| PRIORS | 657-668 | δ₀ ~ N(0,2); ω_lag sd 1.5/√24; ω_sev sd .5/√24; ζ prior median 38%; log τ_rec ~ N(log 12,.5); LA1 ζ .0146, τ_rec 19.2; delay inert | CONFIRMED | trace (.30619, .10206); `disease_onset.py:54-57` | |
| PRIORS | 674-681 | Seed = I₀·K⁰(1902); `_nativeMX` hull = union of ≤1970 western BBS hull and pre-1940 Mexican specimen hull; 299 margin cells at .5 | CONFIRMED | `age_priors.py:1776`; meta `native_hull_variant` (tag "bbs<=1970 + specimens<1940", newly_seeded 299, margin .5); `native_hull_build.py:1-15,81-86` | |
| PRIORS | 683-688 | 40-yr spin-up at 1902–06 means, no disease/release; total split 50/50; 1902 BBS uses N^sp | CONFIRMED | `age_priors.py:1970-1986` (tile of first 5 years, disease zeros, inv_t = S+1000); `age_forward.py:544-545`; `age_priors.py:2058-2059` | |
| PRIORS | 718-724 | μ_i = max(s[N_{t−1}+ρ_fl J_t],1e-6)·exp(η FY + σ e_r) | CONFIRMED | `age_priors.py:2056-2061,2079-2082`; LF:618-622 | |
| PRIORS | 725-732 | ρ_fl Beta(1,4) (3.7e-4); η N(0,1); φ = φ₀ q^tier max(μ,1e-3)^κ; φ₀ Exp(1), q Beta(2,2) (236 tier-1 rows), κ HalfNormal(.5) | CONFIRMED | trace; `age_priors.py:2098-2113`; LF:618-622,670-671; meta obs_quality tier1 236 (2008–18) | |
| PRIORS | 733-740 | e_r N(0,1) over 19,127 routes, Laplace 30 clipped Newton steps from 0; σ free HalfNormal(1), LA1 1.196; sigma_u/sigma_mode inert; ZeroSumNormal held at 0; no zero-sum | CONFIRMED | LF:616,638-659,264; meta 19,127 routes; LA1/result.json sigma 1.19578 | |
| PRIORS | 741-742 | All 191,895 rows weight 1, no holdout | CONFIRMED | LA1 log `rows` n = train = 191,895; obs scale 1 (trace) | |
| PRIORS | 744-749 | 68,704 pseudo-zero rows at route effect 0 on top of absences; ~1–2 units; `--drop_pseudozeros` | CONFIRMED | LA1 log train_with_route 123,191; LF:640-655, 714-715 (`pass`); LF:122-124; S:10574 | |
| PRIORS | 753 | NestWatch 1,089 attempts in 330 cells, 1902–2020 | AMBIGUOUS | recomputed `nest_arrays` filter: 1,089 attempts, 330 cells, years 1968–2020 | 1902–2020 is the `year_range` filter; kept attempts span 1968–2020. |
| PRIORS | 755-768 | m_n = 2F^eff/n_br e^{Xδ_m}, n_br 2.5; covariates; 32-day cycle; NB2 on fledged−1; δ_m N(0,.1), δ_s N(0,.5), a_s N(3.5,1), λ_c N(2.3,1) | CONFIRMED | `age_priors.py:649-667,2015-2046`; ovl; trace | |
| PRIORS | 772-774 | "Every term has weight 1" | AMBIGUOUS | Term weights are 1 (bbs/cbc/bbl/nest/natal defaults), absences w = 1 (npz), but specimen rows carry 0/1 collector weights: 571 of 5,522 rows weight 0 (`specimens_cache_collectors.npz` w sum 4,951) | Say: all term weights 1; specimen rows have a 0/1 collector filter. |
| PRIORS | 776-780 | CBC: latent effort, BBL source, linear drift; 10,511 / 1,823; priors s N(0,5), p N(.6,.3), log φ N(0,1), drift N(0,1) | CONFIRMED | LF:345-424 (prior line 423); LA1 log | |
| PRIORS | 782-784 | BBL m-array with disease; 8,778 / 543; 3 regions × 4 eras, logit N(logit .005, 1.5) | CONFIRMED | LF:497-532; `bbl_adult_marray.npz` grp ∈ {0,1,2}; digitize [1980,1995,2006]; LA1 log | |
| PRIORS | 786-790 | Specimen counts 5,522 cell-decades, NB2; log s_e N(0,3); β_E Uniform(0,1) on the HMC target; log φ N(0,2); comment "Beta(2,2) + logit Jacobian" mismatches | CONFIRMED | LF:752-762: cost adds −log(β(1−β)) once on the logit coordinate → density uniform in β; run_hmc adds no Jacobian for extra blocks (LF:40-42) | |
| PRIORS | 792-794 | Absences 74,306 cell-years t ≤ 1965, cost −log NB2(0 | sN, .43724) | CONFIRMED | npz t max 63, w all 1; LF:711-714; `--presence_k` default .43724203 | |
| PRIORS | 796-798 | Native viability: one-sided on mean log λ^pot (S_a+S_jF, 1902) in Mexico / US native regions | CONFIRMED | LF:589-598; `native_viable_cells.npz` (88 / 257) | |
| PRIORS | 809-817 | Splits [0,155.36,482.74,1e9] not quantiles; J200 bands ~63/26/11%; inputs built under these literals | CONFIRMED | ovl; `_vlF/KERNEL_DISCRETISATION.json` splits_km | |
| PRIORS | 827-849 | rank2 not active | CONFIRMED | EXECUTED_CODE §5: `_exchangeable_w_env` not executed, rank2 branch untaken; ovl form | |
| PRIORS | 856-867 | exchangeable not in candidate; variant adds coupling_priors on 6 pairs, fixed_coupling null, coupling_logit_scale 1.0 | UNSUPPORTED (variant keys) | SENSITIVITY_SET states the four-free overlay was not diffed; no four-free overlay checked | "Not active" part CONFIRMED. |
| PRIORS | 871 | k_trend disabled, w_k_trend deterministic 0 | CONFIRMED | trace | |
| PRIORS | 886-897 | invasion_sites 9 base; 4 cells in candidate inputs; exemption 0 | CONFIRMED | base config; meta inv_locations; ovl | |
| PRIORS | 906-907 | median_fraction .1 ⇒ prior-median total pulse across 9 sites ≈ .58 counts/yr | WRONG (minor, historical) | base q50 = 0.7083: 9 × .1 × .7083 = .64; the .58 (= 9×.1×.64) used an older q50 | ≈ .64 route counts per year at the base q50 .7083. |
| PRIORS | 911-933 | Disease on K (base) not active in candidate | CONFIRMED | EXECUTED_CODE §5: `disease_k_fraction` not executed; `age_fields.py:367-368` | |
| PRIORS | 937-947 | Logistic departure / net-exporter not active | CONFIRMED | `age_forward.py:333-339` (veit overrides) | |
| PRIORS | 952-966 | Unclumped Allee not active; old retention numbers; base prior N(−2,1); overlay N(−3.4915,.25) inert | CONFIRMED | ALLEE_AGG_K = 3; recomputed 42/75/94/99.6% at n50 .127; base config; ovl | |
| PRIORS (notation) | 788 | specimen era rate written s_e | AMBIGUOUS | METHODS_DRAFT §13 renames it s^S_era because "e is the route effect" | Use s^S_era as in METHODS_DRAFT. |
| PRIORS (notation) | 552 / 756 / 759 | m (disease mortality) vs m_n (nest mean); s (gauge) vs s_n (daily nest survival) | AMBIGUOUS | METHODS_DRAFT uses the same pairs while §13 claims double meanings are removed | Distinguished only by subscript; consider renaming m_n / s_n. |
| PRIORS (notation) | 126 / 290 / 367 | γ = Allee rate and γ_a…γ_K = slopes | AMBIGUOUS | NOTATION V4 proposed dropping the slopes; PRIORS still names them | Minor. |
| PRIORS (notation) | 457 / 659-661 | ω_K (juvenile fraction at K) vs ω_sev, ω_lag (basis weights) | AMBIGUOUS | both docs | Minor reuse of ω. |
| TEMPORAL | 20 | invasion_year 1940 base, 1951 candidate | CONFIRMED | `config/data_config.json:25`; `config/overlays/grid54_data.json` timeline.invasion_year 1951 | |
| TEMPORAL | 71-72 | Release 1951, index 49, one cell (27,89) | CONFIRMED | meta inv_timestep 49, inv_locations[0] | |
| TEMPORAL | 73-77 | established1951 derived by `kernel_sens.py derive`, only inv_timestep 38→49 | CONFIRMED | `INPUT_CONTRACT.json` (changed_metadata_keys [inv_timestep], 38→49); `kernel_sens.py:38-55`; DESK_PROVENANCE row 6 | |
| TEMPORAL | 78-82 | grid54_data overlay 1951; base 1940; fresh base ingest would release 1940 | CONFIRMED | as above | |
| TEMPORAL | 89-94 | disease index 91; Δ ≡ 0 before it; no K depression; data_config `timeline._comment` stale | CONFIRMED | meta disease_timestep 91; `age_priors.py:1716-1720`; `age_fields.py:367-368`; `data_config.json:22` | |
| TEMPORAL | 96-98 | onset = map + δ₀ + regional slack, 3-yr smoothstep | CONFIRMED | `age_fields.py:123-134`; `disease_onset.py:63-77` | |
| TEMPORAL | 104-106 | t = 0…123 ↔ 1902…2025; 40-yr spin-up at 1902–06 means, no disease/release | CONFIRMED | meta years; `age_priors.py:1970-1986` | |
| TEMPORAL | 107-109 | Z EMA half-life 10.9 yr + field correction; distinct from τ = 2 state-stream EMA "(docs/DATA_SOURCES.md)" | WRONG (citation) | Half-life: DESK_PROVENANCE §b row 43 [E]. The τ = 2 yr EMA is described in TEMPORAL.md:59-60 itself; DATA_SOURCES.md never mentions it | Cite TEMPORAL.md "Climate" section (states.streams[].ema_tau), not DATA_SOURCES.md. |
| TEMPORAL | 110-112 | Z̄ = 1996–2025 mean; BBS year t uses N_{t−1} | CONFIRMED | `data_loading.py:479-485`; `age_priors.py:2058-2059` | |
| TEMPORAL | 114-119 | absences t ≤ 1965; CBC 1902–65; specimens 1880–1940 with 1880–1901 read against 1902; pseudo-zeros pending | CONFIRMED | absence npz t max 63; LF:349 (≤ 1965); `specimen_lik.py:36,73-74` | |
| DATA_SOURCES | 35-36 | paths relative to `${HOUFIN_PROCESSED}/grid54` = E:\Datasets\houfin\grid54 | CONFIRMED | ovl `_paths_comment`; files found there | |
| DATA_SOURCES | 40 | Z = FIELD54 field54prod_ema s64 (v1), chain DESK EMA 10.9 yr → field_d → dims 0–63; 124×4,318×64, rank 64 | CONFIRMED (provenance) | DESK_PROVENANCE §a rows 26-28, §b row 43 [E]; ovl latent_dim/rank 64 | Not re-executed here. |
| DATA_SOURCES | 41 | Z^d current `_vlF` (build_vl.py --land_share_floor 1e-4), superseded `_vl`; ~170 pairs, max .31; 124×4,318×12×64 | CONFIRMED | ovl input_dir; KERNEL_DISCRETISATION.json; S:10584-10587; Z_disp file 1,644,847,104 B = 124·4318·12·64·4 | `build_vl.py` is untracked in the main repo (`git status` `??`). |
| DATA_SOURCES | 42 | "BBS US/Canada + Mexico … 191,895 rows" | WRONG | meta: 191,895 rows include the 68,704 route-less pseudo-zero rows of the next table row; surveyed rows = 123,191 (LA1 log train_with_route) | 123,191 survey rows (US/Canada 1966–2025 + 236 Mexico 2008–18); 191,895 including pseudo-zeros. 19,127 routes, 236 tier-1, 228 dropped are CONFIRMED (meta, `native_hull_variant`). |
| DATA_SOURCES | 43 | 68,704 pseudo-zeros = 1,808 cells × 38 yr | CONFIRMED | meta (pseudo cells 1,808; years 1902–1939) | |
| DATA_SOURCES | 44 | absences halo400_nativeMX, 74,306 | CONFIRMED | npz | |
| DATA_SOURCES | 45 | NestWatch 1,089 attempts, 330 cells, 1902–2020 | AMBIGUOUS | attempts span 1968–2020 | as PRIORS 753 |
| DATA_SOURCES | 46 | CBC file (TACC path), 10,511 / 1,823 | CONFIRMED | RESOLVED_CONFIG `cli`; LA1 log | |
| DATA_SOURCES | 47 | BBL pairs "fixes the CBC migrant-destination kernel" (East LN(log 265,.83), 218°, κ 6.24; others LN(log 337,.83)) | AMBIGUOUS | Values CONFIRMED (`cbc_obs.py:24-26`; LA1 log kappa_east 6.2424). But the LogNormal parameters, bearing and migrant shares are hard-coded in `cbc_obs.BBL`; at runtime the CSV only sets κ_east (LF:394-396) | Say the kernel was estimated offline from the pairs (p14_bbl_sw.py) and only κ is computed from the CSV at run time. |
| DATA_SOURCES | 48 | BBL 8,778 cohorts, 543 recoveries, to 2025 | CONFIRMED | npz; LA1 log | |
| DATA_SOURCES | 49 | specimens collector cache, 5,522 (582 positive), 1880–1940; filter rule [U] | CONFIRMED | npz; LA1 log | LA1 itself read the TACC copy `takeover_claude/inits/specimens_cache_collectors.npz` (identity with the local file not checked). |
| DATA_SOURCES | 50 | native viability 88 / 257 | CONFIRMED | npz | |
| DATA_SOURCES | 51 | disease arrival map 54 km tif | CONFIRMED | file present; meta disease_onset 92.7–105.0 (≈1994.7–2007) | |
| DATA_SOURCES | 52 | I₀: +Mexican hull, 299 margin at .5; 1,409 seeded (350 core) | CONFIRMED | meta initpop_latent / native_hull_variant | Fractional coarsened values also present (see PRIORS 640). |
| DATA_SOURCES | 54-57 | v2 states pending, 219 cells | CONFIRMED | DESK_PROVENANCE §d | |
| DATA_SOURCES | 59-63 | Reproducibility notes "(DESK_PROVENANCE §c)" | AMBIGUOUS | coord_code note is §c; the dispersal_spec and stale path_features notes are §d items 5 and 1 | Cite §c–§d. Content CONFIRMED. |
| DATA_SOURCES | 67-71 | base 27 km; grid54_data sets 54000 → 67×112, 4,318 land, ESRI:102003 | CONFIRMED | `grid54_data.json`; `data_config.json:31,34`; meta Ny 67, Nx 112, N_land 4,318 | |
| DATA_SOURCES | 72-73 | "see 'Data entering the current model' below" | WRONG (cross-ref) | that section is at line 32, above | "above". |

## Counts (this ledger)

CONFIRMED 102 · WRONG 6 · AMBIGUOUS 17 · UNSUPPORTED 1 (rows counted as listed; rows with a CONFIRMED main claim and a side note are counted CONFIRMED).

## Suspected code issues seen while checking (not doc errors)

1. `laplace_fit.py:760` specimen effort exponent: the cost adds −log(β(1−β)) once, so the HMC target is Uniform(0,1) on β_E, while the comment (and `specimen_lik.py:19`) intends Beta(2,2) + logit Jacobian (which needs the factor twice). If Beta(2,2) was intended, the prior is missing one factor.
2. `laplace_fit.py:714-715` the absence block's "pseudo-zeros are replaced" branch is `pass`, so 1902–39 pseudo-zero rows and range absences both score pre-1940 absence (known; pending user decision).
3. `abs_calib.py:24-27` divides the breeding-convention expected count (s[N_{t−1}+ρJ_t]) by N_t, so the bridge factor carries a ~1% N_{t−1}/N_t term; and the bridge used in PRIORS was computed on LC3, not LA1.
