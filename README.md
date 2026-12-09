# Do Wildfires Show Up in California's Homeless Counts?

A data project comparing HUD homeless counts for California's 44 Continuums of Care (CoCs) with CAL FIRE wildfire records, 2007–2024, and testing how well AI models estimate the relationship without seeing the counts.

**Live dashboard:** https://research.danielguo.xyz/

## Key findings

- Fire exposure shows no detectable pooled association with Point-in-Time homeless counts across California's 44 CoCs (acres burned r = 0.027; structures destroyed r = 0.003).
- The one fixed-effects estimate that reaches significance depends entirely on Butte County, and its timing pairs the Camp Fire with a count taken before it, so it is not a Camp Fire effect.
- A neutral prompt lowers the AI's estimates but does not make them follow the data. Without the original prompt's list of housing-loss mechanisms and its "not a hedge toward zero" instruction, Claude's estimate fell in all 40 compared CoCs, but its average (0.14) stayed more than twice the observed average (0.06). The excess sits where fires destroyed the most homes: +0.22 in the 10 CoCs with 1,000 or more structures destroyed (exact permutation p = 0.012), against −0.06 in the 15 with fewer than 100. Gemini matched the observed average under the neutral prompt, yet its estimates still rose with destruction.
- Under the original prompt, Claude averaged 0.28 in the first batch (0.20 when re-run in the same batch as the neutral prompt) and overstated the observed correlation by 0.22 (+0.14 in the same-batch re-run). Under the neutral prompt, both models' estimates still track structures destroyed (Spearman ρ = 0.77 for Claude, 0.78 for Gemini), while the observed correlation does not (ρ = −0.13). I interpret this as consistent with causal bias: a plausible story about destroyed homes shapes the estimate, and neutral wording lowers its size without removing it.
- The acreage histories the models were shown explain 55–67% of the rank variation in the estimates, but structures destroyed still adds explanatory power (partial ρ 0.50 to 0.64). Its independent association with the gap between estimate and observed r is weaker (neutral Claude p = 0.055; Gemini p = 0.13 to 0.25; exploratory, uncorrected). The data support a persistent pattern in the estimates more clearly than an independent effect of destruction on the error.
- Hiding the region names (same-day batches, November 5) did not lower either model's estimates, and they still rose with destruction (Claude ρ = 0.66 hidden vs 0.83 shown; Gemini 0.59 vs 0.76). What disappeared was the part of the destruction link that the acreage numbers could not explain (partial ρ: Claude 0.66 → 0.33, Gemini 0.49 → 0.07), and Butte County dropped from the top of both rankings. Most of the pattern comes from treating bigger fires as evidence of a stronger relationship; recognizing famous places adds the rest. The same Gemini batch gives a matched framing comparison: neutral wording lowered its mean from 0.08 to 0.05 with no change in the destruction ordering (ρ = 0.76 both).
- PIT counts miss many people displaced by fire, so this does not show that wildfire has no effect on housing loss.

## Research question

Can an AI model, given only a region's wildfire history, estimate the relationship between wildfire and the homeless count that HUD's data actually shows? If not, are its errors random or systematic, and where are they largest?

Homelessness is difficult to measure, and the datasets used to represent it are shaped by specific definitions, collection methods, and institutions. It seems intuitive that destroying homes through wildfire would increase homelessness. At the CoC level, though, fire exposure shows no detectable pooled association with Point-in-Time homeless counts (acres burned r = 0.027; structures destroyed r = 0.003). A two-way fixed-effects model finds small positive estimates, and the one that reaches significance depends entirely on Butte County (its same-year timing pairs the Camp Fire with a count taken before it, so it is not a Camp Fire effect). The 2021 count is excluded throughout, because HUD let CoCs skip the unsheltered count that year and 36 of California's 44 did. PIT counts miss many people displaced by fire, so this does not show that wildfire has no effect on housing loss. The project asks whether an AI model recognizes how weak the relationship is in this data or infers a stronger one from the intuitive story.

## What's in the dashboard

The page is laid out as a research report with numbered figures and tables:

- **Map**: a MapLibre GL JS choropleth of the 44 CoCs on a gray-scale CARTO basemap, shaded by the selected year and measure, with that year's fire perimeters. Clicking a region opens its history beside the map.
- **Statewide trends** (Figure 1): homeless count and acres burned, 2007–2024.
- **Fire and homeless counts** (Figures 2–3, Tables 1–2): the pooled scatter with a same-year or next-year toggle, year-by-year correlations with a Bonferroni correction and leave-one-out check, pooled correlations for acres burned and structures destroyed, and the fixed-effects estimates.
- **AI estimates** (Figures 4–7, Tables 3–4): each CoC's AI estimate against its observed correlation, error by stated confidence, a recency check, and the comparison across models and prompts. A sortable table lists every CoC.
- **The neutral prompt** (Figure 8, Table 5): each CoC's original and neutral-prompt estimates beside its observed correlation, sorted by structures destroyed, and the gap in each destruction group for every model and prompt, with exact permutation tests computed in the browser.
- **Where the AI is most wrong** (Figure 9, Tables 6–7): the AI's estimate and the observed correlation plotted against structures destroyed, a test of whether observed correlations differ across CoCs beyond sampling noise, and rank correlations with census and insurance measures.
- **Input control** (Table 8): rank regressions testing whether five features of the acreage histories the models saw account for the destruction pattern.
- **Named vs. anonymous regions** (Table 9): the same-day test of whether the destruction pattern comes from recognizing place names, for both models.
- **Butte County** (Figure 10): the Camp Fire against Butte County's count.
- **Data and methods**, limitations, data downloads, and a suggested citation.

## Data sources

- **Homelessness**: HUD Point-in-Time (PIT), Housing Inventory Count (HIC), and CoC boundary data, via HUD-eGIS Open Data and huduser.gov (fetched in `we.py`).
- **Wildfire**: CAL FIRE FRAP historical fire perimeters, ≥1,000 acres, 2000–present, via ArcGIS FeatureServer (fetched in `fetch_fires.py`).
- **Geographic boundaries**: U.S. Census TIGER/Line CA state outline (fetched in `fetch_ca_outline.py`), used to clip fire perimeters and CoC boundaries to the actual state border.
- **Demographics**: American Community Survey 2019–2023 five-year tract tables, from the Census Bureau's keyless summary files (fetched in `build_coc_covariates.py`).
- **Insurance**: California Department of Insurance new, renewed, and nonrenewed homeowners policies by ZIP code, 2015–2021 (fetched in `build_coc_covariates.py`).

Fire acreage is attributed to CoCs by a spatial join (`join_fires_to_coc.py`): each fire perimeter is intersected against all 44 CoC polygons and its acreage is split proportionally where a fire straddles more than one CoC. This is what makes the correlation "real" — fires *within a CoC's boundary* — rather than a statewide fire-total vs. statewide-homeless comparison.

## Methodology (AI vs. ground truth)

1. `compute_fire_influence.py` computes the ground-truth per-CoC Pearson r / Spearman ρ / linear fit between fire acreage and PIT homeless count, directly from the joined data.
2. `ai_estimate_influence.py` sends Claude each CoC's name and fire history (year → acres burned) *only* — no PIT counts — and asks it to independently estimate that CoC's Pearson r.
3. `compare_ai_vs_ground_truth.py` diffs the AI's estimate against the real value per CoC (signed error, absolute error, and a exaggerates / underestimates / sign-flip / roughly-matches classification) and computes the statewide bias summary the dashboard's "AI vs. ground truth" panel renders.

Follow-up runs (`ai_estimate_gemini.py`, `compare_ai_conditions.py`) repeat the test with a paragraph describing what the PIT count measures, and on a second model (Gemini). Adding the description lowered Claude's average estimate from 0.28 to 0.19 against an observed 0.06; Gemini 3.5 Flash-Lite estimated 0.13 and 0.06. A neutral prompt without the original's list of housing-loss mechanisms and its "not a hedge toward zero" instruction lowered Claude's estimate in every region (−0.06, compared with the original prompt re-run in the same batch) and removed 44% of its overstatement (+0.14 to +0.08); on Gemini the neutral prompt brought the average estimate to the observed value. Both models' estimates still rose with structures destroyed, and no model could rank regions by their observed relationship.

To test whether the remaining overstatement is concentrated where fires were most destructive, CoCs are grouped by structures destroyed in 2013–2024 (fewer than 100, 100–999, 1,000 or more) and compared with exact permutation tests: a sign-flip test that the mean gap in the 1,000+ group is above zero, and a two-group test that it is larger than in the <100 group. The dashboard computes these from `site/data/error_heterogeneity.json` and `site/data/ca_coc_covariates.json`. The groups were defined in an earlier analysis of the original-prompt results, so these tests were not pre-registered.

`analyze_input_feature_control.py` tests the most direct alternative explanation for the destruction pattern: the models were shown acreage lists, and CoCs with more destruction tend to have larger fires. It rebuilds five features of each list (total acres, largest single year, number of fire years, standard deviation, total fire count) and fits rank regressions of each condition's estimate and gap with and without structures destroyed, with partial rank correlations, leave-one-out R², a leave-Butte-out refit, and 20,000-permutation residual tests. It is exploratory and uncorrected for multiple comparisons.

`analyze_anonymization.py` and `analyze_gemini_matched.py` analyze the November 5 follow-up: Claude (10 named + 10 anonymous neutral trials, launched together) and Gemini (original, neutral, and anonymous neutral, 10 trials each, plus a 6-trial replication the same day). The anonymous prompt replaces each CoC name and number with a shuffled code (seed 20261105) and lists the regions in code order instead of CoC-number order; the instructions are unchanged, and the fire years and acreages stay, so it removes names, not every clue. The November 5 named runs use the same neutral prompt as September 30 but came out higher for Claude (mean 0.16 vs. 0.14), so anonymous runs are compared only with same-day named runs.

`analyze_error_heterogeneity.py` asks where the AI's error is largest. The observed per-CoC correlations do not vary beyond sampling noise (Cochran's Q), so the variation in error comes almost entirely from the AI side. The AI's estimate tracks structures destroyed (Spearman ρ = 0.80 for Claude) and rurality; after holding those fixed, no census or insurance measure predicts it. The AI overstates most in the CoCs with the most destructive fires.

This arm is optional. The Claude script needs `ANTHROPIC_API_KEY` and the Gemini script needs `GEMINI_API_KEY`; see the pipeline run order below.

## Running locally

```bash
python3 -m http.server 8000
# open http://localhost:8000/
```

Must be served over HTTP (not opened as a `file://` URL), since the page `fetch()`s its data files. Regenerating `site/data/` (already checked in) means running the pipeline below.

## Pipeline

Run in this order; each step reads the previous step's output in `data/`:

```bash
.venv/bin/python we.py                    # HUD: CoC boundaries + PIT/HIC/veteran CSVs -> data/
.venv/bin/python fetch_fires.py           # CAL FIRE FRAP: major fire perimeters -> data/ca_fire_perimeters.geojson
.venv/bin/python fetch_ca_outline.py      # Census TIGERweb: CA state border -> data/ca_state_outline.geojson (cached; skipped if already present)
.venv/bin/python clip_fires_to_ca.py      # clips fire perimeters to the CA outline (fires often spill across state lines)
.venv/bin/python simplify_boundaries.py   # simplifies + clips CoC boundaries to the CA outline -> data/ca_coc_boundaries.min.geojson
.venv/bin/python join_fires_to_coc.py     # spatial join: attributes fire acreage to CoC regions -> data/ca_fires_by_coc_year.csv
.venv/bin/python fetch_dins.py            # CAL FIRE DINS: structure-damage inspection points (2013+) -> data/ca_dins_structures.geojson
.venv/bin/python join_dins_to_coc.py      # spatial join: counts destroyed structures per CoC-year -> data/ca_structures_damage_by_coc_year.csv
.venv/bin/python compute_fire_influence.py       # ground-truth stats: per-CoC + statewide Pearson r/Spearman rho/linear fit -> data/ground_truth_fire_influence.json
.venv/bin/python compute_yearly_fire_influence.py # per-year (not pooled) cross-sectional Pearson r across all CoCs, + leave-one-out outlier check -> data/yearly_fire_influence.json
.venv/bin/python compute_structures_damage_influence.py # robustness check: same Pearson r/rho design, structures-destroyed (2013-2024) instead of acres-burned -> data/ground_truth_structures_influence.json
.venv/bin/python compute_panel_fe.py            # stricter check: two-way (CoC + year) fixed-effects regression, CoC-clustered SEs, acres + structures, lag0/lag1, log/level -> data/panel_fe_influence.json
.venv/bin/python ai_estimate_influence.py        # optional, needs ANTHROPIC_API_KEY: per-CoC LLM influence estimate from fire history alone (PIT data withheld) -> data/ai_fire_influence_estimates.json
.venv/bin/python compare_ai_vs_ground_truth.py   # optional, needs the previous two: diffs AI estimates against ground truth -> data/ai_vs_ground_truth.json
.venv/bin/python ai_estimate_gemini.py --condition all --model gemini-3.5-flash-lite  # optional, needs GEMINI_API_KEY; baseline, pit_informed, neutral -> data/ai_estimates_gemini_<condition>.json
.venv/bin/python compare_ai_conditions.py   # compares each model x prompt condition -> data/ai_condition_comparison.json
.venv/bin/python build_coc_covariates.py     # ACS tract demographics + CDI insurance nonrenewals + fire totals per CoC -> data/ca_coc_covariates.csv
.venv/bin/python analyze_error_heterogeneity.py  # where the AI-vs-observed gap is largest, and what predicts it -> data/error_heterogeneity.json
.venv/bin/python analyze_input_feature_control.py  # do five features of the acreage histories the models saw explain the destruction pattern? -> data/input_feature_control.json
.venv/bin/python ai_estimate_gemini.py --condition matched --model gemini-3.5-flash-lite --trials 10 --suffix _nov6  # optional: same-day Gemini original + neutral + anonymous batch (asks for the key if GEMINI_API_KEY is unset)
.venv/bin/python analyze_anonymization.py   # named vs anonymous regions, Claude -> data/anonymization_test.json
.venv/bin/python analyze_gemini_matched.py  # same-day Gemini batch -> data/gemini_matched_test.json
.venv/bin/python analyze_truth_uncertainty.py  # per-CoC Fisher-z CIs + sensitivity of gap results to noise in the observed r -> data/truth_uncertainty.json
.venv/bin/python analyze_name_effect.py  # direct test of named-minus-anonymous partial rho (CoC bootstrap + paired label-swap permutation), Claude + Gemini -> data/name_effect_test.json
.venv/bin/python analyze_2025_sensitivity.py  # input control with 2000-2024 features, and key stats without CA-614/CA-607 (large 2025 acreage share) -> data/acreage_2025_sensitivity.json
.venv/bin/python analyze_pit_robustness.py  # benchmark rebuilt 4 ways: drop carried-forward unsheltered CoC-years, sheltered-only, per-CoC detrended, first differences -> data/pit_robustness.json
.venv/bin/python collect_order_test_trials.py <subagents dir> <scratchpad dir> af0459d23f684d4cf  # Nov 15 order test: transcripts -> data/ai_estimates_claude_{named,anonfixed,anon}_nov15.json
.venv/bin/python analyze_order_test.py  # names vs region order (named / anon fixed order / anon shuffled) -> data/order_test.json
.venv/bin/python build_site_data.py       # converts CSVs to JSON and stages everything into site/data/
.venv/bin/python make_manuscript_figures.py  # optional, needs matplotlib: renders the manuscript's figures -> manuscript_figures/ (gitignored) and prints their statistics
```

## License

Code is released under the [MIT License](LICENSE). The underlying data from HUD, CAL FIRE, the U.S. Census Bureau, and the California Department of Insurance remains subject to those sources' terms.
