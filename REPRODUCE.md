# Reproducing "Causal Expectations in AI Statistical Judgments"

This file maps every table and figure in the manuscript to the script and data file that produce it. The full pipeline order is in [README.md](README.md#pipeline).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

No credentials are needed to reproduce the analysis from the files in `data/`. Re-running the AI experiments needs a `GEMINI_API_KEY` for Gemini; the Claude trials were collected through Claude Code sub-agents and cannot be re-run by script (see "What cannot be reproduced exactly").

## Where each result comes from

| Manuscript item | Script | Output read by the manuscript |
|---|---|---|
| Per-CoC observed correlations, observed mean 0.058 (40 CoCs) | `compute_fire_influence.py` | `data/ground_truth_fire_influence.json` |
| Table 1, acres rows | `compute_fire_influence.py` | `data/ground_truth_fire_influence.json` (`statewide`) |
| Table 1, structures rows | `compute_structures_damage_influence.py` | `data/ground_truth_structures_influence.json` |
| Table 2 | `compute_panel_fe.py` | `data/panel_fe_influence.json` |
| Year-by-year r, 2009 / Los Angeles | `compute_yearly_fire_influence.py` | `data/yearly_fire_influence.json` |
| Cochran's Q, I², split-half (Table 4 conditions), census/insurance checks | `analyze_error_heterogeneity.py` | `data/error_heterogeneity.json` |
| Table 3 (September rows) | `compare_ai_conditions.py` | `data/ai_condition_comparison.json` |
| Table 3 (Gemini Nov. 5 rows), Table 6 Gemini columns | `analyze_gemini_matched.py` | `data/gemini_matched_test.json` (`main_nov6_10_trials`) |
| Table 4, group gaps and sign-flip p-values | `verify_ai_statistics.py` (also `index.html`, client-side) | printed |
| Table 5 | `analyze_input_feature_control.py` | `data/input_feature_control.json` |
| Table 6 Claude columns | `analyze_anonymization.py` | `data/anonymization_test.json` |
| Per-CoC 95% CIs, estimates inside CIs, group-gap sensitivity to noise in the observed r | `analyze_truth_uncertainty.py` | `data/truth_uncertainty.json` |
| Table 6 text: direct test of the name effect on partial ρ (Claude +0.33, p = 0.007; Gemini +0.42, p = 0.068) | `analyze_name_effect.py` | `data/name_effect_test.json` |
| Methods: 2025-acreage sensitivity (features 2000-2024; drop CA-614/CA-607) | `analyze_2025_sensitivity.py` | `data/acreage_2025_sensitivity.json` |
| Methods/Results: PIT robustness (carried-forward counts, sheltered-only, detrended, first differences) | `analyze_pit_robustness.py` | `data/pit_robustness.json` |
| Nov 15 order test (names vs region order) | `collect_order_test_trials.py`, `analyze_order_test.py` | `data/ai_estimates_claude_{named,anonfixed,anon}_nov15.json`, `data/order_test.json` |
| Figures 1-4 | `make_manuscript_figures.py` | `manuscript_figures/fig1-4*.png` |

`verify_ai_statistics.py` recomputes the AI statistics (means, signed gaps, rank agreement, ρ with structures, group gaps, sign-flip p-values, split-half reliability, Butte ranks, paired changes) directly from the raw trial files without importing any other project script. It was used to check every AI number in the manuscript on 2026-11-06.

## Raw model outputs

Every file below stores the exact prompt (`prompt`), the model string (`model`), the run date, and every trial's per-CoC answers (`trials`).

| Condition in the manuscript | File | Recorded model | Date |
|---|---|---|---|
| Claude, original (Sept. 23) | `data/ai_fire_influence_estimates.json` | claude-sonnet-5 | 2026-09-23 (prompt text not stored in this file) |
| Claude, + PIT description | `data/ai_estimates_claude_pit_informed.json` | claude-sonnet-5 | 2026-09-23 |
| Claude, original (Sept. 30) | `data/ai_estimates_claude_baseline_rerun.json` | Claude Code `sonnet` alias | 2026-09-30 |
| Claude, neutral (Sept. 30) | `data/ai_estimates_claude_neutral.json` | Claude Code `sonnet` alias | 2026-09-30 |
| Claude, named (Nov. 5) | `data/ai_estimates_claude_named_nov5.json` | Claude Code `sonnet` alias (sub-agent transcripts record claude-sonnet-5-5) | 2026-11-05 |
| Claude, anonymous (Nov. 5) | `data/ai_estimates_claude_anon_nov5.json` | Claude Code `sonnet` alias (sub-agent transcripts record claude-sonnet-5-5) | 2026-11-05 |
| Gemini, original / + PIT / neutral (Sept.) | `data/ai_estimates_gemini_{baseline,pit_informed,neutral}.json` | gemini-3.5-flash-lite | 2026-09-23 to 09-30 |
| Gemini, Nov. 5 original / neutral / anonymous (10 trials) | `data/ai_estimates_gemini_{baseline,neutral,anon_neutral}_nov6.json` | gemini-3.5-flash-lite | 2026-11-05 |
| Gemini, Nov. 5 six-trial replication | `data/ai_estimates_gemini_{baseline,neutral,anon_neutral}_nov.json` | gemini-3.5-flash-lite | 2026-11-05 |

Gemini prompts are built by `ai_estimate_gemini.py` (`build_prompt`). Anonymous codes: `anon_codes()` in the same file (R01-R44 shuffled with `random.Random(20261105)`, assigned to CoCs in CoC-number order; regions are listed in code order).

## What cannot be reproduced exactly

- The exact Claude model version behind the `sonnet` alias on 2026-09-30 and 2026-11-05 was not recorded.
- No sampling parameters (temperature, top-p) were set for either model; the defaults in effect were not recorded.
- Gemini requests whose output was malformed or missing a CoC were re-sent (up to three attempts per trial); the number of re-sent requests was not logged.
- Claude Code sub-agent transcripts are not in the repository.
- The prompt text for the September 23 original-prompt Claude batch is not stored with its outputs.
- Original HUD (`.xlsb`/`.xlsx`), ACS, and California Department of Insurance downloads are not redistributed (`data/_raw/` is gitignored); `we.py` and `build_coc_covariates.py` re-download them. Source files can change after download.
