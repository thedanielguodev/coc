#!/usr/bin/env python3
"""
Stage the Dec 2026 clean rerun for the site: one file, site/data/v2_site.json,
that index.html reads for every AI figure and table.

Contents
  cocs          the 40 CoCs with a usable observed r: name, observed r, its
                Fisher-z 95% CI, years of data, structures destroyed 2013-2024
  est / sd      per model x arm, per-CoC mean estimate over ten trials and its
                trial-to-trial SD
  stats         per model x arm summary + contrasts, copied from v2_rerun.json
  recall        recall_test.json plus each model's rank agreement with the observed
                r once its recall-implied correlations are held constant
  contamination Claude's rho with structures destroyed under each collection setup
                (same model, earlier neutral prompt, all Dec 7 except the Nov 15 batch)
  robustness    benchmark rebuilt 4 ways (analyze_pit_robustness.py variants), with
                each model's neutral rank agreement and mean gap against it

Run after analyze_v2_rerun.py, analyze_recall.py and analyze_truth_uncertainty.py.
"""

import csv
import json
import pathlib
import statistics as st
from collections import defaultdict

import numpy as np

from analyze_name_effect import partial, spear
from analyze_pit_robustness import coc_points, load_acres, load_pit, r_of

DATA = pathlib.Path(__file__).parent / "data"
DEST = pathlib.Path(__file__).parent / "site" / "data" / "v2_site.json"
MODELS = {"claude": ("claude-sonnet-5-5", "ai_estimates_claude_{}_v2.json", "recall_claude-sonnet-5-5.json", "claude-sonnet-5-5"),
          "lite": ("gemini-flash-lite", "ai_estimates_gemini_{}_v2.json", "recall_gemini-3.5-flash-lite.json", "gemini-3.5-flash-lite"),
          "pro": ("gemini-pro", "ai_estimates_gemini_{}_v2pro.json", "recall_gemini-3.1-pro-preview.json", "gemini-3.1-pro-preview")}
ARMS = ["baseline", "neutral", "pit_informed", "anon_fixed", "anon_neutral"]
CONTAMINATION = [  # (label, file, loaded the project's notes?)
    ("Clean call, empty folder", "ai_estimates_claude_neutral_v1cli.json", False),
    ("Clean call, high effort", "ai_estimates_claude_neutral_v1cli_efforthigh.json", False),
    ("Clean call, sub-agent prompt lines", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault.json", False),
    ("+ Claude Code system prompt", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault_ccsystem.json", False),
    ("+ prompt delivered as a file to read", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault_ccsystem_viaread.json", False),
    ("Same call, run inside the project folder", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault_ccsystem_projctx.json", True),
    ("Sub-agent, December 7", "ai_estimates_claude_neutral_subagent_dec7.json", True),
    ("Sub-agent, November 15", "ai_estimates_claude_named_nov15.json", True),
]


def load(name):
    return json.loads((DATA / name).read_text())


def trial_matrix(fn, cocs):
    T = load(fn)["trials"]
    return np.array([[{r["coc_number"]: float(r["estimated_correlation"]) for r in t}[c] for c in cocs] for t in T])


def main():
    het = load("error_heterogeneity.json")["by_coc"]
    cocs = [r["coc_number"] for r in het]
    names = {r["coc_number"]: r["coc_name"] for r in het}
    observed = np.array([r["truth_lag0_drop2021"] for r in het])
    ci = {r["coc_number"]: r for r in load("truth_uncertainty.json")["by_coc"]}
    structs = {r["coc_number"]: float(r["structures_destroyed_total"])
               for r in csv.DictReader(open(DATA / "ca_coc_covariates.csv"))}
    s = np.array([structs[c] for c in cocs])
    out = {"n_cocs": len(cocs), "run_date": "2026-12-07",
           "observed_mean": round(float(observed.mean()), 4),
           "observed_rho_structures": round(spear(observed, s), 3),
           "cocs": [{"coc_number": c, "coc_name": names[c], "observed": round(float(o), 4),
                     "ci_lo": ci[c]["ci95"][0], "ci_hi": ci[c]["ci95"][1], "n": ci[c]["n"],
                     "structures": structs[c]} for c, o in zip(cocs, observed)],
           "model_ids": {k: v[3] for k, v in MODELS.items()},
           "est": {}, "sd": {}, "mean_sd": {}, "stats": {}, "contrasts": {}}

    v2 = load("v2_rerun.json")["models"]
    for key, (label, pat, _, _) in MODELS.items():
        out["est"][key], out["sd"][key], out["mean_sd"][key] = {}, {}, {}
        for arm in ARMS:
            M = trial_matrix(pat.format(arm), cocs)
            out["est"][key][arm] = [round(float(v), 4) for v in M.mean(0)]
            out["sd"][key][arm] = [round(float(v), 4) for v in M.std(0, ddof=1)]
            out["mean_sd"][key][arm] = round(float(M.std(0, ddof=1).mean()), 3)
        out["stats"][key] = v2[label]["arms"]
        out["contrasts"][key] = v2[label]["contrasts"]

    # Recall: implied correlations from remembered counts, and agreement with the
    # observed r once those are held constant.
    pit = defaultdict(dict)
    for r in csv.DictReader(open(DATA / "ca_coc_pit_by_year.csv")):
        if r["Overall Homeless"] != "" and int(r["year"]) != 2021:
            pit[r["coc_number"]][int(r["year"])] = float(r["Overall Homeless"])
    acres = {(r["coc_number"], int(r["year"])): float(r["acres_burned"])
             for r in csv.DictReader(open(DATA / "ca_fires_by_coc_year.csv"))}
    rt = load("recall_test.json")["models"]
    out["recall"] = {}
    for key, (_, pat, rfn, rid) in MODELS.items():
        rec = defaultdict(lambda: defaultdict(list))
        for t in load(rfn)["trials"]:
            for row in t:
                for y, v in row["counts"].items():
                    rec[row["coc_number"]][int(y)].append(float(v))
        implied = []
        for c in cocs:
            ys = sorted(pit[c])
            recalled = np.array([np.mean(rec[c][y]) for y in ys])
            fire = np.array([acres.get((c, y), 0.0) for y in ys])
            implied.append(float(np.corrcoef(recalled, fire)[0, 1]) if recalled.std() > 0 else 0.0)
        implied = np.array(implied)
        r = {k: v for k, v in rt[rid].items() if k != "own_estimates"}
        r["own"] = {}
        for arm in ("baseline", "neutral", "anon_fixed"):
            e = np.array(out["est"][key][arm])
            r["own"][arm] = {"rho_implied": round(spear(e, implied), 3),
                             "rho_observed": round(spear(e, observed), 3),
                             "rho_observed_given_implied": round(partial(e, observed, [implied]), 3)}
        out["recall"][key] = r

    out["contamination"] = []
    for label, fn, bad in CONTAMINATION:
        M = trial_matrix(fn, cocs)
        e = M.mean(0)
        rank = int((-e).argsort().tolist().index(cocs.index("CA-519")) + 1)
        out["contamination"].append({"label": label, "rho_structures": round(spear(e, s), 3),
                                     "mean": round(float(e.mean()), 3), "butte_rank": rank,
                                     "project_notes": bad})

    # Benchmark robustness, with the clean neutral estimates.
    pr = load("pit_robustness.json")
    pitfull, acres2 = load_pit(), load_acres()
    out["robustness"] = {"carried_forward_coc_years": pr["carried_forward_coc_years"], "variants": {}}
    hi = [c for c in cocs if structs[c] >= 1000]
    lo = [c for c in cocs if structs[c] < 100]
    for variant in ["base", "fresh_only", "sheltered", "detrended", "first_diff"]:
        v = pr["variants"][variant]
        per = {}
        for c in cocs:
            rr = r_of(coc_points(pitfull[c], c, acres2, variant))
            if rr is not None:
                per[c] = rr
        keep = [c for c in cocs if c in per]
        row = {"n_cocs": v["n_cocs"], "median_n_per_coc": v["median_n_per_coc"], "mean_r": v["mean_r"],
               "ci_excluding_zero": v["ci_excluding_zero"], "q_p": v["heterogeneity"]["p_value"],
               "rho_observed_vs_structures": v["rho_observed_vs_structures"], "models": {}}
        for key in MODELS:
            e = dict(zip(cocs, out["est"][key]["neutral"]))
            gap = {c: e[c] - per[c] for c in keep}
            row["models"][key] = {
                "rank_agreement": round(spear(np.array([e[c] for c in keep]), np.array([per[c] for c in keep])), 3),
                "mean_gap": round(st.mean(gap.values()), 3),
                "gap_group_diff": round(st.mean(gap[c] for c in hi if c in gap) - st.mean(gap[c] for c in lo if c in gap), 3)}
        out["robustness"]["variants"][variant] = row

    DEST.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", DEST, f"{DEST.stat().st_size / 1024:.0f} KB")
    for k in MODELS:
        print(k, out["recall"][k]["own"])
    for row in out["contamination"]:
        print(row)
    for k, v in out["robustness"]["variants"].items():
        print(k, v["mean_r"], v["models"])


if __name__ == "__main__":
    main()
