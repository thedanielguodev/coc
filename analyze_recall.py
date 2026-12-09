#!/usr/bin/env python3
"""
Analyze the recall test (recall_test.py): how well each model remembers HUD PIT
counts, and whether its remembered counts could explain its agreement with the
observed per-CoC correlations.

Per model (recalled counts averaged over trials):
  trend_r      per-CoC Pearson r between recalled and actual counts over the
               benchmark years (2007-2024, 2021 dropped); median and share > 0.5
  level_rho    Spearman across CoCs of mean recalled vs mean actual count
  implied_r    per-CoC Pearson r between the recalled counts and the real acres
               burned (same pairing as the benchmark, no-fire years = 0); this
               is the correlation the model "would" compute from what it remembers
  rho(implied, observed)       could recalled counts alone reproduce the observed ranking?
  rho(implied, own estimates)  do the model's v2 neutral/original estimates follow its recalled counts?

Output: data/recall_test.json
"""

import csv
import json
import pathlib
from collections import defaultdict

import numpy as np

from analyze_name_effect import spear

DATA_DIR = pathlib.Path(__file__).parent / "data"
MODELS = {"claude-sonnet-5-5": ("recall_claude-sonnet-5-5.json", "ai_estimates_claude_{}_v2.json"),
          "gemini-3.5-flash-lite": ("recall_gemini-3.5-flash-lite.json", "ai_estimates_gemini_{}_v2.json"),
          "gemini-3.1-pro-preview": ("recall_gemini-3.1-pro-preview.json", "ai_estimates_gemini_{}_v2pro.json")}


def main():
    het = json.loads((DATA_DIR / "error_heterogeneity.json").read_text())["by_coc"]
    cocs = [r["coc_number"] for r in het]
    observed = np.array([r["truth_lag0_drop2021"] for r in het])
    pit = defaultdict(dict)
    for r in csv.DictReader(open(DATA_DIR / "ca_coc_pit_by_year.csv")):
        if r["Overall Homeless"] != "" and int(r["year"]) != 2021:
            pit[r["coc_number"]][int(r["year"])] = float(r["Overall Homeless"])
    acres = {(r["coc_number"], int(r["year"])): float(r["acres_burned"]) for r in csv.DictReader(open(DATA_DIR / "ca_fires_by_coc_year.csv"))}
    out = {"n_cocs": len(cocs), "models": {}}
    for model, (fn, est_pat) in MODELS.items():
        if not (DATA_DIR / fn).exists():
            continue
        trials = json.loads((DATA_DIR / fn).read_text())["trials"]
        rec = {c: {} for c in cocs}
        for t in trials:
            for row in t:
                if row["coc_number"] in rec:
                    for y, v in row["counts"].items():
                        rec[row["coc_number"]].setdefault(int(y), []).append(float(v))
        trend, implied, lvl_r, lvl_a = [], [], [], []
        for c in cocs:
            ys = sorted(pit[c])
            actual = np.array([pit[c][y] for y in ys])
            recalled = np.array([np.mean(rec[c][y]) for y in ys])
            fire = np.array([acres.get((c, y), 0.0) for y in ys])
            trend.append(float(np.corrcoef(recalled, actual)[0, 1]) if recalled.std() > 0 else np.nan)
            implied.append(float(np.corrcoef(recalled, fire)[0, 1]) if recalled.std() > 0 else 0.0)
            lvl_r.append(recalled.mean())
            lvl_a.append(actual.mean())
        trend, implied = np.array(trend), np.array(implied)
        res = {"n_trials": len(trials), "median_trend_r": round(float(np.nanmedian(trend)), 3),
               "n_trend_r_above_0.5": int(np.nansum(trend > 0.5)),
               "level_rho": round(spear(np.array(lvl_r), np.array(lvl_a)), 3),
               "rho_implied_vs_observed": round(spear(implied, observed), 3),
               "mean_implied_r": round(float(implied.mean()), 3), "own_estimates": {}}
        for arm in ("baseline", "neutral", "anon_fixed"):
            p = DATA_DIR / est_pat.format(arm)
            if p.exists():
                T = json.loads(p.read_text())["trials"]
                e = np.array([[{r["coc_number"]: float(r["estimated_correlation"]) for r in t}[c] for c in cocs] for t in T]).mean(0)
                res["own_estimates"][arm] = {"rho_estimate_vs_implied": round(spear(e, implied), 3),
                                             "rho_estimate_vs_observed": round(spear(e, observed), 3)}
        out["models"][model] = res
        print(model, json.dumps(res))
    (DATA_DIR / "recall_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
