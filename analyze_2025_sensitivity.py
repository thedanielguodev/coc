#!/usr/bin/env python3
"""
Does the 2025 acreage in the prompts matter? The region blocks were headed
"2000-2024" but included 2025 acreage for 18 CoCs, while the benchmark and
the structures-destroyed covariate stop at 2024. Re-running the models without
2025 is not possible for the Sept batches (date drift), so this checks the
analysis side:

  A. input control with the five acreage features rebuilt from 2000-2024 only
     (the manuscript's version uses the 2000-2025 histories the models saw);
  B. key statistics after dropping the CoCs where 2025 is a large share of the
     supplied acreage: CA-614 San Luis Obispo (2025 = 64% of its total and its
     peak year) and CA-607 (35%, though only 361 acres).

Output: data/acreage_2025_sensitivity.json
"""

import csv
import json
import pathlib
import statistics as st
from collections import defaultdict

import numpy as np

from analyze_input_feature_control import FEATURES, analyze, rk
from analyze_truth_uncertainty import CONDITIONS, NOV5, trial_means

DATA_DIR = pathlib.Path(__file__).parent / "data"
DEST = DATA_DIR / "acreage_2025_sensitivity.json"
DROP = ["CA-614", "CA-607"]


def features(max_year):
    hist = defaultdict(list)
    for r in csv.DictReader(open(DATA_DIR / "ca_fires_by_coc_year.csv")):
        if int(r["year"]) <= max_year:
            hist[r["coc_number"]].append((float(r["acres_burned"]), float(r["fire_count"])))
    out = {}
    for c, rows in hist.items():
        a = [x for x, _ in rows]
        out[c] = {"total_acres": sum(a), "peak_acres": max(a), "n_fire_years": len(a),
                  "sd_acres": st.pstdev(a) if len(a) > 1 else 0.0, "total_fire_count": sum(f for _, f in rows)}
    return out


def spear(a, b):
    return round(float(np.corrcoef(rk(a), rk(b))[0, 1]), 3)


def summary(e, truth, s, F):
    hi, lo = s >= 1000, s < 100
    gap = e - truth
    ic = analyze(e, s, F)
    return {"mean": round(float(e.mean()), 4), "bias": round(float(gap.mean()), 4),
            "rho_structures": spear(e, s), "gap_1000_plus": round(float(gap[hi].mean()), 3),
            "gap_under_100": round(float(gap[lo].mean()), 3),
            "partial_rho_estimate": ic["partial_rho_structures"], "partial_p": ic["perm_p_two_sided"],
            "loo_gain": ic["loo_delta_r2_structures"]}


def main():
    het = json.loads((DATA_DIR / "error_heterogeneity.json").read_text())["by_coc"]
    cocs = [r["coc_number"] for r in het]
    truth = np.array([r["truth_lag0_drop2021"] for r in het])
    cov = {r["coc_number"]: float(r["structures_destroyed_total"]) for r in csv.DictReader(open(DATA_DIR / "ca_coc_covariates.csv"))}
    s = np.array([cov[c] for c in cocs])
    f25, f24 = features(2025), features(2024)
    est = {k: np.array([r[f"ai_{k}"] for r in het]) for k in CONDITIONS}
    est.update({k: np.array(trial_means(fn, cocs)) for k, fn in NOV5.items() if (DATA_DIR / fn).exists()})
    keep = np.array([c not in DROP for c in cocs])

    def F(feats, mask):
        return [rk([feats[c][f] for c, m in zip(cocs, mask) if m]) for f in FEATURES]

    allm = np.ones(len(cocs), bool)
    out = {"n_cocs_with_2025": sum(1 for c in cocs if c in f25 and f25[c]["total_acres"] != f24.get(c, {}).get("total_acres")),
           "dropped": DROP, "conditions": {}}
    for k, e in est.items():
        out["conditions"][k] = {
            "manuscript_2000_2025": summary(e, truth, s, F(f25, allm)),
            "features_2000_2024": summary(e, truth, s, F(f24, allm)),
            "drop_" + "_".join(DROP): summary(e[keep], truth[keep], s[keep], F(f25, keep)),
        }
    DEST.write_text(json.dumps(out, indent=2))
    for k, v in out["conditions"].items():
        print(k)
        for name, row in v.items():
            print(f"  {name:28s}", {x: row[x] for x in ("mean", "bias", "rho_structures", "gap_1000_plus", "gap_under_100", "partial_rho_estimate", "partial_p")})


if __name__ == "__main__":
    main()
