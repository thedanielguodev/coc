#!/usr/bin/env python3
"""
Direct test of the name effect in the input control: is the partial rho of
structures destroyed (after the five acreage-history features) larger with
region names shown than with names hidden?

analyze_anonymization.py / analyze_gemini_matched.py report the two partial
rhos separately (one significant, one not), which is not itself a test of the
difference. Here, for each model's same-day named vs anonymous neutral batch:
  - CoC bootstrap (resample CoCs, re-rank within the sample) of
    partial_named - partial_anon, and of rho_named - rho_anon with structures;
  - paired label-swap permutation test: under the null that names don't matter,
    each CoC's named and anonymous estimates are exchangeable, so swap them at
    random per CoC and recompute the difference (one-sided, named > anon).

Output: data/name_effect_test.json
"""

import csv
import json
import pathlib

import numpy as np

from analyze_input_feature_control import FEATURES, prompt_features, r2, rk

DATA_DIR = pathlib.Path(__file__).parent / "data"
DEST = DATA_DIR / "name_effect_test.json"
N = 20000
PAIRS = {"claude": ("ai_estimates_claude_named_nov5.json", "ai_estimates_claude_anon_nov5.json"),
         "gemini": ("ai_estimates_gemini_neutral_nov6.json", "ai_estimates_gemini_anon_neutral_nov6.json")}
rng = np.random.default_rng(20261115)


def means(fn, cocs):
    per = {c: [] for c in cocs}
    for t in json.loads((DATA_DIR / fn).read_text())["trials"]:
        for r in t:
            if r["coc_number"] in per:
                per[r["coc_number"]].append(float(r["estimated_correlation"]))
    return np.array([np.mean(per[c]) for c in cocs])


def partial(y, x, F):
    y, x, F = rk(y), rk(x), [rk(f) for f in F]
    _, ry = r2(y, F)
    _, rx = r2(x, F)
    return float(np.corrcoef(ry, rx)[0, 1])


def spear(a, b):
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def q(a, p):
    return round(float(np.quantile(a, p)), 3)


def main():
    het = json.loads((DATA_DIR / "error_heterogeneity.json").read_text())["by_coc"]
    cocs = [r["coc_number"] for r in het]
    cov = {r["coc_number"]: float(r["structures_destroyed_total"]) for r in csv.DictReader(open(DATA_DIR / "ca_coc_covariates.csv"))}
    s = np.array([cov[c] for c in cocs])
    feats = prompt_features()
    F = np.array([[feats[c][f] for c in cocs] for f in FEATURES])
    out = {"n_cocs": len(cocs), "n_resamples": N}
    for model, (fn_named, fn_anon) in PAIRS.items():
        a, b = means(fn_named, cocs), means(fn_anon, cocs)
        p_a, p_b = partial(a, s, list(F)), partial(b, s, list(F))
        d_obs = p_a - p_b
        boot_p, boot_r = [], []
        for _ in range(N):
            i = rng.integers(0, len(cocs), len(cocs))
            Fi = list(F[:, i])
            boot_p.append(partial(a[i], s[i], Fi) - partial(b[i], s[i], Fi))
            boot_r.append(spear(a[i], s[i]) - spear(b[i], s[i]))
        hits = 0
        for _ in range(N):
            swap = rng.random(len(cocs)) < 0.5
            x, y = np.where(swap, b, a), np.where(swap, a, b)
            hits += partial(x, s, list(F)) - partial(y, s, list(F)) >= d_obs - 1e-12
        out[model] = {
            "partial_rho_named": round(p_a, 3), "partial_rho_anon": round(p_b, 3),
            "partial_rho_diff": round(d_obs, 3),
            "boot_partial_diff_95": [q(boot_p, .025), q(boot_p, .975)],
            "perm_p_one_sided": round((hits + 1) / (N + 1), 4),
            "rho_structures_named": round(spear(a, s), 3), "rho_structures_anon": round(spear(b, s), 3),
            "boot_rho_diff_95": [q(boot_r, .025), q(boot_r, .975)],
        }
    DEST.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
