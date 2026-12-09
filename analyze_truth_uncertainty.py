#!/usr/bin/env python3
"""
How much of the AI-vs-truth comparison survives sampling uncertainty in the
per-CoC observed correlations? Each observed r (same-year, 2021 excluded) rests
on at most 17 annual pairs, so individual coefficients are noisy.

1. Fisher-z 95% CI for each of the 40 per-CoC observed r, and how many AI
   condition means fall inside their CoC's interval.
2. Parametric bootstrap: redraw every observed r from its own sampling
   distribution (z ~ N(atanh r, 1/sqrt(n-3))) and recompute the statistics that
   depend on truth: bias, rho(truth, structures), rho(gap, structures), and the
   gap difference between the 1,000+ and <100 structures-destroyed groups.
3. Homogeneous-truth null: if every CoC shared the pooled mean r (which the
   Cochran's Q test cannot reject), how often would sampling noise alone make
   the observed r in the 1,000+ group fall short of the <100 group by as much
   as the AI estimates exceed it? This is a one-sided p for the group gap
   difference that accounts for noise in the benchmark.

rho(estimate, structures) is not recomputed: it does not involve truth.

Output: data/truth_uncertainty.json
"""

import csv
import json
import math
import pathlib
import statistics as st

import numpy as np

from compare_ai_conditions import ranks

DATA_DIR = pathlib.Path(__file__).parent / "data"
DEST = DATA_DIR / "truth_uncertainty.json"
N_SIM = 20000
CONDITIONS = ["claude_baseline", "claude_pit_informed", "claude_baseline_rerun", "claude_neutral",
              "gemini_baseline", "gemini_pit_informed", "gemini_neutral"]
NOV5 = {"claude_named_nov5": "ai_estimates_claude_named_nov5.json",
        "claude_anon_nov5": "ai_estimates_claude_anon_nov5.json",
        "gemini_baseline_nov6": "ai_estimates_gemini_baseline_nov6.json",
        "gemini_neutral_nov6": "ai_estimates_gemini_neutral_nov6.json",
        "gemini_anon_neutral_nov6": "ai_estimates_gemini_anon_neutral_nov6.json"}
rng = np.random.default_rng(20261115)


def spearman(a, b):
    return float(np.corrcoef(ranks(list(a)), ranks(list(b)))[0, 1])


def spearman_rows(M, b):
    """Spearman of each row of M with vector b."""
    R = np.argsort(np.argsort(M, axis=1), axis=1).astype(float)
    rb = np.array(ranks(list(b)), dtype=float)
    R -= R.mean(axis=1, keepdims=True)
    rb -= rb.mean()
    with np.errstate(all="ignore"):  # spurious BLAS warnings on macOS Accelerate; results checked against a loop
        return (R @ rb) / np.sqrt((R ** 2).sum(axis=1) * (rb ** 2).sum())


def trial_means(fn, cocs):
    per = {c: [] for c in cocs}
    for t in json.loads((DATA_DIR / fn).read_text())["trials"]:
        for r in t:
            if r["coc_number"] in per:
                per[r["coc_number"]].append(float(r["estimated_correlation"]))
    return [st.mean(per[c]) for c in cocs]


def q(a, p):
    return round(float(np.quantile(a, p)), 3)


def main():
    het = json.loads((DATA_DIR / "error_heterogeneity.json").read_text())["by_coc"]
    cocs = [r["coc_number"] for r in het]
    r_obs = np.array([r["truth_lag0_drop2021"] for r in het])
    n = np.array([r["truth_lag0_drop2021_n"] for r in het])
    se = 1 / np.sqrt(n - 3)
    z = np.arctanh(r_obs)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)

    cov = {r["coc_number"]: float(r["structures_destroyed_total"]) for r in csv.DictReader(open(DATA_DIR / "ca_coc_covariates.csv"))}
    s = np.array([cov[c] for c in cocs])
    g_hi, g_lo = s >= 1000, s < 100

    est = {k: np.array([r[f"ai_{k}"] for r in het]) for k in CONDITIONS}
    for k, fn in NOV5.items():
        if (DATA_DIR / fn).exists():
            est[k] = np.array(trial_means(fn, cocs))

    # parametric bootstrap draws of truth, and homogeneous-null draws
    boot = np.tanh(z + rng.standard_normal((N_SIM, len(cocs))) * se)
    pooled = float(np.tanh(np.average(z, weights=n - 3)))
    null = np.tanh(math.atanh(pooled) + rng.standard_normal((N_SIM, len(cocs))) * se)
    truth_gd_boot = boot[:, g_hi].mean(1) - boot[:, g_lo].mean(1)
    truth_gd_null = null[:, g_hi].mean(1) - null[:, g_lo].mean(1)
    rho_ts_boot = spearman_rows(boot, s)

    out = {
        "n_cocs": len(cocs), "n_years_per_coc": sorted(set(n.tolist())), "n_sim": N_SIM,
        "group_sizes": {"1000_plus": int(g_hi.sum()), "under_100": int(g_lo.sum())},
        "median_ci_width": round(float(np.median(hi - lo)), 3),
        "ci_width_range": [round(float((hi - lo).min()), 3), round(float((hi - lo).max()), 3)],
        "n_observed_ci_excluding_zero": int(((lo > 0) | (hi < 0)).sum()),
        "pooled_mean_r_inverse_variance": round(pooled, 4),
        "observed_rho_truth_structures": round(spearman(r_obs, s), 3),
        "boot_rho_truth_structures_95": [q(rho_ts_boot, .025), q(rho_ts_boot, .975)],
        "observed_truth_group_diff": round(float(r_obs[g_hi].mean() - r_obs[g_lo].mean()), 3),
        "null_truth_group_diff_95": [q(truth_gd_null, .025), q(truth_gd_null, .975)],
        "by_coc": [{"coc_number": c, "r": round(float(r), 4), "n": int(m), "ci95": [round(float(a), 3), round(float(b), 3)]}
                   for c, r, m, a, b in zip(cocs, r_obs, n, lo, hi)],
        "conditions": {},
    }
    for k, e in est.items():
        gap_boot = e[None, :] - boot
        est_gd = float(e[g_hi].mean() - e[g_lo].mean())
        gap_gd = est_gd - truth_gd_boot
        rho_gs = spearman_rows(gap_boot, s)
        out["conditions"][k] = {
            "mean_estimate": round(float(e.mean()), 4),
            "n_estimates_inside_truth_ci": int(((e >= lo) & (e <= hi)).sum()),
            "rho_estimate_structures": round(spearman(e, s), 3),
            "bias": round(float((e - r_obs).mean()), 4),
            "boot_bias_95": [q(gap_boot.mean(1), .025), q(gap_boot.mean(1), .975)],
            "rho_gap_structures": round(spearman(e - r_obs, s), 3),
            "boot_rho_gap_structures_95": [q(rho_gs, .025), q(rho_gs, .975)],
            "estimate_group_diff": round(est_gd, 3),
            "gap_group_diff": round(est_gd - out["observed_truth_group_diff"], 3),
            "boot_gap_group_diff_95": [q(gap_gd, .025), q(gap_gd, .975)],
            "null_p_gap_group_diff": round(float((est_gd - truth_gd_null <= 0).mean()), 4),
        }
    DEST.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "by_coc"}, indent=1))


if __name__ == "__main__":
    main()
