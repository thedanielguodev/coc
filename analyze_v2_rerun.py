#!/usr/bin/env python3
"""
Dec 2026 clean rerun ("v2"): every prompt condition re-collected in one session
per model, pinned model IDs, recorded settings, and the clarified prompt that
states the benchmark (count years, 2021 dropped, no-fire years = 0 acres).

Arms per model: baseline (original wording), neutral, pit_informed, anon_fixed
(codes, CoC order), anon_neutral (codes, code order). Claude comes from
ai_estimate_claude_cli.py; Gemini from ai_estimate_gemini.py --condition v2
--clarified --temperature 1.0 --suffix <suffix>. Models whose files are missing
are skipped.

Per arm: mean, signed gap (with truth-bootstrap 95% CI), rank agreement with the
observed coefficients, rho with structures destroyed, 1,000+ / <100 gaps and their
difference (truth-fixed one-sided permutation p, truth-bootstrap CI,
homogeneous-truth null p), estimates inside the observed 95% CI, split-half
reliability, input-feature control for estimate and gap, Butte estimate and rank.
Per contrast (wording, PIT description, names, order, names+order): paired change,
rho drop and partial-rho drop with CoC bootstrap CIs, paired swap permutation p.

Output: data/v2_rerun.json
"""

import csv
import json
import math
import pathlib

import numpy as np

from analyze_input_feature_control import FEATURES, analyze, prompt_features, rk
from analyze_name_effect import partial, q, spear

DATA_DIR = pathlib.Path(__file__).parent / "data"
DEST = DATA_DIR / "v2_rerun.json"
ARMS = ["baseline", "neutral", "pit_informed", "anon_fixed", "anon_neutral"]
MODELS = {  # label -> file pattern
    "claude-sonnet-5-5": "ai_estimates_claude_{arm}_v2.json",
    "gemini-flash-lite": "ai_estimates_gemini_{arm}_v2.json",
    "gemini-pro": "ai_estimates_gemini_{arm}_v2pro.json",
}
CONTRASTS = [("baseline", "neutral", "wording (mechanism list + 'not a hedge toward zero' removed)"),
             ("baseline", "pit_informed", "PIT description added"),
             ("neutral", "anon_fixed", "names hidden, order fixed"),
             ("anon_fixed", "anon_neutral", "order shuffled, both anonymous"),
             ("neutral", "anon_neutral", "names + order")]
N = 20000
BUTTE = "CA-519"
rng = np.random.default_rng(20261207)


def load(fn, cocs):
    d = json.loads((DATA_DIR / fn).read_text())
    M = np.array([[{r["coc_number"]: float(r["estimated_correlation"]) for r in t}[c] for c in cocs] for t in d["trials"]])
    a, b = M[0::2].mean(0), M[1::2].mean(0)
    r = float(np.corrcoef(a, b)[0, 1])
    all44 = [float(r["estimated_correlation"]) for t in d["trials"] for r in t]
    return M.mean(0), {"n_trials": len(M), "split_half": round(2 * r / (1 + r), 3),
                       "n_negative_of_all_44coc_estimates": f"{sum(v < 0 for v in all44)}/{len(all44)}",
                       "model_field": d.get("model"), "temperature": d.get("temperature"),
                       "run_date": d.get("run_date")}


def main():
    het = json.loads((DATA_DIR / "error_heterogeneity.json").read_text())["by_coc"]
    cocs = [r["coc_number"] for r in het]
    truth = np.array([r["truth_lag0_drop2021"] for r in het])
    n = np.array([r["truth_lag0_drop2021_n"] for r in het])
    se, z = 1 / np.sqrt(n - 3), np.arctanh(truth)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    cov = {r["coc_number"]: float(r["structures_destroyed_total"]) for r in csv.DictReader(open(DATA_DIR / "ca_coc_covariates.csv"))}
    s = np.array([cov[c] for c in cocs])
    g_hi, g_lo = s >= 1000, s < 100
    feats = prompt_features()
    F = np.array([[feats[c][f] for c in cocs] for f in FEATURES])
    Fr = [rk(f) for f in F]
    boot = np.tanh(z + rng.standard_normal((N, len(cocs))) * se)
    pooled = float(np.tanh(np.average(z, weights=n - 3)))
    null = np.tanh(math.atanh(pooled) + rng.standard_normal((N, len(cocs))) * se)
    truth_gd = float(truth[g_hi].mean() - truth[g_lo].mean())
    truth_gd_boot = boot[:, g_hi].mean(1) - boot[:, g_lo].mean(1)
    truth_gd_null = null[:, g_hi].mean(1) - null[:, g_lo].mean(1)

    out = {"n_cocs": len(cocs), "observed_mean": round(float(truth.mean()), 4),
           "observed_rho_structures": round(spear(truth, s), 3), "models": {}}
    for model, pat in MODELS.items():
        if not all((DATA_DIR / pat.format(arm=a)).exists() for a in ARMS):
            continue
        est, res = {}, {"arms": {}, "contrasts": {}}
        for arm in ARMS:
            e, info = load(pat.format(arm=arm), cocs)
            est[arm] = e
            gap = e - truth
            gd = float(gap[g_hi].mean() - gap[g_lo].mean())
            idx = np.where(g_hi | g_lo)[0]
            hits = 0
            for _ in range(N):
                perm = rng.permutation(gap[idx])
                k = int(g_hi.sum())
                hits += perm[:k].mean() - perm[k:].mean() >= gd - 1e-12
            est_gd = float(e[g_hi].mean() - e[g_lo].mean())
            ic_e, ic_g = analyze(e, s, Fr), analyze(gap, s, Fr)
            res["arms"][arm] = dict(info, **{
                "mean": round(float(e.mean()), 4), "gap": round(float(gap.mean()), 4),
                "gap_se": round(float(gap.std(ddof=1) / np.sqrt(len(gap))), 4),
                "boot_gap_95": [q((e[None, :] - boot).mean(1), .025), q((e[None, :] - boot).mean(1), .975)],
                "rank_agreement_truth": round(spear(e, truth), 3), "rho_structures": round(spear(e, s), 3),
                "gap_1000_plus": round(float(gap[g_hi].mean()), 3), "gap_under_100": round(float(gap[g_lo].mean()), 3),
                "gap_group_diff": round(gd, 3), "perm_p_group_diff_one_sided": round((hits + 1) / (N + 1), 4),
                "boot_gap_group_diff_95": [q(est_gd - truth_gd_boot, .025), q(est_gd - truth_gd_boot, .975)],
                "null_p_gap_group_diff": round(float((est_gd - truth_gd_null <= 0).mean()), 4),
                "n_inside_truth_ci": int(((e >= lo) & (e <= hi)).sum()),
                "n_high_group_above_truth": int((gap[g_hi] > 0).sum()),
                "inputs_r2": ic_e["r2_inputs_only"], "partial_rho": ic_e["partial_rho_structures"],
                "partial_p": ic_e["perm_p_two_sided"], "loo_gain": ic_e["loo_delta_r2_structures"],
                "gap_partial_rho": ic_g["partial_rho_structures"], "gap_partial_p": ic_g["perm_p_two_sided"],
                "butte": round(float(e[cocs.index(BUTTE)]), 3),
                "butte_rank": int((e > e[cocs.index(BUTTE)]).sum()) + 1,
            })
        for a_name, b_name, label in CONTRASTS:
            a, b = est[a_name], est[b_name]
            d = b - a
            p_obs = partial(a, s, list(F)) - partial(b, s, list(F))
            r_obs = spear(a, s) - spear(b, s)
            bp, br = [], []
            for _ in range(N):
                i = rng.integers(0, len(cocs), len(cocs))
                Fi = list(F[:, i])
                bp.append(partial(a[i], s[i], Fi) - partial(b[i], s[i], Fi))
                br.append(spear(a[i], s[i]) - spear(b[i], s[i]))
            hits = 0
            for _ in range(N):
                sw = rng.random(len(cocs)) < 0.5
                x, y = np.where(sw, b, a), np.where(sw, a, b)
                hits += partial(x, s, list(F)) - partial(y, s, list(F)) >= p_obs - 1e-12
            res["contrasts"][f"{a_name}_vs_{b_name}"] = {
                "isolates": label,
                "paired_change_mean": round(float(d.mean()), 4), "paired_change_se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
                "n_higher": int((d > 0).sum()), "n_lower": int((d < 0).sum()), "rho_between_arms": round(spear(a, b), 3),
                "rho_structures_drop": round(r_obs, 3), "boot_rho_drop_95": [q(br, .025), q(br, .975)],
                "partial_rho_drop": round(p_obs, 3), "boot_partial_drop_95": [q(bp, .025), q(bp, .975)],
                "perm_p_partial_drop": round((hits + 1) / (N + 1), 4),
            }
        out["models"][model] = res
        print(f"== {model}")
        for arm, r in res["arms"].items():
            print(f"  {arm:13s} mean {r['mean']:.3f} gap {r['gap']:+.3f}±{r['gap_se']:.3f} agree {r['rank_agreement_truth']:+.2f} "
                  f"rhoS {r['rho_structures']:.2f} hi {r['gap_1000_plus']:+.2f} lo {r['gap_under_100']:+.2f} "
                  f"p {r['perm_p_group_diff_one_sided']:.3f} null {r['null_p_gap_group_diff']:.3f} inCI {r['n_inside_truth_ci']} "
                  f"partial {r['partial_rho']:+.2f} (p {r['partial_p']:.3f}) gapPartial {r['gap_partial_rho']:+.2f} (p {r['gap_partial_p']:.3f}) "
                  f"Butte {r['butte_rank']} sh {r['split_half']} neg {r['n_negative_of_all_44coc_estimates']}")
        for k, c in res["contrasts"].items():
            print(f"  {k:28s} d {c['paired_change_mean']:+.3f}±{c['paired_change_se']:.3f} lower {c['n_lower']}/40 "
                  f"rho drop {c['rho_structures_drop']:+.2f} {c['boot_rho_drop_95']} partial drop {c['partial_rho_drop']:+.2f} "
                  f"{c['boot_partial_drop_95']} p {c['perm_p_partial_drop']:.3f}")
    DEST.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
