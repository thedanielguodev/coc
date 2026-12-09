#!/usr/bin/env python3
"""
Region-order test (Nov 15 Claude batch, three arms launched together, neutral prompt):
  named      names shown, CoC-number order
  anonfixed  names hidden, CoC-number order   -> named vs anonfixed = names only
  anon       names hidden, shuffled code order -> anonfixed vs anon  = order only
named vs anon repeats the Nov 5 comparison (names + order together).

For each arm: mean, bias, rho with structures destroyed, 1,000+ / <100 gaps,
partial rho of structures after the five acreage features (input control) with
its permutation p, LOO R2 gain, Butte estimate and rank, split-half reliability.
For each pair: paired mean change (SE), CoC bootstrap of the difference in rho and
in partial rho, and a paired label-swap permutation p for the partial-rho difference.

Output: data/order_test.json
"""

import csv
import json
import pathlib

import numpy as np

from analyze_input_feature_control import FEATURES, analyze, prompt_features, rk
from analyze_name_effect import partial, q, spear

DATA_DIR = pathlib.Path(__file__).parent / "data"
DEST = DATA_DIR / "order_test.json"
ARMS = {"named": "ai_estimates_claude_named_nov15.json", "anonfixed": "ai_estimates_claude_anonfixed_nov15.json",
        "anon": "ai_estimates_claude_anon_nov15.json"}
PAIRS = [("named", "anonfixed", "names (order held fixed)"), ("anonfixed", "anon", "order (both anonymous)"),
         ("named", "anon", "names + order (Nov 5 design)")]
N = 20000
BUTTE = "CA-519"
rng = np.random.default_rng(20261115)


def load(fn, cocs):
    trials = json.loads((DATA_DIR / fn).read_text())["trials"]
    M = np.array([[{r["coc_number"]: float(r["estimated_correlation"]) for r in t}[c] for c in cocs] for t in trials])
    a, b = M[0::2].mean(0), M[1::2].mean(0)
    r = float(np.corrcoef(a, b)[0, 1])
    return M.mean(0), len(trials), round(2 * r / (1 + r), 3)


def main():
    het = json.loads((DATA_DIR / "error_heterogeneity.json").read_text())["by_coc"]
    cocs = [r["coc_number"] for r in het]
    truth = np.array([r["truth_lag0_drop2021"] for r in het])
    cov = {r["coc_number"]: float(r["structures_destroyed_total"]) for r in csv.DictReader(open(DATA_DIR / "ca_coc_covariates.csv"))}
    s = np.array([cov[c] for c in cocs])
    feats = prompt_features()
    F = np.array([[feats[c][f] for c in cocs] for f in FEATURES])
    Fr = [rk(f) for f in F]
    hi, lo = s >= 1000, s < 100
    est, out = {}, {"n_cocs": len(cocs), "arms": {}, "pairs": {}}
    for arm, fn in ARMS.items():
        e, n, rel = load(fn, cocs)
        est[arm] = e
        ic = analyze(e, s, Fr)
        rank = int((e > e[cocs.index(BUTTE)]).sum()) + 1
        out["arms"][arm] = {"n_trials": n, "mean": round(float(e.mean()), 4), "bias": round(float((e - truth).mean()), 4),
                            "rank_agreement_truth": round(spear(e, truth), 3), "rho_structures": round(spear(e, s), 3),
                            "gap_1000_plus": round(float((e - truth)[hi].mean()), 3), "gap_under_100": round(float((e - truth)[lo].mean()), 3),
                            "partial_rho": ic["partial_rho_structures"], "partial_p": ic["perm_p_two_sided"],
                            "loo_gain": ic["loo_delta_r2_structures"], "butte": round(float(e[cocs.index(BUTTE)]), 3),
                            "butte_rank": rank, "split_half": rel}
    for a_name, b_name, label in PAIRS:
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
        out["pairs"][f"{a_name}_vs_{b_name}"] = {
            "isolates": label,
            "paired_change_mean": round(float(d.mean()), 4), "paired_change_se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
            "n_higher": int((d > 0).sum()), "n_lower": int((d < 0).sum()),
            "rho_between_arms": round(spear(a, b), 3),
            "rho_structures_drop": round(r_obs, 3), "boot_rho_drop_95": [q(br, .025), q(br, .975)],
            "partial_rho_drop": round(p_obs, 3), "boot_partial_drop_95": [q(bp, .025), q(bp, .975)],
            "perm_p_partial_drop": round((hits + 1) / (N + 1), 4),
            "change_vs_structures_rho": round(spear(d, s), 3),
        }
    DEST.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
