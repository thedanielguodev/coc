#!/usr/bin/env python3
"""
Robustness of the per-CoC benchmark to two PIT measurement problems raised in
review:

1. Carried-forward unsheltered counts. HUD requires an unsheltered count only
   every other year. In the HUD file, many CA CoC-years (mostly even years
   2008-2020) repeat the previous year's unsheltered number exactly, i.e. the
   total is a new sheltered count plus an old unsheltered count. Variants:
   drop those CoC-years ("fresh_only"), or use the sheltered count, which is
   collected every year ("sheltered").
2. Shared trends. Homeless counts and acreage can both trend over 2007-2024,
   which can create a correlation with no year-to-year link. Variants:
   residuals after a per-CoC linear year trend ("detrended") and year-over-
   year changes between adjacent count years ("first_diff").

Everything else matches compute_fire_influence.py: same-year pairing, 2021
excluded, years with no qualifying fire enter as 0 acres. For each variant
the script recomputes the per-CoC coefficients and the statistics the paper
reports against them.

Output: data/pit_robustness.json
"""

import csv
import json
import math
import pathlib
import statistics as st
from collections import defaultdict

from analyze_error_heterogeneity import chi2_sf
from compare_ai_conditions import load_trials, pearson, ranks

DATA_DIR = pathlib.Path(__file__).parent / "data"
EXCLUDE_PIT_YEARS = {2021}
MIN_FIRE_YEAR = 2000
STRUCT_MAX_YEAR = 2024
CONDITIONS = [("claude", "neutral"), ("claude", "baseline_rerun"),
              ("gemini", "neutral"), ("gemini", "baseline")]


def load_pit():
    rows = defaultdict(dict)
    with open(DATA_DIR / "ca_coc_pit_by_year.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["Overall Homeless"] == "":
                continue
            rows[r["coc_number"]][int(r["year"])] = {
                "overall": float(r["Overall Homeless"]),
                "sheltered": float(r["Sheltered Total Homeless"]),
                "unsheltered": float(r["Unsheltered Homeless"]),
            }
    return rows


def carried_forward(series, year):
    prev = series.get(year - 1)
    cur = series[year]
    return prev is not None and cur["unsheltered"] > 0 and cur["unsheltered"] == prev["unsheltered"]


def load_acres():
    acres = {}
    with open(DATA_DIR / "ca_fires_by_coc_year.csv", newline="") as f:
        for r in csv.DictReader(f):
            acres[(r["coc_number"], int(r["year"]))] = float(r["acres_burned"])
    return acres


def load_structures():
    tot = defaultdict(float)
    with open(DATA_DIR / "ca_structures_damage_by_coc_year.csv", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["year"]) <= STRUCT_MAX_YEAR:
                tot[r["coc_number"]] += float(r["structures_destroyed"])
    return tot


def residuals(xs, ts):
    mt, mx = st.mean(ts), st.mean(xs)
    den = sum((t - mt) ** 2 for t in ts)
    b = sum((t - mt) * (x - mx) for t, x in zip(ts, xs)) / den if den else 0.0
    return [x - mx - b * (t - mt) for t, x in zip(ts, xs)]


def coc_points(series, coc, acres, variant):
    """Return (x, y) pairs for one CoC under a variant."""
    years = sorted(y for y in series if y not in EXCLUDE_PIT_YEARS and y >= MIN_FIRE_YEAR)
    if variant == "fresh_only":
        years = [y for y in years if not carried_forward(series, y)]
    field = "sheltered" if variant == "sheltered" else "overall"
    pts = [(acres.get((coc, y), 0.0), series[y][field], y) for y in years]
    if variant == "detrended" and len(pts) >= 3:
        ts = [p[2] for p in pts]
        xr = residuals([p[0] for p in pts], ts)
        yr = residuals([p[1] for p in pts], ts)
        return list(zip(xr, yr))
    if variant == "first_diff":
        by_year = {p[2]: p for p in pts}
        return [(by_year[y][0] - by_year[y - 1][0], by_year[y][1] - by_year[y - 1][1])
                for y in years if y - 1 in by_year]
    return [(p[0], p[1]) for p in pts]


def r_of(points):
    if len(points) < 4:
        return None
    return pearson([p[0] for p in points], [p[1] for p in points])


def cochran(rs, ns):
    zs = [math.atanh(max(min(r, 0.999999), -0.999999)) for r in rs]
    ws = [n - 3 for n in ns]
    zbar = sum(w * z for w, z in zip(ws, zs)) / sum(ws)
    q = sum(w * (z - zbar) ** 2 for w, z in zip(ws, zs))
    df = len(rs) - 1
    return {"q": round(q, 2), "df": df, "p_value": round(chi2_sf(q, df), 4),
            "i_squared": round(max(0.0, (q - df) / q), 3) if q else 0.0}


def ci_excludes_zero(r, n):
    if n <= 3:
        return False
    z, se = math.atanh(max(min(r, 0.999999), -0.999999)), 1 / math.sqrt(n - 3)
    return z - 1.96 * se > 0 or z + 1.96 * se < 0


def spearman(x, y):
    return round(pearson(ranks(x), ranks(y)), 3)


def main():
    pit = load_pit()
    acres = load_acres()
    structs = load_structures()
    ai = {}
    for model, cond in CONDITIONS:
        trials = load_trials(model, cond)
        ai[f"{model}_{cond}"] = {c: st.mean(t[c][0] for t in trials) for c in trials[0]}

    n_carried = sum(carried_forward(s, y) for s in pit.values() for y in s
                    if y not in EXCLUDE_PIT_YEARS)
    out = {"methodology": __doc__.strip(),
           "carried_forward_coc_years": n_carried,
           "carried_forward_cocs": sum(any(carried_forward(s, y) for y in s) for s in pit.values()),
           "variants": {}}

    for variant in ["base", "fresh_only", "sheltered", "detrended", "first_diff"]:
        per = {}
        pooled = []
        for coc, series in pit.items():
            pts = coc_points(series, coc, acres, variant)
            pooled.extend(pts)
            r = r_of(pts)
            if r is not None:
                per[coc] = (r, len(pts))
        cocs = sorted(per)
        rs = [per[c][0] for c in cocs]
        ns = [per[c][1] for c in cocs]
        v = {
            "n_cocs": len(cocs),
            "median_n_per_coc": st.median(ns),
            "mean_r": round(st.mean(rs), 4),
            "pooled_r": round(pearson([p[0] for p in pooled], [p[1] for p in pooled]), 4),
            "pooled_n": len(pooled),
            "ci_excluding_zero": sum(ci_excludes_zero(r, n) for r, n in zip(rs, ns)),
            "heterogeneity": cochran(rs, ns),
            "rho_observed_vs_structures": spearman(rs, [structs.get(c, 0.0) for c in cocs]),
            "by_condition": {},
        }
        hi = [c for c in cocs if structs.get(c, 0.0) >= 1000]
        lo = [c for c in cocs if structs.get(c, 0.0) < 100]
        for key, est in ai.items():
            gap = {c: est[c] - per[c][0] for c in cocs}
            v["by_condition"][key] = {
                "rank_agreement_rho": spearman([est[c] for c in cocs], rs),
                "mean_signed_gap": round(st.mean(gap.values()), 4),
                "gap_high_destruction": round(st.mean(gap[c] for c in hi), 3),
                "gap_low_destruction": round(st.mean(gap[c] for c in lo), 3),
                "n_high": len(hi),
                "n_low": len(lo),
            }
        out["variants"][variant] = v

    dest = DATA_DIR / "pit_robustness.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_condition"} | {
        "by_condition": v["by_condition"]} for k, v in out["variants"].items()}, indent=1))
    print("carried-forward CoC-years:", n_carried, "CoCs:", out["carried_forward_cocs"])


if __name__ == "__main__":
    main()
