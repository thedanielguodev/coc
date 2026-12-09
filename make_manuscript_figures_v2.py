#!/usr/bin/env python3
"""
Manuscript figures for the Dec 2026 clean rerun (replaces make_manuscript_figures.py,
whose Claude panels used the contaminated sub-agent batches).

Fig 1  maps: structures destroyed, observed r, neutral estimates of the three models
Fig 2  A: neutral estimates vs. structures destroyed; B: for every model x condition,
       rank agreement with the observed coefficients vs. rho with destruction
Fig 3  the contamination check: rho(estimate, structures) for the same prompt and
       model under each collection setup

Reads data/*.json / *.csv only. Writes manuscript_figures/v2_fig*.png.
"""

import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.patches import Polygon

from analyze_name_effect import spear

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "manuscript_figures")
os.makedirs(OUT, exist_ok=True)
INK, GRAY, GRID = "#1f2328", "#8a9099", "#e3e6ea"
COL = {"claude": "#2a78d6", "lite": "#eb6834", "pro": "#6b4fa3"}
LAB = {"claude": "Claude Sonnet 5.5", "lite": "Gemini 3.5 Flash-Lite", "pro": "Gemini 3.1 Pro"}
PAT = {"claude": "ai_estimates_claude_{}_v2.json", "lite": "ai_estimates_gemini_{}_v2.json",
       "pro": "ai_estimates_gemini_{}_v2pro.json"}
ARMS = [("baseline", "original"), ("neutral", "neutral"), ("pit_informed", "+ PIT text"),
        ("anon_fixed", "codes, same order"), ("anon_neutral", "codes, shuffled")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


het = load("error_heterogeneity.json")["by_coc"]
cocs = [r["coc_number"] for r in het]
truth = np.array([r["truth_lag0_drop2021"] for r in het])
cov = {r["coc_number"]: float(r["structures_destroyed_total"]) for r in csv.DictReader(open(os.path.join(DATA, "ca_coc_covariates.csv")))}
s = np.array([cov[c] for c in cocs])


def means(fn):
    T = load(fn)["trials"]
    return np.array([[{r["coc_number"]: float(r["estimated_correlation"]) for r in t}[c] for c in cocs] for t in T]).mean(0)


est = {m: {a: means(p.format(a)) for a, _ in ARMS} for m, p in PAT.items()}


def polygons(geom):
    return [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]


def fig_maps():
    feats = load("ca_coc_boundaries.min.geojson")["features"]
    panels = [("A. Structures destroyed, 2013-2024", dict(zip(cocs, s + 1)), "log"),
              ("B. Observed r", dict(zip(cocs, truth)), "div")] + [
             (f"{t}. {LAB[m]}, neutral", dict(zip(cocs, est[m]["neutral"])), "div")
             for t, m in zip("CDE", ("claude", "lite", "pro"))]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 7.4))
    axes = axes.ravel()
    div_norm = TwoSlopeNorm(vmin=-0.7, vcenter=0, vmax=0.7)
    all_s = {f["properties"].get("COCNUM"): cov.get(f["properties"].get("COCNUM"), 0) for f in feats}
    log_norm = LogNorm(vmin=1, vmax=max(all_s.values()) + 1)
    for ax, (title, vals, kind) in zip(axes, panels):
        cmap = plt.get_cmap("Purples" if kind == "log" else "RdBu_r")
        norm = log_norm if kind == "log" else div_norm
        if kind == "log":
            vals = {c: v + 1 for c, v in all_s.items()}
        patches, colors = [], []
        for f in feats:
            v = vals.get(f["properties"].get("COCNUM"))
            for ring in polygons(f["geometry"]):
                patches.append(Polygon(ring, closed=True))
                colors.append("#c9cdd3" if v is None else cmap(norm(v)))
        ax.add_collection(PatchCollection(patches, facecolor=colors, edgecolor="white", linewidths=0.3))
        ax.set_xlim(-124.6, -114.0)
        ax.set_ylim(32.4, 42.1)
        ax.set_aspect(1 / math.cos(math.radians(37)))
        ax.axis("off")
        ax.set_title(title, fontsize=9)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
                          fraction=0.045, pad=0.02, aspect=22)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
        if kind == "log":
            cb.set_ticks([1, 10, 100, 1000, 10000])
            cb.set_ticklabels(["0", "10", "100", "1k", "10k"])
    axes[5].axis("off")
    axes[5].text(0.02, 0.55, "Gray: no usable observed correlation\n(San Francisco, Long Beach and Imperial\n"
                 "have no qualifying fires; Nevada County's\nonly fire year in its count window is 2021).\n\n"
                 "Estimates are the mean of ten trials,\ncollected December 7, 2026, with the\nclarified prompt.",
                 fontsize=7.5, color="#4b5058", va="center", transform=axes[5].transAxes)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "v2_fig1_maps.png"))
    plt.close(fig)


def fig_models():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"width_ratios": [1.2, 1]})
    x = s + 1
    ax.scatter(x, truth, s=16, marker="D", color=GRAY, label="Observed r", zorder=2)
    for m in ("claude", "lite", "pro"):
        ax.scatter(x, est[m]["neutral"], s=17, color=COL[m], label=LAB[m], zorder=3, alpha=0.9)
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Structures destroyed, 2013-2024 (+1, log scale)")
    ax.set_ylabel("Correlation")
    ax.set_title("A. Neutral-prompt estimates vs. destruction")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    marks = {"baseline": "o", "neutral": "s", "pit_informed": "^", "anon_fixed": "D", "anon_neutral": "v"}
    for m in ("claude", "lite", "pro"):
        for a, _ in ARMS:
            e = est[m][a]
            bx.scatter(spear(e, s), spear(e, truth), marker=marks[a], s=34, color=COL[m],
                       edgecolors="white", linewidths=0.5, zorder=3)
    bx.scatter([spear(truth, s)], [1.0], marker="*", s=0)  # keep limits honest
    bx.axhline(0, color=INK, lw=0.8)
    bx.axvline(0, color=INK, lw=0.8)
    bx.set_xlim(-0.5, 0.9)
    bx.set_ylim(-0.2, 0.55)
    bx.set_xlabel("Rank correlation with structures destroyed")
    bx.set_ylabel("Rank agreement with observed r")
    bx.set_title("B. Every model and prompt condition")
    bx.grid(color=GRID, lw=0.6)
    bx.set_axisbelow(True)
    hs = [plt.Line2D([], [], marker=mk, ls="", color=INK, label=lab) for (a, lab), mk in
          zip(ARMS, marks.values())]
    bx.legend(handles=hs, frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "v2_fig2_models.png"))
    plt.close(fig)


def fig_contamination():
    rows = [  # (label, file, contaminated?)
        ("Clean call, empty folder, medium effort", "ai_estimates_claude_neutral_v1cli.json", False),
        ("Clean call, high effort", "ai_estimates_claude_neutral_v1cli_efforthigh.json", False),
        ("Clean call, sub-agent prompt text", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault.json", False),
        ("+ Claude Code system prompt", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault_ccsystem.json", False),
        ("+ prompt delivered as a file read", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault_ccsystem_viaread.json", False),
        ("Same call run inside the project folder", "ai_estimates_claude_neutral_v1cli_sublines_effortdefault_ccsystem_projctx.json", True),
        ("Sub-agent, Dec 7 (as in earlier batches)", "ai_estimates_claude_neutral_subagent_dec7.json", True),
        ("Sub-agent, Nov 15 batch", "ai_estimates_claude_named_nov15.json", True),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, (lab, fn, bad) in enumerate(rows):
        r = spear(means(fn), s)
        y = len(rows) - 1 - i
        ax.barh(y, r, color="#c2451a" if bad else COL["claude"], height=0.62)
        ax.text(r + 0.015, y, f"{r:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Rank correlation of Claude's estimates with structures destroyed")
    ax.set_title("Same model, prompt and day; only the setup differs")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "v2_fig3_contamination.png"))
    plt.close(fig)


fig_maps()
fig_models()
fig_contamination()
print("wrote", sorted(f for f in os.listdir(OUT) if f.startswith("v2_")))
