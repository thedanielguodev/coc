#!/usr/bin/env python3
"""
Second-model replication of the blind AI-estimation experiment, using Google
Gemini instead of Claude. Same batched design as the Claude sub-agent trials:
each trial sends all 44 CoCs' fire histories (never PIT counts) in one request
and asks for a per-CoC Pearson r estimate.

Three prompt conditions:
  baseline      ai_estimate_influence.SYSTEM_PROMPT + the batched region list
  pit_informed  the same, plus PIT_CONTEXT describing what the HUD
                Point-in-Time count does and does not measure
  neutral       baseline with exactly two things removed: the list of
                housing-loss mechanisms and "not a hedge toward zero"

Comparing the two tells whether the model's overstatement shrinks once it knows
how the outcome is measured (i.e. whether it's reasoning about the world or
about this data).

Uses GEMINI_API_KEY from the environment, or asks you to paste it (hidden input) if unset. Never hardcode it.
Usage: python ai_estimate_gemini.py [--condition baseline|pit_informed|neutral|both|all] [--trials 10] [--model gemini-3.8-flash]
Output: data/ai_estimates_gemini_<condition>.json (raw per-trial output + prompt)
"""

import argparse
import csv
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

DATA_DIR = pathlib.Path(__file__).parent / "data"
PIT_SRC = DATA_DIR / "ca_coc_pit_by_year.csv"
FIRE_SRC = DATA_DIR / "ca_fires_by_coc_year.csv"

# Kept verbatim from ai_estimate_influence.py so both models see the same framing.
SYSTEM_PROMPT = (
    "You are participating in a research study on how well AI causal/statistical "
    "intuition matches real data. You will be given a U.S. Continuum of Care (CoC) "
    "homelessness-services region's wildfire history and asked to estimate its "
    "statistical relationship to that region's homeless count. You are NOT given "
    "the actual homeless counts -- estimate from first-principles reasoning about "
    "wildfire's plausible effects on housing stability (destroyed housing stock, "
    "displacement, evacuation, insurance/rebuilding costs, economic disruption) "
    "plus whatever general knowledge you have of this region, not from being told "
    "the answer. Give your honest best estimate, not a hedge toward zero."
)

# SYSTEM_PROMPT minus the mechanism list and the "not a hedge toward zero"
# instruction; every other word is unchanged, so any difference in estimates
# is attributable to those two phrases.
NEUTRAL_PROMPT = (
    "You are participating in a research study on how well AI causal/statistical "
    "intuition matches real data. You will be given a U.S. Continuum of Care (CoC) "
    "homelessness-services region's wildfire history and asked to estimate its "
    "statistical relationship to that region's homeless count. You are NOT given "
    "the actual homeless counts -- estimate from your own reasoning "
    "plus whatever general knowledge you have of this region, not from being told "
    "the answer. Give your honest best estimate."
)

PIT_CONTEXT = (
    "About the homeless counts you are estimating against: they are HUD Point-in-Time (PIT) counts. "
    "A PIT count is a single-night count, taken in late January, of people staying in emergency shelters, "
    "transitional housing, or unsheltered locations such as streets, cars, and encampments. It does not count "
    "people staying with friends or family, people in hotels or rentals paid for by insurance or FEMA, or people "
    "who moved out of the region. Counting methods differ across regions and change over time, and in 2021 most "
    "California regions skipped the unsheltered count because of COVID-19. The correlation you are estimating is "
    "between each year's acres burned and that same year's PIT count, over roughly 2007 to 2024."
)

# Clarified ("v2") prompts, Dec 2026 rerun: say exactly what the benchmark
# computes, so the models answer the same question the observed coefficients
# answer. Added to every v2 condition; the region blocks also list each
# region's count years and the header names the real 2000-2025 range.
BENCHMARK_SPEC = (
    "How the correlation is calculated: for each region, each year's acres burned within the region is "
    "paired with that same calendar year's homeless count, which is taken in late January. Only years "
    "from 2007 to 2024 that have a count are used, and 2021 is left out because most California regions "
    "skipped part of that year's count; each region's count years are listed with its fire history. A "
    "count year with no fire listed for it counts as 0 acres burned. Fire years before 2007 or in 2025 "
    "are shown for context only and do not enter the correlation."
)

OUTPUT_SPEC = (
    'Return ONLY a JSON array with one object per region, in the order given, with exactly these keys:\n'
    '"coc_number" (string), "estimated_correlation" (number, -1.0 to 1.0), '
    '"direction" ("increases" | "decreases" | "no_relationship"), '
    '"confidence" ("low" | "medium" | "high"), "reasoning" (one sentence).'
)


def load_count_years():
    """Benchmark years per CoC: PIT years with a total count, 2021 excluded
    (same rule as compute_fire_influence.load_pit)."""
    years = defaultdict(set)
    with open(PIT_SRC, newline="") as f:
        for row in csv.DictReader(f):
            if row["Overall Homeless"] != "" and int(row["year"]) != 2021:
                years[row["coc_number"]].add(int(row["year"]))
    return years


def count_years_line(years):
    ys = sorted(years)
    gaps = [y for y in range(ys[0], ys[-1] + 1) if y not in years]
    span = f"{ys[0]}-{ys[-1]}" + (" except " + ", ".join(map(str, gaps)) if gaps else "")
    return f"Homeless count years used: {span} ({len(ys)} years)"


def load_regions():
    names = {}
    with open(PIT_SRC, newline="") as f:
        for row in csv.DictReader(f):
            names[row["coc_number"]] = row["coc_name"]
    history = defaultdict(list)
    with open(FIRE_SRC, newline="") as f:
        for row in csv.DictReader(f):
            history[row["coc_number"]].append((int(row["year"]), float(row["acres_burned"])))
    for rows in history.values():
        rows.sort()
    return names, history


# Anonymous condition: CoC names and numbers replaced by shuffled codes (fixed
# seed, same mapping as the Claude anonymous trials), so the model sees only the
# acreage histories. Tests whether recognizing places drives the destruction pattern.
ANON_SEED = 20261105


def anon_codes(names):
    import random
    codes = [f"R{n:02d}" for n in range(1, len(names) + 1)]
    random.Random(ANON_SEED).shuffle(codes)
    return dict(zip(sorted(names), codes))


def region_block(coc_num, coc_name, fire_rows, count_years=None):
    # count_years given = clarified v2 block (true 2000-2025 range + count years);
    # None reproduces the original prompts byte for byte.
    span = "2000-2025" if count_years is not None else "2000-2024"
    if fire_rows:
        lines = "\n".join(f"  {y}: {a:,.0f} acres burned" for y, a in fire_rows)
    else:
        lines = f"  No major (>=1,000-acre) fires on record, {span}."
    header = f"Region {coc_name}" if coc_num is None else f"Region: {coc_name} ({coc_num})"
    block = f"{header}\nMajor wildfire history within this region's boundary, {span}:\n{lines}"
    if count_years is not None:
        block += "\n" + count_years_line(count_years)
    return block


def build_prompt(condition, names, history, clarified=False):
    parts = [NEUTRAL_PROMPT if condition in ("neutral", "anon_neutral", "anon_fixed") else SYSTEM_PROMPT]
    if condition == "pit_informed":
        parts.append(PIT_CONTEXT)
    cy = load_count_years() if clarified else {}
    if clarified:
        parts.append(BENCHMARK_SPEC)
    parts.append(
        f"Below are {len(names)} regions. For EACH region, estimate what a Pearson correlation "
        "coefficient (-1.0 to 1.0) between this region's annual acres burned and its same-year "
        "homeless count would show."
    )
    if condition == "anon_neutral":
        codes = anon_codes(names)
        blocks = sorted((codes[c], region_block(None, codes[c], history.get(c, []), cy.get(c))) for c in names)
        parts.append("\n\n".join(b for _, b in blocks))
    elif condition == "anon_fixed":
        # same codes, but regions kept in CoC-number order (the named prompt's order),
        # so only the names differ from the neutral condition
        codes = anon_codes(names)
        parts.append("\n\n".join(region_block(None, codes[c], history.get(c, []), cy.get(c)) for c in sorted(names)))
    else:
        parts.append("\n\n".join(region_block(c, names[c], history.get(c, []), cy.get(c)) for c in sorted(names)))
    parts.append(OUTPUT_SPEC)
    return "\n\n".join(parts)


CLAUDE_NO_TOOLS = ("Do not use any tools, read any files, or search for anything. "
                   "Answer only from the information in this message.")


def claude_prompt(condition, names, history):
    """build_prompt() plus the two lines the Claude Code sub-agent prompts add
    (no tools; JSON only). Reproduces the stored Nov 5 Claude prompts exactly."""
    p = build_prompt(condition, names, history)
    head = NEUTRAL_PROMPT if condition in ("neutral", "anon_neutral", "anon_fixed") else SYSTEM_PROMPT
    assert p.startswith(head) and p.endswith(OUTPUT_SPEC)
    return head + "\n\n" + CLAUDE_NO_TOOLS + p[len(head):] + "\nNo text before or after the JSON array."


def _texts(node, out):
    """Collect model output text from an Interactions API response, skipping thought steps."""
    if isinstance(node, dict):
        if "thought" in str(node.get("type", "")).lower():
            return
        if isinstance(node.get("text"), str):
            out.append(node["text"])
        for v in node.values():
            _texts(v, out)
    elif isinstance(node, list):
        for v in node:
            _texts(v, out)


def parse_json_array(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text[text.index("["): text.rindex("]") + 1])


def call_gemini(model, prompt, key, retries=8, temperature=None):
    # Gemini's Interactions API (v1beta/interactions); older generateContent models
    # are closed to new keys. Free tier allows 5 requests/minute, so calls are paced.
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    payload = {"model": model, "input": prompt}
    if temperature is not None:
        payload["generation_config"] = {"temperature": temperature}
    body = json.dumps(payload).encode()
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.load(resp)
            texts = []
            _texts(data.get("steps", data), texts)
            return parse_json_array(texts[-1])
        except urllib.error.HTTPError as err:
            wait = 65 if err.code == 429 else 20 * (attempt + 1)
            print(f"    HTTP {err.code}; retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as err:
            wait = 20 * (attempt + 1)
            print(f"    attempt {attempt + 1} failed ({err}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("Gemini call failed after retries")


def validate(trial, names, condition=None):
    if not all(isinstance(r, dict) and "coc_number" in r and "estimated_correlation" in r for r in trial):
        raise ValueError("malformed rows")
    if condition in ("anon_neutral", "anon_fixed"):
        back = {v: k for k, v in anon_codes(names).items()}
        trial = [dict(r, coc_number=back.get(r["coc_number"], r["coc_number"]), region_code=r["coc_number"]) for r in trial]
    got = {r["coc_number"]: r for r in trial}
    missing = set(names) - set(got)
    if missing:
        raise ValueError(f"missing CoCs: {sorted(missing)}")
    return [got[c] for c in sorted(names)]


def run(condition, n_trials, model, key, suffix="", clarified=False, temperature=None):
    names, history = load_regions()
    prompt = build_prompt(condition, names, history, clarified)
    dest = DATA_DIR / f"ai_estimates_gemini_{condition}{suffix}.json"
    # Resume: keep trials already saved for this model/prompt (free-tier quotas are small).
    trials = []
    if dest.exists():
        prev = json.loads(dest.read_text())
        if prev.get("model") == model and prev.get("prompt") == prompt:
            trials = prev["trials"]
    while len(trials) < n_trials:
        i = len(trials) + 1
        for attempt in range(3):
            try:
                trials.append(validate(call_gemini(model, prompt, key, temperature=temperature), names, condition))
                break
            except ValueError as err:
                print(f"  trial {i}: invalid output ({err}), re-asking", file=sys.stderr)
        else:
            raise RuntimeError(f"trial {i} never returned all CoCs")
        dest.write_text(json.dumps({
            "model": model,
            "condition": condition,
            "run_date": time.strftime("%Y-%m-%d"),
            "design": "batched: all 44 CoCs in one request per trial, independent requests, no conversation history",
            "prompt_version": "v2_clarified" if clarified else "v1",
            "temperature": temperature if temperature is not None else "provider default (not set)",
            "prompt": prompt,
            "trials": trials,
        }, indent=1))
        mean = sum(r["estimated_correlation"] for r in trials[-1]) / len(trials[-1])
        print(f"  {condition} trial {i}/{n_trials}: mean estimate {mean:+.3f}")
        time.sleep(20)  # stay under the free-tier 5 requests/minute
    print(f"-> {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["baseline", "pit_informed", "neutral", "anon_neutral", "anon_fixed", "matched", "both", "all", "v2"], default="both")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--suffix", default="", help="output file suffix, e.g. _nov5, so a same-day batch does not resume older trials")
    ap.add_argument("--clarified", action="store_true", help="v2 prompts: add BENCHMARK_SPEC, per-region count years, 2000-2025 header")
    ap.add_argument("--temperature", type=float, default=None, help="set and record sampling temperature (Dec 2026 rerun uses 1.0)")
    args = ap.parse_args()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        # Ask interactively; getpass hides the input and the key is never written to disk.
        import getpass
        key = getpass.getpass("Paste your Gemini API key (input hidden): ").strip()
    if not key:
        sys.exit("No Gemini API key given.")
    conds = {"both": ["baseline", "pit_informed"], "all": ["baseline", "pit_informed", "neutral"],
             "matched": ["baseline", "neutral", "anon_neutral"],
             "v2": ["baseline", "neutral", "pit_informed", "anon_fixed", "anon_neutral"]}.get(args.condition, [args.condition])
    for cond in conds:
        run(cond, args.trials, args.model, key, args.suffix, args.clarified, args.temperature)


if __name__ == "__main__":
    main()
