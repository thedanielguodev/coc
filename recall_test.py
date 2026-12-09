#!/usr/bin/env python3
"""
Recall test (Dec 2026 review): do the models know each CoC's HUD PIT counts
from training? If so, agreement with the observed ranking may come from
memorized outcome data rather than reasoning.

Each trial gives the model only the 44 CoC names and numbers (no fire data, no
mention of wildfire) and asks for its best estimate of the total PIT count for
every year 2007-2024. Same clean setups as the main rerun:
  --model claude   headless Claude Code, pinned claude-sonnet-5-5, no tools,
                   empty dir outside the repo (ai_estimate_claude_cli.call)
  --model <gemini id>  Gemini Interactions API, temperature 1.0

Usage: recall_test.py --model claude --trials 5
       recall_test.py --model gemini-3.1-pro-preview --trials 3
Output: data/recall_<label>.json
"""

import argparse
import json
import os
import pathlib
import sys
import time

import ai_estimate_gemini as g

DATA_DIR = pathlib.Path(__file__).parent / "data"
YEARS = list(range(2007, 2025))

PROMPT_HEAD = (
    "You are participating in a research study on what AI models know about U.S. homelessness data. "
    "Below are the 44 California Continuums of Care (CoCs). For each one, give your best estimate of the "
    "total number of people counted as homeless in HUD's annual Point-in-Time (PIT) count for every year "
    "from 2007 to 2024. If you are unsure, still give your best estimate; do not leave any year out."
)
OUTPUT = (
    'Return ONLY a JSON array with one object per CoC, in the order given, with exactly these keys:\n'
    '"coc_number" (string), "counts" (object mapping each year "2007" to "2024" to an integer).'
)


def build_prompt():
    names, _ = g.load_regions()
    lines = "\n".join(f"{c}: {names[c]}" for c in sorted(names))
    return f"{PROMPT_HEAD}\n\n{lines}\n\n{OUTPUT}", names


def validate(arr, names):
    got = {r["coc_number"]: r for r in arr if isinstance(r, dict) and "counts" in r}
    missing = set(names) - set(got)
    if missing:
        raise ValueError(f"missing CoCs: {sorted(missing)[:5]}")
    out = []
    for c in sorted(names):
        counts = {str(y): float(got[c]["counts"][str(y)]) for y in YEARS}
        out.append({"coc_number": c, "counts": counts})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'claude' or a Gemini model id")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()
    prompt, names = build_prompt()
    label = "claude-sonnet-5-5" if args.model == "claude" else args.model
    dest = DATA_DIR / f"recall_{label}.json"
    prev = json.loads(dest.read_text()) if dest.exists() else {}
    trials = prev.get("trials", []) if prev.get("prompt") == prompt else []
    if args.model == "claude":
        import ai_estimate_claude_cli as cc
        cli = cc.find_cli()
        ask = lambda: g.parse_json_array(cc.call(cli, prompt)[0])
        setup = "headless Claude Code (claude -p), claude-sonnet-5-5, no tools, no settings, empty dir outside repo, effort medium"
        temp = "Claude Code default (not exposed)"
    else:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            import getpass
            key = getpass.getpass("Paste your Gemini API key (input hidden): ").strip()
        ask = lambda: g.call_gemini(args.model, prompt, key, temperature=1.0)
        setup = "Gemini Interactions API"
        temp = 1.0
    while len(trials) < args.trials:
        for attempt in range(3):
            try:
                trials.append(validate(ask(), names))
                break
            except (ValueError, KeyError, TypeError, RuntimeError) as err:
                print(f"  attempt {attempt + 1} failed: {str(err)[:150]}", file=sys.stderr)
        else:
            sys.exit("trial failed three times")
        dest.write_text(json.dumps({"model": label, "setup": setup, "temperature": temp,
                                    "run_date": time.strftime("%Y-%m-%d"), "prompt": prompt,
                                    "trials": trials}, indent=1))
        print(f"  {label} trial {len(trials)}/{args.trials} saved", flush=True)
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
