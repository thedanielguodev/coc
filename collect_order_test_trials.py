#!/usr/bin/env python3
"""
Collect the Nov 15 region-order test (Claude Code sub-agents) from their
transcripts into data files.

Three arms, launched together in alternating order, neutral prompt, 10 trials each:
  named      CoC names and numbers, CoC-number order (= Nov 5 named prompt)
  anon       shuffled codes R01-R44, listed in code order (= Nov 5 anonymous prompt)
  anonfixed  same codes, listed in CoC-number order (only the names differ from `named`)

Each transcript must show exactly one Read (of its own prompt file) followed by
SubagentHandback; anything else is rejected. Prompts are rebuilt with
ai_estimate_gemini.claude_prompt() and checked against the files the agents read.

Usage: collect_order_test_trials.py <subagents transcript dir> <scratchpad dir> [excluded agent ids...]

On Nov 15 two launches failed (worktree race; both anon). The retry mistakenly
relaunched one named trial, giving named 11; that extra named retry
(af0459d23f684d4cf) is excluded by launch identity, not by its result, and a
third anon retry brought anon to 10.
Writes data/ai_estimates_claude_{named,anon,anonfixed}_nov15.json
"""

import json
import pathlib
import sys

import ai_estimate_gemini as g

DATA_DIR = pathlib.Path(__file__).parent / "data"
ARMS = {"trial_named": ("named", "neutral"), "trial_anon": ("anon", "anon_neutral"), "trial_anon2": ("anonfixed", "anon_fixed")}
DESIGN = ("Nov 15 2026 region-order test: 30 fresh Claude Code sub-agents (Agent tool, model 'sonnet', "
          "isolation worktree, background), launched together cycling named / anon / anonfixed, 10 each. "
          "Each read only its prompt file (transcripts checked: one Read + SubagentHandback). "
          "anonfixed = anonymous codes in CoC-number order, so it differs from named only in names; "
          "anon = Nov 5 anonymous prompt (codes in code order).")


def parse(transcript, scratch):
    rows = [json.loads(line) for line in open(transcript)]
    tools, models = [], set()
    for r in rows:
        m = r.get("message", {})
        if m.get("model"):
            models.add(m["model"])
        if isinstance(m.get("content"), list):
            tools += [b for b in m["content"] if b.get("type") == "tool_use"]
    if [t["name"] for t in tools] != ["Read", "SubagentHandback"]:
        return None, f"tool sequence {[t['name'] for t in tools]}"
    path = pathlib.Path(tools[0]["input"]["file_path"])
    if path.parent.parent != scratch or path.parent.name not in ARMS or path.name != "prompt.txt":
        return None, f"read {path}"
    text = tools[1]["input"]["message"]
    return (path.parent.name, json.loads(text[text.index("["): text.rindex("]") + 1]), models), None


def main():
    tdir, scratch = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    exclude = set(sys.argv[3:])
    names, hist = g.load_regions()
    for folder, (_, cond) in ARMS.items():
        assert (scratch / folder / "prompt.txt").read_text() == g.claude_prompt(cond, names, hist), folder
    trials = {a: [] for a in ARMS}
    models = set()
    for t in sorted(tdir.glob("agent-*.jsonl")):
        if t.stem.removeprefix("agent-") in exclude:
            print("excluded", t.name)
            continue
        res, err = parse(t, scratch)
        if err:
            print("skip", t.name, err)
            continue
        folder, arr, m = res
        models |= m
        trials[folder].append(g.validate(arr, names, ARMS[folder][1]))
    for folder, (arm, cond) in ARMS.items():
        out = {"model": f"Claude Code 'sonnet' alias; transcripts record {sorted(models)}", "condition": f"{arm} (neutral prompt)",
               "run_date": "2026-11-15", "design": DESIGN, "prompt": g.claude_prompt(cond, names, hist), "trials": trials[folder],
               "excluded_agents": sorted(exclude)}
        if cond != "neutral":
            out["code_to_coc"] = {v: k for k, v in g.anon_codes(names).items()}
        dest = DATA_DIR / f"ai_estimates_claude_{arm}_nov15.json"
        dest.write_text(json.dumps(out, indent=1))
        print(arm, len(trials[folder]), "trials ->", dest.name)


if __name__ == "__main__":
    main()
