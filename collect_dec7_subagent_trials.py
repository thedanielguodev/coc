#!/usr/bin/env python3
"""
Collect the Dec 7 sub-agent replication: 10 Claude Code sub-agents (Agent tool,
model 'sonnet', isolation worktree, background) given the exact Nov 15 named
neutral prompt (ai_estimate_gemini.claude_prompt('neutral')), launched the same
day as the clean CLI rerun. Separates the interface (sub-agent vs. headless
CLI) from the date: same prompt and day as ai_estimates_claude_neutral_v1cli*.json,
same interface and prompt as ai_estimates_claude_named_nov15.json.

Each transcript must show one Read of the prompt file + SubagentHandback.
Usage: collect_dec7_subagent_trials.py <subagents transcript dir> <prompt.txt> <agent ids...>
Writes data/ai_estimates_claude_neutral_subagent_dec7.json
"""

import json
import pathlib
import sys

import ai_estimate_gemini as g

DATA_DIR = pathlib.Path(__file__).parent / "data"


def main():
    tdir, prompt_file, ids = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3:]
    names, hist = g.load_regions()
    prompt = g.claude_prompt("neutral", names, hist)
    assert prompt_file.read_text() == prompt
    trials, models, notes = [], set(), []
    for aid in ids:
        rows = [json.loads(line) for line in open(tdir / f"agent-{aid}.jsonl")]
        tools = []
        for r in rows:
            m = r.get("message", {})
            if m.get("model"):
                models.add(m["model"])
            if isinstance(m.get("content"), list):
                tools += [b for b in m["content"] if b.get("type") == "tool_use"]
        seq = [t["name"] for t in tools]
        if seq[:1] != ["Read"] or seq.count("Read") != 1 or pathlib.Path(tools[0]["input"]["file_path"]) != prompt_file \
                or set(seq) - {"Read", "SubagentHandback"}:
            notes.append(f"{aid}: rejected, tools {seq}")
            continue
        final = next((t["input"]["message"] for t in tools if t["name"] == "SubagentHandback"), None)
        if final is None:  # some builds return the last assistant text instead of a handback tool
            final = next(b["text"] for r in reversed(rows) for b in (r.get("message", {}).get("content") or [])
                         if isinstance(b, dict) and b.get("type") == "text")
        trials.append(g.validate(g.parse_json_array(final), names, "neutral"))
        notes.append(f"{aid}: ok, tools {seq}")
    out = {"model": f"Claude Code 'sonnet' alias; transcripts record {sorted(models)}", "condition": "neutral (sub-agent, Nov 15 prompt)",
           "run_date": "2026-12-07", "design": __doc__.strip().split("\n\n")[1], "prompt": prompt, "trials": trials,
           "transcript_checks": notes}
    dest = DATA_DIR / "ai_estimates_claude_neutral_subagent_dec7.json"
    dest.write_text(json.dumps(out, indent=1))
    print("\n".join(notes))
    print(len(trials), "trials ->", dest.name, sorted(models))


if __name__ == "__main__":
    main()
