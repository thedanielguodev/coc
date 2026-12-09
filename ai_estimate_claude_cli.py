#!/usr/bin/env python3
"""
Dec 2026 clean rerun of the Claude arm (reviewer points on blinding, model
version, and prompt/benchmark mismatch).

Each trial is one headless Claude Code call (`claude -p`) with:
  - a pinned model ID (--model claude-sonnet-5-5), checked against the
    model the response reports,
  - every tool disabled (--tools ""), no MCP servers, no settings files,
    no session saved, and a one-line system prompt,
  - an empty working directory outside the repo, so there is nothing to read
    even in principle,
  - the same prompt text Gemini receives (ai_estimate_gemini.build_prompt with
    clarified=True), so the two models no longer differ by two extra lines.

Claude Code does not expose temperature, so sampling uses its default; the
effort level is set explicitly and recorded. No ANTHROPIC_API_KEY is needed
(subscription login).

Conditions are launched interleaved (baseline, neutral, pit_informed,
anon_fixed, anon_neutral, baseline, ...) so every arm shares one model version
and one day. Resumable: trials already saved for the same model/prompt are kept.

Usage: python ai_estimate_claude_cli.py [--trials 10] [--workers 4]
Output: data/ai_estimates_claude_<condition>_v2.json
"""

import argparse
import itertools
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import ai_estimate_gemini as g

DATA_DIR = pathlib.Path(__file__).parent / "data"
MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
SYSTEM = "Answer the user's message."
CONDITIONS = ["baseline", "neutral", "pit_informed", "anon_fixed", "anon_neutral"]
CLEAN_DIR = pathlib.Path("/private/tmp/claude-501/clean_run")


def find_cli():
    if os.environ.get("CLAUDE_CLI"):
        return os.environ["CLAUDE_CLI"]
    hits = sorted(pathlib.Path.home().glob(".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"))
    if not hits:
        sys.exit("Claude Code binary not found; set CLAUDE_CLI")
    return str(hits[-1])


DEFAULT_SYSTEM = False  # --default-system: keep Claude Code's own system prompt (diagnostic)
PROJECT_CONTEXT = False  # --project-context: run inside the repo with settings on, so CLAUDE.md loads (contamination test)
PROJECT_DIR = pathlib.Path(__file__).parent / ".claude" / "worktrees" / "ctx_test"
VIA_READ = False  # --via-read: put the prompt in a file and have the model Read it, as the sub-agents did (diagnostic)
READ_INSTRUCTION = ("Read the file {path} and follow its instructions exactly. Do not read any other file. "
                    "Your final message must be only the JSON array it asks for.")


def cli_args(cli, effort=EFFORT):
    eff = ["--effort", effort] if effort != "default" else []
    sysp = [] if DEFAULT_SYSTEM else ["--system-prompt", SYSTEM]
    tools = ["--tools", "Read", "--allowedTools", "Read"] if VIA_READ else ["--tools", ""]
    srcs = [] if PROJECT_CONTEXT else ["--setting-sources", ""]
    return [cli, "-p", "--model", MODEL, *eff, *tools, "--strict-mcp-config",
            *srcs, *sysp, "--no-session-persistence",
            "--output-format", "json"]


def call(cli, prompt, effort=EFFORT):
    run_dir = PROJECT_DIR if PROJECT_CONTEXT else CLEAN_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    if VIA_READ:
        f = run_dir / "prompt.txt"
        if not f.exists() or f.read_text() != prompt:
            f.write_text(prompt)
        prompt = READ_INSTRUCTION.format(path=f)
    proc = subprocess.run(cli_args(cli, effort), input=prompt, capture_output=True, text=True,
                          cwd=run_dir, timeout=1200)
    if proc.returncode != 0:
        raise RuntimeError(f"cli exit {proc.returncode}: {proc.stderr[-400:]}")
    out = json.loads(proc.stdout)
    if out.get("is_error"):
        raise RuntimeError(f"cli error: {str(out.get('result'))[:400]}")
    usage = out.get("modelUsage", {})
    if MODEL not in usage:
        raise RuntimeError(f"unexpected model(s) {list(usage)}")
    return out["result"], {
        "model_reported": MODEL,
        "num_turns": out.get("num_turns"),
        "output_tokens": usage[MODEL].get("outputTokens"),
        "thinking_tokens": usage[MODEL].get("thinkingTokens"),
        "duration_ms": out.get("duration_ms"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--v1", action="store_true",
                    help="control: original (unclarified) prompts, same CLI setup -> *_v1cli.json")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--effort", default=EFFORT, help="low|medium|high|xhigh|max|default (omit the flag)")
    ap.add_argument("--subagent-lines", action="store_true",
                    help="with --v1: use the exact sub-agent prompt text (claude_prompt: two extra lines)")
    ap.add_argument("--default-system", action="store_true",
                    help="diagnostic: keep Claude Code's default system prompt instead of the one-line one")
    ap.add_argument("--project-context", action="store_true", help="contamination test: run inside the repo so CLAUDE.md loads")
    ap.add_argument("--via-read", action="store_true", help="diagnostic: deliver the prompt as a file the model Reads")
    args = ap.parse_args()
    global DEFAULT_SYSTEM, VIA_READ, PROJECT_CONTEXT
    DEFAULT_SYSTEM, VIA_READ, PROJECT_CONTEXT = args.default_system, args.via_read, args.project_context
    clarified, tag = (False, "v1cli") if args.v1 else (True, "v2")
    if args.subagent_lines:
        tag += "_sublines"
    if args.effort != EFFORT:
        tag += f"_effort{args.effort}"
    if args.default_system:
        tag += "_ccsystem"
    if args.via_read:
        tag += "_viaread"
    if args.project_context:
        tag += "_projctx"
    conds = args.conditions
    cli = find_cli()
    version = subprocess.run([cli, "--version"], capture_output=True, text=True).stdout.strip()
    names, history = g.load_regions()
    build = g.claude_prompt if args.subagent_lines else (lambda c, n, h: g.build_prompt(c, n, h, clarified=clarified))
    prompts = {c: build(c, names, history) for c in conds}
    lock = threading.Lock()

    state = {}
    for c in conds:
        dest = DATA_DIR / f"ai_estimates_claude_{c}_{tag}.json"
        prev = json.loads(dest.read_text()) if dest.exists() else {}
        keep = prev.get("model") == MODEL and prev.get("prompt") == prompts[c]
        state[c] = {"dest": dest, "trials": prev.get("trials", []) if keep else [],
                    "meta": prev.get("trial_meta", []) if keep else [], "failed_attempts": prev.get("failed_attempts", 0) if keep else 0}

    # interleaved job list: one slot per missing trial, cycling through conditions
    jobs = []
    for i in range(args.trials):
        for c in conds:
            if len(state[c]["trials"]) + sum(1 for j in jobs if j == c) < args.trials:
                jobs.append(c)

    def save(c):
        s = state[c]
        s["dest"].write_text(json.dumps({
            "model": MODEL,
            "condition": c,
            "run_date": time.strftime("%Y-%m-%d"),
            "prompt_version": "v2_clarified" if clarified else "v1 (original prompt, same text Gemini received)",
            "design": ("batched: all 44 CoCs in one request per trial; each trial a separate headless Claude Code "
                       "call from an empty directory outside the repo, all tools disabled, no MCP, no settings, "
                       "no saved session; conditions launched interleaved"),
            "client": f"Claude Code {version} (`claude -p`, subscription login, no ANTHROPIC_API_KEY)",
            "flags": cli_args("claude", args.effort)[1:],
            "system_prompt": "Claude Code default" if DEFAULT_SYSTEM else SYSTEM,
            "effort": args.effort,
            "temperature": "Claude Code default (not exposed by the CLI)",
            "prompt": prompts[c],
            "trials": s["trials"],
            "trial_meta": s["meta"],
            "failed_attempts": s["failed_attempts"],
        }, indent=1))

    def work(c):
        for attempt in range(4):
            try:
                text, meta = call(cli, prompts[c], args.effort)
                trial = g.validate(g.parse_json_array(text), names, c)
            except (ValueError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as err:
                print(f"  {c}: attempt {attempt + 1} failed ({str(err)[:200]})", file=sys.stderr)
                with lock:
                    state[c]["failed_attempts"] += 1
                time.sleep(10)
                continue
            with lock:
                state[c]["trials"].append(trial)
                state[c]["meta"].append(meta)
                save(c)
                mean = sum(r["estimated_correlation"] for r in trial) / len(trial)
                print(f"  {c} trial {len(state[c]['trials'])}/{args.trials}: mean {mean:+.3f} "
                      f"({meta['duration_ms'] / 1000:.0f}s)", flush=True)
            return
        print(f"  {c}: gave up on one trial", file=sys.stderr)

    print(f"{len(jobs)} trials to run with {version}, model {MODEL}, effort {EFFORT}", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, jobs))
    for c in conds:
        print(f"{c}: {len(state[c]['trials'])} trials -> {state[c]['dest'].name}")


if __name__ == "__main__":
    main()
