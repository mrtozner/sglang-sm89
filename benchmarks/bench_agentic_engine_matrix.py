#!/usr/bin/env python3
"""Compare stock SGLang, sglang-sm89, and vLLM on the same tool trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from bench_agentic_tool_chain import (
    ANSWER_SCHEMA,
    ARMS,
    CALL_SCHEMA,
    GROUPS,
    MAX_TOKENS,
    PHASES,
    SYSTEM_INSTRUCTIONS,
    TOOL_CATALOG,
    _p95,
    encode_compact,
    run_workload,
    summarize,
)

ENGINES = ("sglang-stock", "sglang-sm89", "vllm")
URL_ARGS = ("stock_url", "overlay_url", "vllm_url")
FORMAT = "sm89-agentic-engine-matrix-v1"


def engine_order(seed: int, round_index: int) -> list[str]:
    engines = list(ENGINES)
    random.Random(seed).shuffle(engines)
    offset = round_index % len(engines)
    return engines[offset:] + engines[:offset]


def validate_endpoint(base_url: str, model: str, timeout: float) -> str:
    url = urlsplit(base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Expected an HTTP(S) server URL without credentials, query or fragment")
    base_url = base_url.rstrip("/")
    with urllib.request.urlopen(base_url + "/v1/models", timeout=timeout) as response:
        served_ids = {m["id"] for m in json.load(response)["data"]}
    if model not in served_ids:
        raise ValueError(f"{base_url} does not serve {model!r}. Found {sorted(served_ids)!r}.")
    return base_url


def summarize_engine(runs: list[dict], temperatures: list[float]) -> dict:
    trials = [trial for run in runs for trial in run["trials"]]
    waves = [wave for run in runs for wave in run["waves"]]
    summary = summarize(trials, temperatures)
    for temperature in temperatures:
        for arm in ARMS:
            arm_trials = [t for t in trials if t["temperature"] == temperature and t["arm"] == arm]
            arm_waves = [w for w in waves if w["temperature"] == temperature and w["arm"] == arm]
            for group in GROUPS:
                row = summary[f"temp_{temperature}"][arm][group]
                group_waves = arm_waves if group == "all_groups" else [
                    w for w in arm_waves if (w["iteration"] == 0) == (group == "initial_group")
                ]
                group_trials = arm_trials if group == "all_groups" else [
                    t for t in arm_trials if t["cache_phase"] == group
                ]
                elapsed_ms = sum(w["wall_ms"] for w in group_waves)
                row["wave_wall_ms"] = round(elapsed_ms, 3)
                row["valid_tasks_per_s"] = round(
                    row["exact_match_trajectories"] * 1000 / elapsed_ms, 3
                )
                for phase in PHASES:
                    row[phase]["wall_ms_p95"] = _p95([t["phases"][phase]["wall_ms"] for t in group_trials])
    return summary


def build_report(config: dict, runs: dict, *, require_complete: bool = False) -> dict:
    expected = {(concurrency, index) for concurrency in config["concurrencies"] for index in range(config["rounds"])}
    report = {
        "format": FORMAT,
        "config": config,
        "engine_order": [engine_order(config["seed"], i) for i in range(config["rounds"])],
        "runs": runs,
        "summary": {},
    }
    for engine in ENGINES:
        engine_runs = runs.get(engine, [])
        cells = {(run["concurrency"], run["round"]) for run in engine_runs}
        if len(cells) != len(engine_runs) or not cells <= expected:
            raise ValueError(f"{engine} has duplicate or unexpected concurrency/round cells")
        if require_complete and cells != expected:
            raise ValueError(f"{engine} is missing concurrency/round cells: {sorted(expected - cells)}")
        if config["dry_run"] or not engine_runs:
            continue
        report["summary"][engine] = {
            str(concurrency): summarize_engine(
                [run for run in engine_runs if run["concurrency"] == concurrency],
                config["temperatures"],
            )
            for concurrency in config["concurrencies"]
            if any(run["concurrency"] == concurrency for run in engine_runs)
        }
    return report


def merge_reports(paths: list[str]) -> dict:
    config = None
    runs = {engine: [] for engine in ENGINES}
    for path in paths:
        part = json.loads(Path(path).read_text(encoding="utf-8"))
        if part.get("format") != FORMAT:
            raise ValueError(f"{path} is not an engine-matrix report")
        if config is None:
            config = part["config"]
        elif part["config"] != config:
            raise ValueError(f"{path} has a different matrix configuration")
        for engine, engine_runs in part["runs"].items():
            runs[engine].extend(engine_runs)
    return build_report(config, runs, require_complete=True)


def collect(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    try:
        temps = [float(value) for value in args.temps.split(",")]
        concurrencies = [int(value) for value in args.concurrency.split(",")]
    except ValueError:
        parser.error("Use comma-separated numeric --temps and --concurrency values")
    if not all(math.isfinite(t) and 0 <= t <= 2 for t in temps) or len(set(temps)) != len(temps):
        parser.error("--temps must contain distinct values between 0 and 2")
    if len({round(t * 100) for t in temps}) != len(temps):
        parser.error("--temps must use distinct hundredths for isolated prompt namespaces")
    if min(concurrencies) < 1 or max(concurrencies) > 99 or len(set(concurrencies)) != len(concurrencies):
        parser.error("--concurrency must contain distinct integers from 1 to 99")
    if args.pairs < 1 or not 2 <= args.iterations <= 99 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Use --pairs >= 1, 2 <= --iterations <= 99, and --timeout > 0")
    if args.rounds < 1 or (args.round is not None and not 0 <= args.round < args.rounds):
        parser.error("--rounds must be positive; --round is zero-based and must fall within --rounds")
    if not args.dry_run and (not args.model or not args.run_id):
        parser.error("Live runs require a shared --model ID and --run-id")

    model = args.model or "dry-run-model"
    run_id = args.run_id or "dry-" + uuid.uuid4().hex[:12]
    selected = (args.engine,) if args.engine else ENGINES
    endpoints = dict(zip(ENGINES, (getattr(args, name) for name in URL_ARGS)))
    if not args.dry_run:
        if any(not endpoints[engine] for engine in selected):
            parser.error("Provide the endpoint URL for each selected engine")
        if len({endpoints[engine].rstrip("/") for engine in selected}) != len(selected):
            parser.error("Use distinct URLs, or collect one engine at a time with --engine")
        for engine in selected:
            endpoints[engine] = validate_endpoint(endpoints[engine], model, args.timeout)

    config = {
        "cache_strategy": "isolated_prompt_namespaces",
        "concurrencies": concurrencies,
        "dry_run": args.dry_run,
        "enable_thinking": args.enable_thinking,
        "iterations": args.iterations,
        "max_completion_tokens": MAX_TOKENS,
        "model": model,
        "prompt_and_schema_sha256": hashlib.sha256(encode_compact({
            "system": SYSTEM_INSTRUCTIONS,
            "catalog": TOOL_CATALOG,
            "call_schema": CALL_SCHEMA,
            "answer_schema": ANSWER_SCHEMA,
        }).encode("utf-8")).hexdigest(),
        "pairs": args.pairs,
        "rounds": args.rounds,
        "run_id": run_id,
        "seed": args.seed,
        "temperatures": temps,
        "timeout_s": args.timeout,
    }
    runs = {engine: [] for engine in selected}
    indices = range(args.rounds) if args.round is None else (args.round,)
    for index in indices:
        for concurrency in concurrencies:
            for engine in engine_order(args.seed, index):
                if engine not in runs:
                    continue
                base_url = endpoints[engine]
                workload = argparse.Namespace(
                    base_url=base_url,
                    concurrency=concurrency,
                    dry_run=args.dry_run,
                    enable_thinking=args.enable_thinking,
                    iterations=args.iterations,
                    model=model,
                    no_flush_cache=True,
                    pairs=args.pairs,
                    run_id=f"{run_id}-r{index:03d}-c{concurrency:02d}",
                    seed=args.seed + index,
                    timeout=args.timeout,
                    url=base_url + "/v1/chat/completions" if base_url else None,
                )
                trials, arm_orders, waves = run_workload(workload, temps)
                runs[engine].append({
                    "arm_orders": arm_orders,
                    "base_url": base_url,
                    "concurrency": concurrency,
                    "round": index,
                    "trials": trials,
                    "waves": [] if args.dry_run else waves,
                })
    return build_report(config, runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="Optional JSON output path")
    parser.add_argument("--merge", nargs="+", metavar="REPORT", help="Merge one-engine/round reports")
    parser.add_argument("--engine", choices=ENGINES, help="Select one engine for serial single-GPU runs")
    parser.add_argument("--stock-url")
    parser.add_argument("--overlay-url")
    parser.add_argument("--vllm-url")
    parser.add_argument("--model", help="Shared /v1/models ID configured on all engines")
    parser.add_argument("--run-id", help="Fresh identifier shared by all arms and rounds of one comparison")
    parser.add_argument("--concurrency", default="1,4,8")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--round", type=int, help="Collect one zero-based round")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1741, help="Seed for task fixtures and execution order")
    parser.add_argument("--temps", default="0.0,0.6")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        report = merge_reports(args.merge) if args.merge else collect(args, parser)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    encoded = json.dumps(report, indent=2)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    if not report["config"]["dry_run"] and any(
        not phase["exact_match"]
        for runs in report["runs"].values()
        for run in runs
        for trial in run["trials"]
        for phase in trial["phases"].values()
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
