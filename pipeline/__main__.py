"""python -m pipeline {plan,run,analyze}."""

import argparse
import math
from pathlib import Path

from .artifacts import dumps, file_lock
from .protocol import load_cases
from .study import analyse, load_config, plan, run


def main():
    parser = argparse.ArgumentParser(description="Paired semantic-preservation audit.")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run"):
        p = sub.add_parser(command)
        p.add_argument(
            "-n",
            "--n",
            type=int,
            default=30,
            help="Number of distinct source topics from the selected dataset.",
        )
        p.add_argument("--config", type=Path, default=Path("config.json"))
        p.add_argument("--dataset", type=Path, default=Path("data/cases.jsonl"))
        p.add_argument("--cache", type=Path, default=Path("cache"))
        p.add_argument(
            "--models",
            help="Comma-separated judge IDs from config; default: all configured judges.",
        )
        p.add_argument(
            "--minutes", type=float, help="Time budget for this run invocation."
        )
        if command == "run":
            p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("analyze")
    p.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "analyze":
            if not (args.output / "manifest.json").is_file():
                raise FileNotFoundError(f"No run manifest at {args.output}")
            with file_lock(args.output / ".run.lock", blocking=False):
                summary = analyse(args.output)
        else:
            config = load_config(args.config, args.models)
            if args.minutes is not None:
                if not math.isfinite(args.minutes) or args.minutes <= 0:
                    raise ValueError("--minutes must be positive and finite")
                if args.minutes * 60 <= config["analysis_reserve_seconds"]:
                    raise ValueError("Budget is smaller than the analysis reserve")
                config["max_minutes"] = args.minutes
            cases = load_cases(args.dataset, args.n, config["seed"])
            forecast = plan(cases, config, args.cache)
            print(dumps(forecast), flush=True)
            if args.command == "plan":
                return
            with (
                file_lock(args.cache / ".pipeline.lock", blocking=False),
                file_lock(args.output / ".run.lock", blocking=False),
            ):
                summary = run(args.output, args.cache, config, cases, args.dataset)
        print(
            dumps(
                {
                    "topics": summary.get("topics"),
                    "status": summary.get("status"),
                    "metrics": summary.get("metrics"),
                    "output": str(args.output.resolve()),
                }
            )
        )
    except (ValueError, FileNotFoundError, BlockingIOError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
