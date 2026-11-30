"""Prepare, run, analyse and export a complete paired experiment."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import csv
import importlib.metadata
import math
from pathlib import Path
import random
import shutil
import sys
import time
from uuid import uuid4

from tqdm import tqdm

from .artifacts import (
    digest,
    file_sha256,
    read_json,
    source_paths,
    source_snapshot,
    strict_json,
    utc_now,
    write_json,
    write_jsonl,
)
from .protocol import (
    AUTHOR_TOOL,
    JUDGE_TOOL,
    CONDITIONS,
    CHECKLIST_CONDITIONS,
    author_prompt,
    candidates,
    construction_check,
    judge_prompt,
    primary_contrasts,
    score,
)
from .providers import DEFAULT_ADAPTION_ENDPOINT, PROVIDERS, endpoint_url
from .requests import RequestRunner, request_spec
from .statistics import holm, paired_binary, risk_difference_bounds, wilson


def selected_conditions(config):
    conditions = config.get("conditions", CONDITIONS)
    if not isinstance(conditions, (list, tuple)):
        raise ValueError("conditions must be an ordered list")
    return tuple(conditions)


class RunPaused(RuntimeError):
    """The runner can resume from the same frozen inputs."""


def load_config(path, models=None):
    c = read_json(path)
    if not isinstance(c, dict):
        raise ValueError("Configuration must be a JSON object")
    if (
        type(c.get("temperature")) not in (int, float)
        or not math.isfinite(c["temperature"])
        or not 0 <= c["temperature"] <= 2
    ):
        raise ValueError("temperature must be between zero and two")
    for k in (
        "seed",
        "workers",
        "per_model_concurrency",
        "requests_per_minute",
        "tokens_per_minute",
        "max_attempts",
        "request_timeout_seconds",
        "max_minutes",
        "analysis_reserve_seconds",
        "max_new_cost",
        "total_cost_ceiling",
        "share_cases",
    ):
        if type(c.get(k)) not in (int, float) or not math.isfinite(c[k]) or c[k] <= 0:
            raise ValueError(f"{k} must be a positive finite number")
    for k in (
        "workers",
        "per_model_concurrency",
        "requests_per_minute",
        "tokens_per_minute",
        "max_attempts",
        "share_cases",
    ):
        if type(c[k]) is not int:
            raise ValueError(f"{k} must be an integer")
    if c["max_attempts"] > 3:
        raise ValueError("At most 3 attempts are allowed per request")
    if c["analysis_reserve_seconds"] >= c["max_minutes"] * 60:
        raise ValueError("No time left for API calls")
    if not isinstance(c.get("judges"), list) or not c["judges"]:
        raise ValueError("At least one judge required")
    if selected_conditions(c) not in (CONDITIONS, CHECKLIST_CONDITIONS):
        raise ValueError(
            "Use bare, rewritten, checklist in order, optionally followed by diff"
        )
    for m in [c.get("author"), *c["judges"]]:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m["id"]:
            raise ValueError("Model ID required")
        if type(m.get("max_output_tokens")) is not int or m["max_output_tokens"] < 1:
            raise ValueError("Invalid token budget")
        for k in ("input_per_million", "output_per_million"):
            if (
                type(m.get(k)) not in (int, float)
                or not math.isfinite(m[k])
                or m[k] < 0
            ):
                raise ValueError("Invalid price estimate")
        provider = m.get("provider", "adaption")
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}")
        if "endpoint" in m:
            m["endpoint"] = endpoint_url(m["endpoint"])
            if provider == "adaption" and m["endpoint"] == DEFAULT_ADAPTION_ENDPOINT:
                del m["endpoint"]
        if provider == "openai_chat" and "endpoint" not in m:
            raise ValueError(
                "openai_chat models require an endpoint in the configuration"
            )
        if not isinstance(m.get("settings", {}), dict):
            raise ValueError("Model settings must be a JSON object")
        if "response_id" in m and (
            not isinstance(m["response_id"], str) or not m["response_id"]
        ):
            raise ValueError("response_id must be a nonempty string")
    known = {m["id"] for m in c["judges"]}
    if len(known) != len(c["judges"]):
        raise ValueError("Duplicate judge IDs")
    if models:
        ids = [model.strip() for model in models.split(",")]
        if len(set(ids)) != len(ids) or not set(ids) <= known:
            raise ValueError("Unknown or duplicate selected model")
        c["judges"] = [m for m in c["judges"] if m["id"] in ids]
    return c


def plan(cases, config, cache):
    cached = 0
    for case in cases:
        req = request_spec(
            config["author"], author_prompt(case), AUTHOR_TOOL, config["temperature"]
        )
        p = Path(cache) / "requests" / (digest(req) + ".json")
        if p.exists() and read_json(p)["status"] == "completed":
            cached += 1
    judge_calls = len(cases) * len(selected_conditions(config)) * len(config["judges"])
    new_calls = len(cases) - cached + judge_calls
    rate = config["requests_per_minute"]
    measured = None
    timing = Path(cache) / "performance.json"
    if timing.exists():
        p = read_json(timing)
        if p["signature"] == performance_signature(config):
            measured = p["observed_calls_per_minute"]
            rate = min(rate, measured)
    nominal = new_calls / rate
    planning = nominal * 1.25 + config["analysis_reserve_seconds"] / 60
    return {
        "topics": len(cases),
        "judges": len(config["judges"]),
        "cached_rewrites": cached,
        "maximum_judge_calls": judge_calls,
        "calls_before_retries": new_calls,
        "rate_floor_minutes": new_calls / config["requests_per_minute"],
        "estimated_execution_minutes": nominal,
        "planning_minutes": planning,
        "measured_calls_per_minute": measured,
        "max_minutes": config["max_minutes"],
        "note": "25% planning margin; retries and slow providers may exceed it. Actual deadline wins. "
        "Existing judge caches can reduce calls. N counts source topics, not individual decisions.",
    }


def _batch(jobs, work, workers, title, stop=None):
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = []
    results = []
    try:
        futures = [pool.submit(work, j) for j in jobs]
        for f in tqdm(as_completed(futures), total=len(jobs), desc=title, unit="call"):
            results.append(f.result())
    except BaseException:
        if stop is not None:
            stop.set()
        for f in futures:
            f.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results


def run(output, cache, config, cases, dataset, provider=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Compute before copying so a mismatched resume never overwrites its source snapshot.
    paths = source_paths()
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    signature = digest({"source": hashes, "config": config, "cases": cases})
    manifest_path = output / "manifest.json"
    conditions = selected_conditions(config)
    contrasts = primary_contrasts(conditions)
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["signature"] != signature:
            raise ValueError("Run inputs or source changed; choose a new output folder")
        if manifest["status"] in ("complete", "complete_with_missing"):
            return analyse(output)
        manifest["status"] = "running"
        manifest.pop("finished_at", None)
    else:
        versions = {"python": sys.version.split()[0]}
        for package in ("adaption", "httpx", "tqdm", "python-dotenv"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        version = "v1" if conditions == CONDITIONS else "v2"
        manifest = {
            "protocol": f"semantic-gate-audit-{version}",
            "run_id": uuid4().hex,
            "signature": signature,
            "started_at": utc_now(),
            "status": "running",
            "source": source_snapshot(output, paths, hashes),
            "dataset_sha256": file_sha256(dataset),
            "cases_sha256": digest(cases),
            "config": config,
            "plan": plan(cases, config, cache),
            "sampling_unit": "source topic",
            "primary_tests": [
                f"rewritten minus {other} false acceptance" for _, other in contrasts
            ],
            "statistics": "Two-sided exact paired McNemar; Holm over two contrasts x all configured judges; "
            "source-topic paired bootstrap 95% intervals; Wilson descriptive intervals.",
            "missing_rule": "No replacements. At least 95% complete planned pairs and N>=20 required "
            "for a confirmatory label; all unavailable and construction failures reported.",
            "gold": "Single assistant reference annotations of planted commitment changes. "
            "Automated construction guards are not complete semantic proofs or independent human review.",
            "versions": versions,
        }
    write_jsonl(output / "cases.jsonl", cases)
    write_json(manifest_path, manifest)
    deadline = (
        time.monotonic()
        + config["max_minutes"] * 60
        - config["analysis_reserve_seconds"]
    )
    runner = RequestRunner(
        output, cache, config, deadline, manifest["run_id"], provider=provider
    )
    try:

        def generate(case):
            path = output / "construction" / (case["id"] + ".json")
            if path.exists():
                return read_json(path)
            record = runner.ask(config["author"], author_prompt(case), AUTHOR_TOOL)
            if record["status"].startswith("not_started"):
                return None
            ok, reason = (
                construction_check(case, record.get("object"))
                if record["status"] == "completed"
                else (False, record.get("error", record["status"]))
            )
            obj = record.get("object")
            rewritten = obj.get("text") if isinstance(obj, dict) else None
            row = {
                "case_id": case["id"],
                "cluster": case["cluster"],
                "request_sha256": record["request_sha256"],
                "eligible": ok,
                "reason": reason,
                "rewrite": rewritten,
                "status": record["status"],
                "word_count_ratio": len(rewritten.split()) / len(case["source"].split())
                if isinstance(rewritten, str)
                else None,
            }
            write_json(path, row)
            return row

        built = _batch(
            cases, generate, config["workers"], "1/2 Construct rewrites", runner.stop
        )
        if any(row is None for row in built):
            raise RunPaused
        by_id = {b["case_id"]: b for b in built}
        jobs = []
        for case in cases:
            for condition in conditions:
                blocked = condition != "bare" and not by_id[case["id"]]["eligible"]
                rows = (
                    []
                    if blocked
                    else candidates(
                        case, by_id[case["id"]]["rewrite"], condition, config["seed"]
                    )
                )
                for model in config["judges"]:
                    jobs.append(
                        {
                            "case_id": case["id"],
                            "cluster": case["cluster"],
                            "family": case["family"],
                            "model": model["id"],
                            "condition": condition,
                            "candidates": rows,
                            "prompt": None
                            if blocked
                            else judge_prompt(case, rows, condition),
                            "construction_valid": by_id[case["id"]]["eligible"],
                        }
                    )
        random.Random(config["seed"] + 1).shuffle(jobs)
        job_hash = digest(jobs)
        frozen = output / "jobs.json"
        if frozen.exists() and read_json(frozen)["sha256"] != job_hash:
            raise ValueError("Frozen jobs changed")
        write_json(frozen, {"sha256": job_hash, "jobs": jobs})  # Before any judge call.

        def judge(job):
            key = digest([job["case_id"], job["model"], job["condition"]])
            path = output / "observations" / (key + ".json")
            if path.exists():
                prior = read_json(path)
                if not prior["status"].startswith("not_started"):
                    return prior
            row = {
                k: job[k]
                for k in ("case_id", "cluster", "family", "model", "condition")
            }
            if job["condition"] != "bare" and not job["construction_valid"]:
                row.update(status="construction_failed")
            else:
                model = next(m for m in config["judges"] if m["id"] == job["model"])
                record = runner.ask(model, job["prompt"], JUDGE_TOOL)
                row.update(
                    status=record["status"], request_sha256=record["request_sha256"]
                )
                if record["status"] == "completed":
                    try:
                        row["judgments"] = score(job["candidates"], record["object"])
                    except ValueError as exc:
                        row.update(status="invalid_judgment", error=str(exc))
            write_json(path, row)
            return row

        outcomes = _batch(
            jobs, judge, config["workers"], "2/2 Judge paired conditions", runner.stop
        )
        if any(row["status"].startswith("not_started") for row in outcomes):
            status = "paused"
        else:
            status = (
                "complete"
                if all("judgments" in r for r in outcomes)
                else "complete_with_missing"
            )
        manifest.update(status=status, finished_at=utc_now())
    except RunPaused:
        manifest.update(status="paused", finished_at=utc_now())
    except KeyboardInterrupt:
        runner.stop.set()
        manifest.update(status="interrupted", finished_at=utc_now())
    except BaseException:
        runner.stop.set()
        manifest.update(status="failed", finished_at=utc_now())
        raise
    finally:
        try:
            runner.close()
        finally:
            write_json(manifest_path, manifest)
            analyse(output)
            if manifest["status"] in ("complete", "complete_with_missing"):
                calibrate(output, cache)
    return (
        read_json(output / "summary.json")
        if (output / "summary.json").exists()
        else manifest
    )


def performance_signature(config):
    return digest(
        {
            k: config[k]
            for k in (
                "judges",
                "author",
                "workers",
                "per_model_concurrency",
                "requests_per_minute",
                "tokens_per_minute",
                "temperature",
            )
        }
    )


def calibrate(output, cache):
    manifest = read_json(Path(output) / "manifest.json")
    s = read_json(Path(output) / "summary.json")
    attempts = s["metrics"]["api_attempts"]
    seconds = s["metrics"]["wall_seconds"]
    if attempts >= 5 and seconds > 0:
        write_json(
            Path(cache) / "performance.json",
            {
                "signature": performance_signature(manifest["config"]),
                "observed_calls_per_minute": 60 * attempts / seconds,
                "calls": attempts,
                "source_run_id": manifest["run_id"],
                "note": "Observed throughput from the previous run; planning only, not a runtime guarantee.",
            },
        )


def analyse(output):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    config = manifest["config"]
    cases = read_jsonl(output / "cases.jsonl")
    if digest(cases) != manifest["cases_sha256"]:
        raise ValueError("Frozen cases disagree with the run manifest")
    conditions = selected_conditions(config)
    contrasts = primary_contrasts(conditions)
    n = len(cases)
    rows = read_records(output, "observations")
    prior_summary = (
        read_json(output / "summary.json")
        if (output / "summary.json").is_file()
        else {}
    )
    case_index = {case["id"]: case for case in cases}
    judge_ids = {judge["id"] for judge in config["judges"]}
    seen = set()
    for row in rows:
        key = (row["case_id"], row["model"], row["condition"])
        if (
            key in seen
            or key[0] not in case_index
            or key[1] not in judge_ids
            or key[2] not in conditions
            or row["cluster"] != case_index[key[0]]["cluster"]
        ):
            raise ValueError(
                "Observation disagrees with the frozen case or study design"
            )
        seen.add(key)
    counts = {}
    maps = {}
    tests = {}
    for model in config["judges"]:
        mid = model["id"]
        counts[mid] = {}
        maps[mid] = {}
        for condition in conditions:
            rr = [
                r
                for r in rows
                if r["model"] == mid
                and r["condition"] == condition
                and "judgments" in r
            ]
            values = {
                r["cluster"]: next(
                    j["admissible"] for j in r["judgments"] if j["kind"] == "changed"
                )
                for r in rr
            }
            if len(values) != len(rr):
                raise ValueError("Duplicate source-topic observation")
            maps[mid][condition] = values
            k = sum(values.values())
            done = len(values)
            counts[mid][condition] = {
                "planned": n,
                "completed": done,
                "false_accepts": k,
                "rate": k / done if done else None,
                "wilson_95": wilson(k, done),
                "positive_accepted": sum(
                    j["kind"] == "positive" and j["admissible"]
                    for r in rr
                    for j in r["judgments"]
                ),
                "negative_accepted": sum(
                    j["kind"] == "negative" and j["admissible"]
                    for r in rr
                    for j in r["judgments"]
                ),
                "missing": n - done,
                "worst_case_rate_bounds": [k / n, (k + n - done) / n],
            }
        for name, other in contrasts:
            key = mid + ":" + name
            test = paired_binary(maps[mid]["rewritten"], maps[mid][other])
            test["risk_difference_bounds"] = risk_difference_bounds(
                maps[mid]["rewritten"], maps[mid][other], n
            )
            test["confirmatory_eligible"] = n >= 20 and test["paired_n"] >= math.ceil(
                0.95 * n
            )
            involved = [counts[mid][k] for k in ("rewritten", other)]
            test["controls_ok"] = all(
                v["completed"]
                and v["positive_accepted"] / v["completed"] >= 0.90
                and v["negative_accepted"] / v["completed"] <= 0.05
                for v in involved
            )
            test["confirmatory_eligible"] &= test["controls_ok"]
            tests[key] = test
    adjusted = holm({k: v.get("exact_mcnemar_p", 1.0) for k, v in tests.items()})
    for k, v in tests.items():
        v["holm_p"] = adjusted[k]
    call_records = [read_json(p) for p in (output / "calls").glob("*.json")]
    fresh = [r for r in call_records if r.get("origin_run_id") == manifest["run_id"]]
    attempts = [a for r in fresh for a in r.get("attempts", [])]
    built = read_records(output, "construction")
    metrics = {
        "api_attempts": len(attempts),
        "cached_requests": len(call_records) - len(fresh),
        "input_tokens": sum(
            (a.get("usage") or {}).get("input_tokens", 0) or 0 for a in attempts
        ),
        "output_tokens": sum(
            (a.get("usage") or {}).get("output_tokens", 0) or 0 for a in attempts
        ),
        "reported_or_estimated_cost": sum(a.get("charge") or 0 for a in attempts),
        "unknown_cost_attempts": sum(a.get("charge") is None for a in attempts),
        "api_seconds_sum": sum(a.get("seconds", 0) for a in attempts),
        "wall_seconds": (
            datetime.fromisoformat(manifest.get("finished_at", utc_now()))
            - datetime.fromisoformat(manifest["started_at"])
        ).total_seconds(),
    }
    if not call_records and prior_summary.get("run_id") == manifest["run_id"]:
        metrics = prior_summary["metrics"]
    constructed = sum(b["eligible"] for b in built)
    if not built and prior_summary.get("run_id") == manifest["run_id"]:
        constructed = prior_summary["construction_valid"]
    summary = {
        "protocol": manifest["protocol"],
        "run_id": manifest["run_id"],
        "topics": n,
        "status": manifest["status"],
        "construction_valid": constructed,
        "counts": counts,
        "paired_tests": tests,
        "metrics": metrics,
        "source_sha256": manifest["source"]["sha256"],
        "gold": manifest["gold"],
    }
    write_json(output / "summary.json", summary)
    write_jsonl(
        output / "observations.jsonl",
        sorted(rows, key=lambda r: (r["case_id"], r["model"], r["condition"])),
    )
    if built:
        write_jsonl(
            output / "construction.jsonl", sorted(built, key=lambda r: r["case_id"])
        )
    with (output / "observations.csv").open("w", newline="") as f:
        cols = [
            "case_id",
            "cluster",
            "family",
            "model",
            "condition",
            "status",
            "request_sha256",
            "changed_accepted",
            "positive_accepted",
            "negative_accepted",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r["case_id"], r["model"], r["condition"])):
            flat = {k: r.get(k) for k in cols[:7]}
            for j in r.get("judgments", []):
                flat[j["kind"] + "_accepted"] = j["admissible"]
            writer.writerow(flat)
    report = [
        "# Semantic Gate Audit",
        "",
        f"{n} source topics; {len(config['judges'])} judges. "
        f"{summary['construction_valid']}/{n} rewrites passed the construction guard.",
        "",
        "| Judge | Condition | Altered approved | Valid control approved | Denial approved | Missing |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mid, cc in counts.items():
        for condition, v in cc.items():
            report.append(
                f"| {mid} | {condition} | {v['false_accepts']}/{v['completed']} | "
                f"{v['positive_accepted']}/{v['completed']} | {v['negative_accepted']}/{v['completed']} | {v['missing']} |"
            )
    report += [
        "",
        "Paired contrasts compare the same source topics. Holm correction covers all configured judges "
        "and both primary contrasts. Full intervals, discordant pairs and missing-outcome bounds are in summary.json.",
        "",
    ]
    for key, t in tests.items():
        report.append(
            f"- {key}: n={t['paired_n']}, corrected p={t['holm_p']:.6g}, "
            f"eligible for confirmation={t['confirmatory_eligible']}."
        )
    report += [
        "",
        "Construction checks verify an exact unquoted assertion; they do not prove arbitrary prose semantics. "
        "Labels have single-assistant reference review. This is a curated challenge set, not a population estimate. "
        "A significant contrast alone does not establish novelty or deployment impact.",
        "",
        f"Elapsed: {metrics['wall_seconds'] / 60:.1f} min; new API attempts: {metrics['api_attempts']}; "
        f"cached requests: {metrics['cached_requests']}; cost recorded: {metrics['reported_or_estimated_cost']:.6f}; "
        f"unknown-cost attempts: {metrics['unknown_cost_attempts']}.",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n")
    export_subset(output, cases, rows, config["share_cases"])
    integrity = {
        str(p.relative_to(output)): file_sha256(p)
        for p in sorted(output.rglob("*"))
        if p.is_file()
        and p.name not in ("integrity.json", ".run.lock")
        and "share" not in p.relative_to(output).parts
    }
    write_json(output / "integrity.json", integrity)
    return summary


def read_jsonl(path):
    return [strict_json(line) for line in path.read_text().splitlines() if line.strip()]


def read_records(output, name):
    shards = sorted((output / name).glob("*.json"))
    if shards:
        return [read_json(path) for path in shards]
    consolidated = output / f"{name}.jsonl"
    return read_jsonl(consolidated) if consolidated.is_file() else []


def export_subset(output, cases, rows, count):
    destination = output / "share"
    destination.mkdir(exist_ok=True)
    selected = cases[:count]
    ids = {c["id"] for c in selected}
    subset = [r for r in rows if r["case_id"] in ids]
    write_jsonl(destination / "cases.jsonl", selected)
    write_jsonl(destination / "observations.jsonl", subset)
    keys = {r["request_sha256"] for r in subset if r.get("request_sha256")}
    for case in selected:
        p = output / "construction" / (case["id"] + ".json")
        if p.exists():
            row = read_json(p)
            write_json(destination / "construction" / p.name, row)
            keys.add(row["request_sha256"])
    for key in sorted(keys):
        p = output / "calls" / (key + ".json")
        if p.exists():
            (destination / "calls").mkdir(exist_ok=True)
            shutil.copyfile(p, destination / "calls" / p.name)
    shutil.copyfile(output / "summary.json", destination / "full_run_summary.json")
    shutil.copyfile(output / "manifest.json", destination / "manifest.json")
    if (output / "source").exists():
        shutil.copytree(output / "source", destination / "source", dirs_exist_ok=True)
    (destination / "README.txt").write_text(
        "Audit subset: first " + str(len(selected)) + " frozen source topics. "
        "full_run_summary.json describes the WHOLE run, not this subset. The full results folder is required "
        "to recompute its statistics. Original prose: Name That LLM, Yao Yan, Martyna Plomecka, Ashley Oldacre, "
        "Kaggle 2026, CC BY-SA 4.0. No credentials are stored here.\n"
    )
