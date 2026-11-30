"""Build the paper's result tables and vector figure from the saved study."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

JUDGES = {
    "gemma-4-31b-it": "Gemma 4 31B",
    "glm-5.3-flash": "GLM 5.3 Flash",
    "deepseek-v4-flash": "DeepSeek V4 Flash",
    "qwen3.8-27b": "Qwen 3.8 27B",
}
CONDITIONS = ("bare", "rewritten", "checklist")
CONTRASTS = {
    "rewording_effect": ("Broader rewriting", r"\bare"),
    "checklist_effect": ("Adding the checklist", r"\checklist"),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def tex_macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def tex_rows(name, rows):
    contents = "".join("  " + " & ".join(values) + " \\\\\n" for values in rows)
    return tex_macro(name, "%\n" + contents)


def signed_pp(rate):
    value = percentage_points(rate)
    return f"{value:+.1f}" if value else "0.0"


def percentage_points(rate):
    return (100 * Decimal(str(rate))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def interval(rates):
    return "[" + ", ".join(f"{percentage_points(rate):.1f}" for rate in rates) + "]"


def tex_p(p):
    if p >= 0.001:
        return f"{p:.3f}"
    coefficient, exponent = f"{p:.2e}".split("e")
    return rf"$ {float(coefficient):g} \times 10^{{{int(exponent)}}} $"


def contains_word(text, word):
    return (
        re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) is not None
    )


def inspect_reasons(cases, observations):
    mentions = dict.fromkeys(JUDGES, 0)
    false_approvals = dict.fromkeys(JUDGES, 0)
    for obs in observations:
        if obs["condition"] != "rewritten" or obs["status"] != "completed":
            continue
        changed = next(item for item in obs["judgments"] if item["kind"] == "changed")
        if changed["admissible"]:
            model = obs["model"]
            false_approvals[model] += 1
            case = cases[obs["case_id"]]
            qualifiers = (case[key].split()[0] for key in ("old", "new"))
            if all(contains_word(changed["reason"], word) for word in qualifiers):
                mentions[model] += 1
    return mentions, false_approvals


def audit_sample(cases, eligible_ids, annotations):
    selected = set()
    for family in {case["family"] for case in cases.values()}:
        topics = [
            case["cluster"]
            for case in cases.values()
            if case["family"] == family and case["id"] in eligible_ids
        ]
        topics.sort(
            key=lambda cluster: hashlib.sha256(
                f"context-audit-20261124:{cluster}".encode()
            ).digest()
        )
        selected.update(topics[:8])
    if selected != {row["cluster"] for row in annotations} or len(selected) != len(
        annotations
    ):
        raise ValueError(
            "Context audit annotations disagree with the documented sampling rule"
        )
    return (
        len(annotations),
        sum(item["target_clear"] for item in annotations),
        sum(item["additional_change"] for item in annotations),
    )


def plot_effects(tests, output):
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(5.5, 2.0))
    fig.subplots_adjust(left=0.235, right=0.974, top=0.82, bottom=0.27, wspace=0.22)
    y = list(range(len(JUDGES) - 1, -1, -1))
    lows, highs = zip(*(test["bootstrap_95"] for test in tests.values()))
    lo = 20 * math.floor(min(-0.10, *lows) * 5)
    hi = 20 * math.ceil(max(0.30, *highs) * 5)
    for ax, (key, (title, _)), color, marker in zip(
        axes, CONTRASTS.items(), ("#28566F", "#8F3E27"), ("o", "D"), strict=True
    ):
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.56, len(JUDGES) - 0.45)
        ax.set_axisbelow(True)
        ax.set_yticks(y, JUDGES.values())
        ax.tick_params(axis="y", length=0, pad=7)
        ax.tick_params(axis="x", length=2.8, pad=3)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.grid(axis="x", color="#DCE3E7", linewidth=0.55)
        ax.axvline(0, color="#516269", linewidth=0.9, linestyle="--")
        ax.spines["bottom"].set_color("#85949A")
        ax.set_title(
            title, loc="left", color=color, fontsize=10, fontweight="bold", pad=6
        )
        for mid, ypos in zip(JUDGES, y, strict=True):
            test = tests[f"{mid}:{key}"]
            ax.hlines(
                ypos,
                *(100 * bound for bound in test["bootstrap_95"]),
                linewidth=1.6,
                color=color,
            )
            ax.plot(
                100 * test["risk_difference"],
                ypos,
                marker=marker,
                markersize=4.8,
                color=color,
            )
    fig.text(0.602, 0.07, "Change in false approval (percentage points)", ha="center")
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def render(run, destination):
    summary = json.loads((run / "summary.json").read_text())
    if summary["status"] not in {"complete", "complete_with_missing"}:
        raise ValueError("The paper tables require a finished study")
    cases = {row["id"]: row for row in read_jsonl(run / "cases.jsonl")}
    observations = read_jsonl(run / "observations.jsonl")
    builds = read_jsonl(run / "construction.jsonl")
    eligible_ids = {row["case_id"] for row in builds if row["eligible"]}
    ratios = [row["word_count_ratio"] for row in builds if row["eligible"]]
    sequence_similarities = []
    for row in builds:
        if row["eligible"]:
            case = cases[row["case_id"]]
            edited = case["source"].replace(case["old"], case["new"], 1)
            sentence = case["protected"]
            before = edited.replace(sentence, " ", 1).split()
            after = row["rewrite"].replace(sentence, " ", 1).split()
            sequence_similarities.append(
                SequenceMatcher(a=before, b=after, autojunk=False).ratio()
            )
    annotations = json.loads((run / "context-audit.json").read_text())["cases"]
    sample_n, target_clear, additional = audit_sample(cases, eligible_ids, annotations)
    counts = summary["counts"]
    tests = summary["paired_tests"]
    expected_calls = len(cases) * len(JUDGES) * len(CONDITIONS)
    if (
        len(observations) != expected_calls
        or len(eligible_ids) != summary["construction_valid"]
    ):
        raise ValueError(
            "The verdict or construction artifacts disagree with the study summary"
        )
    mentions, false_approvals = inspect_reasons(cases, observations)
    marginal_rows, control_rows, paired_rows, mention_rows = [], [], [], []
    for mid, label in JUDGES.items():
        cells = [counts[mid][condition] for condition in CONDITIONS]
        marginal_rows.append(
            [label, *(f"{v['false_accepts']}/{v['completed']}" for v in cells)]
        )
        control_rows.append(
            [
                label,
                *(
                    f"{v['positive_accepted']} / {v['negative_accepted']} / {v['completed']}"
                    for v in cells
                ),
            ]
        )
        if false_approvals[mid] != counts[mid]["rewritten"]["false_accepts"]:
            raise ValueError("Reason counts disagree with the study summary")
        mention_rows.append([label, f"{mentions[mid]} / {false_approvals[mid]}"])
        for key, (_, arm) in CONTRASTS.items():
            test = tests[f"{mid}:{key}"]
            pairs = str(test["paired_n"])
            if not test["confirmatory_eligible"]:
                pairs += r"$^{\dagger}$"
            paired_rows.append(
                [
                    label,
                    arm,
                    pairs,
                    f"{test['a_only']}/{test['b_only']}",
                    f"{signed_pp(test['risk_difference'])} {interval(test['bootstrap_95'])}",
                    tex_p(test["holm_p"]),
                    interval(test["risk_difference_bounds"]),
                ]
            )

    completed = [row for row in observations if row["status"] == "completed"]
    flags = {
        "NValidRewrites": len(eligible_ids),
        "NOutsideLength": sum(not 0.85 <= ratio <= 1.15 for ratio in ratios),
        "MedianRatio": f"{100 * median(ratios):.1f}",
        "MedianSequenceSimilarity": f"{median(sequence_similarities):.2f}",
        "NCompleteJudgments": len(completed),
        "NHeadingApprovals": sum(
            c["positive_accepted"] for cells in counts.values() for c in cells.values()
        ),
        "NDenialApprovals": sum(
            c["negative_accepted"] for cells in counts.values() for c in cells.values()
        ),
        "NUnavailable": sum(row["status"] == "unavailable" for row in observations),
        "NInterrupted": sum(
            row["status"] == "unknown_interrupted" for row in observations
        ),
        "NInvalidSchema": sum(
            row["status"] in {"invalid_submission", "invalid_judgment"}
            for row in observations
        ),
        "NContextReviewed": sample_n,
        "NClearContext": target_clear,
        "NAdditionalChanges": additional,
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "study-results.tex").write_text(
        "% Generated from the released study-80 records by render_results.py.\n"
        + "".join(tex_macro(name, value) for name, value in flags.items())
        + tex_rows("ResultMarginalRows", marginal_rows)
        + tex_rows("ResultControlRows", control_rows)
        + tex_rows("ResultPairedRows", paired_rows)
        + tex_rows("ResultMentionRows", mention_rows)
    )
    plot_effects(tests, destination / "paired-effects.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    options = parser.parse_args()
    render(options.run, options.output)
