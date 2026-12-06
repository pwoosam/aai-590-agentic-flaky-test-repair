"""Freeze paired cohorts and summarize behavioral results."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .assertions import REVIEW
from .graph import ARMS
from .maven import FIVE_PASS_PROTOCOL


def jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path: Path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def select_cohort(rows, limit, seed):
    by_project = defaultdict(list)
    for row in rows:
        by_project[row["project"]].append(row["case_id"])
    rng = random.Random(seed)
    projects = sorted(by_project)
    rng.shuffle(projects)
    for project in projects:
        by_project[project].sort()
        rng.shuffle(by_project[project])
    ids = []
    while len(ids) < limit and any(by_project.values()):
        for project in projects:
            if by_project[project] and len(ids) < limit:
                ids.append(by_project[project].pop())
    return ids


def complete_rows(records, ids, arms):
    by_key = {(row["case_id"], row["arm"]): row for row in records}
    expected = {(case_id, arm) for case_id in ids for arm in arms}
    if len(by_key) != len(records) or set(by_key) != expected:
        raise ValueError(
            f"Incomplete or unpaired batch ({len(expected - set(by_key))} missing)"
        )
    return by_key


def rate(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def paired_results(records, *, include_discordance=False):
    pairs = defaultdict(dict)
    for row in records:
        pairs[row["case_id"]][row["arm"]] = row
    results = []
    for left, right in (
        ("workflow-adapted", "workflow-base"),
        ("workflow-base", "one-shot-base"),
    ):
        clusters = defaultdict(list)
        for items in pairs.values():
            if left not in items or right not in items:
                continue
            a, b = items[left], items[right]
            clusters[a["project_id"]].append(
                int(a["validated"] is True) - int(b["validated"] is True)
            )
        groups = list(clusters.values())
        n = sum(map(len, groups))
        if not n:
            continue
        delta = sum(map(sum, groups)) / n
        interval = (None, None)
        if len(groups) > 1:
            rng = random.Random(590)
            samples = []
            for _ in range(2000):
                drawn = rng.choices(groups, k=len(groups))
                samples.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
            samples.sort()
            interval = (samples[50], samples[1949])
        results.append(
            {
                "arm": left,
                "comparison": right,
                "paired_cases": n,
                "projects": len(groups),
                "difference": delta,
                "lower_95": interval[0],
                "upper_95": interval[1],
                **(
                    {
                        "left_only": sum(v == 1 for group in groups for v in group),
                        "right_only": sum(v == -1 for group in groups for v in group),
                    }
                    if include_discordance
                    else {}
                ),
            }
        )
    return results


def summarize(records, output: Path, *, manifest=None):
    if manifest:
        complete_rows(records, manifest["case_ids"], manifest["arms"])
    five_pass = bool(
        manifest
        and manifest.get("settings", {}).get("evaluation_protocol")
        == FIVE_PASS_PROTOCOL
    )
    output.mkdir(parents=True, exist_ok=True)
    groups = []
    retries = []
    reasons = []
    for arm in ARMS:
        rows = [row for row in records if row["arm"] == arm]
        if not rows:
            continue
        reproduced = sum(row["reproduced_status"] == "reproduced" for row in rows)
        validated = sum(row["validated"] is True for row in rows)
        accepted = [
            row["wall_clock_seconds"] for row in rows if row["validated"] is True
        ]
        groups.append(
            {
                "arm": arm,
                "selected": len(rows),
                "runnable": sum(
                    row["reproduced_status"] in {"reproduced", "not_reproduced"}
                    for row in rows
                ),
                "reproduced": reproduced,
                "attempted": sum(row["attempt_count"] > 0 for row in rows),
                "first_attempt_validated": sum(
                    bool(row["attempts"] and row["attempts"][0]["validated"] is True)
                    for row in rows
                ),
                "validated": validated,
                "rejected": sum(row["validated"] is False for row in rows),
                "needs_assertion_review": sum(
                    row["rejection_reason"] == REVIEW for row in rows
                ),
                "inconclusive_or_not_attempted": sum(
                    row["validated"] is None and row["rejection_reason"] != REVIEW
                    for row in rows
                ),
                "repair_rate_selected": rate(validated, len(rows)),
                "repair_rate_reproduced": rate(validated, reproduced),
                "median_seconds_all": median(row["wall_clock_seconds"] for row in rows),
                "median_seconds_validated": median(accepted) if accepted else None,
                "retry_count_distribution": json.dumps(
                    dict(sorted(Counter(row["retry_count"] for row in rows).items()))
                ),
            }
        )
        if five_pass:
            group = groups[-1]
            for key in (
                "reproduced",
                "runnable",
                "repair_rate_reproduced",
                "needs_assertion_review",
            ):
                del group[key]
            group["five_pass_count"] = group.pop("validated")
            group["five_pass_rate_selected"] = group.pop("repair_rate_selected")
            group["first_attempt_five_pass"] = group.pop("first_attempt_validated")
            group["median_seconds_five_pass"] = group.pop("median_seconds_validated")
            group["attempted"] = sum(bool(row["attempts"]) for row in rows)
            group["returned_candidate"] = sum(row["attempt_count"] > 0 for row in rows)
            group["five_pass_rate_with_candidate"] = rate(
                validated, group["returned_candidate"]
            )
        totals, successes = Counter(), Counter()
        for row in rows:
            for attempt in row["attempts"]:
                category = attempt["retry_category"]
                if category:
                    totals[category] += 1
                    successes[category] += attempt["validated"] is True
        retries.extend(
            {
                "arm": arm,
                "retry_category": category,
                "dispatched": n,
                "next_attempt_validated": successes[category],
                "next_attempt_validation_rate": rate(successes[category], n),
            }
            for category, n in sorted(totals.items())
        )
        counts = Counter(
            (row["reproduced_status"], row["rejection_reason"] or "none")
            for row in rows
        )
        reasons.extend(
            {"arm": arm, "reproduced_status": status, "reason": reason, "count": n}
            for (status, reason), n in sorted(counts.items())
        )
    tables = {
        "funnel": groups,
        "paired": paired_results(records, include_discordance=five_pass),
        "retries": retries,
        "reasons": reasons,
    }
    for name, rows in tables.items():
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            if rows:
                writer = csv.DictWriter(file, rows[0])
                writer.writeheader()
                writer.writerows(rows)
    lines = ["# Flaky-test repair experiment", ""]
    if five_pass:
        lines += [
            "**Endpoint: five consecutive post-patch passes; local reproduction and assertion preservation were not checked.**",
            "",
        ]
    if not manifest or manifest.get("split") != "test":
        lines += ["**Not a held-out result.**", ""]
    for name, rows in tables.items():
        if not rows:
            continue
        keys = list(rows[0])
        lines += [
            f"## {name.title()}",
            "",
            "| " + " | ".join(keys) + " |",
            "| " + " | ".join("---" for _ in keys) + " |",
        ]
        lines.extend(
            "| "
            + " | ".join(
                "n/a" if row[key] is None else str(row[key]).replace("|", r"\|")
                for key in keys
            )
            + " |"
            for row in rows
        )
        lines.append("")
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
