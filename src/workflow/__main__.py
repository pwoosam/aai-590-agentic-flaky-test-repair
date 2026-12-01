"""CLI for the vertical slice, calibration, and frozen benchmark."""

import argparse
import asyncio
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

from dotenv import dotenv_values

from .assertions import REVIEW
from .cases import Case, load_cases, stage_archive
from .experiment import (
    complete_rows,
    fingerprint,
    jsonl,
    select_cohort,
    summarize,
    write_json,
)
from .graph import ARMS, Run, recipe_for, run_case
from .maven import (
    CANDIDATE_FORMAT_POLICY,
    IMAGE,
    MAVEN_COMPATIBILITY_POLICY,
    REPRODUCTION_POLICY,
    STUDY_IMAGES,
    Budget,
    Maven,
)
from .progress import progress, show_progress
from .prompting import (
    COORDINATOR_PREFLIGHT_SIGNAL,
    DIFF_PROMPT_POLICY,
    USER_PROMPT_CHAR_LIMIT,
    qwen_preflight_messages,
)
from .providers import (
    BASE,
    COORDINATOR,
    QWEN_CHECKPOINTS,
    QWEN_MAX_TOKENS,
    QWEN_TIMEOUT_SECONDS,
    REVISION,
    PilotCopilot,
    ProviderFailure,
    Qwen,
    Replay,
    coordinate,
)
from .training_audit import audit

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "workflow_fixture"
MODEL_SETTINGS = ("QWEN_BASE_MODEL", "QWEN_ADAPTED_MODEL", "QWEN_ADAPTER_SHA256")


def live_setup():
    file_values = dotenv_values(ROOT / ".env", interpolate=False)
    values = {
        key: os.environ.get(key, file_values.get(key))
        for key in ("QWEN_ENDPOINT", *MODEL_SETTINGS, "QWEN_API_KEY")
    }
    for key in ("QWEN_ENDPOINT", *MODEL_SETTINGS):
        if not values[key]:
            raise ValueError(
                f"{key} is required in the repository .env or shell environment"
            )
    if values["QWEN_BASE_MODEL"] == values["QWEN_ADAPTED_MODEL"]:
        raise ValueError("Base and adapted model IDs must differ")
    if not re.fullmatch(r"[a-f0-9]{64}", values["QWEN_ADAPTER_SHA256"]):
        raise ValueError("QWEN_ADAPTER_SHA256 must identify the deployed adapter")
    return values


def configure(args):
    generator = getattr(args, "copilot_generator", None)
    checkpoint = getattr(args, "qwen_checkpoint", "3b")
    if checkpoint == "7b" and (
        args.split != "validation"
        or args.profile != "benchmark"
        or args.replay
        or generator
        or args.jobs != 1
        or not getattr(args, "case", None)
        or getattr(args, "frozen", None)
    ):
        raise ValueError(
            "Qwen 7B requires an explicit validation pilot cohort, benchmark profile, and jobs 1"
        )
    if generator and (
        args.split != "validation"
        or args.profile != "smoke"
        or args.replay
        or args.arm != ["workflow-base"]
        or args.jobs != 1
        or not getattr(args, "case", None)
    ):
        raise ValueError(
            "--copilot-generator requires an explicit validation smoke cohort, workflow-base, and jobs 1"
        )
    qwen_max_tokens = getattr(args, "qwen_max_tokens", QWEN_MAX_TOKENS)
    if not 1 <= qwen_max_tokens <= QWEN_MAX_TOKENS:
        raise ValueError(f"--qwen-max-tokens must be between 1 and {QWEN_MAX_TOKENS}")
    save_candidates = getattr(args, "save_candidates", False)
    if save_candidates and args.profile != "smoke":
        raise ValueError("--save-candidates is only available for smoke runs")
    if args.replay and (args.profile != "smoke" or args.split == "test"):
        raise ValueError(
            "Replay/mocked proposals are only allowed for a non-test smoke"
        )
    if args.replay is None and not args.allow_public_source:
        raise ValueError(
            "Confirm that the staged public source can go to your endpoint with --allow-public-source"
        )
    if args.split == "test" and (not args.frozen or args.profile != "benchmark"):
        raise ValueError("Held-out evaluation requires a frozen benchmark protocol")
    if args.profile == "benchmark" and args.arm:
        raise ValueError("Benchmark mode requires all three paired arms")
    if args.profile == "benchmark" and args.coordinator != COORDINATOR:
        raise ValueError("The benchmark requires the verified GPT-6.1 Sol coordinator")
    budget = Budget(
        (
            args.attempts
            if args.attempts is not None
            else (3 if args.profile == "smoke" else 2)
        ),
        (
            args.trigger_trials
            if args.trigger_trials is not None
            else (1 if args.profile == "smoke" else 3)
        ),
        (
            args.control_trials
            if args.control_trials is not None
            else (1 if args.profile == "smoke" else 2)
        ),
        (
            args.timeout
            if args.timeout is not None
            else (50 if args.profile == "smoke" else 150)
        ),
    )
    live = None if args.replay or generator else live_setup()
    return {
        "profile": args.profile,
        "budget": asdict(budget),
        "coordinator": args.coordinator,
        "models": {key: live[key] for key in MODEL_SETTINGS} if live else None,
        **({"qwen_timeout_seconds": QWEN_TIMEOUT_SECONDS} if live else {}),
        **({"qwen_max_tokens": qwen_max_tokens} if live else {}),
        **(
            {
                "qwen_checkpoint": {
                    "family": checkpoint,
                    "base": QWEN_CHECKPOINTS[checkpoint][0],
                    "revision": QWEN_CHECKPOINTS[checkpoint][1],
                }
            }
            if checkpoint != "3b"
            else {}
        ),
        **(
            {
                "copilot_generator": generator,
                "copilot_timeout_seconds": QWEN_TIMEOUT_SECONDS,
                "copilot_output_limit": "provider_managed",
            }
            if generator
            else {}
        ),
        **({"save_candidates": True} if save_candidates else {}),
        "maven_images": args.image or "per_case_java_version",
        "maven_compatibility_policy": MAVEN_COMPATIBILITY_POLICY,
        "regression_scope": args.regression_scope,
        "patch_line_endings": "match_source",
        "candidate_format_policy": CANDIDATE_FORMAT_POLICY,
        "diff_prompt_policy": DIFF_PROMPT_POLICY,
        "user_prompt_char_limit": USER_PROMPT_CHAR_LIMIT,
        "reproduction_policy": REPRODUCTION_POLICY,
        "assertion_policy": "purpose_v1",
        "jobs": args.jobs,
    }, live


def fixture_stage(root):
    case = Case(
        "fixture",
        "fixture",
        "fixture",
        "fixture",
        ".",
        "example.ValueTest#verifiesLabel",
    )
    original = root / "source"
    shutil.copytree(
        FIXTURE, original, ignore=shutil.ignore_patterns("replay.json", "target")
    )
    path = "src/test/java/example/ValueTest.java"
    context = {
        "test": case.test_name,
        "environment": {},
        "files": [
            {
                "path": path,
                "kind": "failing test",
                "text": (original / path).read_text(encoding="utf-8"),
            }
        ],
    }
    return case, original, context


def case_rows(args):
    if args.split == "fixture":
        return [{"case_id": "fixture", "project": "fixture"}]
    rows = [row for row in load_cases(args.cases) if row["split"] == args.split]
    if args.case:
        if not set(args.case) <= {row["case_id"] for row in rows}:
            raise ValueError("Requested case is not in the chosen split")
        rows = [row for row in rows if row["case_id"] in set(args.case)]
    if not rows:
        raise ValueError("No matching cases")
    return rows


def live_provider(live, arm, *, max_tokens=QWEN_MAX_TOKENS, checkpoint="3b"):
    adapted = arm == "workflow-adapted"
    return Qwen(
        live["QWEN_ENDPOINT"],
        live["QWEN_ADAPTED_MODEL" if adapted else "QWEN_BASE_MODEL"],
        live["QWEN_ADAPTER_SHA256"] if adapted else None,
        max_tokens=max_tokens,
        api_key=live.get("QWEN_API_KEY"),
        checkpoint=checkpoint,
    )


async def verify_live_models(live, *, checkpoint="3b"):
    messages = qwen_preflight_messages()
    for arm in ("workflow-base", "workflow-adapted"):
        progress("preflight", "Checking Qwen %s", arm)
        provider = live_provider(live, arm, max_tokens=16, checkpoint=checkpoint)
        try:
            await provider.propose(messages)
        except ProviderFailure as exc:
            raise ProviderFailure(f"{arm} preflight failed: {exc}") from exc
        progress("preflight", "Verified Qwen %s", arm)


def save_row(output, result):
    with (output / "runs.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(result, sort_keys=True) + "\n")
    print(
        result["case_id"],
        result["arm"],
        result["reproduced_status"],
        result["validated"],
        result["rejection_reason"] or "-",
        flush=True,
    )


async def execute(args):
    settings, live = configure(args)
    checkpoint = settings.get("qwen_checkpoint", {}).get("family", "3b")
    rows = case_rows(args)
    arms = args.arm or (["workflow-base"] if args.profile == "smoke" else list(ARMS))
    if args.split == "test":
        if args.case:
            raise ValueError("Held-out case IDs are determined by the frozen protocol")
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        if (
            frozen["settings"] != settings
            or frozen["experiment_version"] != 1
            or frozen["case_manifest"] != fingerprint(load_cases(args.cases))
        ):
            raise ValueError(
                "Live configuration or case manifest differs from the freeze"
            )
        order = {case_id: index for index, case_id in enumerate(frozen["case_ids"])}
        rows = sorted(
            (row for row in rows if row["case_id"] in order),
            key=lambda row: order[row["case_id"]],
        )
        if len(rows) != len(order):
            raise ValueError("Frozen cohort is not fully available")
    if live and args.profile == "benchmark":
        await verify_live_models(live, checkpoint=checkpoint)
    manifest = {
        "settings": settings,
        "split": args.split,
        "arms": arms,
        "provider_mode": (
            "replay"
            if args.replay
            else "copilot_live_smoke" if settings.get("copilot_generator") else "live"
        ),
        "case_ids": [row["case_id"] for row in rows],
    }
    if args.split != "fixture":
        manifest["case_manifest"] = fingerprint(load_cases(args.cases))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "batch.json"
    runs_path = args.output / "runs.jsonl"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(
                "Output directory belongs to another configuration or cohort"
            )
    elif runs_path.exists():
        raise ValueError("Existing records have no matching batch manifest")
    else:
        write_json(manifest_path, manifest)
    completed = set()
    if runs_path.exists():
        prior = jsonl(runs_path)
        completed = {(row["case_id"], row["arm"]) for row in prior}
        if len(completed) != len(prior):
            raise ValueError("Existing batch has duplicate records")
    budget = Budget(**settings["budget"])
    progress(
        "batch",
        "%s: %d cases, %d arms, %d concurrent cases",
        args.split,
        len(rows),
        len(arms),
        args.jobs,
    )

    async def process_case(row):
        case_id = row["case_id"]
        if all((row["case_id"], arm) in completed for arm in arms):
            progress(case_id, "Skipping already recorded arms")
            return
        progress(case_id, "Staging original source and Maven dependencies")
        with tempfile.TemporaryDirectory(prefix="reproflake-study-") as workdir:
            start = perf_counter()
            root = Path(workdir)
            try:
                if args.split == "fixture":
                    case, original, context = fixture_stage(root)
                    cache = args.cache
                else:
                    case = Case.from_row(row)
                    original, cache, context = stage_archive(
                        args.archives / f"{case.archive_id}.zip",
                        case,
                        root,
                    )
                if not cache.is_dir():
                    raise FileNotFoundError("No Maven dependency cache")
            except (OSError, KeyError, ValueError, BadZipFile) as exc:
                for arm in arms:
                    if (row["case_id"], arm) not in completed:
                        reason = f"stage_{type(exc).__name__}"
                        save_row(
                            args.output,
                            {
                                "case_id": row["case_id"],
                                "project_id": row["project"],
                                "category": row.get("category"),
                                "split": args.split,
                                "arm": arm,
                                "provider_mode": manifest["provider_mode"],
                                "reproduced_status": "inconclusive",
                                "attempt_count": 0,
                                "retry_count": 0,
                                "retry_counts_by_category": {},
                                "rejection_reason": reason,
                                "stop_reason": reason,
                                "validated": None,
                                "maven_passed": False,
                                "wall_clock_seconds": round(perf_counter() - start, 4),
                                "attempts": [],
                            },
                        )
                print(f"Staging failed for {row['case_id']}: {exc}")
                return
            image = args.image or (
                STUDY_IMAGES.get(
                    case.java_version,
                    (
                        f"maven:3.9.11-eclipse-temurin-{case.java_version}"
                        if case.java_version
                        else IMAGE
                    ),
                )
            )
            runner = Maven(cache, image, budget.timeout, args.regression_scope)
            baseline, baseline_seconds = None, 0.0
            route, route_seconds = "", 0.0
            staging_seconds = perf_counter() - start
            for arm in arms:
                if (case.case_id, arm) in completed:
                    progress(case.case_id, "%s: result already recorded", arm)
                    continue
                progress(
                    case.case_id,
                    "Starting %s (%s)",
                    arm,
                    "replay" if args.replay else "live",
                )
                if args.replay:
                    provider = Replay(args.replay)
                elif settings.get("copilot_generator"):
                    provider = PilotCopilot(settings["copilot_generator"])
                else:
                    provider = live_provider(
                        live,
                        arm,
                        max_tokens=settings["qwen_max_tokens"],
                        checkpoint=checkpoint,
                    )
                run = Run(
                    case,
                    arm,
                    budget,
                    original,
                    runner,
                    provider,
                    context,
                    args.coordinator,
                    recipe=recipe_for(case),
                    route=route if arm != "one-shot-base" else "",
                    staging_seconds=staging_seconds
                    + (route_seconds if arm != "one-shot-base" else 0),
                    candidate_history=() if settings.get("save_candidates") else None,
                )
                if baseline is not None:
                    run.use_prior_baseline, run.baseline, run.baseline_seconds = (
                        True,
                        baseline,
                        baseline_seconds,
                    )
                run = await run_case(run)
                baseline, baseline_seconds = run.baseline, run.baseline_seconds
                if run.route and not route:
                    route, route_seconds = run.route, run.route_seconds
                artifact = args.output / case.case_id / arm
                if run.candidate_history is not None:
                    artifact.mkdir(parents=True, exist_ok=True)
                    write_json(
                        artifact / "candidates.json",
                        [
                            {"attempt": index, "text": text}
                            for index, text in run.candidate_history
                        ],
                    )
                if run.verdict and run.verdict.validated:
                    artifact.mkdir(parents=True, exist_ok=True)
                    (artifact / "repair.patch").write_bytes(
                        run.candidate.encode("utf-8")
                    )
                    (artifact / "pr.md").write_text(
                        f"# Repair {case.test_name}\n\n"
                        f"Run mode: {run.provider.mode}. Recipe: {run.recipe}. "
                        f"The patch passed the recorded trigger/control and regression checks.\n",
                        encoding="utf-8",
                    )
                elif run.baseline.failure or (run.verdict and run.verdict.diagnostic):
                    artifact.mkdir(parents=True, exist_ok=True)
                    diagnostic = (
                        run.verdict.diagnostic if run.verdict else run.baseline.failure
                    )
                    (artifact / "diagnostic.txt").write_text(
                        diagnostic, encoding="utf-8"
                    )
                    if run.verdict and run.verdict.reason == REVIEW:
                        (artifact / "review.patch").write_bytes(
                            run.candidate.encode("utf-8")
                        )
                save_row(args.output, run.record())

    slots = asyncio.Semaphore(args.jobs)

    async def bounded(row):
        async with slots:
            await process_case(row)

    async with asyncio.TaskGroup() as group:
        for row in rows:
            group.create_task(bounded(row))


def freeze(args):
    val = json.loads((args.validation / "batch.json").read_text(encoding="utf-8"))
    if (
        val["split"] != "validation"
        or val["provider_mode"] != "live"
        or val["settings"]["profile"] != "benchmark"
    ):
        raise ValueError("Freeze requires a live benchmark-profile validation batch")
    rows = load_cases(args.cases)
    if val.get("case_manifest") != fingerprint(rows):
        raise ValueError("Validation batch used a different case manifest")
    expected = {row["case_id"] for row in rows if row["split"] == "validation"}
    if set(val["case_ids"]) != expected or set(val["arms"]) != set(ARMS):
        raise ValueError("Freeze requires all validation cases and all arms")
    records = jsonl(args.validation / "runs.jsonl")
    complete_rows(records, val["case_ids"], ARMS)
    if any(
        record["split"] != "validation" or record["provider_mode"] != "live"
        for record in records
    ):
        raise ValueError("Validation records include the wrong split or provider mode")
    if not all(
        any(row["arm"] == arm and row["attempt_count"] for row in records)
        for arm in ARMS
    ):
        raise ValueError("Require observed model proposals from all arms before freeze")
    audit = json.loads(args.training_audit.read_text(encoding="utf-8"))
    if (
        val["settings"].get("qwen_checkpoint") is not None
        or audit["base"] != BASE
        or audit["revision"] != REVISION
        or audit["adapter_sha256"] != val["settings"]["models"]["QWEN_ADAPTER_SHA256"]
    ):
        raise ValueError("Training audit is for a different base or adapter")
    test = [row for row in rows if row["split"] == "test"]
    limit = args.limit if args.limit is not None else len(test)
    if not 1 <= limit <= len(test):
        raise ValueError("Invalid held-out cohort size")
    if args.output.exists():
        raise ValueError("Refusing to overwrite an existing protocol")
    write_json(
        args.output,
        {
            "experiment_version": 1,
            "settings": val["settings"],
            "seed": args.seed,
            "case_manifest": fingerprint(rows),
            "case_ids": select_cohort(test, limit, args.seed),
            "population_size": len(test),
            "training_audit": fingerprint(audit),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doc = commands.add_parser("doctor")
    doc.add_argument("--coordinator", default=COORDINATOR)
    doc.add_argument(
        "--qwen",
        action="store_true",
        help="Also check both configured Qwen model identities",
    )
    run = commands.add_parser("run")
    for subcommand in (doc, run):
        subcommand.add_argument(
            "--qwen-checkpoint",
            choices=QWEN_CHECKPOINTS,
            default="3b",
            help="Check a pinned Qwen checkpoint; 7b runs require a validation pilot cohort",
        )
    run.add_argument(
        "--split", choices=("fixture", "train", "validation", "test"), default="fixture"
    )
    run.add_argument("--profile", choices=("smoke", "benchmark"), default="smoke")
    run.add_argument(
        "--cases", type=Path, default=Path("data/reproflake/workflow_cases.csv")
    )
    run.add_argument("--archives", type=Path, default=Path("data/reproflake/archives"))
    run.add_argument("--cache", type=Path, default=Path("data/workflow/fixture-m2"))
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--replay", type=Path)
    run.add_argument("--coordinator", default=COORDINATOR)
    run.add_argument("--allow-public-source", action="store_true")
    run.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show live workflow and Maven trial progress on stderr",
    )
    run.add_argument(
        "--save-candidates",
        action="store_true",
        help="Save raw model responses locally for smoke runs, even if rejected",
    )
    run.add_argument("--arm", action="append", choices=ARMS)
    run.add_argument(
        "--copilot-generator",
        choices=(COORDINATOR,),
        help="Validation-only comparison generator",
    )
    run.add_argument("--case", action="append")
    run.add_argument("--frozen", type=Path)
    run.add_argument("--image")
    run.add_argument(
        "--jobs",
        type=int,
        default=1,
        choices=range(1, 5),
        help="Concurrent cases; arms remain sequential within a case",
    )
    run.add_argument(
        "--regression-scope", choices=("module", "test-class"), default="module"
    )
    for name in ("attempts", "trigger-trials", "control-trials", "timeout"):
        run.add_argument("--" + name, type=int)
    run.add_argument(
        "--qwen-max-tokens",
        type=int,
        default=QWEN_MAX_TOKENS,
        help="Shared completion budget for all live arms; recorded in the protocol",
    )
    frozen = commands.add_parser("freeze")
    frozen.add_argument("--cases", type=Path, required=True)
    frozen.add_argument("--validation", type=Path, required=True)
    frozen.add_argument("--training-audit", type=Path, required=True)
    frozen.add_argument("--limit", type=int)
    frozen.add_argument("--seed", type=int, default=590)
    frozen.add_argument("--output", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("--batch", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    training = commands.add_parser("training-audit")
    training.add_argument("--colab-run", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            if args.qwen_checkpoint != "3b" and not args.qwen:
                raise ValueError("--qwen-checkpoint requires --qwen for doctor")
            live = live_setup() if args.qwen else None
            result = asyncio.run(
                coordinate(("ready",), COORDINATOR_PREFLIGHT_SIGNAL, args.coordinator)
            )
            print(f"{args.coordinator}: {result}")
            if live:
                asyncio.run(verify_live_models(live, checkpoint=args.qwen_checkpoint))
                print("Qwen base and adapted model identities verified")
        elif args.command == "run":
            with show_progress(args.verbose):
                asyncio.run(execute(args))
        elif args.command == "freeze":
            freeze(args)
        elif args.command == "training-audit":
            audit(args.colab_run, args.output)
        else:
            summarize(
                jsonl(args.batch / "runs.jsonl"),
                args.output,
                manifest=json.loads(
                    (args.batch / "batch.json").read_text(encoding="utf-8")
                ),
            )
    except (OSError, ValueError, ProviderFailure) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
