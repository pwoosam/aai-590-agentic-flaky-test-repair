"""The MAF graph with bounded deterministic evidence and retry edges."""

import asyncio
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

from agent_framework import WorkflowBuilder, WorkflowContext, executor

from .cases import Case
from .maven import (
    Baseline,
    Budget,
    Maven,
    Verdict,
    normalize_candidate,
    reproduce,
    validate,
)
from .progress import progress
from .prompting import (
    REPRODUCED_TARGET_EVIDENCE,
    coordinator_routing_signal,
    prompt_messages,
    retry_feedback,
)
from .providers import ProviderFailure, coordinate

ARMS = ("one-shot-base", "workflow-base", "workflow-adapted")
FIVE_PASS_ARMS = ("workflow-base", "workflow-adapted")
DATASET_FLAKE_EVIDENCE = (
    "ReproFlake records this case as flaky; the original was not run locally."
)


@dataclass
class Run:
    case: Case
    arm: str
    budget: Budget
    original: Path
    runner: Maven
    provider: object
    prompt_context: dict
    coordinator_model: str | None
    use_prior_baseline: bool = False
    recipe: str = ""
    route: str = ""
    route_seconds: float = 0.0
    staging_seconds: float = 0.0
    baseline: Baseline = field(default_factory=lambda: Baseline("not_run"))
    baseline_seconds: float = 0.0
    attempts: list[dict] = field(default_factory=list)
    retry_category: str | None = None
    feedback: str = ""
    candidate: str = ""
    candidate_history: tuple[tuple[int, str], ...] | None = None
    seen: set[str] = field(default_factory=set)
    verdict: Verdict | None = None
    stopped_by: str = ""
    started: float = field(default_factory=perf_counter)
    five_pass: bool = False

    @property
    def limit(self):
        return 1 if self.arm == "one-shot-base" else self.budget.attempts

    def record(self):
        retries = {}
        for attempt in self.attempts:
            category = attempt["retry_category"]
            if category:
                retries[category] = retries.get(category, 0) + 1
        last = self.verdict
        return {
            "case_id": self.case.case_id,
            "project_id": self.case.project,
            "category": self.case.category,
            "split": self.case.split,
            "arm": self.arm,
            "provider_mode": self.provider.mode,
            "recipe": self.recipe or None,
            "coordinator_route": self.route or None,
            "coordinator_seconds": self.route_seconds,
            "reproduced_status": self.baseline.status,
            "attempt_count": sum(
                attempt["candidate_returned"] for attempt in self.attempts
            ),
            "retry_count": sum(retries.values()),
            "retry_counts_by_category": retries,
            "rejection_reason": (last.reason if last else self.baseline.reason) or None,
            "validated": last.validated if last else None,
            "maven_passed": bool(last and last.maven_passed),
            "wall_clock_seconds": round(
                perf_counter()
                - self.started
                + self.staging_seconds
                + (self.baseline_seconds if self.use_prior_baseline else 0),
                4,
            ),
            "stop_reason": self.stopped_by or None,
            "attempts": self.attempts,
        }


def recipe_for(case: Case) -> str:
    if case.split == "fixture":
        return "fixture"
    if case.nondex_seed:
        return "nondex"
    if case.polluter or case.category in {"Order-dependent", "Time-dependent"}:
        return "unsupported"
    return "rerun"


@executor(id="reproduce")
async def baseline_node(run: Run, ctx: WorkflowContext[Run]) -> None:
    run = replace(run)
    if run.use_prior_baseline:
        progress(run.case.case_id, "%s: reusing the paired original baseline", run.arm)
    else:
        if run.recipe == "unsupported":
            run.baseline = Baseline("unsupported", "unsupported_recipe")
        elif run.five_pass:
            run.baseline = Baseline("not_checked")
        else:
            start = perf_counter()
            run.baseline = await asyncio.to_thread(
                reproduce, run.runner, run.original, run.case, run.recipe, run.budget
            )
            run.baseline_seconds = perf_counter() - start
    progress(
        run.case.case_id,
        "%s: original baseline %s (%s)",
        run.arm,
        run.baseline.status,
        run.baseline.reason or "no error",
    )
    await ctx.send_message(run)


@executor(id="coordinate")
async def coordinator_node(run: Run, ctx: WorkflowContext[Run]) -> None:
    run = replace(run)
    if run.coordinator_model and run.arm != "one-shot-base" and not run.route:
        progress(run.case.case_id, "%s: waiting for the coordinator", run.arm)
        start = perf_counter()
        try:
            run.route = await coordinate(
                ("test_context", "related_context"),
                coordinator_routing_signal(run.recipe),
                run.coordinator_model,
            )
        except ProviderFailure as exc:
            run.verdict = Verdict(None, str(exc))
            run.stopped_by = "coordinator_error"
        run.route_seconds = perf_counter() - start
        progress(run.case.case_id, "%s: coordinator %s", run.arm, run.route or "failed")
    await ctx.send_message(run)


@executor(id="propose")
async def propose_node(run: Run, ctx: WorkflowContext[Run]) -> None:
    run = replace(run, attempts=[*run.attempts])
    context = dict(run.prompt_context)
    context["environment"] = dict(context["environment"])
    if run.route == "test_context":
        context["files"] = [
            item
            for item in context["files"]
            if item["kind"] in {"failing test", "reported polluter"}
        ]
    if run.five_pass:
        context["environment"]["Dataset evidence"] = DATASET_FLAKE_EVIDENCE
    else:
        context["environment"]["Fresh original result"] = REPRODUCED_TARGET_EVIDENCE
    if run.arm != "one-shot-base" and run.baseline.failure:
        context["environment"]["Original failure"] = run.baseline.failure[:350]
    attempt = {
        "index": len(run.attempts) + 1,
        "retry_category": run.retry_category,
        "candidate_returned": False,
        "finish_reason": None,
        "rejection_reason": None,
        "validated": None,
    }
    run.attempts.append(attempt)
    progress(
        run.case.case_id,
        "%s: requesting proposal %d/%d (%s)",
        run.arm,
        attempt["index"],
        run.limit,
        run.retry_category or "initial",
    )
    start = perf_counter()
    try:
        proposal = await run.provider.propose_with_metadata(
            prompt_messages(context, run.feedback)
        )
    except ProviderFailure as exc:
        run.verdict = Verdict(None, str(exc))
        run.stopped_by = "provider_error"
        attempt["rejection_reason"] = str(exc)
        progress(
            run.case.case_id,
            "%s: proposal request failed after %.1fs",
            run.arm,
            perf_counter() - start,
        )
    else:
        run.candidate = proposal.text
        attempt["candidate_returned"] = True
        attempt["finish_reason"] = proposal.finish_reason
        progress(
            run.case.case_id,
            "%s: received proposal %d after %.1fs (finish_reason=%s)",
            run.arm,
            attempt["index"],
            perf_counter() - start,
            proposal.finish_reason or "unavailable",
        )
        if run.candidate_history is not None:
            run.candidate_history += ((attempt["index"], run.candidate),)
        run.candidate, attempt["candidate_normalizations"] = await asyncio.to_thread(
            normalize_candidate, run.candidate, run.original
        )
    await ctx.send_message(run)


@executor(id="validate")
async def validate_node(run: Run, ctx: WorkflowContext[Run]) -> None:
    # Edges may still be evaluating the prior message while the next node runs.
    run = replace(
        run, attempts=[*run.attempts[:-1], dict(run.attempts[-1])], seen=set(run.seen)
    )
    if run.candidate in run.seen:
        run.verdict = Verdict(False, "duplicate_candidate")
        run.stopped_by = "duplicate_candidate"
    else:
        run.seen.add(run.candidate)
        progress(
            run.case.case_id,
            "%s: validating proposal %d",
            run.arm,
            run.attempts[-1]["index"],
        )
        run.verdict = await asyncio.to_thread(
            validate,
            run.runner,
            run.original,
            run.case,
            run.recipe,
            run.budget,
            run.baseline,
            run.candidate,
            **({"five_pass": True} if run.five_pass else {}),
        )
    verdict = run.verdict
    progress(
        run.case.case_id,
        "%s: proposal %d %s (%s)",
        run.arm,
        run.attempts[-1]["index"],
        verdict.reason or "validated",
        verdict.validation_stage or "proposal",
    )
    run.attempts[-1].update(
        rejection_reason=verdict.reason or None,
        validated=verdict.validated,
        maven_passed=verdict.maven_passed,
        validation_stage=verdict.validation_stage,
    )
    if run.five_pass:
        run.attempts[-1]["target_trials"] = list(verdict.target_trials)
    if verdict.applied_patch is not None:
        run.candidate = verdict.applied_patch
    if not verdict.validated:
        if verdict.retryable and len(run.attempts) < run.limit:
            run.retry_category = verdict.reason
            run.feedback = retry_feedback(
                verdict.reason, verdict.diagnostic, run.candidate
            )
        elif not run.stopped_by:
            run.stopped_by = "attempt_budget" if verdict.retryable else verdict.reason
    await ctx.send_message(run)


@executor(id="report")
async def report_node(run: Run, ctx: WorkflowContext[None, Run]) -> None:
    await ctx.yield_output(run)


def _can_propose(run):
    return (
        run.baseline.status == ("not_checked" if run.five_pass else "reproduced")
        and not run.baseline.reason
    )


def _retry(run):
    return run.verdict.retryable and len(run.attempts) < run.limit


def build_workflow():
    builder = WorkflowBuilder(start_executor=baseline_node)
    builder.add_edge(baseline_node, coordinator_node, condition=_can_propose)
    builder.add_edge(
        baseline_node, report_node, condition=lambda item: not _can_propose(item)
    )
    builder.add_edge(
        coordinator_node, propose_node, condition=lambda item: not item.stopped_by
    )
    builder.add_edge(
        coordinator_node, report_node, condition=lambda item: bool(item.stopped_by)
    )
    builder.add_edge(
        propose_node, validate_node, condition=lambda item: not item.stopped_by
    )
    builder.add_edge(
        propose_node, report_node, condition=lambda item: bool(item.stopped_by)
    )
    builder.add_edge(validate_node, propose_node, condition=_retry)
    builder.add_edge(
        validate_node, report_node, condition=lambda item: not _retry(item)
    )
    return builder.build()


async def run_case(run: Run) -> Run:
    events = await build_workflow().run(run)
    for event in events:
        if event.type in {"error", "executor_failed"}:
            raise RuntimeError(f"Workflow {event.type}: {event.data}")
    outputs = events.get_outputs()
    if len(outputs) != 1 or not isinstance(outputs[0], Run):
        raise RuntimeError("The workflow did not emit exactly one result")
    return outputs[0]
