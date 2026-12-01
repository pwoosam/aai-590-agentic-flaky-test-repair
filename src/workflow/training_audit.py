"""Audit Colab training provenance and export recorded loss metrics."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from .experiment import jsonl, write_json
from .providers import BASE, REVISION


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _losses(rows):
    result = []
    for row in rows:
        for key in ("loss", "eval_loss"):
            if key in row and "step" in row:
                loss = float(row[key])
                if not math.isfinite(loss) or loss < 0:
                    raise ValueError(f"Invalid {key} value at step {row['step']}")
                result.append((key, int(row["step"]), loss))
    return result


def audit(run: Path, output: Path):
    train, comparison = run / "train", run / "comparison-validation"
    training = _read(train / "run_config.json")
    evaluated = _read(comparison / "run_config.json")
    config = training["config"]
    if (
        config["model_id"] != BASE
        or config["revision"] != REVISION
        or training["dry_run"]
        or config != evaluated["config"]
        or evaluated["split"] != "validation"
        or training["data_manifest_sha256"] != evaluated["data_manifest_sha256"]
    ):
        raise ValueError("Training and validation do not have matching run provenance")
    adapter = train / "adapter"
    if (
        not (adapter / "adapter_config.json").is_file()
        or not (adapter / "tokenizer_config.json").is_file()
    ):
        raise ValueError("Adapter/tokenizer export is incomplete")
    with (adapter / "adapter_model.safetensors").open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != evaluated["adapter_sha256"]:
        raise ValueError("Validation used a different adapter")
    logged = set(_losses(jsonl(train / "metrics.jsonl")))
    trainer_state = _read(train / "trainer_state.json")
    state = _losses(trainer_state["log_history"])
    outcome = {}
    if (train / "status.json").is_file():
        status = _read(train / "status.json")
        selected = _read(train / "adapter_selection.json")
        if (
            status["status"]
            not in {"deadline", "target_reached", "cuda_oom", "invalid_validation"}
            or status["selection"] != selected
            or status["global_step"] != trainer_state["global_step"]
            or not 1 <= selected["step"] <= trainer_state["global_step"]
            or selected["adapter_sha256"] != digest
        ):
            raise ValueError("Training outcome disagrees with Trainer state or adapter")
        outcome = {
            "training_status": status["status"],
            "selected_checkpoint": selected,
            "epochs_reached": trainer_state["epoch"],
            "completed_epoch_target": (
                status["status"] == "target_reached"
                and status["matched_step_target"] is None
                and status["global_step"] == status["schedule_max_steps"]
                and math.isclose(
                    trainer_state["epoch"],
                    config["training"]["num_train_epochs"],
                    abs_tol=1e-6,
                )
            ),
        }
    # Colab evaluates again after saving trainer_state, possibly on the best checkpoint.
    loss = {(kind, step): value for kind, step, value in state}
    if not set(state) <= logged:
        raise ValueError("Training loss logs disagree")
    training_points = sum(kind == "loss" for kind, _ in loss)
    validation_points = sum(kind == "eval_loss" for kind, _ in loss)
    has_curve = min(training_points, validation_points) >= 2
    if not has_curve:
        print(
            "warning: Loss curve skipped; need at least two distinct steps per series "
            f"(training: {training_points}, validation: {validation_points}).",
            file=sys.stderr,
        )
    likelihood_path = comparison / "validation_likelihood.json"
    try:
        likelihood = _read(likelihood_path)
    except FileNotFoundError as exc:
        raise ValueError(
            f"Missing matched-validation report: {likelihood_path}. "
            "Export it from the same Colab run."
        ) from exc
    base, lora = likelihood["base"], likelihood["lora"]
    if (
        base["sequence_sha256"] != lora["sequence_sha256"]
        or base["examples"] != lora["examples"]
        or base["examples"] < 1
        or any(
            not math.isfinite(item["cross_entropy"]) or item["cross_entropy"] < 0
            for item in (base, lora)
        )
    ):
        raise ValueError("Base and adapted validation examples differ")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "series", "loss"))
        writer.writerows(
            (step, kind, value) for (kind, step), value in sorted(loss.items())
        )
    curve = output / "loss.svg"
    if has_curve:
        _plot(loss, curve)
    else:
        curve.unlink(missing_ok=True)
    write_json(
        output / "training-audit.json",
        {
            "base": BASE,
            "revision": REVISION,
            "adapter_sha256": digest,
            "data_manifest_sha256": training["data_manifest_sha256"],
            "sequence_sha256": base["sequence_sha256"],
            "matched_validation_examples": base["examples"],
            "cohort": likelihood["cohort"],
            "base_validation_cross_entropy": base["cross_entropy"],
            "adapted_validation_cross_entropy": lora["cross_entropy"],
            "loss_points": len(loss),
            "training_loss_points": training_points,
            "validation_loss_points": validation_points,
            "loss_curve_status": "available" if has_curve else "insufficient_points",
            **outcome,
        },
    )


def _plot(loss, path):
    max_step = max(1, max(step for _, step in loss))
    max_loss = max(0.01, max(loss.values()))
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">',
        '<path d="M56 36V300H608" fill="none" stroke="#333"/>',
        '<text x="260" y="346">Optimizer step</text>',
        f'<text x="24" y="44">{max_loss:.3g}</text>',
        '<text x="38" y="315">0</text>',
        f'<text x="575" y="319">{max_step}</text>',
        '<text x="56" y="24">Cross-entropy loss</text>',
    ]
    for index, (kind, color) in enumerate(
        (("loss", "#2563eb"), ("eval_loss", "#b45309"))
    ):
        points = " ".join(
            f"{56 + 552 * step / max_step:.1f},{300 - 264 * value / max_loss:.1f}"
            for (key, step), value in sorted(loss.items())
            if key == kind
        )
        lines += [
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>',
            f'<text x="{400 + index * 100}" y="24" fill="{color}">{kind}</text>',
        ]
    path.write_text("\n".join(lines + ["</svg>"]) + "\n", encoding="utf-8")
