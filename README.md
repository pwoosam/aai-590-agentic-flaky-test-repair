# aai-590-agentic-flaky-test-repair

**AAI 590 Capstone: Multi-Agent Flaky-Test Repair for CI/CD**

This repository supports a capstone paper on reproducing and repairing flaky tests
in Java/Maven CI pipelines. The proposed system uses the Microsoft Agent Framework
to coordinate failure reproduction, patch proposal, and isolated validation.
Qwen2.5-Coder-3B-Instruct will be fine-tuned on existing source code and fixing
patches from ReproFlake, without requiring new root-cause labels.

**Research question:** Does fine-tuning on prior flaky-test repairs improve the
validated repair rate compared with the same agent workflow using the base model?
Evaluation will use held-out projects, repeated tests under the conditions that
trigger flakiness, and regression checks.

## Current status

The full-corpus data acquisition and exploratory analysis are complete.
[dataset_acquisition_eda.ipynb](./dataset_acquisition_eda.ipynb) documents data
cleaning, repair patterns, historical execution outcomes, and project-wise splits.
[reproflake_data.py](./reproflake_data.py) supports acquisition, parsing, and
reference-pair preparation. The [Colab pipeline](#train-and-compare-on-colab)
implements LoRA training and static comparison against the same un-tuned Qwen
checkpoint. The [workflow guide](WORKFLOW.md) shows how to reproduce a failure,
validate candidate repairs in Maven, and run the paired comparison after the
Qwen endpoints are deployed. Neither the EDA nor the static comparison
establishes repair performance.

## Run the data analysis

Use Python 3.11+ and Git:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab dataset_acquisition_eda.ipynb
```

Select the environment's kernel and run all cells from this directory. The
notebook contains concise methodology, figures, quality audits, and computed
answers to the four data-summary questions.

### Complete-corpus acquisition

- **All metadata:** 1,115 cases, 300 archives, and project/commit/issue references.
- **Every source archive:** approximately **45.1 GB** across the three official
  individually downloadable collections.
- **Complete execution results:** approximately **2.61 GB**.
- Allow approximately **47.7 GB plus working space**. A disk-space check runs
  before acquisition; all raw data remains compressed.
- Downloads use at most four workers and resume `.part` files with validated
  HTTP ranges. Published sizes and MD5 checksums are verified before promotion;
  SHA-256 fingerprints and timestamps are retained in the download manifest.
  Cached archives are reverified on subsequent runs.
- The default notebook analyzes the **full corpus**, without artifact sampling
  or a 512 MB transfer cap. Downloaded code/scripts are never executed.

The alternative approximately 44 GB `data.zip` is a nested bundle of the source
archives, not additional data. It is not downloaded a second time.

## Outputs

Complete raw archives, metadata, and inspected original/patch bytes are retained
in ignored `data/reproflake/`. Tables, figures, split assignments, provenance,
and a report-ready `data_summary.md` are saved in ignored `outputs/reproflake/`.
The executed notebook retains its results.

The expanded EDA includes:

- Row-level normalization examples and before/after cohort counts.
- Missingness by mechanism and discovery source.
- Repair size, edit scope, and context-size distributions.
- Paired original/fixed comparisons with case and observation weighting.
- Correlation sensitivity checks and project-wise split composition.

Explanations and interpretations are written in Markdown cells. The report text
is an authored summary of the analyzed snapshot, not Python-generated prose.
Rerunning refreshes tables and figures; review the written findings if the data
snapshot changes.

Reference source/patch JSONL files are separated by project partition under
`data/reproflake/reference_pairs/`. These are **reference/training-preparation
pairs, not a turnkey SFT dataset**: source context was selected from patch paths
and therefore reveals edit locations. Do not feed this oracle context to
evaluation agents. The model pipeline below builds fresh original-only prompts
instead of consuming these exports.

The blind holdout manifest omits solution patches, fixed revisions, issue/PR
links, and patch-derived metrics. Trusted benchmark preparation must mount only
original source and permitted execution evidence, never the full archive or
reference outputs. Derive evaluation context independently from the failing
test and original repository.

## Dataset and attribution

ReproFlake, *A Dataset of Reproducible Flaky-Test Failures*:

- [Paper](https://arxiv.org/abs/2605.21677)
- [Official website](https://sites.google.com/view/reproflakedataset)
- [Artifact documentation](https://anonymous.4open.science/r/ReproFlake-C9E6/README.md)
- [Complete dataset](https://doi.org/10.5281/zenodo.17508466): approximately **44 GB**.
- Individually accessible archives:
  [part 1](https://zenodo.org/records/18474558),
  [part 2](https://zenodo.org/records/18634501),
  [part 3](https://zenodo.org/records/18605131).
- [Execution results](https://zenodo.org/records/18451345): approximately **2.61 GB**.

Zenodo declares **CC BY 4.0**. Cite the paper and dataset, and review the separate
licenses of included project code before training or redistribution. Upstream
metadata is mutable; cached raw bytes, URLs, timestamps, and SHA-256 fingerprints
identify the analyzed snapshot. Zenodo file checksums are retained as publisher
provenance and verified for every downloaded archive. Parsed source/patch ZIP
members are additionally CRC-checked and locally hashed.

The full execution-results ZIP is downloaded and streamed with libarchive rather
than materializing its approximately 356 MB central directory as Python objects.
All result entries contribute to inventories; every `.log` payload is read for
line and explicit UTF-8 replacement counts. Repetition summaries support individual
test rows, embedded repeated invocations, and NonDex XML-report rows. Report-level
outcomes remain separate from exactly named test outcomes. Locale thousands
separators and condition typos are normalized; negative duration sentinels become
missing without losing valid outcomes. Malformed, unmatched, skipped/unknown,
and duplicate evidence is audited. Original/fixed/order/code-change conditions
remain separate. Historical publisher trials are not new independent validation
or evidence of this project's agent performance.

## Interpretation and leakage controls

- Test instances, source archives, projects, and unique repairs are different
  units. Do not turn multiple tests sharing one fix into independent examples.
- Approximately 70/15/15% of projects define training/validation/test partitions.
  Shared parsed patches crossing partitions are quarantined. Exact checks cover
  all parsed source archives; near-duplicate and fork checks remain necessary.
- Normalize documented spelling/whitespace and known duplicated-owner URL
  errors; preserve raw data, missing revisions, and structural missingness.
- Source and patch sizes inform context/output complexity. Patch-derived
  quantities, fixing revisions, and solution-bearing issues are not blind inputs.
- Removed assertion lines are review signals, not proof of weakening; skipped
  or deleted tests are conservatively quarantined from pair exports.
- Binary differences and generated build-output edits are retained in corpus
  statistics but excluded from ordinary text-repair exports. Large snapshot
  diffs are not silently truncated; inspect target quality and tokenizer budgets
  before converting the reference pairs into SFT examples.
- `git apply --check` is a static consistency check in a temporary directory:
  it does **not** establish compilation, behavioral correctness, or flakiness
  elimination. No downloaded tests, scripts, or containers are run.

## Train and compare on Colab

The [training notebook](./notebooks/train_colab.ipynb) is self-contained: the
helpers, dependency list, and training script are included in its cells.
It uses Qwen2.5-Coder-3B-Instruct with Unsloth NF4 QLoRA, FP16 compute, and a
Colab T4, L4, or A100. No code ZIP, Git checkout, or alternate model profile is required.

Prepare the original-only repair inputs after running the acquisition notebook:

```bash
python -m src.training.prepare --output outputs/reproflake/repair_pairs
(cd outputs/reproflake && zip -r repair_pairs.zip repair_pairs)
```

After reviewing the project licenses and sensitive content, upload
`repair_pairs.zip` to `MyDrive/reproflake/`. Select a T4, L4, or A100, set a unique
`RUN_ID`, leave `RUN_MODE = "new"`, and run the notebook top to bottom.
The three-hour budget includes setup. Training uses a 16,384-token sequence cap
to limit GPU memory use, with 2,048 tokens reserved for the patch and up to 14,336
for the prompt and chat template. The notebook checks the longest eligible
sequences under the detected GPU's memory guard and stops if preflight fails.
Both preflight and training verify that decoder-layer gradient checkpointing
is active before the first batch.
T4 training remains capped at 12 GiB. L4
training leaves 2 GiB of free VRAM as headroom; L4 comparison and A100 training
and comparison leave 4 GiB. A passing preflight does not guarantee that Colab
will stay connected or that three epochs will fit.

If preflight fails, check the subprocess traceback, not just its exit code.
The notebook shows the last lines in the error and saves each attempt under
`runs/<RUN_ID>/memory_preflight/attempt-*.log` on Drive. Primary and challenger
attempt logs are saved beside their respective training artifacts. If the
dependency install fails, the install cell shows pip's error directly instead
of reporting a downstream preflight failure.

Start with a new run ID rather than reusing an older 32K run. If switching
within the same compute window, set `BUDGET_SECONDS` to the remaining allowance.

The primary targets up to three epochs at learning rate `1e-4` and selects
the lowest validation-loss checkpoint from a fixed validation cohort. The
first-epoch score is a reference point from this run, not a replication of
the old one-epoch schedule. A `5e-5` trial is optional and only runs after the
primary adapter is saved and there is measured capacity to score the same
optimizer step. `selection.json` reports the winner or why no challenger was
compared. If no checkpoint could be scored, the latest recoverable primary
adapter is exported as unscored. If a CUDA OOM or invalid validation loss
occurs after a checkpoint commits, the notebook stops and exports a saved
checkpoint without rerunning training.

On disconnect, reopen the same notebook on the same GPU family and VRAM capacity,
set `RUN_MODE = "resume"`, and reuse the exact `RUN_ID`. Start a new `RUN_ID` when
switching GPUs. The run pins the notebook's code, so resume an interrupted run
with the notebook version that started it. Do not use the same ID in two
runtimes at once.
Resume restores the newest verified full checkpoint in Drive (adapter,
optimizer, scheduler, RNG, and Trainer progress); updates after that save can
be lost. Reconnecting does not reset the deadline. After it expires, the
notebook can still export an existing checkpoint, but will not continue
training. Use the printed `train/adapter` path from the winning arm for serving.
To check recovery without using the main run, use a separate run ID,
interrupt after a `Drive checkpoint committed` message, restart, and confirm
that training restores that step and advances rather than starting at zero.

Project-disjoint assignments and checksums are validated before training.
Prompts use only original source and allowlisted environment evidence.
One representative per distinct repair prevents shared fixes from dominating
the training loss. Complete targets that exceed the budget are excluded from
SFT and counted, but long-reference cases remain in generation evaluation.
Prompt and padding tokens are masked from the loss.

After selecting an adapter, the notebook compares it with the base model on
validation. It records matched token-weighted loss, paired predictions, timing,
static patch similarity, and project-level bootstrap intervals. Keep the test
split untouched until model selection is frozen. A deadline-stopped run or
matched-step challenger is recorded as such, not as a completed three-epoch run.

Patch matching, textual diff parse rate, and changed-line F1 are static
reference-similarity diagnostics, not validated repair rates. The pipeline does
not apply patches or run Maven, repeated-trigger tests, or regression checks.
Peak CUDA measurements describe PyTorch's allocator, not GPU-wide usage.

## Serve Qwen for the live MAF evaluation

Open [the serving notebook](./notebooks/serve_colab.ipynb) in a fresh Colab GPU
runtime and select the audited `train/adapter` directory from Drive. It serves
both the pinned base and the fine-tuned model from one GPU. The optional
ngrok tunnel takes an `NGROK_AUTHTOKEN` from Colab Secrets. No OpenAI key is
needed. The notebook's **Connection URL and MAF configuration**
cell gives you the live URL and settings to put in the repository-root `.env`
file (see [`.env.example`](./.env.example)) for the
[local MAF evaluation](./WORKFLOW.md#connect-deployed-qwen-and-freeze-the-comparison).

## Validation

```bash
python -m compileall -q reproflake_data.py src
python -m black --check reproflake_data.py src dataset_acquisition_eda.ipynb notebooks/train_colab.ipynb
python -m black --check notebooks/serve_colab.ipynb
```

For headless execution with the existing dependencies:

```bash
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path("dataset_acquisition_eda.ipynb")
notebook = nbformat.read(path, as_version=4)
NotebookClient(
    notebook, timeout=None, kernel_name="python3",
    resources={"metadata": {"path": str(Path.cwd())}},
).execute()
nbformat.write(notebook, path)
PY
```
