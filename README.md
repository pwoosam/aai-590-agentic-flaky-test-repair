# Multi-Agent Flaky-Test Repair for CI/CD

**AAI 590 capstone**

This project tests whether fine-tuning Qwen2.5-Coder on historical Java/Maven
repairs improves patch yield. The Microsoft Agent Framework coordinates patch
generation and screening; Maven runs the target test offline in Docker.

## Results

The 3B and 7B comparisons used the same 182 ReproFlake cases from 21 unseen
projects. A candidate counted if the patched target test passed five consecutive
runs under the supported recipe. All cases stayed in the denominator, including
those that never reached test execution.

| Model | Base | Fine-tuned |
| --- | ---: | ---: |
| Qwen2.5-Coder 3B | 5/182 (2.75%) | 0/182 |
| Qwen2.5-Coder 7B | 3/182 (1.65%) | 0/182 |

Fine-tuning did not improve five-pass yield. The 3B adapter lowered matched
validation loss from 0.4260 to 0.2925, but better prediction of reference patches
did not translate into better holdout results. Five passes do not establish that
a flake was eliminated or that a patch is safe to merge.

## Review the results without live services

- [Evaluation notebook](notebooks/evaluate_local.ipynb): saved holdout runs,
  separate reproduction-based pilots, and the capstone Results and Conclusion.
- [3B training audit and loss data](outputs/workflow/training/): checkpoint
  provenance, training loss, and matched validation likelihood.
- [3B holdout](outputs/workflow/five-pass/3b/) and
  [7B holdout](outputs/workflow/five-pass/7b/): frozen manifests, candidate
  evidence, and `runs.jsonl` ledgers with 364 case/arm outcomes per model size.
- [Summary tables and artifact index](outputs/workflow/five-pass/paper/):
  yield, paired differences, terminal reasons, retries, and latency to a local
  result, not time to a published pull request.

## Repository contents

| File or directory | What it contains |
| --- | --- |
| [`README.md`](README.md), [`WORKFLOW.md`](WORKFLOW.md) | Project overview and file guide; workflow setup, fixture replay, and live evaluation instructions. |
| [`dataset_acquisition_eda.ipynb`](dataset_acquisition_eda.ipynb), [`reproflake_data.py`](reproflake_data.py) | **Data cleaning and EDA:** acquisition, integrity checks, metadata normalization, missingness and duplicate audits, and figures about execution evidence, repairs, and splits. |
| [`src/training/data.py`](src/training/data.py), [`src/training/prepare.py`](src/training/prepare.py) | Prepare repair pairs and original-only prompts, check project partitions, and package inputs for Colab. |
| [`train_3B_colab.ipynb`](notebooks/train_3B_colab.ipynb), [`train_7B_colab.ipynb`](notebooks/train_7B_colab.ipynb) | **Model training and optimization:** QLoRA, GPU memory checks, checkpoint selection by validation loss, and an optional learning-rate comparison. Saved outputs compare each adapter with its base model. |
| [`serve_3B_colab.ipynb`](notebooks/serve_3B_colab.ipynb), [`serve_7B_colab.ipynb`](notebooks/serve_7B_colab.ipynb) | Serve the pinned base model and selected adapter from a Colab GPU. |
| [`evaluate_local.ipynb`](notebooks/evaluate_local.ipynb), [`src/workflow/experiment.py`](src/workflow/experiment.py) | **Model and pipeline analysis:** run the local comparison and summarize saved ledgers, including paired yield, failures, retries, and timing. |
| [`src/five_pass_local.py`](src/five_pass_local.py), [`src/holdout_local.py`](src/holdout_local.py) | Freeze the final cohorts and check ledger completeness; shared study configuration, source review, and provenance helpers. |
| [`src/workflow/`](src/workflow/) | **Pipeline design and implementation:** `__main__.py` is the CLI; `cases.py` and `prepare.py` load and stage cases; `graph.py` coordinates the workflow; `prompting.py` and `providers.py` handle prompts and model clients. `diff_context.py`, `assertions.py`, and `maven.py` support patch screening and isolated test execution. `progress.py` tracks runs, and `training_audit.py` verifies training exports. The `__init__.py` files mark Python packages. |
| [`prompts/`](prompts/) | `qwen.toml` defines patch and retry prompts; `copilot.toml` defines routing prompts. |
| [`workflow_fixture/`](workflow_fixture/) | `pom.xml`, `Value.java`, and `ValueTest.java` define a small Maven project; `replay.json` supplies scripted model responses. |
| [`workflow_tests/`](workflow_tests/) | `test_colab_training.py` and `test_colab_serving.py` cover notebook helpers; `test_handoff.py`, `test_holdout_local.py`, and `test_five_pass.py` cover handoff and cohort integrity; `test_workflow.py`, `test_assertions.py`, and `test_patch_line_endings.py` cover orchestration and patch checks. |
| [`requirements.txt`](requirements.txt), [`requirements-workflow.txt`](requirements-workflow.txt), [`.env.example`](.env.example), [`.gitignore`](.gitignore) | Notebook/data and workflow dependencies, an example deployment configuration, and exclusions for raw data, credentials, and caches. |
| [`outputs/workflow/`](outputs/workflow/) | Training audit and loss data (`training/`), archived pilot runs (`pilot-*`) and their comparisons (`paper/`), and final holdout evidence (`five-pass/`). |

## Local setup

Use Python 3.11+ and Git. Full data acquisition also requires the system
`libarchive` library. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-workflow.txt
python -m black --check .
```

Use `7b` in both paths for the 7B comparison. For an end-to-end smoke test, see
the [fixture replay](WORKFLOW.md#run-the-vertical-slice). For a new live run, use
the [holdout setup guide](WORKFLOW.md#run-the-capstone-holdout-from-local-jupyter)
and a separate output directory. Keep deployment credentials out of notebooks
and Git; see [`.env.example`](.env.example).

## Data and training

[ReproFlake](https://arxiv.org/abs/2605.21677) contains 1,115 test cases from
140 projects across 300 source archives. Projects were kept disjoint across
training (869 cases), validation (64), and test (182). Reference fixes are
used as training targets and for scoring, never as context for generating
evaluation patches.

Open the saved notebooks to inspect results without rerunning them. To reproduce
the data analysis, start `python -m jupyter lab dataset_acquisition_eda.ipynb`.
Full acquisition needs about 48 GB plus working space; raw files and generated
EDA artifacts are kept in ignored `data/reproflake/` and `outputs/reproflake/`.
For model training, prepare and archive the inputs after acquisition:

```bash
python -m src.training.prepare --output outputs/reproflake/repair_pairs
(cd outputs/reproflake && zip -r repair_pairs.zip repair_pairs)
```

Follow the relevant Colab training notebook for GPU
setup, run configuration, and adapter export. The [ReproFlake dataset](https://doi.org/10.5281/zenodo.17508466)
is listed as CC BY 4.0; included projects retain their own licenses.

## Acknowledgments and AI use

As disclosed in the capstone paper, **GitHub Copilot** assisted with generating and refining Microsoft Agent Framework workflow components, supporting the model training pipeline, and helping with model hosting and execution in Google Colab. It also assisted with repository documentation.

Separately, **Qwen2.5-Coder** generated patch candidates in the experiments.
**GPT-6.1 Sol** was used for workflow routing and generated candidates in one exploratory pilot; it was not a final holdout arm.
