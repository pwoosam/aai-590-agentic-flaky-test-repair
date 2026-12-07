# Flaky-test repair workflow

For the capstone’s final 182-case comparison, see the
[five-pass holdout](#run-the-capstone-holdout-from-local-jupyter). The
reproduction, regression, and assertion-review procedure below describes the
general workflow and the earlier pilots, not the final scoring protocol.

In the reproduction-based workflow, the Python Microsoft Agent Framework
graph reproduces an original Java/Maven failure before asking for a repair.
Copilot GPT-6.1 Sol can route the workflow; Qwen generates the diffs in the
Qwen arms. Maven and deterministic
validation code decide whether a candidate passes. Original target trials stop
as soon as they show both a clean pass and a failure; the original regression
suite still runs to establish a baseline. If only one outcome appears and
the trials remain valid, the runner uses the full trial budget. A patch must
still pass every configured target trial and the regression check.

All arms ask Qwen to produce a minimal unified diff that preserves the
original assertions. The prompt includes a small unrelated formatting example,
repository-relative paths, and numbered source. When the source file doesn't
fit, the prompt prioritizes the complete failing Java method; oversized
methods are still bounded by the prompt budget. Displayed line numbers are
not part of the diff body. The user message can include up to 7,500
characters, with at most 2,800 characters of source per related file.
Colab enforces the checkpoint's separate 32,768-token combined input/output
limit and a 512 KiB request body limit. With 2,048 output tokens reserved, the
tokenized input can use up to 30,720 tokens. The prompt specifies `diff --git `
or `--- `, hunk prefixes, and line counts. A malformed-diff retry sends the
parser diagnostic and repeats those rules.

All arms use the same wrapper cleanup:
unwrap a single Markdown fence that encloses the whole response or remove an
initial `diff -ruN` preamble directly before `---`/`+++` file headers. When a
hunk fails parsing, the workflow can also restore a missing context space if
the old lines match the staged original at the declared positions and the
declared counts balance. It can separately recount a well-marked hunk when
its boundaries are unambiguous and context and removed lines match the
staged original. If the entire old side of a hunk has a unique source match
after ignoring leading or trailing tabs and spaces, the workflow copies the
original whitespace into its context and removed lines and logs
`source_whitespace`. It leaves added lines, internal whitespace, paths, and
hunk start positions unchanged. Git still has to accept the result.
If a complete patch response ends without a newline, the workflow adds the
terminator Git requires and logs `terminal_newline`. On an apply failure, retry
feedback shows the first old-side mismatch at the reported hunk position
when available, including indentation. Duplicate detection compares the
normalized patch text. Before apply, the validator matches diff lines to the
target's LF or CRLF endings; mixed-ending files require exact matching.
The exported patch is the one tested. No changes are pushed and no PR is opened.

The validator compares edited Java test assertions within their original method,
not against ReproFlake's reference patches. It accepts supported order-independent
rewrites that retain the expected values, including the published Hutool
membership pattern, without treating order as part of the test's purpose. A
size check that was already separate must stay in place unless its coverage is
preserved. Removed checks with no replacement, vacuous replacements, and
disabled tests still fail. For unfamiliar rewrites, a candidate that passes
Maven is recorded as `assertion_review_required` and saved in `review.patch`,
not counted as a validated repair. References can be audited separately without
being exposed to the repair workflow.

## Where prompts are defined

[Qwen's prompt templates](prompts/qwen.toml) contain the repair instructions,
source-context layout, retry feedback, and connectivity probe.
[Copilot's templates](prompts/copilot.toml) contain the route-selection prompt
and its connectivity variant. [`src/workflow/prompting.py`](src/workflow/prompting.py)
renders them; the workflow graph decides when to use each one. The training
and serving notebooks keep their own prompts so they remain self-contained.

If you change experimental prompt wording, update `DIFF_PROMPT_POLICY` in
`prompting.py` and use a fresh output directory so results from different prompts
aren't combined.

## Run the vertical slice

Use Python 3.11+, Git, a working Docker engine, and an authenticated Copilot
account. Install the workflow packages separately from the notebook packages.
Install `requirements.txt` as well if you need to download ReproFlake assets.

```bash
python -m pip install -r requirements-workflow.txt
python -m src.workflow doctor
docker pull maven:3.9.11-eclipse-temurin-17
mkdir -p data/workflow/fixture-m2
docker run --rm \
  -v "$PWD/workflow_fixture:/fixture:ro" \
  -v "$PWD/data/workflow/fixture-m2:/m2" \
  maven:3.9.11-eclipse-temurin-17 \
  sh -c 'mkdir /tmp/project && cp -R /fixture/. /tmp/project && cd /tmp/project && mvn -B -q -Dmaven.repo.local=/m2 test'
python -m src.workflow run \
  --replay workflow_fixture/replay.json --output outputs/workflow/fixture
python -m src.workflow summarize \
  --batch outputs/workflow/fixture --output outputs/workflow/fixture-summary
```

The online Maven command above warms dependencies **only for the checked-in
fixture**. The workflow runs Maven offline. The fixture uses an explicit input
switch to exercise a matching failure and a clean control. It then replays
three responses: a malformed diff, a Java compilation error, and a passing
replacement diff. Expected telemetry: three attempts, two retries (one
`malformed_diff` and one `compile_failure`), and a local `repair.patch` and
`pr.md`. The replay is not evidence of Qwen repair performance.

To run one real validation case using publisher archives and its NonDex seed:

```bash
python -m pip install -r requirements.txt
docker pull maven:3.8.8-eclipse-temurin-11
CASE=hutoolhutoolcore8761c24getFieldNamesTest
python -m src.workflow.prepare --split validation --case "$CASE"
python -m src.workflow run --split validation --case "$CASE" --attempts 1 \
  --trigger-trials 3 --regression-scope test-class \
  --replay workflow_fixture/replay.json --output outputs/workflow/real-smoke
```

This run does not pass off a fixture repair as a real-case patch: the single
malformed replay response exercises the proposal and rejection stages. Only
original source and dependencies are staged. The full ZIP, fixed source,
reference patch, issue/PR contents, and historic test output are never mounted
or sent to providers. The runner supports Maven/Surefire reruns and NonDex with the published seed.
It uses NonDex 2.1.1 except when a Java 17 archive contains the 2.1.7 plugin
JAR and POM. Java 8, 11, and 17 benchmark cases default to Maven 3.8.8
Temurin images; the fixture keeps its own Maven 3.9.11 image. Unsupported trigger recipes, absent
images/dependencies, missing XML, and timeouts are recorded as funnel outcomes.
Use `--image` to select a compatible image before freezing research settings.
The smoke narrows the regression check to the target class. The default is
the whole target module; freeze and report whichever regression scope the
validation pilot supports.

For a live smoke run, add `--save-candidates` and use a new output directory
to inspect raw model responses. Each case/arm gets a `candidates.json` with
attempt numbers and response text, including duplicates and malformed diffs.
A failed request that returned no candidate appears only in `runs.jsonl`.
Each attempt in `runs.jsonl` records `finish_reason` independently of the
validation result. `length` means Qwen reached the output token limit; `stop`
means it emitted an end-of-sequence token in the Colab server. The field is
`null` when no recognized reason is available, including failed requests and
replay. Verbose progress also shows the reason for returned proposals.
Keep these files local; they may contain excerpts of the input source.
`runs.jsonl` records `candidate_normalizations` separately for each returned
response, including `missing_context_prefix`, `hunk_recount`,
`source_whitespace`, and `terminal_newline`. An empty list means no
normalization was applied. `validation_stage` records where validation
finished (`screen`, `apply`, `assertions`, or `maven`), separate from whether
it passed. It is `null` when validation was not reached. Use a fresh output
directory when changing recorded settings, including the prompt budget.

Add `-v` or `--verbose` to `python -m src.workflow run` to see timestamped
progress in the terminal: case staging, original reproduction, coordinator
and proposal activity, patch validation, and each Maven trial. Progress goes
to stderr without printing credentials, prompts, raw model output, or Maven
output. It does not change benchmark settings, so it can also be enabled when
resuming a run.

## Connect deployed Qwen and freeze the comparison

To run Qwen on Colab, upload or open
[`notebooks/serve_3B_colab.ipynb`](./notebooks/serve_3B_colab.ipynb), select a GPU
runtime, and select the same Drive `train/adapter` export that you will audit.
The notebook loads the pinned base and adapted model together. Add
`NGROK_AUTHTOKEN` to Colab Secrets and grant the notebook access. Run the
optional ngrok tunnel section to connect from your workflow host, then copy
the four exports from **Connection URL and MAF configuration** into the
repository-root `.env` file. Leave Docker, Maven, and the authenticated GitHub
Copilot coordinator on the workflow host. If you're switching tunnel
providers mid-session, restart the Colab runtime and rerun the notebook.

```bash
python -m pip install -r requirements-workflow.txt
cp -n .env.example .env
chmod 600 .env
```

Replace the four Qwen connection settings in `.env` with the notebook's values
and add the generated bearer token as `QWEN_API_KEY`. Both `NAME=value` and
the notebook's `export NAME='value'` syntax work. The workflow loads these five
settings automatically for `doctor --qwen` and live runs. Shell exports take
precedence over `.env`; unset stale exports if you want to use the file instead.
`.env` is ignored by Git. Never put the token in `.env.example`.

```bash
python -m src.workflow doctor --qwen
```

The ngrok auth token starts the tunnel; it is not the Qwen API bearer token.
Keep the ngrok token in Colab Secrets, not in the repository `.env`. Inference
does not call OpenAI. Colab sign-in and Drive authorization are still required.
Use the public HTTPS hostname for temporary, interactive experiments where
permitted by [Colab's restrictions](https://research.google.com/colaboratory/faq.html#disallowed-activities).
The API still returns non-streaming completions; switching tunnels does not
change the workflow's Qwen timeout. See [ngrok's free-plan limits](https://ngrok.com/docs/pricing-limits/free-plan-limits).
Stop the tunnel and server when finished, clear token output, and remove the
expired token from `.env` or unset `QWEN_API_KEY` if you exported it. After a
notebook restart, refresh the URL and token from the notebook. If free runtime
or network limits prevent the validation pilot from completing
reliably, use a suitable runtime before freezing the run. The API can also
run without a tunnel for clients on the same host as the notebook runtime.

An application using the OpenAI Python SDK can make the same request using
the `/v1` base URL printed by the notebook (not the full MAF endpoint):

```python
import os

from dotenv import dotenv_values
from openai import OpenAI

config = {**dotenv_values(".env", interpolate=False), **os.environ}
client = OpenAI(
    base_url=config["QWEN_ENDPOINT"].removesuffix("/chat/completions"),
    api_key=config["QWEN_API_KEY"],
)
reply = client.chat.completions.create(
    model=config["QWEN_ADAPTED_MODEL"],
    messages=[{"role": "user", "content": "Reply with READY. Do not write code."}],
    temperature=0,
    max_tokens=16,
)
print(reply.choices[0].message.content)
```

### Endpoint contract

Set `QWEN_ENDPOINT` to the chat-completions URL,
`QWEN_BASE_MODEL` and `QWEN_ADAPTED_MODEL` to its two model IDs, and
`QWEN_ADAPTER_SHA256` to the SHA-256 of the deployed adapter file. Supply
`QWEN_API_KEY` in `.env` or through the shell environment if needed. For any
deployment, do not copy tokens into source or experiment artifacts. Enable
source transmission only for reviewed, public ReproFlake inputs with
`--allow-public-source`.

The client sends `model`, `messages`, `temperature: 0`, and `max_tokens: 2048`.
The service must use the pinned Qwen tokenizer/chat template, greedy decoding,
and matching 4-bit quantization. It must return the actual served model ID,
`choices[0].message.content`, and the following `reproflake_model` provenance
object in each completion. For the base model `adapter_sha256` must be `null`.
The endpoint should derive this metadata from the loaded model, not echo the
request. Switching away from replay involves configuration, not a code edit.
Run `python -m src.workflow doctor --qwen` to check both model identities
without sending any case data. A live benchmark also runs this preflight
before recording any case results.

```json
{
  "base": "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit",
  "revision": "84f4805873850233fe5b2b156d3e3435425b4098",
  "quantization": "bnb-4bit-nf4",
  "adapter_sha256": null,
  "chat_template": "qwen2.5-instruct",
  "do_sample": false
}
```

1. Rerun the real validation case without `--replay`, using a fresh output
   directory and `--arm workflow-base --arm workflow-adapted --allow-public-source`.
   If the flake reproduces, this exercises both models on the same baseline.
2. Before freezing the holdout, complete the paired validation comparison in
   the training notebook. Audit the selected arm's directory, which contains `train/` and
   `comparison-validation/validation_likelihood.json`. If the challenger won,
   use the `challenger/` subdirectory of the Drive run. The audit is not needed
   to run validation. It records available loss points in `loss.csv`; too few
   points to plot a curve do not block the freeze.

   ```bash
   python -m src.workflow training-audit --colab-run /path/to/colab-run \
     --output outputs/workflow/training
   ```

3. Use validation-only pilots to calibrate trial limits and timeouts; keep the
   exact same finalized flags for the held-out run. `--jobs` permits up to
   four concurrent cases; use `--jobs 1` for the single-GPU notebook endpoint,
   which returns HTTP 429 if a completion is already in progress. Check real
   generations in the pilot: the short `doctor` prompt does not exercise the
   full output budget. The Qwen client uses a five-minute request timeout;
   `--timeout` controls Maven only. Run all validation cases with all three
   paired arms. If a smaller completion budget is needed, pilot
   `--qwen-max-tokens` (default 2,048) uniformly across the arms and use the
   same cap in validation and test. Record token-limit finishes separately
   from timeouts and from malformed diffs. The cap is recorded in the batch
   settings and checked against the freeze. Then freeze the holdout:

   ```bash
   python -m src.workflow.prepare --split validation
   python -m src.workflow run --split validation --profile benchmark --jobs 1 \
     --allow-public-source --output outputs/workflow/validation
   python -m src.workflow freeze --cases data/reproflake/workflow_cases.csv \
     --validation outputs/workflow/validation \
     --training-audit outputs/workflow/training/training-audit.json \
     --output outputs/workflow/frozen.json
   ```

   The command above selects all 182 holdout cases. To run a smaller cohort,
   add `--limit 10` (or another size) before executing **any** holdout case.
   This samples a seeded, project-aware cohort without reducing validation
   or dropping benchmark arms. The freeze records the population and selected IDs.

4. Download the frozen held-out cohort, run it without changes, and export the
   paper tables:

   ```bash
   python -m src.workflow.prepare --split test --frozen outputs/workflow/frozen.json
   python -m src.workflow run --split test --profile benchmark --jobs 1 --allow-public-source \
     --frozen outputs/workflow/frozen.json --output outputs/workflow/test
   python -m src.workflow summarize --batch outputs/workflow/test \
     --output outputs/workflow/paper
   ```

`runs.jsonl` captures each case/arm, reproduction state, returned candidates,
dispatched retries by rejection category, terminal reason, validation outcome,
and elapsed seconds. A timeout after sending a retry counts as a retry but
not as a returned candidate. A non-reproduced/inconclusive case is retained;
`validated` is `null` when the final outcome is not evaluable. The benchmark
reports repair yield over all selected cases and conditional on reproduction,
paired differences (project-clustered intervals), and retry and latency tables.
Compare `workflow-adapted` against `workflow-base` for the effect of adaptation;
compare `workflow-base` against `one-shot-base` for the combined effect of
guidance and retry budget. Latency ends at a local result, not a published PR.
A passing patch is evidence only for the test conditions actually exercised.

### Run the capstone holdout from local Jupyter

To review the completed study, open the saved
[`evaluate_local.ipynb`](notebooks/evaluate_local.ipynb) without rerunning
cells, or use the [recorded evidence](README.md#review-the-results-without-live-services).

For a new **five-pass evaluation**, use Python 3.11+ and install `requirements.txt` and `requirements-workflow.txt`.

For a fresh checkout, run `python -m src.workflow.prepare` from the repository
root before freezing. With no `--split` argument this builds the case manifest
from metadata without downloading the source archives. The holdout cell
downloads only the archives needed by the frozen cohort.

Start with the notebook's final five-pass section. Freeze the full
test split directly and run the paired holdout with the 3B deployment, then switch
the Colab serving notebook and local `.env` to 7B and repeat. Sol is not a
holdout arm. Both families use the same cohort, generation settings and
offline Maven checks. The protocol keeps unsupported or blocked cases in
the selected denominator. No validation runs are required or used to
score these holdouts. It requires five consecutive patched target
passes using the supported case recipe; it does not run the original,
compare a regression baseline, or review assertion preservation. Report
this as five-pass candidate yield, not proof of flake removal.
Run each family's holdout cell after freezing that family; no confirmation
string is needed. The cell still checks the frozen manifest and environment
before execution.

The notebook preserves candidate and passing-patch files alongside the run
ledgers. The saved study is under `outputs/workflow/five-pass/`. The final
Results and Conclusion are notebook Markdown cells; the analysis cell
produces tables and an evidence index, not a separate prose export.

### Archived reproduction-based experiments

The historical notebook cells are not required to run or score the final
holdout. The earlier 3B training-audit cell requires `REPROFLAKE_COLAB_EXPORT`
to point to the local copy of the Colab run. The deadline pilot uses the same
six validation cases for the Qwen workflow
arms and GPT-6.1 Sol as a tool-free patch generator. The Sol option is
restricted to explicitly selected validation smoke cases and cannot run a
frozen test batch. The workflow and Maven budgets match the Qwen pilot; the
Copilot service manages its own output-token limit.

The notebook can also compare the pinned Qwen 7B base and its deployed
adapter on the same six cases. Configure the 7B endpoint and adapter in
`.env`, then run the **Qwen 7B base and fine-tuned adapter** section.
`doctor --qwen --qwen-checkpoint 7b` verifies both served identities; the
7B pilot reuses the 3B workflow budgets and writes a separate manifest and
ledger. That pilot checks serving provenance, not 7B training provenance.

The historical reproduction-based holdout cell still requires its launch
string. After interruption, that notebook path can
resume only at a complete-case boundary; preserve a partial case rather than
mixing original baselines across its arms. The CLI remains unchanged. The
evidence cell accepts only a complete frozen batch and writes the summary
tables and evidence index under `outputs/workflow/paper/`. The historical
full-validation batch was interrupted and is not used in the final results.
