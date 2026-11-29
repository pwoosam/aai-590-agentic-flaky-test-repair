# Flaky-test repair experiment

The Python Microsoft Agent Framework graph reproduces an original Java/Maven
failure before asking for a repair. Copilot GPT-6.1 Sol only coordinates; the
configured Qwen model is the only live diff generator. Maven and deterministic
validation code decide whether a candidate passes. Each retry asks for a full
replacement diff against the same original source. Before apply, the validator
matches diff lines to each target file's LF or CRLF endings without relaxing
context checks. Mixed-ending files require exact matching. The exported patch
uses the same line endings as the patch that was tested. No changes are pushed
and no PR is opened.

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
or sent to providers. The runner currently supports Maven/Surefire reruns and
NonDex 2.1.1 with the published seed. Unsupported trigger recipes, absent
images/dependencies, missing XML, and timeouts are recorded as funnel outcomes.
Use `--image` to select a compatible image before freezing research settings.
The smoke narrows the regression check to the target class. The default is
the whole target module; freeze and report whichever regression scope the
validation pilot supports.

## Connect deployed Qwen and freeze the comparison

Set `QWEN_ENDPOINT` to the URL of your chat-completions endpoint,
`QWEN_BASE_MODEL` and `QWEN_ADAPTED_MODEL` to its two model IDs, and
`QWEN_ADAPTER_SHA256` to the SHA-256 of the deployed adapter file. Supply
`QWEN_API_KEY` through the environment if needed. Do not copy tokens into source
or experiment artifacts. Enable source transmission only for reviewed, public
ReproFlake inputs with `--allow-public-source`.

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

1. Rerun the real validation case twice without `--replay`, once with
   `--arm workflow-base` and once with `--arm workflow-adapted`. Use new output
   directories and `--allow-public-source`. This verifies the actual service
   identity and the path from proposal to verdict.
2. Audit the exported Colab run and review the training/validation curve and
   matched validation loss. Notebook screenshots and synthetic logs do not
   satisfy this gate.

   ```bash
   python -m src.workflow training-audit --colab-run /path/to/colab-run \
     --output outputs/workflow/training
   ```

3. Use validation-only pilots to calibrate trial limits and timeouts; keep the
   exact same finalized flags for the held-out run. `--jobs` permits up to
   four concurrent cases; use what the validation machine can sustain.
   Run all validation cases
   with all three paired arms and then freeze:

   ```bash
   python -m src.workflow.prepare --split validation
   python -m src.workflow run --split validation --profile benchmark \
     --allow-public-source --output outputs/workflow/validation
   python -m src.workflow freeze --cases data/reproflake/workflow_cases.csv \
     --validation outputs/workflow/validation \
     --training-audit outputs/workflow/training/training-audit.json \
     --output outputs/workflow/frozen.json
   ```

   If validation indicates that all 182 held-out cases are impractical, choose
   `freeze --limit N` before executing **any** held-out case. Sampling is
   seeded and project-aware. The freeze records the full population size and
   selected case IDs.
4. Download the frozen held-out cohort, run it without changes, and export the
   paper tables:

   ```bash
   python -m src.workflow.prepare --split test --frozen outputs/workflow/frozen.json
   python -m src.workflow run --split test --profile benchmark --allow-public-source \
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
