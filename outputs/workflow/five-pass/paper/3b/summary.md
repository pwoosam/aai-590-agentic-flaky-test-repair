# Flaky-test repair experiment

**Endpoint: five consecutive post-patch passes; local reproduction and assertion preservation were not checked.**

## Funnel

| arm | selected | attempted | rejected | inconclusive_or_not_attempted | median_seconds_all | retry_count_distribution | five_pass_count | five_pass_rate_selected | first_attempt_five_pass | median_seconds_five_pass | returned_candidate | five_pass_rate_with_candidate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| workflow-base | 182 | 128 | 123 | 54 | 87.49515 | {"0": 66, "1": 116} | 5 | 0.027473 | 3 | 154.0462 | 128 | 0.039062 |
| workflow-adapted | 182 | 128 | 128 | 54 | 56.455349999999996 | {"0": 144, "1": 38} | 0 | 0.0 | 0 | n/a | 128 | 0.0 |

## Paired

| arm | comparison | paired_cases | projects | difference | lower_95 | upper_95 | left_only | right_only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| workflow-adapted | workflow-base | 182 | 21 | -0.027472527472527472 | -0.06716417910447761 | -0.005076142131979695 | 0 | 5 |

## Retries

| arm | retry_category | dispatched | next_attempt_validated | next_attempt_validation_rate |
| --- | --- | --- | --- | --- |
| workflow-base | diff_not_applicable | 30 | 2 | 0.066667 |
| workflow-base | malformed_diff | 61 | 0 | 0.0 |
| workflow-base | target_still_fails | 25 | 0 | 0.0 |
| workflow-adapted | malformed_diff | 38 | 0 | 0.0 |

## Reasons

| arm | reproduced_status | reason | count |
| --- | --- | --- | --- |
| workflow-base | not_checked | compile_failure | 1 |
| workflow-base | not_checked | diff_not_applicable | 23 |
| workflow-base | not_checked | duplicate_candidate | 14 |
| workflow-base | not_checked | malformed_diff | 48 |
| workflow-base | not_checked | none | 5 |
| workflow-base | not_checked | policy_rejection | 12 |
| workflow-base | not_checked | source_review_blocked | 18 |
| workflow-base | not_checked | stage_ValueError | 1 |
| workflow-base | not_checked | target_still_fails | 25 |
| workflow-base | unsupported | unsupported_recipe | 35 |
| workflow-adapted | not_checked | malformed_diff | 17 |
| workflow-adapted | not_checked | policy_rejection | 111 |
| workflow-adapted | not_checked | source_review_blocked | 18 |
| workflow-adapted | not_checked | stage_ValueError | 1 |
| workflow-adapted | unsupported | unsupported_recipe | 35 |
