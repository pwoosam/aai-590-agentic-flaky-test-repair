# Flaky-test repair experiment

**Endpoint: five consecutive post-patch passes; local reproduction and assertion preservation were not checked.**

## Funnel

| arm | selected | attempted | rejected | inconclusive_or_not_attempted | median_seconds_all | retry_count_distribution | five_pass_count | five_pass_rate_selected | first_attempt_five_pass | median_seconds_five_pass | returned_candidate | five_pass_rate_with_candidate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| workflow-base | 182 | 128 | 122 | 57 | 58.932100000000005 | {"0": 92, "1": 90} | 3 | 0.016484 | 3 | 118.6497 | 127 | 0.023622 |
| workflow-adapted | 182 | 128 | 127 | 55 | 48.0068 | {"0": 175, "1": 7} | 0 | 0.0 | 0 | n/a | 127 | 0.0 |

## Paired

| arm | comparison | paired_cases | projects | difference | lower_95 | upper_95 | left_only | right_only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| workflow-adapted | workflow-base | 182 | 21 | -0.016483516483516484 | -0.048 | 0.0 | 0 | 3 |

## Retries

| arm | retry_category | dispatched | next_attempt_validated | next_attempt_validation_rate |
| --- | --- | --- | --- | --- |
| workflow-base | compile_failure | 6 | 0 | 0.0 |
| workflow-base | diff_not_applicable | 19 | 0 | 0.0 |
| workflow-base | malformed_diff | 29 | 0 | 0.0 |
| workflow-base | target_still_fails | 36 | 0 | 0.0 |
| workflow-adapted | malformed_diff | 7 | 0 | 0.0 |

## Reasons

| arm | reproduced_status | reason | count |
| --- | --- | --- | --- |
| workflow-base | not_checked | compile_failure | 1 |
| workflow-base | not_checked | diff_not_applicable | 19 |
| workflow-base | not_checked | duplicate_candidate | 3 |
| workflow-base | not_checked | malformed_diff | 29 |
| workflow-base | not_checked | maven_error | 2 |
| workflow-base | not_checked | none | 3 |
| workflow-base | not_checked | policy_rejection | 44 |
| workflow-base | not_checked | provider_invalid_or_unreachable | 1 |
| workflow-base | not_checked | source_review_blocked | 18 |
| workflow-base | not_checked | stage_ValueError | 1 |
| workflow-base | not_checked | target_still_fails | 26 |
| workflow-base | unsupported | unsupported_recipe | 35 |
| workflow-adapted | not_checked | malformed_diff | 1 |
| workflow-adapted | not_checked | policy_rejection | 126 |
| workflow-adapted | not_checked | provider_invalid_or_unreachable | 1 |
| workflow-adapted | not_checked | source_review_blocked | 18 |
| workflow-adapted | not_checked | stage_ValueError | 1 |
| workflow-adapted | unsupported | unsupported_recipe | 35 |
