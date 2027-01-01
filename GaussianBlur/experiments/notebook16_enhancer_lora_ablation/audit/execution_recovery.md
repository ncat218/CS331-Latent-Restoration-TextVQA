# Execution recovery

- Initial frozen A/B full evaluation job 218000 failed after 309 completed questions per arm because Exact Match called `choose_answer` on question 36153, whose answers normalize to empty strings. The primary soft-accuracy implementation and generated predictions were unaffected.
- `eval16.py` now returns Exact Match 0 for this edge case. The first 309 saved rows in A and B were rechecked against the corrected function: 0 mismatches.
- A/B was resubmitted as job 218610 with resumable JSONL files, starting at the first missing question; no inference results were deleted.
- Stale downstream jobs 218035, 218047?218049, 218060, 218071, 218092?218094 were canceled because their dependency on failed 218000 could never be satisfied.
- Jobs 218024 and 218002 depend only on currently running training jobs 218013 and 217966, respectively. They are valid immediate dependencies. No new report or optional jobs are queued until all six primary prediction files complete.
- Jobs 169978?169980 belong to older work and were not modified.
- Direct report job 218622 uses afterany on the three primary evaluation jobs. It will run when they end and explicitly fail if any arm lacks 1,000 predictions; it cannot enter DependencyNeverSatisfied due to an upstream failure.
