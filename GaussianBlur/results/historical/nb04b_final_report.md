# Notebook 04b — review status and Notebook 05 decision

## Completed work

- All 312 visual cases are available: 54 changed and 100 unchanged from Notebook 03; 58 changed and 100 unchanged from Notebook 04.
- Reviewer 2 filled ROI quality, original/blurred readability, and character/number preservation for all 312 cases. See `reviewer2_disclosure.md` for its prior exposure to some changed-case results.
- The received reviewer 1 file has 312 ROI labels, but every row is explicitly marked preliminary and its readability/preservation judgments are all `uncertain`. The raw file is preserved as `reviewer1_received_raw.csv`; the analysis copy `reviewer1.csv` leaves those unevaluated fields blank.

## Agreement and adjudication

- ROI agreement: **90/312 (28.8%)**; Cohen's κ **0.016**.
- **222 ROI disagreements** are listed in `adjudication_needed.csv`. The four other requested judgments have no usable reviewer 1 labels, so their agreement and κ are pending.
- `roi_comparison.csv` remains pending adjudication. Do not pool changed and unchanged cases to report an overall ROI error rate.

## Notebook 05

The current review cannot support a defensible choice among ROI reliability, text-preserving enhancement, and reasoning transfer. The first action is to obtain a full independent reviewer 1 rereview of all five requested judgments or independent adjudication of the 222 ROI conflicts. Reviewer 2's labels suggest ROI reliability warrants investigation, but the near-zero agreement prevents treating that as a settled conclusion.

See `reviewer1_quality_audit.md` and `agreement_report.md` for the exact counts. No training, inference, GPU job, checkpoint or old source code was changed.
