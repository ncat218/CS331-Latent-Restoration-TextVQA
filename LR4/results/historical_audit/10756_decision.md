# S0 diagnostic memo

Mode full. Grounding usable for 150/792 questions.
Grounding policy: provisional_ocr_150.
O3-O5 use provisional OCR matches pending human review.

Paired 95% image-cluster intervals

- O1 vs O0 (all, 792 questions, 500 images): +18.17 pp [+15.17, +21.19]
- O2 vs O0 (all, 792 questions, 500 images): +16.72 pp [+13.95, +19.57]
- O1 vs O0 (grounded, 150 questions, 150 images): +22.00 pp [+15.33, +28.87]
- O2 vs O0 (grounded, 150 questions, 150 images): +17.40 pp [+11.27, +23.87]
- O3 vs O0 (grounded, 150 questions, 150 images): +18.47 pp [+12.53, +24.73]
- O4 vs O0 (grounded, 150 questions, 150 images): +0.00 pp [+0.00, +0.00]
- O5 vs O0 (grounded, 150 questions, 150 images): +20.47 pp [+14.33, +26.93]
- O3 vs O2 (grounded, 150 questions, 150 images): +1.07 pp [+0.00, +2.80]
- O3 vs O4 (grounded, 150 questions, 150 images): +18.47 pp [+12.53, +24.73]
- O5 vs O3 (grounded, 150 questions, 150 images): +2.00 pp [+0.00, +4.67]

Inspect the alignment gate, mask overlays and coverage before interpreting these effects.
Treat O1 as a clean-feature reference and O2–O5 as label-assisted diagnostic interventions.
O1 shows positive clean-feature headroom. Inspect O2–O5 before selecting an S1 design.
