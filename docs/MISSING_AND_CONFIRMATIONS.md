# Missing artifacts and decisions

- Original 11305 run.json has source=null. A complete source checkout identity for the original launch is unverified. Core modules, recipe, later checkpoint-compatible snapshots and checkpoint hashes are retained.
- The locked T01–T06 sdrpn_select.py hash 63fac7df20f472079690128531334bb7eccf3b4ecd6481c46c0f199956c33d92 is absent from copied snapshots. Read-only Git recovery examined the four available commits touching that path and found no byte-identical version. Other selector implementations remain archived; they must not be silently substituted as an exact historical replay.
- Five unique unresolved individual source hashes remain (see UNRESOLVED_SOURCE_HASHES.json). Some concern an earlier failed preflight/B2-v2 or an audit helper rather than the final selected checkpoint. This distinction is visible in the original metadata paths.
- S1a, A1 and S1b-blur primary checkpoint checksums still need confirmation. Additional VR/SR/crop/clean-control references are preserved in CHECKPOINT_REFERENCES.json. Most trained weights have no supplied public download URL. No binary weights are included.
- A separate config.json for 11305 does not exist in the collected path. Its actual config is embedded in run.json and exported as configs/s1b_11305.json. A1_clean/A2_clean paths were incorrect aliases; actual A1clean/A2clean training metadata was fetched successfully.
- D01 failed during the live-grounding comparison and has partial cost evidence only. D02 has no verified complete code/result pair in this export. Neither is presented as a completed accuracy benchmark.
- Some raw prediction JSONL and historical notebook output/image artifacts are excluded. Retain or retrieve those original files externally for exact CI recomputation and qualitative case review; summarized results are not sufficient for recomputing every CI.
- The original NB06 full Python/CUDA environment fingerprint is incomplete. GPU replay of the staged repository has not been performed. The local host has a different Python version; successful syntax/CLI/CPU import checks are not GPU validation.
- Confirm checkpoint hosting, redistribution permissions and license of the group's code before public release. The bundled report/slide versions should be checked against the final submitted versions; PDFs are archived as supplied, not edited.

No confirmation is needed to keep reviewing the staging directory. These are outstanding provenance/publication issues, not invented missing results.
