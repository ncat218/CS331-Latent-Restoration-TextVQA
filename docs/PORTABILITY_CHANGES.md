# Export adaptations

1. Original code snapshots, run/binding metadata and result files are retained separately by source root. Recorded absolute paths remain as historical evidence.
2. Notebook outputs, execution counts and widget metadata were removed. Code cells are preserved. Original notebook hashes and transformations are recorded in EXPORT_CHANGES.json.
3. tools/configuration.py and configs/paths.example.json supply local asset paths and checkpoint-hash checks. LR4/scripts/infer.py and GaussianBlur/scripts/infer.py call the archived model modules. These new helpers are not claimed as historical benchmark source.
4. LR4/scripts/train.py reuses the archived matched-study worker and rejects a changed split/source. It writes into an external directory and limits sparse checkpoint writes. It does not reproduce the original interrupted/resumed training trajectory byte for byte.
5. demo/server.py derives from demo/historical/server.py by replacing asset locations and making the bind address configurable with localhost as the default. The historical dependency source is preserved under demo/dependencies. demo/start.py checks local files and reads a runtime token from the environment; no token is shipped.
6. tools/prepare_notebook.py generates a path-adapted notebook outside the repository. It does not edit the archived notebook.
7. Build/editor caches and egg-info were removed only from staging. STAGING_CLEANUP.json records the removed directories. Original HPC directories were not modified.
8. Copied author-note links to unexported workspace files are rendered as literal provenance references. Runnable file links are supplied in EXPERIMENT_INDEX.md.

No training, inference, Slurm submission or GitHub push occurred in this export. Only module construction on CPU was used for parameter-count/import verification.
