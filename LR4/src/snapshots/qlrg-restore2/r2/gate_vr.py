"""Pre-declared gate for confirming the vision-LoRA restorer on official validation.

The decision uses only val_inner results of the development run:
  1. VR on LR4 beats A0 on LR4 with the lower 95% bound above zero, and
  2. VR on CLEAN is at most 1.0 point below A0 on CLEAN (the same CLEAN tolerance as earlier selections).
Exit code 0 means run the confirmation; 3 means skip it. The decision is written to gate.json.
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary_path = args.dev_run / "summary.json"
    decision = {"dev_run": str(args.dev_run), "rule": "VR-A0 LR4 ci_low > 0 and VR-A0 CLEAN delta >= -1.0"}
    final = args.dev_run / "train" / "final.pt"
    if not summary_path.is_file() or not final.is_file():
        decision.update(run=False, reason="development summary or trained checkpoint is missing")
    else:
        contrasts = json.loads(summary_path.read_text(encoding="utf-8")).get("eval_vr", {}).get("contrasts", {})
        lr4, clean = contrasts.get("VR LR4 - A0 LR4"), contrasts.get("VR CLEAN - A0 CLEAN")
        if lr4 is None or clean is None:
            decision.update(run=False, reason="VR contrasts are missing from the development summary")
        else:
            passed = lr4["ci_low"] is not None and lr4["ci_low"] > 0 and clean["delta_pp"] >= -1.0
            decision.update(run=bool(passed), lr4=lr4, clean=clean,
                            reason="passed" if passed else "gate not met on val_inner")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, indent=1), encoding="utf-8")
    print(json.dumps(decision, indent=1), flush=True)
    sys.exit(0 if decision["run"] else 3)


if __name__ == "__main__":
    main()
