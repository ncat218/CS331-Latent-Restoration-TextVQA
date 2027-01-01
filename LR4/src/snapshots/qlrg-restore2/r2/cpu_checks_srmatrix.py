"""Login-node checks for r2.sr_matrix: imports, archived boxes and view construction. No GPU, no Qwen weights."""

import py_compile
from pathlib import Path

from qlrg.common import sha256
from qlrg.experiment import paired_images
from r2.common import MAIN_S1, setup


def main():
    py_compile.compile(str(Path(__file__).with_name("sr_matrix.py")), doraise=True)
    from r2.sr_matrix import ARM_NAMES, LAYOUTS, SELECTOR, SELECTOR_BENCHMARK, arm_name
    from scripts.crop_matrix import view_plan
    from scripts.crop_restore_followup import load_boxes

    S = setup()
    a2 = {"path": str(MAIN_S1 / "variants/A2/checkpoint.pt"), "sha256": sha256(MAIN_S1 / "variants/A2/checkpoint.pt")}
    proposals, _ = load_boxes(SELECTOR_BENCHMARK, S["dataset_hashes"]["official_val"], a2)
    boxes = proposals[SELECTOR]
    manifest = S["manifests"]["official_val"]
    expected = {(im["image_id"], q["question_id"]) for im in manifest["images"] for q in im["questions"]}
    assert boxes.keys() == expected, "archived boxes do not cover the official questions"
    missing = sum(1 for v in boxes.values() if v["box"] is None)
    image = manifest["images"][0]
    _, lr4 = paired_images(S["paths"]["textvqa"], image)
    box = boxes[(image["image_id"], image["questions"][0]["question_id"])]["box"]
    for budget in ("fair576", "native"):
        for layout in LAYOUTS:
            flags = (False, False) if layout == "fusion" else (False,)
            views, names, _, tokens = view_plan(lr4, box, layout, budget, flags)
            print(budget, layout, names, [v.size for v in views], tokens)
    assert len(ARM_NAMES) == 24 and arm_name("SR", "A2", "native", "fusion") in ARM_NAMES
    print(f"boxes: {len(boxes)} questions, {missing} without a box")
    print("SRMATRIX CPU CHECKS PASSED")


if __name__ == "__main__":
    main()
