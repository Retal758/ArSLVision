"""End-to-end check of the unified program on test images.

python tools/self_test.py --data /content/data --n 60

1. Runs analyze() on n random test images (all tasks, all members).
2. Accuracy of every model on these images (it should be close to the reported test accuracy).
3. Checks that the framework reproduces the saved Stage 1-4 outputs: for each branch, the share of images where
   the predicted letter is the same as in the saved results (expected: about 100%; small differences come from
   float16 vs float32 on the GPU).
4. Copies 8 test images to examples/ for the web application.
"""
import os, sys, argparse, shutil, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arslvision import ArSLVision
from arslvision.framework import BACKBONE

def run_self_test(S, data="/content/data", n=60):
    fw = S.cfg["framework"]
    idx = pd.read_csv(S.paths(f"{fw['stage1_2_dir']}/index.csv"))
    test_rows = np.where(idx.split.values == "test")[0]
    rows = np.random.RandomState(42).choice(test_rows, n, replace=False)
    img_dir = f"{data}/sign_data/images"
    files = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}

    s1 = np.load(S.paths(f"{fw['stage1_2_dir']}/stage1_wbf.npz"))
    saved = {f"Det: {dn}": s1["det_prob"][k] for k, dn in enumerate(s1["det_names"])}
    for m in S.framework.members:
        for v in ["masked", "crop"]:
            saved[f"Cls-{v}: {BACKBONE[m]} ({m})"] = np.load(S.paths(f"{fw['stage3_dir']}/{m}/{m}_{v}_probs.npz"))["probs"]

    correct, agree, times = {}, {}, []
    for k, r in enumerate(rows):
        res = S.analyze(f"{img_dir}/{files[idx.stem[r]]}")
        y = S.names[idx.class_id[r]]
        for c in res["classification"]:
            correct.setdefault(f"{c['member']} | {c['assignment']} | {c['model']}", []).append(c["letter"] == y)
        correct.setdefault("FRAMEWORK (final)", []).append(res["framework"]["letter"] == y)
        for b, p in res["framework"]["all_branch_probs"].items():
            correct.setdefault(f"framework branch | {b}", []).append(S.names[int(p.argmax())] == y)
            if b in saved:
                agree.setdefault(b, []).append(int(p.argmax()) == int(saved[b][r].argmax()))
        times.append(res["total_ms"])
        if (k + 1) % 10 == 0: print(f"{k + 1}/{len(rows)} images", flush=True)

    acc = pd.Series({k: np.mean(v) for k, v in correct.items()}).rename("accuracy_on_sample")
    print(f"\nAccuracy on {n} test images:"); print(acc.round(3).to_string())
    ag = pd.Series({k: np.mean(v) for k, v in agree.items()}).rename("same_letter_as_saved")
    print("\nAgreement with the saved Stage 1-3 outputs:"); print(ag.round(3).to_string())
    print(f"\nmean time per image (all tasks): {np.mean(times[1:]):.0f} ms on {S.device}")

    ex_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
    os.makedirs(ex_dir, exist_ok=True)
    for r in rows[:8]:
        shutil.copy(f"{img_dir}/{files[idx.stem[r]]}", f"{ex_dir}/{S.names[idx.class_id[r]]}_{idx.stem[r]}.jpg")
    print("examples copied to", ex_dir)
    return acc, ag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/data")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    run_self_test(ArSLVision(), a.data, a.n)
