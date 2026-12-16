"""Measure FAR/FRR on YOUR photos and suggest a match threshold.

Dataset layout:   dataset/<person_name>/*.jpg   (>= 5 photos per person, real conditions)

    python scripts/evaluate_thresholds.py --dataset dataset --target-far 0.001
"""
import argparse
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.domain.errors import FaceError                    # noqa: E402
from app.infrastructure.config import Settings             # noqa: E402
from app.infrastructure.insightface_engine import InsightFaceEngine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--target-far", type=float, default=0.001)
    ap.add_argument("--model-dir", default="./models")
    a = ap.parse_args()

    engine = InsightFaceEngine(Settings(model_dir=a.model_dir))
    embs, names, skipped = {}, {}, 0
    skip_reasons = {}
    for pdir in sorted(p for p in Path(a.dataset).iterdir() if p.is_dir()):
        for img_path in sorted(pdir.glob("*")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            try:
                emb = extract_with_padding(engine, img).embedding
                embs.setdefault(pdir.name, []).append(emb)
                names.setdefault(pdir.name, []).append(img_path.name)
            except FaceError as e:
                skipped += 1
                skip_reasons[e.code] = skip_reasons.get(e.code, 0) + 1
                print(f"skip {pdir.name}/{img_path.name}: {e.code} - {e.message}")

    genuine, genuine_names, impostor = [], [], []
    for person, lst in embs.items():
        for (ia, x), (ib, y) in itertools.combinations(enumerate(lst), 2):
            genuine.append(float(x @ y))
            genuine_names.append((genuine[-1], names[person][ia], names[person][ib]))
    for (_, l1), (_, l2) in itertools.combinations(embs.items(), 2):
        impostor += [float(x @ y) for x in l1 for y in l2]
    if not genuine or not impostor:
        sys.exit("Need >=2 people with >=2 usable photos each.")

    g, i = np.array(genuine), np.array(impostor)
    if skip_reasons:
        print("\nSkipped images by reason:", dict(sorted(skip_reasons.items())))
        print("(many LOW_QUALITY -> relax MIN_SHARPNESS / MIN_DET_SCORE or fix capture conditions)")
    print(f"\npeople={len(embs)} genuine_pairs={len(g)} impostor_pairs={len(i)} skipped={skipped}")
    print(f"genuine  mean={g.mean():.3f} min={g.min():.3f}")
    print(f"impostor mean={i.mean():.3f} max={i.max():.3f}\n")
    print("Lowest 5 same-person pairs (look at these photos):")
    for sc, fa, fb in sorted(genuine_names)[:5]:
        print(f"  {sc:.3f}  {fa}  vs  {fb}")
    print()
    print("threshold    FAR        FRR")
    for th in np.arange(0.30, 0.76, 0.05):
        print(f"  {th:.2f}    {(i >= th).mean():8.4%}  {(g < th).mean():8.4%}")

        # Threshold for the target FAR on this sample (can be unsafely low with few people) ...
    far_ok = [t for t in np.arange(0.20, 0.90, 0.005) if (i >= t).mean() <= a.target_far]
    t_far = float(far_ok[0]) if far_ok else 0.90
    # ... so also keep a safety margin above the worst impostor seen, with a sane floor.
    t_margin = float(i.max()) + 0.25
    t = max(t_far, t_margin, 0.45)
    t = float(np.ceil(t * 20) / 20)          # round up to nearest 0.05
    print(f"\nThreshold for FAR <= {a.target_far:.3%} on this sample : {t_far:.3f}")
    print(f"Worst impostor + 0.25 safety margin                   : {t_margin:.3f}")
    print(f"Suggested: THRESHOLD_MATCH={t:.2f}  THRESHOLD_REVIEW={max(t - 0.10, 0.30):.2f}"
          f"   (FAR {(i >= t).mean():.4%}, FRR {(g < t).mean():.2%})")
    print("Caveat: genuine pairs from one session are optimistic; re-test on photos taken on")
    print("different days/lighting, and include lookalikes/relatives if possible.")

def extract_with_padding(engine, img):
    """Evaluation-only helper for tightly cropped dataset photos."""
    try:
        return engine.extract(img)
    except FaceError as e:
        if e.code not in ("NO_FACE", "FACE_TOO_SMALL"):
            raise
    h, w = img.shape[:2]
    padded = cv2.copyMakeBorder(img, h // 2, h // 2, w // 2, w // 2,
                                cv2.BORDER_CONSTANT, value=(127, 127, 127))
    longest = max(padded.shape[:2])
    if longest < 640:                      # upscale so the face is big enough for the gates
        f = 640 / longest
        padded = cv2.resize(padded, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return engine.extract(padded)          # may still raise FaceError -> counted as skipped

if __name__ == "__main__":
    main()
