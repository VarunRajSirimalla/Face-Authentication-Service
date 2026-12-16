"""Measure liveness (anti-spoof) performance on YOUR captures.

Dataset layout (photos taken through the SAME camera path as production):
    liveness_dataset/live/*.jpg        real people, real faces
    liveness_dataset/print/*.jpg       printed photos held to the camera
    liveness_dataset/screen/*.jpg      face shown on a phone/monitor
    liveness_dataset/replay/*.jpg      frames of a video replayed on a screen
(any folder other than `live` is treated as an attack type)

    python scripts/evaluate_liveness.py --dataset liveness_dataset --max-apcer 0.05
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def metrics(live, attacks, total_attacks, th):
    """Attacks blocked by the quality gates count as blocked (that is what production does)."""
    bpcer = float((np.array(live) < th).mean()) if len(live) else float("nan")
    apcer = {}
    for t, scores in attacks.items():
        accepted = int((np.array(scores) >= th).sum())
        apcer[t] = accepted / max(total_attacks[t], 1)
    return bpcer, apcer


def main():
    import cv2
    from app.domain.errors import FaceError
    from app.infrastructure.antispoof_liveness import build_liveness
    from app.infrastructure.config import Settings
    from app.infrastructure.insightface_engine import InsightFaceEngine

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="liveness_dataset")
    ap.add_argument("--max-apcer", type=float, default=0.05,
                    help="worst acceptable attack-acceptance rate for ANY attack type")
    a = ap.parse_args()

    settings = Settings()
    if settings.liveness_provider != "onnx":
        sys.exit("Set LIVENESS_PROVIDER=onnx (and the model path) in .env first.")
    engine, liveness = InsightFaceEngine(settings), build_liveness(settings)

    scores, totals, gated, files = {}, {}, {}, {}
    for d in sorted(p for p in Path(a.dataset).iterdir() if p.is_dir()):
        scores[d.name], gated[d.name], files[d.name] = [], 0, []
        imgs = [p for p in sorted(d.glob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        totals[d.name] = len(imgs)
        for p in imgs:
            img = cv2.imread(str(p))
            if img is None:
                gated[d.name] += 1
                continue
            try:
                face = engine.extract(img)
            except FaceError:
                gated[d.name] += 1
                continue
            s = liveness.score(img, face.bbox)
            scores[d.name].append(s)
            files[d.name].append((s, p.name))

    if "live" not in scores or not scores["live"]:
        sys.exit("Need liveness_dataset/live/ with usable photos.")
    live = scores.pop("live")
    live_total = totals.pop("live")
    attacks = {k: v for k, v in scores.items() if totals[k]}
    if not attacks:
        sys.exit("Need at least one attack folder (print/screen/replay).")

    print(f"\nlive: {len(live)}/{live_total} usable | mean={np.mean(live):.3f} "
          f"min={np.min(live):.3f} max={np.max(live):.3f}")
    for k, v in attacks.items():
        stat = f"mean={np.mean(v):.3f} max={np.max(v):.3f}" if v else "none scored"
        print(f"{k}: {len(v)}/{totals[k]} scored, {gated[k]} blocked by quality gates | {stat}")

    print("\nthreshold   BPCER(live rejected)   " + "   ".join(f"APCER[{k}]" for k in attacks))
    for th in np.arange(0.10, 0.96, 0.05):
        b, ap_ = metrics(live, attacks, totals, th)
        print(f"  {th:.2f}      {b:8.2%}            " + "   ".join(f"{ap_[k]:9.2%}" for k in attacks))

    ok = [t for t in np.arange(0.05, 0.99, 0.01)
          if max(metrics(live, attacks, totals, t)[1].values()) <= a.max_apcer]
    print()
    if ok:
        t = float(ok[0])
        b, ap_ = metrics(live, attacks, totals, t)
        print(f"Lowest threshold with every APCER <= {a.max_apcer:.0%}: {t:.2f}  "
              f"-> BPCER {b:.2%}, APCER " + ", ".join(f"{k} {v:.1%}" for k, v in ap_.items()))
        print(f"Suggested: THRESHOLD_LIVENESS={t:.2f}")
        if b > 0.10:
            print("WARNING: >10% of real people would be rejected. The pre-trained model does "
                  "not fit your camera well (see the notes on what to do).")
    else:
        print(f"No threshold keeps every attack type <= {a.max_apcer:.0%} APCER. "
              "Passive liveness alone is not enough for these attacks.")

    for k in attacks:
        worst = sorted(files[k], reverse=True)[:3]
        if worst:
            print(f"Highest-scoring {k} attacks (these fooled it most): "
                  + ", ".join(f"{n} ({s:.2f})" for s, n in worst))
    print("Lowest-scoring live photos: "
          + ", ".join(f"{n} ({s:.2f})" for s, n in sorted(files['live'])[:3]))


if __name__ == "__main__":
    main()