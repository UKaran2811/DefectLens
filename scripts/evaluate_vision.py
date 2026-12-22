import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from visionforge.core.config import ARTIFACTS
from visionforge.data.pcb_bank import images, mask_for
from visionforge.data.taxonomy import SUBSETS
from visionforge.vision.detector import Detector

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="data/processed/1cls")
ap.add_argument("--subsets", nargs="+", default=SUBSETS)
a = ap.parse_args()
results = {}
for s in a.subsets:
    if not (ARTIFACTS / f"{s}.pt").exists():
        print(s, "skipped: no trained model")
        continue
    model, root = Detector.load(ARTIFACTS / f"{s}.pt"), Path(a.data_root) / s
    y, score, px_y, px_s = [], [], [], []
    for label, kind in ((0, "good"), (1, "bad")):
        for p in images(root / "test" / kind):
            amap = model.anomaly_map(Image.open(p))
            y.append(label)
            score.append(float(amap.max()))
            mask = np.zeros(amap.shape, bool)
            if label:
                mask = np.array(Image.open(mask_for(root, p)).convert("L")) > 0
            px_y.append(mask[::4, ::4].ravel())  # every 4th pixel, to fit in memory
            px_s.append(amap[::4, ::4].ravel())
    px_y, px_s = np.concatenate(px_y), np.concatenate(px_s)
    pred, hit = np.array(score) > model.threshold, px_s > model.threshold
    results[s] = {"image_auroc": roc_auc_score(y, score), "image_ap": average_precision_score(y, score),
                  "image_f1": f1_score(y, pred), "pixel_auroc": roc_auc_score(px_y, px_s),
                  "pixel_iou": float((hit & px_y).sum() / max(1, (hit | px_y).sum()))}
    print(s, results[s])
Path("artifacts/vision_metrics.json").write_text(json.dumps(results, indent=2))
